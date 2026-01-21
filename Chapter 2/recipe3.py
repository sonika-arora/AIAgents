"""
Chapter 2 - Recipe 3: Research Assistant with MCP
A ReAct agent that uses Model Context Protocol to access filesystem and web search tools.
"""

import os
import asyncio
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.tools import tool
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_mcp_adapters.sessions import StdioConnection
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from mcp import StdioServerParameters

# Load environment variables from .env file
load_dotenv()


# Fallback tools in case MCP servers fail
@tool
def list_files(directory: str = ".") -> str:
    """List files and directories in the specified path."""
    try:
        path = Path(directory)
        items = list(path.iterdir())
        files = [f"📄 {item.name}" for item in items if item.is_file()]
        dirs = [f"📁 {item.name}/" for item in items if item.is_dir()]
        return "\n".join(dirs + files) if (dirs or files) else "Directory is empty"
    except Exception as e:
        return f"Error listing directory: {e}"


@tool
def read_file(file_path: str) -> str:
    """Read the contents of a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return f"File: {file_path}\n\n{content[:2000]}"  # Limit to first 2000 chars
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def get_file_info(file_path: str) -> str:
    """Get information about a file (size, type, extension)."""
    try:
        path = Path(file_path)
        if not path.exists():
            return f"File not found: {file_path}"
        
        size = path.stat().st_size
        is_file = path.is_file()
        extension = path.suffix
        
        info = f"Path: {file_path}\n"
        info += f"Type: {'File' if is_file else 'Directory'}\n"
        if is_file:
            info += f"Size: {size} bytes\n"
            info += f"Extension: {extension}\n"
        
        return info
    except Exception as e:
        return f"Error getting file info: {e}"


def get_llm_model(provider: str = None):
    """
    Get LLM model based on provider.
    Supports multiple FREE and paid options.
    
    Args:
        provider: One of 'ollama', 'gemini', 'groq', 'openai', 'anthropic'
                 If None, auto-detects based on available API keys.
    
    Returns:
        Configured chat model
    """
    # Auto-detect if not specified
    if provider is None:
        if os.environ.get("GROQ_API_KEY"):
            provider = "groq"
        elif os.environ.get("GOOGLE_API_KEY"):
            provider = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            # Default to Ollama (free, local)
            provider = "ollama"
            print("No API keys found. Defaulting to Ollama (free, local model).")
            print("Install with: curl -fsSL https://ollama.com/install.sh | sh")
            print("Then run: ollama pull llama2")
    
    provider = provider.lower()
    
    if provider == "ollama":
        # FREE - Runs locally, no API key needed
        from langchain_community.chat_models import ChatOllama
        print("Using Ollama (FREE, local)")
        return ChatOllama(
            model="llama2",  # or "mistral", "codellama", etc.
            temperature=0
        )
    
    elif provider == "gemini":
        # FREE tier available - 60 requests/minute
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found. Get free key at: "
                "https://makersuite.google.com/app/apikey"
            )
        print("Using Google Gemini (FREE tier)")
        return ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=api_key,
            temperature=0
        )
    
    elif provider == "groq":
        # FREE tier - Very fast inference
        from langchain_groq import ChatGroq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Get free key at: "
                "https://console.groq.com/"
            )
        print("Using Groq (FREE tier, fast inference)")
        return ChatGroq(
            model="llama-3.1-8b-instant",  # Current model as of Jan 2026
            groq_api_key=api_key,
            temperature=0
        )
    
    elif provider == "openai":
        # Paid, but new users get free credits
        from langchain_openai import ChatOpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found. Sign up at: "
                "https://platform.openai.com/"
            )
        print("Using OpenAI GPT-4")
        return ChatOpenAI(
            model="gpt-4",
            openai_api_key=api_key,
            temperature=0
        )
    
    elif provider == "anthropic":
        # Paid - High quality
        from langchain_anthropic import ChatAnthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Sign up at: "
                "https://console.anthropic.com/"
            )
        print("Using Anthropic Claude")
        return ChatAnthropic(
            model="claude-sonnet-4-20250514",
            api_key=api_key
        )
    
    else:
        raise ValueError(
            f"Unknown provider: {provider}. "
            "Choose from: ollama, gemini, groq, openai, anthropic"
        )


# Define the agent state
class AgentState(TypedDict):
    """State that flows through the ReAct graph."""
    messages: Annotated[list, add_messages]


async def create_mcp_toolkit(documents_path: str = None):
    """
    Create a toolkit combining tools from multiple MCP servers.
    
    Args:
        documents_path: Path to documents directory for filesystem server.
                       If None, uses current working directory.
    
    Returns:
        List of tools from all connected MCP servers.
    """
    tools = []
    
    # Default to current directory if no path specified
    if documents_path is None:
        documents_path = os.getcwd()
    
    # Configure filesystem MCP server
    filesystem_params = StdioServerParameters(
        command="npx",
        args=[
            "-y",
            "@modelcontextprotocol/server-filesystem",
            documents_path,
        ],
    )
    
    # Configure Brave Search MCP server
    brave_api_key = os.environ.get("BRAVE_API_KEY")
    if not brave_api_key:
        print("Warning: BRAVE_API_KEY not found. Search functionality will be limited.")
        print("Set it with: export BRAVE_API_KEY=your_api_key")
    
    brave_search_params = StdioServerParameters(
        command="npx",
        args=[
            "-y",
            "@modelcontextprotocol/server-brave-search",
        ],
        env={"BRAVE_API_KEY": brave_api_key} if brave_api_key else None,
    )
    
    # Connect to filesystem server using StdioConnection
    print(f"Connecting to filesystem MCP server (path: {documents_path})...")
    try:
        filesystem_config = {
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                documents_path
            ]
        }
        filesystem_connection = StdioConnection(filesystem_config)
        fs_tools = await load_mcp_tools(None, connection=filesystem_connection)
        tools.extend(fs_tools)
        print(f"  ✓ Loaded {len(fs_tools)} filesystem tools")
    except Exception as e:
        import traceback
        print(f"  ✗ Failed to connect to filesystem server:")
        print(f"     Error: {e}")
        traceback.print_exc()
    
    # Connect to search server
    if brave_api_key:
        print("Connecting to Brave Search MCP server...")
        try:
            search_config = {
                "transport": "stdio",
                "command": "npx",
                "args": [
                    "-y",
                    "@modelcontextprotocol/server-brave-search"
                ],
                "env": {"BRAVE_API_KEY": brave_api_key}
            }
            search_connection = StdioConnection(search_config)
            search_tools = await load_mcp_tools(None, connection=search_connection)
            tools.extend(search_tools)
            print(f"  ✓ Loaded {len(search_tools)} search tools")
        except Exception as e:
            import traceback
            print(f"  ✗ Failed to connect to search server:")
            print(f"     Error: {e}")
            traceback.print_exc()
    
    # If no MCP tools available, use fallback Python tools
    if not tools:
        print("  ⚠️  MCP servers unavailable. Using fallback Python tools instead.")
        tools = [list_files, read_file, get_file_info]
        print(f"  ✓ Loaded {len(tools)} fallback tools")
    
    print(f"\nTotal tools available: {len(tools)}")
    for tool_item in tools:
        desc = getattr(tool_item, 'description', 'No description')
        name = getattr(tool_item, 'name', str(tool_item))
        print(f"  - {name}: {desc[:80]}...")
    
    return tools


async def build_research_agent(documents_path: str = None, llm_provider: str = None):
    """
    Build a ReAct research agent with MCP tool integration.
    
    Args:
        documents_path: Path to documents directory for filesystem access.
        llm_provider: LLM provider to use ('ollama', 'gemini', 'groq', 'openai', 'anthropic')
                     If None, auto-detects based on available API keys.
    
    Returns:
        Compiled LangGraph agent.
    """
    # Create MCP toolkit
    tools = await create_mcp_toolkit(documents_path)
    
    # Initialize LLM model (supports multiple providers including FREE options)
    model = get_llm_model(llm_provider)
    model_with_tools = model.bind_tools(tools)
    
    # Define agent node - calls LLM to reason and decide on actions
    def agent(state: AgentState):
        """Agent node: Reasons about the problem and decides what to do next."""
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    
    # Define conditional edge - decides whether to continue or end
    def should_continue(state: AgentState):
        """
        Conditional edge: Route to tools if agent wants to act, 
        or END if agent has final answer.
        """
        last_message = state["messages"][-1]
        
        if last_message.tool_calls:
            return "tools"
        
        return END
    
    # Build the graph
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("agent", agent)
    # ToolNode with error handling - continues even if some tools fail
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    
    # Set entry point
    graph.set_entry_point("agent")
    
    # Add edges
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")
    
    # Compile and return
    return graph.compile()


async def run_research_assistant(query: str, documents_path: str = None, llm_provider: str = None, verbose: bool = True):
    """
    Run the research assistant with a query.
    
    Args:
        query: The research question or task.
        documents_path: Path to documents directory.
        llm_provider: LLM provider ('ollama', 'gemini', 'groq', 'openai', 'anthropic')
        verbose: Whether to print detailed execution trace.
    
    Returns:
        Final response from the agent.
    """
    print("\n" + "="*80)
    print("RESEARCH ASSISTANT WITH MCP")
    print("="*80)
    print(f"\nQuery: {query}\n")
    
    # Build the agent
    agent = await build_research_agent(documents_path, llm_provider)
    
    # Prepare initial state with system context
    current_dir = os.getcwd()
    system_message = {
        "role": "system",
        "content": f"You are a helpful research assistant. The current working directory is: {current_dir}. Use relative paths like './file.py' or just 'file.py' when accessing files."
    }
    initial_state = {
        "messages": [
            system_message,
            {"role": "user", "content": query}
        ]
    }
    
    # Run the agent
    print("\n" + "-"*80)
    print("AGENT EXECUTION TRACE")
    print("-"*80 + "\n")
    
    step = 0
    final_response = None
    
    async for event in agent.astream(initial_state):
        step += 1
        
        if verbose:
            for node_name, node_state in event.items():
                print(f"Step {step}: {node_name.upper()}")
                
                if node_name == "agent":
                    last_msg = node_state["messages"][-1]
                    
                    # Check for reasoning/thinking
                    if hasattr(last_msg, 'content') and last_msg.content:
                        print(f"  Reasoning: {last_msg.content[:200]}...")
                    
                    # Check for tool calls
                    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
                        print(f"  Tool Calls:")
                        for tool_call in last_msg.tool_calls:
                            print(f"    - {tool_call['name']}({tool_call.get('args', {})})")
                    
                    final_response = last_msg
                
                elif node_name == "tools":
                    print(f"  Executing tools...")
                    for msg in node_state["messages"]:
                        if hasattr(msg, 'content'):
                            result = str(msg.content)[:150]
                            print(f"    Result: {result}...")
                
                print()
    
    print("-"*80)
    print("FINAL ANSWER")
    print("-"*80 + "\n")
    
    if final_response and hasattr(final_response, 'content'):
        print(final_response.content)
    else:
        print("No final response generated.")
    
    print("\n" + "="*80 + "\n")
    
    return final_response


# Example usage
async def main():
    """Example usage of the research assistant."""
    
    print("\n" + "="*80)
    print("RECIPE 3: REAL-WORLD SCENARIO - Competitive Strategy Analysis")
    print("="*80)
    print("\nScenario: Your competitor just launched a new AI product.")
    print("Task: Analyze internal docs + web research to draft response strategy")
    print("\nMCP Powers:")
    print("  • Filesystem MCP → Access internal company documents")
    print("  • Brave Search MCP → Research competitor announcements")
    print("  • Agent → Synthesize both sources into actionable strategy")
    print("="*80 + "\n")
    
    # Example 1: Internal document analysis (MCP Filesystem)
    print("\n📁 STEP 1: Analyzing Internal Company Documents")
    print("-" * 80)
    print("The agent will use MCP to read multiple internal files...")
    print()
    
    await run_research_assistant(
        query="""First, list what files are in the 'company_docs' directory.
        Then read q3_launch_plan.md and tell me about our upcoming product launch.""",
        documents_path=os.getcwd()
    )
    
    print("\n\n" + "="*80)
    print("🌐 STEP 2: THE FULL RECIPE 3 - Internal + External Research")
    print("="*80)
    print("\nThis is Steps 3 & 4 from the chapter:")
    print("  Step 3: Agent reads internal docs AND searches web")
    print("  Step 4: Agent synthesizes both sources into strategy")
    print("="*80 + "\n")
    
    await run_research_assistant(
        query="""I need you to research our competitor landscape and draft a response strategy.

Here's what I need:

STEP 1 - Internal Analysis:
- Read 'company_docs/q3_launch_plan.md' to understand our upcoming AgentHub launch
- Read 'company_docs/competitor_analysis.md' to see our existing competitor research

STEP 2 - External Research:
- Search the web for 'AI agent platform launches 2026' to find recent competitor news
- Search for 'AutoAgent FlowAI new features 2026' to check what our main competitors announced

STEP 3 - Synthesize:
- Compare what we found in our internal docs vs what's happening in the market
- Identify any gaps or opportunities
- Draft 3 key recommendations for our launch strategy

This combines MCP Filesystem (internal) + MCP Brave Search (external) exactly like the chapter!""",
        documents_path=os.getcwd()
    )
    
    # Example 2: Research query (requires BRAVE_API_KEY)
    # await run_research_assistant(
    #     query="What are the latest developments in AI agents as of 2026? "
    #           "Search for recent information and summarize the key trends.",
    #     documents_path=os.getcwd()
    # )
    
    # Example 3: Combined internal + external research
    # await run_research_assistant(
    #     query="What do our internal docs say about the Q3 product launch, "
    #           "and how does it compare to what competitors announced recently?",
    #     documents_path="/path/to/documents"
    # )


if __name__ == "__main__":
    asyncio.run(main())
