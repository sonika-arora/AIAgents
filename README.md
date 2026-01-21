# Chapter 2: The ReAct Pattern - Research Assistant with MCP

This project implements **Recipe 3** from Chapter 2, demonstrating a ReAct (Reasoning and Acting) agent that uses the Model Context Protocol (MCP) to access real-world tools.

## What is ReAct?

ReAct is an agent pattern that combines **reasoning** and **acting** in an iterative loop:

1. **Think**: The agent reasons about what to do next
2. **Act**: The agent executes a tool or action
3. **Observe**: The agent sees the results
4. **Repeat**: The agent thinks again based on new information

This mirrors how humans solve complex problems - we don't just act blindly, we think, try something, evaluate the results, and adapt.

## What is MCP?

Model Context Protocol (MCP) is a standardized way to connect AI agents to external tools and data sources. Instead of writing custom integrations for every API, database, or service, you connect to MCP servers that expose capabilities through a common interface.

Benefits:
- **Standardized**: One protocol for all tool integrations
- **Discoverable**: Tools advertise their capabilities automatically
- **Secure**: Proper authentication and permission handling
- **Modular**: Add new tools without changing agent code

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Research Assistant                      │
│                                                               │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐          │
│  │  Agent   │─────>│  Tools   │─────>│  Agent   │          │
│  │ (Reason) │<─────│ (Act)    │<─────│ (Observe)│          │
│  └──────────┘      └──────────┘      └──────────┘          │
│       │                  │                                   │
│       │                  │                                   │
│       v                  v                                   │
│  Claude Sonnet    MCP Tool Servers                          │
│                   ├─ Filesystem                             │
│                   └─ Brave Search                           │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **ReAct Loop**: Iterative reasoning and acting using LangGraph
- **MCP Integration**: Connect to multiple tool servers seamlessly
- **Filesystem Access**: Read, write, and navigate local documents
- **Web Search**: Query current information via Brave Search
- **Parallel Tool Calls**: Execute multiple tools simultaneously
- **Execution Tracing**: See the agent's reasoning at each step

## Prerequisites

- Python 3.10 or higher
- Node.js 18+ (for MCP servers)
- **LLM Provider** (Choose one - **FREE options available!**):
  - ⭐ **Ollama** (Completely free, runs locally) - **RECOMMENDED**
  - ⭐ **Google Gemini** (Free tier: 60 requests/min)
  - ⭐ **Groq** (Free tier with fast inference)
  - OpenAI API key (paid, but new users get credits)
  - Anthropic API key (paid)
- Brave Search API key (optional, for web search)

## Installation

1. **Clone or navigate to the workspace:**
   ```bash
   cd /Users/sonika.arora/workspace/agents
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Choose and set up your LLM provider:**

   **For Ollama (FREE, RECOMMENDED):**
   ```bash
   # Install Ollama
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Pull a model
   ollama pull llama2
   
   # No .env needed! Just run the code.
   ```

   **For Gemini/Groq/OpenAI/Claude:**
   ```bash
   # Copy the example env file
   cp env.example .env
   
   # Edit .env and add your chosen API key
   # See "Getting Started with FREE LLM Providers" section above
   ```

4. **Verify MCP servers are available:**
   ```bash
   # The MCP servers will be installed automatically via npx
   # when the agent runs, but you can test them manually:
   
   npx -y @modelcontextprotocol/server-filesystem --help
   npx -y @modelcontextprotocol/server-brave-search --help
   ```

## Getting Started with FREE LLM Providers

### ⭐ Option 1: Ollama (RECOMMENDED - Completely Free!)

**No API key needed!** Runs entirely on your machine.

1. **Install Ollama:**
   ```bash
   # macOS/Linux
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Or download from: https://ollama.com/
   ```

2. **Pull a model:**
   ```bash
   ollama pull llama2
   # Or try: mistral, codellama, llama3, etc.
   ```

3. **Done!** Just leave all API keys empty in `.env` - the code will auto-use Ollama.

### ⭐ Option 2: Google Gemini (Free Tier - 60 requests/min)

1. Go to https://makersuite.google.com/app/apikey
2. Sign in with Google account
3. Click "Create API Key"
4. Add to `.env`: `GOOGLE_API_KEY=your_key_here`

### ⭐ Option 3: Groq (Free Tier - Fast Inference)

1. Go to https://console.groq.com/
2. Sign up for free account
3. Get API key from dashboard
4. Add to `.env`: `GROQ_API_KEY=your_key_here`

### Option 4: OpenAI (Paid - New users get free credits)

1. Go to https://platform.openai.com/
2. Sign up and add payment method
3. New users get $5 in free credits
4. Add to `.env`: `OPENAI_API_KEY=your_key_here`

### Option 5: Anthropic Claude (Paid - High Quality)

1. Go to https://console.anthropic.com/
2. Sign up and add payment method
3. Create API key
4. Add to `.env`: `ANTHROPIC_API_KEY=your_key_here`

### Brave Search API Key (Optional - For Web Search)

1. Go to https://brave.com/search/api/
2. Sign up for free tier (2,000 queries/month)
3. Get your API key
4. Add to `.env`: `BRAVE_API_KEY=your_key_here`

## Usage

### Basic Usage

Run the example:
```bash
python research_assistant_mcp.py
```

### Custom Queries

Edit the `main()` function in `research_assistant_mcp.py`:

```python
import asyncio
from research_assistant_mcp import run_research_assistant

async def custom_query():
    await run_research_assistant(
        query="Your research question here",
        documents_path="/path/to/your/documents"
    )

asyncio.run(custom_query())
```

### Example Queries

**1. File System Exploration:**
```python
await run_research_assistant(
    query="List all Python files in this directory and summarize their purpose.",
    documents_path=os.getcwd()
)
```

**2. Web Research:**
```python
await run_research_assistant(
    query="What are the latest developments in AI agents as of 2026?",
)
```

**3. Combined Research:**
```python
await run_research_assistant(
    query="""
    What do our internal docs say about the Q3 product launch, 
    and how does it compare to what competitors announced recently?
    """,
    documents_path="/path/to/documents"
)
```

## How It Works

### 1. Agent State
The agent maintains conversational state as it loops:
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
```

### 2. MCP Toolkit Creation
Tools are loaded from multiple MCP servers:
```python
tools = await create_mcp_toolkit(documents_path)
# Returns: [read_file, write_file, list_directory, brave_search, ...]
```

### 3. ReAct Graph
The graph implements the reasoning loop:
- **Agent Node**: Calls Claude to reason and decide
- **Tools Node**: Executes requested tools via MCP
- **Conditional Edge**: Routes to tools or ends when done

### 4. Execution Flow

```
User Query → Agent (Reasons) → Tools (Act) → Agent (Observes) → ...
                                                    ↓
                                            Final Answer
```

Example trace:
```
Step 1: AGENT
  Reasoning: I need to check what files are available...
  Tool Calls: list_directory({path: "."})

Step 2: TOOLS
  Executing tools...
    Result: [file1.py, file2.py, README.md]

Step 3: AGENT
  Reasoning: I found 3 files. Let me read the Python files...
  Tool Calls: read_file({path: "file1.py"}), read_file({path: "file2.py"})

Step 4: TOOLS
  Executing tools...
    Result: [contents of file1.py, contents of file2.py]

Step 5: AGENT
  Final Answer: Based on the files, here's a summary...
```

## Available MCP Tools

### Filesystem Tools
- `read_file` - Read contents of a file
- `write_file` - Write or update a file
- `list_directory` - List files in a directory
- `create_directory` - Create a new directory
- `move_file` - Move or rename files
- `search_files` - Search for files by pattern

### Search Tools
- `brave_search` - Search the web for current information

## Customization

### Adding More MCP Servers

You can add any MCP-compatible server. For example, to add a database server:

```python
# In create_mcp_toolkit()
db_server = StdioServerParameters(
    command="npx",
    args=["-y", "@your/mcp-database-server"],
    env={"DB_CONNECTION_STRING": os.environ["DB_URL"]}
)

async with stdio_client(db_server) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        db_toolkit = MCPToolkit(session=session)
        tools.extend(db_toolkit.get_tools())
```

### Changing the Model

Swap Claude for another model:

```python
# Use GPT-4
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4", temperature=0)

# Use local model
from langchain_community.chat_models import ChatOllama
model = ChatOllama(model="llama2")
```

### Adding Human-in-the-Loop

Make the agent ask for approval before certain actions:

```python
from langgraph.checkpoint.memory import MemorySaver

# Add checkpointer
memory = MemorySaver()
agent = graph.compile(checkpointer=memory, interrupt_before=["tools"])

# Run with approval
config = {"configurable": {"thread_id": "1"}}
for event in agent.stream(initial_state, config):
    if "__interrupt__" in event:
        # Ask user for approval
        approval = input("Approve tool call? (y/n): ")
        if approval.lower() == "y":
            agent.update_state(config, None)
```

## Troubleshooting

### "ANTHROPIC_API_KEY not found"
Make sure you've set the environment variable:
```bash
export ANTHROPIC_API_KEY=your_key_here
# Or add to .env file
```

### "Failed to connect to filesystem server"
Ensure Node.js is installed and npx is available:
```bash
node --version  # Should be 18+
npx --version
```

### "No MCP tools available"
Check that MCP servers are installing correctly:
```bash
npx -y @modelcontextprotocol/server-filesystem --version
```

### Rate Limiting
If you hit API rate limits, add delays between requests:
```python
model = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    max_tokens_to_sample=1000,
    timeout=60
)
```

## Project Structure

```
agents/
├── research_assistant_mcp.py   # Main implementation
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── env.example                 # Environment variables template
├── .env                        # Your API keys (git-ignored)
└── .gitignore                  # Git ignore patterns
```

## Next Steps

After mastering Recipe 3, you can:

1. **Add More Tools**: Connect to databases, APIs, Google Drive, etc.
2. **Implement Recipe 4**: Build multi-agent systems with A2A protocol
3. **Add Persistence**: Use checkpointers to save agent state
4. **Create Specialized Agents**: Research agent, writing agent, analyst agent
5. **Build UIs**: Add Streamlit or Gradio interface

## Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [MCP Specification](https://modelcontextprotocol.io/)
- [Anthropic API Docs](https://docs.anthropic.com/)
- [MCP Server Registry](https://github.com/modelcontextprotocol/servers)

## License

This is example code for educational purposes from "The ReAct Pattern" chapter.
