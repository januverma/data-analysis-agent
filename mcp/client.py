"""
MCP Client - Data Analysis Agent

This client connects to the MCP server and runs an agent loop using
Claude's native tool calling. It demonstrates the complete flow:
    1. Connect to MCP server
    2. Discover available tools
    3. Run agent loop with Claude API
    4. Route tool calls through MCP protocol

Usage:
    python client.py "Load test_data.csv and calculate the average salary"
    
    # Or interactively:
    python client.py
"""

from dotenv import load_dotenv
load_dotenv()

import asyncio
import argparse
import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# --- Configuration ---
SERVER_SCRIPT = "server.py"
MODEL = "claude-sonnet-4-20250514"
MAX_STEPS = 15
MAX_TOKENS = 1024

SYSTEM_PROMPT = """You are a data analysis assistant. You help users analyze CSV data.

Your workflow:
1. Load data with load_csv (give each dataset a descriptive name)
2. Use schema to understand the data structure
3. Use run_code to perform analysis (set 'result = ...' to show output)
4. Use list_data to see what's currently loaded

Guidelines:
- Break complex analysis into small steps
- Inspect data before writing complex transformations
- Variables persist between run_code calls - use this for multi-step analysis
- Always set 'result = ...' to see output from your code

When you have the answer, state it clearly and concisely."""


def mcp_tool_to_claude_tool(mcp_tool) -> dict:
    """Convert MCP tool schema to Claude API tool schema."""
    return {
        "name": mcp_tool.name,
        "description": mcp_tool.description or "",
        "input_schema": mcp_tool.inputSchema
    }


async def run_agent(user_message: str, verbose: bool = True):
    """
    Run the data analysis agent.
    
    Args:
        user_message: The user's query
        verbose: Whether to print step-by-step progress
    
    Returns:
        The final response from the agent
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Query: {user_message}")
        print('='*60)
    
    # Connect to MCP server
    server_params = StdioServerParameters(
        command="python",
        args=[SERVER_SCRIPT]
    )
    
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the MCP connection
            await session.initialize()
            
            # Discover tools from server
            tools_response = await session.list_tools()
            claude_tools = [mcp_tool_to_claude_tool(t) for t in tools_response.tools]
            
            if verbose:
                tool_names = [t["name"] for t in claude_tools]
                print(f"\n🔌 Connected to MCP server")
                print(f"📦 Available tools: {tool_names}")
            
            # Set up Claude client
            client = anthropic.Anthropic()
            messages = [{"role": "user", "content": user_message}]
            
            # Agent loop
            for step in range(MAX_STEPS):
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    system=SYSTEM_PROMPT,
                    tools=claude_tools,
                    messages=messages
                )
                
                if response.stop_reason == "tool_use":
                    # Extract tool call
                    tool_use = next(
                        block for block in response.content 
                        if block.type == "tool_use"
                    )
                    tool_name = tool_use.name
                    tool_args = tool_use.input
                    
                    if verbose:
                        print(f"\n[Step {step + 1}] 🔧 {tool_name}")
                        if tool_name == "run_code":
                            # Pretty print code
                            code = tool_args.get('code', '')
                            for line in code.split('\n'):
                                print(f"    {line}")
                        else:
                            print(f"    {tool_args}")
                    
                    # Call tool via MCP
                    result = await session.call_tool(tool_name, tool_args)
                    
                    # Extract text from result
                    if result.content:
                        result_text = result.content[0].text
                    else:
                        result_text = "No result"
                    
                    if verbose:
                        # Truncate for display
                        display_result = result_text[:300]
                        if len(result_text) > 300:
                            display_result += "..."
                        print(f"  → {display_result}")
                    
                    # Update message history
                    messages.append({
                        "role": "assistant", 
                        "content": response.content
                    })
                    messages.append({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": tool_use.id,
                            "content": result_text
                        }]
                    })
                
                else:
                    # Model is done - extract final text response
                    final_text = next(
                        (block.text for block in response.content 
                         if hasattr(block, "text")),
                        "No response"
                    )
                    
                    if verbose:
                        print(f"\n{'='*60}")
                        print("💬 Answer:")
                        print('='*60)
                        print(final_text)
                    
                    return final_text
            
            # Max steps reached
            error_msg = "Error: Maximum steps reached without completing analysis"
            if verbose:
                print(f"\n❌ {error_msg}")
            return error_msg


async def interactive_mode():
    """Run the agent in interactive mode."""
    print("\n" + "="*60)
    print("Data Analysis Agent - Interactive Mode")
    print("="*60)
    print("Enter your queries below. Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            query = input("You: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            await run_agent(query, verbose=True)
            print()  # Blank line between queries
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Data Analysis Agent using MCP and Claude"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Query to analyze. If omitted, runs in interactive mode."
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Only show final answer, not step-by-step progress"
    )
    
    args = parser.parse_args()
    
    if args.query:
        # Single query mode
        asyncio.run(run_agent(args.query, verbose=not args.quiet))
    else:
        # Interactive mode
        asyncio.run(interactive_mode())


if __name__ == "__main__":
    main()
