from dotenv import load_dotenv
load_dotenv()

import anthropic
from tools import TOOL_DEFINITIONS, execute_tool, reset_state

client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are a data analysis assistant. You help users analyze CSV data.

Your workflow:
1. Load data with load_csv
2. Use schema to understand the data structure
3. Use run_code to perform analysis (set 'result = ...' to show output)

Be concise. When you have the answer, state it clearly."""

MAX_STEPS = 15

def run_agent(user_message: str) -> str:
    print(f"\n{'='*50}")
    print(f"User: {user_message}")
    print('='*50)
    
    reset_state()
    messages = [{"role": "user", "content": user_message}]
    
    for step in range(MAX_STEPS):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages
        )
        
        if response.stop_reason == "tool_use":
            tool_use = next(block for block in response.content if block.type == "tool_use")
            tool_name = tool_use.name
            tool_args = tool_use.input
            
            print(f"\n[Step {step + 1}] 🔧 {tool_name}")
            if tool_name == "run_code":
                print(f"    {tool_args['code']}")
            else:
                print(f"    {tool_args}")
            
            result = execute_tool(tool_name, tool_args)
            print(f"  → {result[:200]}{'...' if len(result) > 200 else ''}")
            
            messages.append({"role": "assistant", "content": response.content})
            messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": result
                }]
            })
        
        else:
            final_text = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "No response"
            )
            print(f"\n💬 Agent: {final_text}")
            return final_text
    
    return "Error: Max steps reached"


if __name__ == "__main__":
    run_agent("Load test_data.csv as 'employees', then tell me the average salary and who earns the most")
