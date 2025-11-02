import asyncio

from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec
from llama_index.core.agent.workflow import (
    FunctionAgent,
    ToolCall,
    ToolCallResult)

from llama_index.core.workflow import Context

# Set up llama3.2 works with tools from ollama as our LLM 
llm= Ollama(model="llama3.2", request_timeout=120.0)
Settings.llm= llm

SYSTEM_PROMPT= """\
You are an AI assistant for Tool calling. 
Before helping, work with our tools to interact with our database.
"""

#Defining agent
async def get_agent(tools: McpToolSpec):
    tools = await tools.to_tool_list_async()

    agent= FunctionAgent(
        name="Agent",
        description="An agent that interacts with our database",
        tools=tools,
        llm=llm,
        system_prompt=SYSTEM_PROMPT)

    return agent

# agent interactrion
async def handle_user_message(
        message_context: str,
        agent: FunctionAgent,
        agent_context: Context,
        verbose: bool=False,):
    print("started handling user message")

    handler = agent.run(message_context, ctx= agent_context)
    async for event in handler.stream_events():
        if verbose and type(event) == ToolCall:
            print(f"Calling tool {event.tool_name} with kwargs {event.tool_kwargs}")
        elif verbose and type(event) == ToolCallResult:
            print(f"Tool {event.tool_name} returned {event.tool_output}")
    response= await handler
    return str(response)

async def main():
    # Initialize MCP client and tool spec
    mcp_client = BasicMCPClient("http://127.0.0.1:8000/sse")
    mcp_tool = McpToolSpec(client=mcp_client)
    # Get the agent
    agent= await get_agent(mcp_tool)
    context= Context(agent)
    
    # Print available tools
    tools = await mcp_tool.to_tool_list_async()
    print("Available tools:")
    for tool in tools:
        print(f"{tool.metadata.name}: {tool.metadata.description}")
    
    
    # Main interaction loop
    print("\nEnter 'exit' to quit")
    while True:
        try:
            user_input = input("\nEnter your message: ")
            if user_input.lower() == "exit":
                break
                
            print(f"\nUser: {user_input}")
            response = await handle_user_message(user_input, agent, context, verbose=True)
            print(f"Agent: {response}")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {str(e)}")



# Run the async entrypoint
if __name__ == "__main__":
    asyncio.run(main())


