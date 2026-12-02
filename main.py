
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

load_dotenv()


# -------------------------------
# 1. Calculator Tool
# -------------------------------
@tool
def calculator(a: float, b: float) -> str:
    """Add two numbers together."""
    return f"The sum of {a} and {b} is {a + b}"


# -------------------------------
# 2. Greeting Tool
# -------------------------------
@tool
def say_hello(name: str) -> str:
    """Greet a person by name."""
    return f"Hello {name}, I hope you are doing well!"


# -------------------------------
# 3. Main Function
# -------------------------------
def main():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    # Connect to Groq AI
    model = ChatOpenAI(
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0
    )

    # Register tools
    tools = [calculator, say_hello]

    # Create general-purpose AI agent
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt="""
        You are a helpful, intelligent, friendly, and conversational AI assistant.

        Your abilities:
        - Answer general knowledge questions.
        - Explain difficult topics in simple language.
        - Help with programming and debugging.
        - Give useful advice and suggestions.
        - Have natural conversations.
        - Perform calculations using your calculator tool.
        - Greet users using your greeting tool.

        Instructions:
        - Respond naturally, like ChatGPT.
        - Give clear and useful answers.
        - Use examples when helpful.
        - Remember the conversation context.
        - Do not use tools unless necessary.
        """
    )

    print("\n================================")
    print("       MY AI ASSISTANT")
    print("================================")
    print("Ask me anything!")
    print("Type 'quit' to exit.")

    # Conversation history
    messages = []

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "quit":
            print("\nAssistant: Goodbye! Have a great day.")
            break

        if not user_input:
            continue

        # Add user message
        messages.append(HumanMessage(content=user_input))

        print("\nAssistant: ", end="", flush=True)

        try:
            full_response = ""

            # Stream the response
            for message, metadata in agent.stream(
                {"messages": messages},
                stream_mode="messages"
            ):

                # Only display the main AI response
                if metadata.get("langgraph_node") != "model":
                    continue

                # Ignore tool-call messages
                if message.tool_calls:
                    continue

                # Display text content
                if isinstance(message.content, str):
                    content = message.content
                else:
                    content = "".join(
                        block.get("text", "")
                        for block in message.content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                    )

                if content:
                    print(content, end="", flush=True)
                    full_response += content

            print()

            # Save assistant response in conversation history
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=full_response))

        except Exception as e:
            print(f"\nError: {e}")

            # Remove failed user message
            messages.pop()


if __name__ == "__main__":
    main()
