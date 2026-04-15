from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langsmith import traceable
import os

load_dotenv()

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# -------------------- TOOLS --------------------

@tool
def get_product(product: str) -> int:
    """Return the price of a product"""
    print(f"[TOOL] Fetching price for: {product}")
    prices = {
        "laptop": 12345,
        "headphones": 345,
        "keyboard": 234
    }
    return prices.get(product.lower(), 0)


@tool
def get_discounts(price: int, discount_tier: str) -> float:
    """Apply discount based on tier"""
    print(f"[TOOL] Applying {discount_tier} discount")

    discounts = {
        "gold": 5,
        "silver": 3,
        "bronze": 2
    }

    discount = discounts.get(discount_tier.lower(), 0)
    final_price = price * (1 - discount / 100)

    return round(final_price, 2)


# -------------------- AGENT --------------------

@traceable(name="langchain agent loop")
def run_agent(question: str) -> str:
    tools = [get_product, get_discounts]
    tool_dict = {t.name: t for t in tools}

    llm = init_chat_model(MODEL, model_provider="ollama", temperature=0.5)
    llm_with_tools = llm.bind_tools(tools)

    print(f"\nQUESTION: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a strict shopping assistant.\n"
                "RULES:\n"
                "1. ALWAYS call get_product first\n"
                "2. THEN call get_discounts\n"
                "3. NEVER calculate yourself\n"
                "4. DO NOT answer directly\n"
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        print(f"[AI]: {ai_message}")

        tool_calls = ai_message.tool_calls

        # ✅ If no tool calls → final answer
        if not tool_calls:
            print(f"\n✅ FINAL ANSWER: {ai_message.content}")
            return ai_message.content

        # ✅ Execute tool calls
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print(f"[CALLING TOOL] {tool_name} with {tool_args}")

            result = tool_dict[tool_name].invoke(tool_args)

            print(f"[TOOL RESULT] {result}")

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                )
            )

    return "❌ Max iterations reached"


# -------------------- MAIN --------------------

def main():
    print("Hello from LangChain!")

    question = "What is the price of a laptop for silver tier?"
    run_agent(question)


if __name__ == "__main__":
    main()