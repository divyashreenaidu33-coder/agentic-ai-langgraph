"""
Phase 4A Module 1, Demo - A fully autonomous agent: reach a target number with four tools

We give the agent four tools (add, subtract, multiply, divide), a start number and a target.
We do NOT give it a plan: it picks every step, reads each result, and decides when it is done.

  Goal 1: start at 12, reach 60
  Goal 2: start at 12, reach 500 - but now every tool only accepts a second number from 1 to 9,
          and the agent is NOT told. Its first idea is refused by a tool; it reads the refusal
          and re-plans by itself, in several small steps.

The rule "1 to 9" lives in the TOOLS (our code), not in the prompt: the agent learns it from the refusal.
Every run can take a different path: that is what autonomous means. It can also give up, or claim
success wrongly - so our code checks the last value itself, and the recursion limit stops a runaway loop.

Run:
  python m1_lab04_demo_autonomous_calculator.py
"""
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from m1_shared_desk import llm


# --------------------------------------------
# STEP 1: The four tools (with the 1 to 9 rule switched on for Goal 2)
# --------------------------------------------
RULES = {"small_numbers_only": False}


def check(b):
    if RULES["small_numbers_only"] and not 1 <= b <= 9:
        return f"Not allowed: the second number must be a whole number from 1 to 9 (you gave {b})."
    return ""


def number(x):
    return str(int(x)) if x == int(x) else str(round(x, 4))


@tool
def add(a: float, b: float) -> str:
    """Return a + b."""
    return check(b) or number(a + b)


@tool
def subtract(a: float, b: float) -> str:
    """Return a - b."""
    return check(b) or number(a - b)


@tool
def multiply(a: float, b: float) -> str:
    """Return a * b."""
    return check(b) or number(a * b)


@tool
def divide(a: float, b: float) -> str:
    """Return a / b."""
    if b == 0:
        return "Not allowed: cannot divide by zero."
    return check(b) or number(a / b)


agent = create_agent(llm, tools=[add, subtract, multiply, divide], system_prompt=(
    "You reach a target number from a start number using ONLY the tools, one tool call at a time. "
    "Never do arithmetic yourself: every number you use must come from a tool result or the start number. "
    "If a tool refuses, read the reason and try another way; keep going until you reach the target. "
    "When you reach the target, say DONE and list the steps."))


# --------------------------------------------
# STEP 2: Run a goal, print every decision the agent makes, then check the result in code
# --------------------------------------------
def run(start, target):
    print(f"GOAL: start at {start}, reach exactly {target}")
    step, last = 0, str(start)
    try:
        for update in agent.stream({"messages": [{"role": "user", "content": f"Start at {start}. Reach exactly {target}."}]},
                                   {"recursion_limit": 40}, stream_mode="updates"):
            for node, data in update.items():
                for message in data["messages"]:
                    if message.type == "ai" and message.tool_calls:
                        for call in message.tool_calls:
                            step += 1
                            print(f"  step {step}: the agent chose {call['name']}({call['args']['a']}, {call['args']['b']})")
                    elif message.type == "tool":
                        print(f"          result: {message.content}")
                        if not message.content.startswith("Not allowed"):
                            last = message.content
                    elif message.type == "ai":
                        print(f"  AGENT: {message.content}")
    except GraphRecursionError:
        print("  STOPPED: the recursion limit ended a runaway loop")
    verdict = "REACHED" if last == str(target) else "NOT REACHED"
    print(f"  CHECK (our code, not the agent): last value {last} -> {verdict}\n")


run(12, 60)
RULES["small_numbers_only"] = True                  # the agent is NOT told: it finds out from the tools
run(12, 500)
