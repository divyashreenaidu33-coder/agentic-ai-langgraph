"""
LangGraph Basics 8 - The same agent with LangGraph's ready-made ToolNode and tools_condition

  START, agent, then
      tools_condition says "tools" : tools (ToolNode), back to agent
      tools_condition says END     : END

Compare with Basics 7:
  run_tools (our 8 lines)  is replaced by  ToolNode([...])        - runs every tool call, adds ToolMessages
  needs_tools (our route)  is replaced by  tools_condition         - "tools" if the last message has tool calls
Everything else is the same. ToolNode is just a node someone already wrote for you.

Run:
  python basics/lg_08_toolnode.py
"""
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPHS = os.path.join(HERE, "graphs")


def save_picture(graph, name):
    os.makedirs(GRAPHS, exist_ok=True)
    with open(os.path.join(GRAPHS, name + ".mmd"), "w", encoding="utf-8") as f:
        f.write(graph.get_graph().draw_mermaid())
    try:
        with open(os.path.join(GRAPHS, name + ".png"), "wb") as f:
            f.write(graph.get_graph().draw_mermaid_png())
        print(f"Graph picture saved: graphs/{name}.png")
    except Exception:
        print(f"No internet for the PNG; paste graphs/{name}.mmd into https://mermaid.live")


# --------------------------------------------
# STEP 1: Load .env and create the model
# --------------------------------------------
load_dotenv(os.path.join(HERE, "..", ".env"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key)

# --------------------------------------------
# STEP 2: The same tools as Basics 7
# --------------------------------------------
MEMBERS = {"M1001": "Gold", "M1002": "Silver"}
COVERAGE = {("Gold", "physiotherapy"): "Covered, 20 sessions a year, 10% co-pay",
            ("Silver", "physiotherapy"): "Covered, 10 sessions a year, 20% co-pay",
            ("Gold", "dental"): "Covered, 2 cleanings a year",
            ("Silver", "dental"): "Not covered"}


@tool
def get_member_plan(member_id: str) -> str:
    """Look up a member's plan (Gold or Silver) by member ID, for example M1002."""
    return MEMBERS.get(member_id.upper(), "Member not found")


@tool
def check_coverage(plan: str, treatment: str) -> str:
    """Check whether a treatment (physiotherapy or dental) is covered on a plan."""
    return COVERAGE.get((plan.title(), treatment.lower()), "No rule for this treatment")


tools = [get_member_plan, check_coverage]
llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------
# STEP 3: State and the agent node (same as Basics 7)
# --------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state):
    reply = llm_with_tools.invoke(state["messages"])
    return {"messages": [reply]}


# --------------------------------------------
# STEP 4: Build with ToolNode and tools_condition
# --------------------------------------------
builder = StateGraph(ChatState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))                 # the ready-made tool node
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)    # "tools" or END
builder.add_edge("tools", "agent")                         # still needed: the loop back

graph = builder.compile()
save_picture(graph, "lg_08")

# --------------------------------------------
# STEP 5: Ask, and watch each step
# --------------------------------------------
question = "I am member M1003. Is physiotherapy covered for me?"
print("\nQ:", question)
inputs = {"messages": [{"role": "system", "content": "You help CityCare members. Use the tools; never guess."},
                       {"role": "user", "content": question}]}
for step in graph.stream(inputs):
    node = list(step)[0]
    for message in step[node]["messages"]:
        if message.type == "ai" and message.tool_calls:
            names = []
            for call in message.tool_calls:
                names.append(call["name"])
            print(f"  [{node}] asks for: {names}")
        elif message.type == "tool":
            print(f"  [{node}] {message.name} -> {message.content}")
        else:
            print(f"  [{node}] answer: {message.content}")
