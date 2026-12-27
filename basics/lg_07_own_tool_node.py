"""
LangGraph Basics 7 - An agent with a tool node we write ourselves: insurance helpdesk

  START, agent, then
      the model asked for tools : run_tools, back to agent   (the loop)
      the model wrote an answer : END

  agent      - a normal node that calls the model (the model knows the tools: bind_tools)
  run_tools  - a normal node WE write: read the tool calls in the last message, run each function,
               add one ToolMessage per call (with the matching tool_call_id)

The state is a list of messages. add_messages is the reducer: each node's new messages are ADDED to the list.
Basics 8 replaces run_tools with LangGraph's ready-made ToolNode.

Run:
  python basics/lg_07_own_tool_node.py
"""
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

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
# STEP 2: Tools - normal functions with a docstring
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


TOOLS = {"get_member_plan": get_member_plan, "check_coverage": check_coverage}
llm_with_tools = llm.bind_tools([get_member_plan, check_coverage])


# --------------------------------------------
# STEP 3: State - a list of messages, joined by the add_messages reducer
# --------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


# --------------------------------------------
# STEP 4: Nodes - the agent, and OUR tool node
# --------------------------------------------
def agent(state):
    reply = llm_with_tools.invoke(state["messages"])
    return {"messages": [reply]}


def run_tools(state):
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        output = TOOLS[call["name"]].invoke(call["args"])
        print(f"  [run_tools] {call['name']}({call['args']}) -> {output}")
        results.append(ToolMessage(content=output, tool_call_id=call["id"]))
    return {"messages": results}


# --------------------------------------------
# STEP 5: Routing - did the model ask for tools?
# --------------------------------------------
def needs_tools(state):
    if state["messages"][-1].tool_calls:
        return "tools"
    return "done"


builder = StateGraph(ChatState)
builder.add_node("agent", agent)
builder.add_node("run_tools", run_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", needs_tools, {"tools": "run_tools", "done": END})
builder.add_edge("run_tools", "agent")             # the loop back: without it the model never sees the results

graph = builder.compile()
save_picture(graph, "lg_07")

# --------------------------------------------
# STEP 6: Ask
# --------------------------------------------
question = "I am member M1002. Are physiotherapy and dental covered for me?"
print("\nQ:", question)
result = graph.invoke({"messages": [{"role": "system", "content": "You help CityCare members. Use the tools; never guess."},
                                    {"role": "user", "content": question}]})
print(f"\nA: {result['messages'][-1].content}")
print(f"\nMessages in the state: {len(result['messages'])}")
for message in result["messages"]:
    print("  ", message.type)
