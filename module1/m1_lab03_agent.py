"""
Phase 4A Module 1, Lab 3 - The physio agent: a model node, a tool node and a loop

An agent is the Lab 2 loop with the MODEL deciding:

  START -> agent -> (asked for tools?) yes -> tools -> back to agent
                                      no  -> END (the model wrote the answer)

The model chooses which tools to call, in what order, and when it is done. Our code only runs the tools.

  Part A: our own tool node (8 lines): read the tool calls, run each function, add a ToolMessage
  Part B: the same graph with LangGraph's ready-made ToolNode and tools_condition
  Part C: the same agent in one line with create_agent (LangChain builds this graph for you)

Run:
  python m1_lab03_agent.py
"""
from typing import TypedDict, Annotated
from langchain_core.messages import ToolMessage
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from m1_shared_desk import llm, TOOLS, SYSTEM, reset, show

QUESTION = "I am M1002. Is physiotherapy covered, what will 6 sessions cost me, and book the first free slot this week."
llm_with_tools = llm.bind_tools(TOOLS)              # the model now knows the 7 tools and their descriptions


# --------------------------------------------
# STEP 1: State and the agent node
# --------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]          # every message is appended: the agent's working memory


def agent(state):
    return {"messages": [llm_with_tools.invoke([{"role": "system", "content": SYSTEM}] + state["messages"])]}


# --------------------------------------------
# STEP 2: Part A - our own tool node and our own routing function
# --------------------------------------------
TOOL_BY_NAME = {}
for desk_tool in TOOLS:
    TOOL_BY_NAME[desk_tool.name] = desk_tool


def run_tools(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        output = TOOL_BY_NAME[call["name"]].invoke(call["args"])
        results.append(ToolMessage(content=output, tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def needs_tools(state):
    if state["messages"][-1].tool_calls:
        return "run_tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("agent", agent)
builder.add_node("run_tools", run_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", needs_tools, ["run_tools", END])
builder.add_edge("run_tools", "agent")               # the loop back
own = builder.compile()

# --------------------------------------------
# STEP 3: Part B - the same graph with ToolNode and tools_condition
# --------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(TOOLS))           # replaces run_tools
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)   # replaces needs_tools: "tools" or END
builder.add_edge("tools", "agent")
prebuilt = builder.compile()

# --------------------------------------------
# STEP 4: Part C - create_agent builds the same loop in one line
# --------------------------------------------
one_line = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM)

# --------------------------------------------
# STEP 5: The same question through all three
# --------------------------------------------
for title, graph in [("Part A: our own tool node", own), ("Part B: ToolNode", prebuilt), ("Part C: create_agent", one_line)]:
    reset()                                          # put the slots back, so every part can book
    print(f"=== {title} ===\nQ: {QUESTION}")
    for step in graph.stream({"messages": [{"role": "user", "content": QUESTION}]}, stream_mode="updates"):
        show(step)
    print()
