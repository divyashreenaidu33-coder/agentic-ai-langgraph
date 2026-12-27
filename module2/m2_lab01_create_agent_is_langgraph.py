"""
Phase 4A Module 2, Lab 1 - create_agent (LangChain) is a LangGraph graph

In Module 1 Lab 3 we built the agent by hand (agent node + tool node + loop) and then got the same thing
from create_agent in one line. This lab opens the box: create_agent RETURNS a compiled LangGraph graph.

  Part A: look inside - its type, its nodes and edges, its picture
  Part B: because it is a graph, it can be ONE NODE of our own graph:
          START -> desk_agent (the whole create_agent graph) -> receipt -> END

That is also why create_agent accepts checkpointer=, store=, interrupt() and streaming: they are LangGraph features.

Run:
  python m2_lab01_create_agent_is_langgraph.py
"""
from typing import TypedDict, Annotated
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from m2_shared_desk import llm, TOOLS, SYSTEM, list_bookings

agent = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM)

# --------------------------------------------
# STEP 1: Part A - look inside the agent
# --------------------------------------------
print("=== Part A: what create_agent returns ===")
print(f"  type: {type(agent).__name__}  (a LangGraph CompiledStateGraph: {isinstance(agent, CompiledStateGraph)})")
picture = agent.get_graph()
nodes = []
for name in picture.nodes:
    nodes.append(name)
print(f"  nodes: {nodes}")
for edge in picture.edges:
    print(f"  edge:  {edge.source} -> {edge.target}{'   (conditional)' if edge.conditional else ''}")
print("  The same shape as Module 1 Lab 3: model -> tools -> back to model, until the model answers.\n")


# --------------------------------------------
# STEP 2: Part B - the whole agent as one node of our own graph
# --------------------------------------------
class DeskState(TypedDict):
    messages: Annotated[list, add_messages]          # the same key the agent uses, so they share it
    receipt: str


def receipt(state):
    return {"receipt": f"RECEIPT for M1002 - bookings: {list_bookings('M1002')}"}


builder = StateGraph(DeskState)
builder.add_node("desk_agent", agent)                # a compiled graph used as a node (a subgraph)
builder.add_node("receipt", receipt)
builder.add_edge(START, "desk_agent")
builder.add_edge("desk_agent", "receipt")
builder.add_edge("receipt", END)
graph = builder.compile()

print("=== Part B: our graph with the agent inside ===")
question = "I am M1002. Book me the first free physiotherapy slot this week."
for where, step in graph.stream({"messages": [{"role": "user", "content": question}]},
                                stream_mode="updates", subgraphs=True):
    inside = "inside desk_agent" if where else "our graph"
    for node, update in step.items():
        if node == "receipt":
            print(f"  [{inside}] {node}: {update['receipt']}")
        elif where:                                  # show the agent's own steps only once, from inside
            for message in update["messages"]:
                if message.type == "ai" and message.tool_calls:
                    names = []
                    for call in message.tool_calls:
                        names.append(call["name"])
                    print(f"  [{inside}] {node}: calls {', '.join(names)}")
                elif message.type == "tool":
                    print(f"  [{inside}] {node}: {message.name} -> {message.content}")
                else:
                    print(f"  [{inside}] {node}: ANSWER {message.content}")
