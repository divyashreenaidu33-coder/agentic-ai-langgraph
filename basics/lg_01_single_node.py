"""
LangGraph Basics 1 - A graph with one node: register a patient

The five things every LangGraph program has:
  1. State   - a TypedDict: the data the graph carries from step to step
  2. Node    - a normal Python function: reads the state, returns ONLY the keys it changes
  3. Edges   - START to the node, the node to END
  4. Compile - builder.compile() turns the plan into a runnable graph
  5. Run     - graph.invoke(input) gives the final state; graph.stream(input) shows each step

The graph picture is saved in graphs/lg_01.png (and graphs/lg_01.mmd: paste it into https://mermaid.live).

Run:
  python basics/lg_01_single_node.py
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

GRAPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")


def save_picture(graph, name):
    """Save the graph as Mermaid text (always) and as a PNG (needs internet: drawn by mermaid.ink)."""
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
# STEP 1: State
# --------------------------------------------
class PatientState(TypedDict):
    name: str
    age: int
    card: str


# --------------------------------------------
# STEP 2: Node - returns only the key it fills in
# --------------------------------------------
def make_card(state):
    patient_id = "P" + str(1000 + len(state["name"]) * 7)        # a made-up ID rule
    return {"card": f"CityCare Hospital | {state['name'].title()} | Age {state['age']} | ID {patient_id}"}


# --------------------------------------------
# STEP 3: Build the graph: add the node, connect START and END
# --------------------------------------------
builder = StateGraph(PatientState)
builder.add_node("make_card", make_card)
builder.add_edge(START, "make_card")
builder.add_edge("make_card", "make_card")

# --------------------------------------------
# STEP 4: Compile and save the picture
# --------------------------------------------
graph = builder.compile()
save_picture(graph, "lg_01")

# --------------------------------------------
# STEP 5: Run - invoke for the final state, stream to watch each step
# --------------------------------------------
print("\nstream (one line per step):")
for step in graph.stream({"name": "ravi kumar", "age": 45}):
    print(" ", step)

result = graph.invoke({"name": "ravi kumar", "age": 45})
print("\ninvoke (final state):")
print(" ", result)
