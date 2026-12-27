"""
LangGraph Basics 3 - Conditional edge: small claims are approved, large ones go to an officer

  START, check_claim, then
      route = "auto"     : auto_approve,   END
      route = "officer"  : officer_review, END

add_conditional_edges(from_node, routing_function, {route name: next node})
The routing function reads the state and returns a route NAME (a clear word, not True/False).

Run:
  python basics/lg_03_conditional.py
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

GRAPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")
AUTO_LIMIT = 50000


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
# STEP 1: State
# --------------------------------------------
class ClaimState(TypedDict):
    claim_id: str
    amount: int
    note: str
    decision: str


# --------------------------------------------
# STEP 2: Nodes
# --------------------------------------------
def check_claim(state):
    return {"note": f"Claim {state['claim_id']} for Rs. {state['amount']:,} received"}


def auto_approve(state):
    return {"decision": "Approved automatically"}


def officer_review(state):
    return {"decision": "Sent to the medical officer for review"}


# --------------------------------------------
# STEP 3: The routing function - returns the NAME of the route
# --------------------------------------------
def route_claim(state):
    if state["amount"] <= AUTO_LIMIT:
        return "auto"
    return "officer"


# --------------------------------------------
# STEP 4: Build: one normal edge in, a conditional edge out, each branch to END
# --------------------------------------------
builder = StateGraph(ClaimState)
builder.add_node("check_claim", check_claim)
builder.add_node("auto_approve", auto_approve)
builder.add_node("officer_review", officer_review)
builder.add_edge(START, "check_claim")
builder.add_conditional_edges("check_claim", route_claim, {"auto": "auto_approve", "officer": "officer_review"})
builder.add_edge("auto_approve", END)            # one edge per branch (not add_edge([a, b], END))
builder.add_edge("officer_review", END)

graph = builder.compile()
save_picture(graph, "lg_03")

# --------------------------------------------
# STEP 5: Two claims, two paths
# --------------------------------------------
for claim in [{"claim_id": "C-101", "amount": 18000}, {"claim_id": "C-102", "amount": 125000}]:
    print(f"\n{claim['claim_id']} (Rs. {claim['amount']:,}):")
    for step in graph.stream(claim):
        print(" ", step)
