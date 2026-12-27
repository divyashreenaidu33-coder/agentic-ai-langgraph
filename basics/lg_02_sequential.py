"""
LangGraph Basics 2 - Sequential graph: a hospital bill, step by step

  START, room_charges, add_doctor_fee, apply_insurance, END

Each node does one job and returns only the keys it adds. LangGraph merges them into the state,
so the next node sees everything filled in so far.

Run:
  python basics/lg_02_sequential.py
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

GRAPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")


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
# STEP 1: State - inputs first, then the values the nodes fill in
# --------------------------------------------
class BillState(TypedDict):
    room_days: int
    room_rate: int
    doctor_fee: int
    insurance_percent: int
    room_total: int
    bill_total: int
    insurance_pays: int
    patient_pays: int


# --------------------------------------------
# STEP 2: Nodes - one job each
# --------------------------------------------
def room_charges(state):
    return {"room_total": state["room_days"] * state["room_rate"]}


def add_doctor_fee(state):
    return {"bill_total": state["room_total"] + state["doctor_fee"]}


def apply_insurance(state):
    insurance = state["bill_total"] * state["insurance_percent"] // 100
    return {"insurance_pays": insurance, "patient_pays": state["bill_total"] - insurance}


# --------------------------------------------
# STEP 3: Edges in a straight line
# --------------------------------------------
builder = StateGraph(BillState)
builder.add_node("room_charges", room_charges)
builder.add_node("add_doctor_fee", add_doctor_fee)
builder.add_node("apply_insurance", apply_insurance)
builder.add_edge(START, "room_charges")
builder.add_edge("room_charges", "add_doctor_fee")
builder.add_edge("add_doctor_fee", "apply_insurance")
builder.add_edge("apply_insurance", END)

graph = builder.compile()
save_picture(graph, "lg_02")

# --------------------------------------------
# STEP 4: Run and watch the bill grow
# --------------------------------------------
patient = {"room_days": 3, "room_rate": 4000, "doctor_fee": 2500, "insurance_percent": 80}
print("\nInput:", patient)
for step in graph.stream(patient):
    print(" ", step)

result = graph.invoke(patient)
print(f"\nBill Rs. {result['bill_total']:,}: insurance pays Rs. {result['insurance_pays']:,}, "
      f"patient pays Rs. {result['patient_pays']:,}")
