"""
LangGraph Basics 4 - Loop: try the next appointment slot until one is free

  START, try_slot, then
      "free"     : confirm,  END
      "busy"     : try_slot  (loop back)
      "give_up"  : no_slot,  END

A loop is just a conditional edge that points back to an earlier node.
Every loop needs a stop rule (here: at most 5 tries), or it could run forever.

Run:
  python basics/lg_04_loop.py
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

GRAPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")
SLOTS = ["9:00", "9:30", "10:00", "10:30", "11:00", "11:30", "12:00"]
MAX_TRIES = 5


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
class SlotState(TypedDict):
    doctor: str
    booked: list
    tries: int
    slot: str
    is_free: bool
    message: str


# --------------------------------------------
# STEP 2: Nodes
# --------------------------------------------
def try_slot(state):
    slot = SLOTS[state["tries"]]
    is_free = slot not in state["booked"]
    print(f"  try {state['tries'] + 1}: {slot} is {'free' if is_free else 'booked'}")
    return {"slot": slot, "is_free": is_free, "tries": state["tries"] + 1}


def confirm(state):
    return {"message": f"Booked {state['doctor']} at {state['slot']} after {state['tries']} tries"}


def no_slot(state):
    return {"message": f"No free slot with {state['doctor']} in the first {MAX_TRIES}; added to the waiting list"}


# --------------------------------------------
# STEP 3: Routing - free, busy (loop) or give up
# --------------------------------------------
def next_step(state):
    if state["is_free"]:
        return "free"
    if state["tries"] >= MAX_TRIES:
        return "give_up"
    return "busy"


builder = StateGraph(SlotState)
builder.add_node("try_slot", try_slot)
builder.add_node("confirm", confirm)
builder.add_node("no_slot", no_slot)
builder.add_edge(START, "try_slot")
builder.add_conditional_edges("try_slot", next_step, {"free": "confirm", "busy": "try_slot", "give_up": "no_slot"})
builder.add_edge("confirm", END)
builder.add_edge("no_slot", END)

graph = builder.compile()
save_picture(graph, "lg_04")

# --------------------------------------------
# STEP 4: Two doctors - one with a free slot, one fully booked
# --------------------------------------------
doctors = [{"doctor": "Dr. Mehta", "booked": ["9:00", "9:30", "10:00"], "tries": 0},
           {"doctor": "Dr. Rao", "booked": SLOTS, "tries": 0}]
for request in doctors:
    print(f"\n{request['doctor']}:")
    result = graph.invoke(request)
    print(" ", result["message"])
