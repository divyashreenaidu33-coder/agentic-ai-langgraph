"""
Phase 4A Module 1, Lab 2 - Find a slot: a loop with a stop rule (no model)

A loop is just a conditional edge that points BACK to an earlier node.
Every loop needs a stop rule, or it could run forever.

  START -> try_day -> "free"    -> book     -> END
                   -> "busy"    -> next_day -> try_day   (the loop)
                   -> "give_up" -> no_slot  -> END       (stop rule: at most max_tries days)

This is the same shape as the agent loop in Lab 3: model -> tools -> back to the model, until done.

Run:
  python m1_lab02_loop.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from m1_shared_desk import DAYS, SLOTS, book_slot


# --------------------------------------------
# STEP 1: State and nodes
# --------------------------------------------
class SlotState(TypedDict):
    member_id: str
    day_index: int
    tries: int
    max_tries: int
    result: str


def try_day(state):
    day = DAYS[state["day_index"]]
    print(f"  [try_day] {day}: {SLOTS[day] or 'full'}")
    return {"tries": state["tries"] + 1}


def next_step(state):
    if SLOTS[DAYS[state["day_index"]]]:
        return "free"
    if state["tries"] >= state["max_tries"] or state["day_index"] + 1 >= len(DAYS):
        return "give_up"
    return "busy"


def next_day(state):
    return {"day_index": state["day_index"] + 1}


def book(state):
    day = DAYS[state["day_index"]]
    return {"result": book_slot(state["member_id"], day, SLOTS[day][0])}


def no_slot(state):
    return {"result": f"No free slot after {state['tries']} tries: the desk will call back."}


# --------------------------------------------
# STEP 2: The graph - the "busy" edge goes back
# --------------------------------------------
builder = StateGraph(SlotState)
builder.add_node("try_day", try_day)
builder.add_node("next_day", next_day)
builder.add_node("book", book)
builder.add_node("no_slot", no_slot)
builder.add_edge(START, "try_day")
builder.add_conditional_edges("try_day", next_step, {"free": "book", "busy": "next_day", "give_up": "no_slot"})
builder.add_edge("next_day", "try_day")                 # the loop
builder.add_edge("book", END)
builder.add_edge("no_slot", END)
graph = builder.compile()

# --------------------------------------------
# STEP 3: From Monday (Monday and Tuesday are full), then Thursday only, when Thursday is full
# --------------------------------------------
print("Priya wants the first free slot from Monday (up to 3 days):")
print("  RESULT:", graph.invoke({"member_id": "M1002", "day_index": 0, "tries": 0, "max_tries": 3})["result"])

SLOTS["Thu"] = []
print("\nArjun can only come on Thursday (max_tries = 1), and Thursday is now full:")
print("  RESULT:", graph.invoke({"member_id": "M1001", "day_index": 3, "tries": 0, "max_tries": 1})["result"])
