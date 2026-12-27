"""
Phase 4A Module 1, Lab 6 - Debugging and recovery: watch, retry, find the bad step, fix it, resume (no model)

The desk's quote workflow:  START -> load_member -> find_slot -> price -> quote -> END
Two things go wrong, as they do in real systems:
  - the slot service times out twice before it answers          (a temporary error)
  - the member service returns a stale record: Gold, not Silver  (a wrong value)

Four tools to deal with them:
  1. stream(stream_mode="updates")     watch what every node changed, in order
  2. RetryPolicy(retry_on=TimeoutError) run a node again when it fails for a temporary reason (name the error)
  3. get_state_history(config)         every saved checkpoint: find the one right after the bad step
  4. update_state(...) + invoke(None)  correct the value in that checkpoint and resume from there

Run:
  python m1_lab07_debug_and_recover.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import RetryPolicy
from m1_shared_desk import copay

CALLS = {"find_slot": 0}


# --------------------------------------------
# STEP 1: State and nodes (two of them misbehave on purpose)
# --------------------------------------------
class QuoteState(TypedDict):
    member_id: str
    plan: str
    slot: str
    price: str
    quote: str


def load_member(state):
    return {"plan": "Gold"}                              # BUG: a stale cache; M1002 is really on Silver


def find_slot(state):
    CALLS["find_slot"] += 1
    if CALLS["find_slot"] <= 2:
        print(f"    find_slot attempt {CALLS['find_slot']}: the slot service timed out")
        raise TimeoutError("slot service timed out")
    print(f"    find_slot attempt {CALLS['find_slot']}: ok")
    return {"slot": "Wed 11:00"}


def price(state):
    return {"price": copay(state["plan"], 6)}


def quote(state):
    return {"quote": f"{state['member_id']} ({state['plan']}): first slot {state['slot']}; {state['price']}"}


builder = StateGraph(QuoteState)
builder.add_node("load_member", load_member)
builder.add_node("find_slot", find_slot,                   # retry only the error that is worth retrying
                 retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.2, retry_on=TimeoutError))
builder.add_node("price", price)
builder.add_node("quote", quote)
builder.add_edge(START, "load_member")
builder.add_edge("load_member", "find_slot")
builder.add_edge("find_slot", "price")
builder.add_edge("price", "quote")
builder.add_edge("quote", END)
graph = builder.compile(checkpointer=InMemorySaver())     # checkpoints make history and resume possible
config = {"configurable": {"thread_id": "priya-quote"}}

# --------------------------------------------
# STEP 2: Watch the run - the retry saves it, but the quote is wrong
# --------------------------------------------
print("1. Run and watch each step:")
for step in graph.stream({"member_id": "M1002"}, config, stream_mode="updates"):
    for node, update in step.items():
        print(f"  [{node}] {update}")
print("  Priya is on Silver (20% co-pay): she should pay Rs. 1740, not Rs. 870.\n")

# --------------------------------------------
# STEP 3: Find the checkpoint right after the bad step (load_member)
# --------------------------------------------
print("2. The saved checkpoints, newest first:")
bad = None
for snapshot in graph.get_state_history(config):
    print(f"  next: {snapshot.next}   plan: {snapshot.values.get('plan')}")
    if snapshot.next == ("find_slot",):
        bad = snapshot                                      # the state just after load_member ran

# --------------------------------------------
# STEP 4: Fix the value there and resume - load_member does not run again
# --------------------------------------------
print("\n3. Fix the plan in that checkpoint, then resume from it:")
fixed = graph.update_state(bad.config, {"plan": "Silver"})
for step in graph.stream(None, fixed, stream_mode="updates"):
    for node, update in step.items():
        print(f"  [{node}] {update}")
