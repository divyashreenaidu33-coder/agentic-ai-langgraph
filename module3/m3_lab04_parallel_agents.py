"""
Phase 4A Module 3, Lab 3 - Parallel checks, then parallel agents: Priya's pre-operative clearance

  Part A - the WORKFLOW pattern (parallelization): four CODE checks run at the same time, then combine
           (no model). Four edges leave START, so the four nodes run in the same step;
           Annotated[list, operator.add] joins their results without clashing.
  Part B - the MULTI-AGENT version: three specialist AGENTS work at the same time on their part of the
           clearance, sent with Send(...); the results are joined in code into a go / no-go list.

Run:
  python m3_lab04_parallel_agents.py
"""
import operator
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
import m3_shared_care_team as team


# --------------------------------------------
# STEP 1: Part A - four code checks at the same time
# --------------------------------------------
class CheckState(TypedDict):
    findings: Annotated[list, operator.add]


def preauth(state):
    return {"findings": [f"pre-authorization: {team.preauth_status('PA-501')}"]}


def sugar(state):
    return {"findings": ["HbA1c 7.1%: under 8%, OK for surgery"]}


def room(state):
    rent = team.ROOMS["semi-private"]
    ok = rent <= team.POLICY["room_rent_limit"]
    return {"findings": [f"room: semi-private Rs. {rent} a day, {'within' if ok else 'ABOVE'} the limit"]}


def aspirin(state):
    return {"findings": ["aspirin: on the medicine list - must stop 5 days before surgery"]}


def combine(state):
    print("  [combine] waited for all four:")
    for line in state["findings"]:
        print(f"    - {line}")
    return {}


builder = StateGraph(CheckState)
for name, node in [("preauth", preauth), ("sugar", sugar), ("room", room), ("aspirin", aspirin)]:
    builder.add_node(name, node)
    builder.add_edge(START, name)                    # four edges from START: they run at the same time
    builder.add_edge(name, "combine")                # combine waits for all four
builder.add_node("combine", combine)
builder.add_edge("combine", END)

team.reset()
team.request_preauth("M1002", "total knee replacement", 250000)
print("=== Part A: four code checks in parallel (no model) ===")
builder.compile().invoke({"findings": []})

# --------------------------------------------
# STEP 2: Part B - three specialist agents at the same time (Send)
# --------------------------------------------
JOBS = {"insurance": "Is the knee replacement pre-authorization approved, and is a semi-private room "
                     "(Rs. 4,000 a day) within her room-rent limit?",
        "pharmacy": "Review her current medicines and the standard after-surgery antibiotic against her allergies.",
        "clinical": "Is she fit for surgery on Friday 12 Dec, and what must happen before it?"}
AGENTS = {}
for department in JOBS:
    AGENTS[department] = team.specialist(department)


class ClearanceState(TypedDict):
    reports: Annotated[list, operator.add]


def send_to_desks(state):
    jobs = []
    for department, job in JOBS.items():
        jobs.append(Send("desk", {"department": department, "job": job}))
    return jobs


def desk(job):                                       # one copy of this node runs per Send, each with its own input
    result = AGENTS[job["department"]].invoke({"messages": [{"role": "user", "content": job["job"]}]})
    print(f"  [{job['department']}] tools: {team.tool_calls(result['messages'])}")
    return {"reports": [f"{job['department']}: {result['messages'][-1].content}"]}


def clearance(state):
    print("\n  PRE-OPERATIVE CLEARANCE (joined in code):")
    for report in state["reports"]:
        print(f"    - {report}")
    return {}


builder = StateGraph(ClearanceState)
builder.add_node("desk", desk)
builder.add_node("clearance", clearance)
builder.add_conditional_edges(START, send_to_desks, ["desk"])
builder.add_edge("desk", "clearance")
builder.add_edge("clearance", END)

print("\n=== Part B: three desk agents in parallel (Send) ===")
builder.compile().invoke({"reports": []})
