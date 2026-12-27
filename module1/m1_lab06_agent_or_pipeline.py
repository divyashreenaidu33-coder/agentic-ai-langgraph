"""
Phase 4A Module 1, Lab 4 - Agent or pipeline? The same desk built both ways

  Pipeline: OUR code fixes the steps:  read the request -> plan -> coverage -> cost -> first free slot -> book
            One model call (to read the member ID and the number of sessions); every other step is plain code.
  Agent:    the Lab 3 agent - the MODEL picks the steps.

Three requests:
  1. The usual one: coverage, cost of 6 sessions, book the first free slot   -> both get it right
  2. The usual one for another member                                         -> both get it right
  3. "Cancel my Thursday session and tell me what 4 sessions would cost"     -> the pipeline books a slot anyway

For each run: what was done, and how many model calls it took.
Rule of thumb: steps always the same -> pipeline (cheaper, predictable, easy to audit);
               steps depend on the request or on what was found -> agent.

Run:
  python m1_lab06_agent_or_pipeline.py
"""
from typing import TypedDict
from pydantic import BaseModel
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from m1_shared_desk import llm, TOOLS, SYSTEM, reset, get_member_plan, check_coverage, copay, find_slots, book_slot, list_bookings

REQUESTS = ["I am M1002. Is physiotherapy covered, what will 6 sessions cost me, and book the first free slot this week.",
            "I am M1001. Is physio covered, what do 6 sessions cost, and please book me the first free slot.",
            "I am M1002. Cancel my Thursday session, and just tell me what 4 sessions would cost."]


# --------------------------------------------
# STEP 1: The pipeline - fixed steps; the model only reads the request
# --------------------------------------------
class Request(BaseModel):
    member_id: str
    sessions: int


class PipelineState(TypedDict):
    request: str
    member_id: str
    sessions: int
    plan: str
    report: list


def read_request(state):
    found = llm.with_structured_output(Request).invoke("Read the member ID and the number of sessions "
                                                       "(6 if not given) from: " + state["request"])
    return {"member_id": found.member_id, "sessions": found.sessions, "report": []}


def plan(state):
    member = get_member_plan(state["member_id"])
    return {"plan": member.split(", ")[1].split(" ")[0], "report": state["report"] + [member]}


def coverage(state):
    return {"report": state["report"] + [check_coverage(state["plan"])]}


def cost(state):
    return {"report": state["report"] + [copay(state["plan"], state["sessions"])]}


def book_first_slot(state):
    first = find_slots().split("; ")[0]                 # for example "Wed: 11:00, 16:00"
    day, times = first.split(": ")
    return {"report": state["report"] + [book_slot(state["member_id"], day, times.split(", ")[0])]}


builder = StateGraph(PipelineState)
steps = [("read_request", read_request), ("plan", plan), ("coverage", coverage), ("cost", cost), ("book", book_first_slot)]
previous = START
for name, node in steps:
    builder.add_node(name, node)
    builder.add_edge(previous, name)
    previous = name
builder.add_edge(previous, END)
pipeline = builder.compile()

# --------------------------------------------
# STEP 2: The agent - the same tools, the model decides
# --------------------------------------------
agent = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM)

# --------------------------------------------
# STEP 3: Every request through both; count the model calls
# --------------------------------------------
for number, request in enumerate(REQUESTS, 1):
    print(f"=== Request {number}: {request}")

    reset()
    result = pipeline.invoke({"request": request})
    print("  PIPELINE (1 model call):")
    for line in result["report"]:
        print(f"    {line}")
    print(f"    bookings now: {list_bookings(result['member_id'])}")

    reset()
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    calls, tools_used = 0, []
    for message in result["messages"]:
        if message.type == "ai":
            calls += 1
            for call in message.tool_calls:
                tools_used.append(call["name"])
    print(f"  AGENT ({calls} model calls), tools: {tools_used}")
    print(f"    {result['messages'][-1].content}")
    print(f"    bookings now: {list_bookings('M1001' if 'M1001' in request else 'M1002')}\n")
