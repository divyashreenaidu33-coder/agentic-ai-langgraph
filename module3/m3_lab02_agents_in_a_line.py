"""
Phase 4A Module 3, Lab 1 - Prompt chaining, then agents in a line: Priya's admission

  Part A - the WORKFLOW pattern (prompt chaining): fixed steps, each one model call, a code gate between
           read the surgeon's referral -> (gate: is surgery planned?) -> write the admission note
  Part B - the MULTI-AGENT version: three specialist agents in a line, each with its own tools;
           each one passes its result to the next through the shared state (that is agent-to-agent communication)
           insurance desk (pre-authorization) -> appointments desk (bed + surgery) -> clinical desk (fitness, preparation)

Same shape (a line); different nodes (single model calls vs agents that use tools).

Run:
  python m3_lab02_agents_in_a_line.py
"""
from typing import TypedDict
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
import m3_shared_care_team as team

REFERRAL = ("Referral from Dr. Rao, Orthopaedics: Priya, M1002, 53, severe osteoarthritis of the right knee. "
            "Physiotherapy for 3 months has not helped. Plan: total knee replacement, preferably Friday. "
            "Estimated cost Rs. 2,50,000. Type 2 diabetes on metformin; takes aspirin 75 mg daily.")


# --------------------------------------------
# STEP 1: Part A - prompt chaining (workflow)
# --------------------------------------------
class Facts(BaseModel):
    patient: str
    procedure: str
    surgery_planned: bool
    medicines: list[str]


class ChainState(TypedDict):
    facts: dict
    note: str


def read_referral(state):
    facts = team.llm.with_structured_output(Facts).invoke("Read this referral:\n" + REFERRAL)
    print(f"  [read_referral] {facts.model_dump()}")
    return {"facts": facts.model_dump()}


def gate(state):                                         # plain code between the steps
    return "write_note" if state["facts"]["surgery_planned"] else END


def write_note(state):
    note = team.llm.invoke(f"Write a 3-line admission note for the ward from these facts: {state['facts']}").content
    print(f"  [write_note] {note}")
    return {"note": note}


chain = StateGraph(ChainState)
chain.add_node("read_referral", read_referral)
chain.add_node("write_note", write_note)
chain.add_edge(START, "read_referral")
chain.add_conditional_edges("read_referral", gate, ["write_note", END])
chain.add_edge("write_note", END)
print("=== Part A: prompt chaining (3 fixed steps, no tools) ===")
chain.compile().invoke({})


# --------------------------------------------
# STEP 2: Part B - three agents in a line, passing results along
# --------------------------------------------
class LineState(TypedDict):
    handover: list                                       # what each desk did: the next desk reads it


DESKS = [("insurance", "Request the pre-authorization for the total knee replacement (estimate 250000)."),
         ("appointments", "Book the surgery on Friday and a semi-private room, if the pre-authorization is approved."),
         ("clinical", "Is Priya fit for surgery, and what must she do before it?")]


def make_desk(department, job):
    agent = team.specialist(department)

    def desk(state):
        notes = "\n".join(state["handover"]) or "nothing yet"
        result = agent.invoke({"messages": [{"role": "user", "content":
                               f"Referral: {REFERRAL}\nWhat the desks before you did:\n{notes}\nYour job: {job}"}]})
        print(f"  [{department}] tools: {team.tool_calls(result['messages'])}\n      {result['messages'][-1].content}")
        return {"handover": state["handover"] + [f"{department}: {result['messages'][-1].content}"]}
    return desk


line = StateGraph(LineState)
previous = START
for department, job in DESKS:
    line.add_node(department, make_desk(department, job))
    line.add_edge(previous, department)
    previous = department
line.add_edge(previous, END)

team.reset()
print("\n=== Part B: agents in a line (each desk reads the handover from the desks before it) ===")
line.compile().invoke({"handover": []})
print(f"\nBookings made: {team.STATE['bookings']}")
