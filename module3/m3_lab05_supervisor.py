"""
Phase 4A Module 3, Lab 4 - Orchestrator and workers, then a supervisor: Priya's discharge day

  Part A - the WORKFLOW pattern (orchestrator-workers): the orchestrator (one model call) decides WHICH
           discharge papers are needed; one worker per paper (a single model call, sent with Send) writes it.
           The workers have no tools and run once.
  Part B - the MULTI-AGENT version (a supervisor): a supervisor agent reads the request and the answers so far,
           picks the NEXT desk and its task, and loops until FINISH. The desks are agents with their own tools.
           Stop rule: at most MAX_STEPS turns. The final answer is joined in code, so no desk's answer is dropped.

  START -> supervisor -> (insurance | pharmacy | clinical | appointments | billing) -> back to supervisor
                      -> FINISH -> write_answer -> END

Run:
  python m3_lab05_supervisor.py
"""
import operator
from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
import m3_shared_care_team as team

REQUEST = ("I am Priya (M1002) and I go home today. Please settle my bill with the insurer, tell me my going-home "
           "medicines, and book my first physiotherapy session - the earliest slot is fine.")
MAX_STEPS = 6
DESKS = ""
for name, job in team.WHAT_EACH_DESK_DOES.items():
    DESKS += f"\n- {name}: {job}"


# --------------------------------------------
# STEP 1: Part A - orchestrator and workers (single model calls, no tools)
# --------------------------------------------
class Papers(BaseModel):
    papers: list[str] = Field(description="The discharge papers this patient needs, 2 to 4 short titles")


class PaperState(TypedDict):
    papers: list
    written: Annotated[list, operator.add]


def orchestrator(state):
    papers = team.llm.with_structured_output(Papers).invoke(
        "Which discharge papers does this knee-replacement patient need? " + REQUEST).papers
    print(f"  [orchestrator] decided: {papers}")
    return {"papers": papers}


def send_workers(state):
    jobs = []
    for paper in state["papers"]:
        jobs.append(Send("worker", {"paper": paper}))
    return jobs


def worker(job):
    text = team.llm.invoke(f"Write the paper '{job['paper']}' for Priya after knee replacement, in 2 short lines.").content
    print(f"  [worker] {job['paper']}: {text[:110]}...")
    return {"written": [job["paper"]]}


builder = StateGraph(PaperState)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", send_workers, ["worker"])
builder.add_edge("worker", END)
print("=== Part A: orchestrator and workers (no tools: the workers can only write, not check) ===")
builder.compile().invoke({"written": []})


# --------------------------------------------
# STEP 2: Part B - a supervisor with five desk agents
# --------------------------------------------
class Decision(BaseModel):
    next: Literal["insurance", "pharmacy", "clinical", "appointments", "billing", "FINISH"]
    task: str = Field(description="One short instruction for that desk (its part only), with the patient's ID; "
                                  "no questions for the patient")


class DeskState(TypedDict):
    notes: list
    next: str
    task: str
    steps: int
    answer: str


AGENTS = {}
for department in team.DEPARTMENTS:
    AGENTS[department] = team.specialist(department)
decide = team.llm.with_structured_output(Decision)


def supervisor(state):
    if state["steps"] >= MAX_STEPS:
        print("  [supervisor] step limit reached")
        return {"next": "FINISH"}
    decision = decide.invoke(f"You run a hospital's discharge desk. Desks:{DESKS}\nPick the desk for the next part "
                             f"of the request not answered yet; FINISH when every part is answered.\n"
                             f"Request: {REQUEST}\nAnswers so far: {state['notes'] or 'none'}")
    print(f"  [supervisor] next: {decision.next}" + (f" - {decision.task}" if decision.next != "FINISH" else ""))
    return {"next": decision.next, "task": decision.task}


def make_desk(department):
    def desk(state):
        result = AGENTS[department].invoke({"messages": [{"role": "user", "content": state["task"]}]})
        print(f"  [{department}] tools: {team.tool_calls(result['messages'])}")
        return {"notes": state["notes"] + [f"{department}: {result['messages'][-1].content}"], "steps": state["steps"] + 1}
    return desk


def write_answer(state):
    return {"answer": "\n".join(state["notes"])}


def route(state):
    return "write_answer" if state["next"] == "FINISH" else state["next"]


builder = StateGraph(DeskState)
builder.add_node("supervisor", supervisor)
builder.add_node("write_answer", write_answer)
builder.add_edge(START, "supervisor")
for department in team.DEPARTMENTS:
    builder.add_node(department, make_desk(department))
    builder.add_edge(department, "supervisor")          # every desk reports back to the supervisor
builder.add_conditional_edges("supervisor", route, list(team.DEPARTMENTS) + ["write_answer"])
builder.add_edge("write_answer", END)
graph = builder.compile()

team.reset()
team.request_preauth("M1002", "total knee replacement", 250000)
print("\n=== Part B: a supervisor and five desk agents ===")
result = graph.invoke({"notes": [], "next": "", "task": "", "steps": 0, "answer": ""})
print(f"\nANSWER (joined in code):\n{result['answer']}\n\nBookings: {team.STATE['bookings']}")
