"""
Phase 4A Module 3, Lab 6 - Main build: planner, executors and reviewer - Priya's discharge plan

  planner    - one model call splits the discharge plan into sections, each for one desk (a typed list)
  executors  - the desk AGENTS write their sections at the same time (Send), each with its own tools
  reviewer   - a reviewer agent checks every section against the hospital's discharge rules and sends
               weak sections back with feedback (only those sections, at most MAX_ROUNDS rounds)
  assemble   - plain code joins the approved sections into one document

  START -> planner -> executor (one per section, Send) -> reviewer -> (all approved, or MAX_ROUNDS) -> assemble -> END
                                                                     -> (some need work) -> executor (only those)

Module 2 Lab 3 was ONE agent planning for itself; here the plan is carried out by a TEAM of specialist agents,
and a separate reviewer judges their work (the evaluator-optimizer pattern, with agents).

Run:
  python m3_lab07_planner_executor_reviewer.py
"""
import operator
from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
import m3_shared_care_team as team

MAX_ROUNDS = 2
DISCHARGE_RULES = {"insurance": "States that pre-authorization PA-501 is APPROVED and the approved amount.",
                   "pharmacy": "Lists every going-home medicine and flags the cefuroxime / penicillin-allergy "
                               "cross-reactivity for a doctor to decide.",
                   "clinical": "Gives the warning signs, including fever above 38 C, and home-care advice.",
                   "appointments": "Every booking it mentions is in the system's real bookings (given below) "
                                   "with a day and time; it includes a physiotherapy booking.",
                   "billing": "Gives the patient's share (Rs. 68,000) and the insurer's share, as stated by the tools."}
AGENTS = {}
for department in team.DEPARTMENTS:
    AGENTS[department] = team.specialist(department)


# --------------------------------------------
# STEP 1: Typed shapes for the plan and the review
# --------------------------------------------
class Section(BaseModel):
    title: str
    desk: Literal["insurance", "pharmacy", "clinical", "appointments", "billing"]
    instruction: str = Field(description="What the desk must write, in one sentence")


class Plan(BaseModel):
    sections: list[Section] = Field(description="3 to 5 sections of a discharge plan, one desk each")


class Verdict(BaseModel):
    approved: bool
    feedback: str = Field(description="What to fix if not approved, else empty")


class PlanState(TypedDict):
    sections: list
    drafts: Annotated[list, operator.add]            # every executor adds {title, desk, text}
    to_redo: list
    rounds: int
    document: str


# --------------------------------------------
# STEP 2: The nodes
# --------------------------------------------
def planner(state):
    desks = ""
    for name, job in team.WHAT_EACH_DESK_DOES.items():
        desks += f"\n- {name}: {job}"
    plan = team.llm.with_structured_output(Plan).invoke(
        f"Plan the discharge plan document for Priya (M1002): her total knee replacement is DONE and she goes home "
        f"today, so only follow-ups are booked now. Desks:{desks}\n"
        f"Each desk's section must meet its rule: {DISCHARGE_RULES}")
    print("[planner]")
    sections = []
    for section in plan.sections:
        print(f"   - {section.title} -> {section.desk}: {section.instruction}")
        sections.append(section.model_dump())
    return {"sections": sections, "to_redo": sections, "rounds": 0}


def send_sections(state):
    jobs = []
    for section in state["to_redo"]:
        jobs.append(Send("executor", section))
    return jobs


def executor(section):
    task = f"Write the '{section['title']}' section of Priya's discharge plan: {section['instruction']}"
    if section.get("feedback"):
        task += f"\nThe reviewer asked you to fix: {section['feedback']}"
    result = AGENTS[section["desk"]].invoke({"messages": [{"role": "user", "content": task}]})
    print(f"[executor {section['desk']}] {section['title']} - tools: {team.tool_calls(result['messages'])}")
    return {"drafts": [{"title": section["title"], "desk": section["desk"], "text": result["messages"][-1].content}]}


def latest_drafts(state):
    latest = {}
    for draft in state["drafts"]:                    # a redone section replaces the older draft
        latest[draft["title"]] = draft
    return latest


def reviewer(state):
    judge = team.llm.with_structured_output(Verdict)
    real_bookings = team.STATE["bookings"] or ["none"]          # a fact from the system, not what a desk claims
    redo_titles = []
    for section in state["to_redo"]:
        redo_titles.append(section["title"])
    to_redo = []
    for title, draft in latest_drafts(state).items():
        if title not in redo_titles:                            # approved in an earlier round
            continue
        verdict = judge.invoke(f"You review one section of a hospital discharge plan.\nRule for this section: "
                               f"{DISCHARGE_RULES[draft['desk']]}\nReal bookings in the system: {real_bookings}\n"
                               f"Section '{title}':\n{draft['text']}")
        print(f"[reviewer] {title}: {'approved' if verdict.approved else 'REDO - ' + verdict.feedback}")
        if not verdict.approved:
            for section in state["sections"]:
                if section["title"] == title:
                    to_redo.append(dict(section, feedback=verdict.feedback))
    return {"to_redo": to_redo, "rounds": state["rounds"] + 1}


def after_review(state):
    if state["to_redo"] and state["rounds"] < MAX_ROUNDS:
        return send_sections(state)
    return "assemble"


def assemble(state):
    text = "DISCHARGE PLAN - Priya (M1002), total knee replacement\n"
    for title, draft in latest_drafts(state).items():
        text += f"\n## {title} ({draft['desk']})\n{draft['text']}\n"
    return {"document": text}


builder = StateGraph(PlanState)
builder.add_node("planner", planner)
builder.add_node("executor", executor)
builder.add_node("reviewer", reviewer)
builder.add_node("assemble", assemble)
builder.add_edge(START, "planner")
builder.add_conditional_edges("planner", send_sections, ["executor"])
builder.add_edge("executor", "reviewer")
builder.add_conditional_edges("reviewer", after_review, ["executor", "assemble"])
builder.add_edge("assemble", END)
graph = builder.compile()

# --------------------------------------------
# STEP 3: Run it
# --------------------------------------------
team.reset()
team.request_preauth("M1002", "total knee replacement", 250000)
result = graph.invoke({"drafts": []})
print(f"\nRounds of review: {result['rounds']}\n\n{result['document']}")
print(f"Bookings: {team.STATE['bookings']}")
