"""
Phase 4A Module 3, Lab 2 - Routing, then hand-offs: Priya at home after surgery

  Part A - the WORKFLOW pattern (routing): CODE picks ONE desk from a typed field, once (as Module 1 Lab 1)
  Part B - the MULTI-AGENT version (a network): no boss. Each desk agent answers ONLY its own part and decides
           itself who should take the case next - in one structured reply (create_agent(response_format=Reply)).
           Command(goto=...) moves the case. Stop rule: at most MAX_HANDOFFS hand-offs.

Priya's message has three parts for three desks, so one routing decision is not enough.

Run:
  python m3_lab03_handoffs.py
"""
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
import m3_shared_care_team as team

MESSAGE = ("Day 3 at home after my knee replacement. The wound looks a bit red. Should I still take the antibiotic "
           "cefuroxime with my penicillin allergy? And please book my first physio session - the earliest slot is fine.")
DESKS = ["clinical", "pharmacy", "appointments"]
MAX_HANDOFFS = 3
JOBS = ""
for name in DESKS:
    JOBS += f"\n- {name}: {team.WHAT_EACH_DESK_DOES[name]}"


# --------------------------------------------
# STEP 1: Part A - routing: one typed decision, made once
# --------------------------------------------
class Route(BaseModel):
    desk: Literal["clinical", "pharmacy", "appointments"]


desk = team.llm.with_structured_output(Route).invoke("Which ONE desk should handle this message? " + MESSAGE).desk
print(f"=== Part A: routing ===\n  Code sends the whole message to: {desk} - the other two parts are left for nobody\n")


# --------------------------------------------
# STEP 2: Part B - hand-offs: each desk answers its part, then hands on or finishes
# --------------------------------------------
class Reply(BaseModel):
    answer: str = Field(description="Your answer to YOUR desk's part of the message only")
    hand_to: Literal["clinical", "pharmacy", "appointments", "none"] = Field(
        description="The desk for a part nobody has answered yet; none if every part is answered")


class CaseState(TypedDict):
    notes: list
    handoffs: int


def make_desk(department):
    agent = create_agent(team.llm, tools=team.TOOLS[department], response_format=Reply, system_prompt=(
        f"{team.BASE} You are the {department} desk. Rules: {' '.join(team.RULES[department])} "
        f"Answer ONLY the part that belongs to your desk; leave other parts to the right desk.\nDesks:{JOBS}"))

    def desk_node(state):
        done = "\n".join(state["notes"]) or "nothing yet"
        result = agent.invoke({"messages": [{"role": "user", "content": f"Patient message: {MESSAGE}\nAnswered so far:\n{done}"}]})
        reply = result["structured_response"]
        print(f"  [{department}] tools: {team.tool_calls(result['messages'])}\n      {reply.answer}")
        notes = state["notes"] + [f"{department}: {reply.answer}"]
        if reply.hand_to in ("none", department) or state["handoffs"] >= MAX_HANDOFFS:
            print("      -> finish")
            return Command(goto=END, update={"notes": notes})
        print(f"      -> hands the case to {reply.hand_to}")
        return Command(goto=reply.hand_to, update={"notes": notes, "handoffs": state["handoffs"] + 1})
    return desk_node


builder = StateGraph(CaseState)
for department in DESKS:
    builder.add_node(department, make_desk(department), destinations=tuple(DESKS) + (END,))
builder.add_edge(START, "clinical")                    # the nurse line answers first
network = builder.compile()

team.reset()
print("=== Part B: hand-offs (each desk decides who is next) ===")
result = network.invoke({"notes": [], "handoffs": 0})
print(f"\nHand-offs: {result['handoffs']}; bookings: {team.STATE['bookings']}")
