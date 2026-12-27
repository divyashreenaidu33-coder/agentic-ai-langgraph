"""
Phase 4A Module 3 Exercise - the discharge readiness panel (parallel agents, a rule in code)

Use case: before Priya goes home after her knee replacement, three specialists must each say she is ready.
They look at different parts of her record, so they can work AT THE SAME TIME (parallelization).
The final decision is NOT another model call: a rule in code says "go home only if all three say ready".

          +-> pharmacist --+
  START --+-> physio     --+--> decide (code) --> END
          +-> billing    --+

Your tasks - search this file for TODO (the solution is with the trainer):
  TODO 1  the state field that COLLECTS the three verdicts (a list with a reducer, so parallel writes add up)
  TODO 2  the edges: START to each specialist (fan-out) and each specialist to decide (fan-in)
  TODO 3  the decision rule in code: ready only if every verdict is ready; otherwise list the blockers

Run (from this folder):
  python m3_exercise_discharge_panel.py
"""
import os
import time
import operator
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, "..", ".env"))
llm = ChatOpenAI(model=os.getenv("AZURE_OPENAI_DEPLOYMENT"), base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
                 api_key=os.getenv("AZURE_OPENAI_API_KEY"), temperature=0, seed=7)

# --------------------------------------------
# STEP 1: Priya's record on discharge morning (made up); each specialist reads only its own part
# --------------------------------------------
RECORD = {"medicines": "Going-home list checked against her home medicines: metformin restarted, aspirin restarted "
                       "on day 2, enoxaparin 40 mg daily for 14 days. She injected herself once with a nurse watching.",
          "mobility": "Walked 40 m with a walker. Has NOT tried stairs yet. Lives on the 2nd floor; the building has no lift.",
          "billing": "Cashless claim approved (approval no. A-5521). Co-pay 20% paid at the counter. No pending dues."}


class Verdict(BaseModel):
    ready: bool = Field(description="True only if this part of the record is safe for going home today")
    reason: str = Field(description="One short sentence: why")


# --------------------------------------------
# STEP 2: The state
# --------------------------------------------
class State(TypedDict):
    record: dict
    verdicts: list   # TODO 1: three nodes write this AT THE SAME TIME. Give it a reducer that ADDS the lists:
                     #         Annotated[list, operator.add]   (without it, LangGraph stops with an error)
    decision: str


def specialist(name, part, question):
    """Make one specialist node: it reads only its part of the record and answers with a Verdict."""
    def node(state):
        started = time.perf_counter()
        verdict = llm.with_structured_output(Verdict).invoke(
            f"You are the {name} at CityCare. {question}\n\nRecord: {state['record'][part]}")
        print(f"  [{name:<10}] {'READY    ' if verdict.ready else 'NOT READY'} {verdict.reason}"
              f"   ({time.perf_counter() - started:.1f} s)")
        return {"verdicts": [{"who": name, "ready": verdict.ready, "reason": verdict.reason}]}
    return node


def decide(state):
    # TODO 3: the rule is CODE, not a model. Collect "who: reason" for every verdict that is not ready.
    #         Any blockers -> {"decision": "NOT TODAY. Blockers -> ..."}; none -> {"decision": "GO HOME TODAY: ..."}
    raise NotImplementedError("TODO 3: decide")


builder = StateGraph(State)
builder.add_node("pharmacist", specialist("pharmacist", "medicines",
                                          "Are her going-home medicines safe and can she manage them herself?"))
builder.add_node("physio", specialist("physio", "mobility",
                                      "Can she move safely in her own home after a knee replacement?"))
builder.add_node("billing", specialist("billing", "billing", "Is everything settled for her to leave?"))
builder.add_node("decide", decide)
# TODO 2: for each of "pharmacist", "physio", "billing": an edge from START to it (fan-out)
#         and an edge from it to "decide" (fan-in). decide runs once, after all three.
raise NotImplementedError("TODO 2: the parallel edges")
builder.add_edge("decide", END)
graph = builder.compile()

# --------------------------------------------
# STEP 3: Discharge morning, then the afternoon after the physio's stair practice
# --------------------------------------------
for title, record in [("Morning", RECORD),
                      ("Afternoon (after stair practice)",
                       {**RECORD, "mobility": "Walked 60 m with a walker. Climbed 2 floors of stairs with a rail and the "
                                              "physio beside her, safely. Lives on the 2nd floor; the building has no lift."})]:
    print(f"\n=== {title} ===")
    started = time.perf_counter()
    result = graph.invoke({"record": record, "verdicts": [], "decision": ""})
    print(f"  DECISION: {result['decision']}")
    print(f"  (three specialists at the same time: {time.perf_counter() - started:.1f} s in all)")
