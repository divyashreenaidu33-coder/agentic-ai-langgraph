"""
Phase 4A Module 2, Lab 3 - Plan and execute: write the whole plan first, then carry it out

ReAct (Lab 2) decides one step at a time. Plan-and-execute splits the work:

  planner    - one model call writes the WHOLE plan as a typed list of short steps (you can read and approve it)
  executor   - the ReAct agent carries out ONE step at a time; it sees only that step and the results so far
  replanner  - reads the results: finished (write the answer), or add steps (at most one revision)

  START -> planner -> executor -> (steps left?) yes -> executor
                                                no  -> replanner -> (finished?) yes -> END
                                                                                no  -> executor

Run:
  python m2_lab03_plan_and_execute.py
"""
import operator
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from m2_shared_desk import llm, TOOLS, SYSTEM

REQUEST = ("I am M1002. Cancel my Thursday 15:00 session. Then book me the first afternoon slot (after 12:00) "
           "this week, and tell me what 6 sessions will cost me.")
TOOL_NAMES = []
for desk_tool in TOOLS:
    TOOL_NAMES.append(desk_tool.name)


class Plan(BaseModel):
    steps: list[str] = Field(description="2 to 5 steps in order; each is ONE short action (at most 12 words)")


class Review(BaseModel):
    finished: bool = Field(description="True if the results answer the whole request")
    answer: str = Field(description="The answer for the patient, from the results")
    more_steps: list[str] = Field(description="Extra short steps if not finished, else empty")


class PlanState(TypedDict):
    request: str
    steps: list
    results: Annotated[list, operator.add]           # every executed step adds its result
    revised: bool
    finished: bool
    answer: str


executor = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM + " Do only the step you are given, then stop.")
MODEL_CALLS = {"count": 0}


# --------------------------------------------
# STEP 1: The three nodes
# --------------------------------------------
def planner(state):
    plan = llm.with_structured_output(Plan).invoke(
        f"You plan for a physiotherapy desk. Tools available: {TOOL_NAMES}.\nRequest: {state['request']}")
    MODEL_CALLS["count"] += 1
    print("[planner] the plan:")
    for number, step in enumerate(plan.steps, 1):
        print(f"   {number}. {step}")
    return {"steps": plan.steps, "revised": False, "finished": False}


def execute_step(state):
    step = state["steps"][0]
    done_so_far = "\n".join(state["results"]) or "nothing yet"
    result = executor.invoke({"messages": [{"role": "user", "content":
                              f"Member M1002. Done so far:\n{done_so_far}\n\nYour step: {step}"}]})
    for message in result["messages"]:
        if message.type == "ai":
            MODEL_CALLS["count"] += 1
    outcome = result["messages"][-1].content.replace("\n", " ")
    print(f"[executor] {step}\n           -> {outcome}")
    return {"steps": state["steps"][1:], "results": [f"{step}: {outcome}"]}


def replanner(state):
    review = llm.with_structured_output(Review).invoke(
        f"Request: {state['request']}\nResults so far:\n" + "\n".join(state["results"]))
    MODEL_CALLS["count"] += 1
    if review.finished or state["revised"] or not review.more_steps:
        print("[replanner] finished")
        return {"finished": True, "answer": review.answer}
    print(f"[replanner] not finished, adding: {review.more_steps}")
    return {"steps": review.more_steps, "revised": True}


def after_step(state):
    return "executor" if state["steps"] else "replanner"


def after_review(state):
    return END if state["finished"] else "executor"


builder = StateGraph(PlanState)
builder.add_node("planner", planner)
builder.add_node("executor", execute_step)
builder.add_node("replanner", replanner)
builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_conditional_edges("executor", after_step, ["executor", "replanner"])
builder.add_conditional_edges("replanner", after_review, ["executor", END])
graph = builder.compile()

# --------------------------------------------
# STEP 2: Run it
# --------------------------------------------
print(f"REQUEST: {REQUEST}\n")
result = graph.invoke({"request": REQUEST, "results": []})
print(f"\nANSWER: {result['answer']}")
print(f"Model calls: {MODEL_CALLS['count']} - more than ReAct needs: the price of a plan you can read before it runs")
