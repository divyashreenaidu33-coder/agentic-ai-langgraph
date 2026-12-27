"""
Phase 4A Module 1 Exercise - the Visitor Pass Desk

Use case: relatives message the CityCare front desk to visit a patient. The agent finds the ward, reads that
ward's rules and issues a visitor pass. Every ward has different rules, and the ICU needs a nurse to say yes.

  START -> agent -> (tool calls and steps left?) yes -> tools -> back to agent
                                                  no  -> END

Your tasks - search this file for TODO (the solution is with the trainer):
  TODO 1  the ward_rules tool: return the visiting hours, the visitor limit and whether a nurse must approve
  TODO 2  the routing function: go to "tools" only if the model asked for tools AND fewer than MAX_STEPS were used
  TODO 3  the approval gate inside issue_pass: for a ward that needs approval, ask the nurse; on "no", no pass

Run (from this folder):
  python m1_exercise_visitor_pass.py
  (for the ICU request, type yes or no when the nurse is asked)
"""
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, "..", ".env"))
llm = ChatOpenAI(model=os.getenv("AZURE_OPENAI_DEPLOYMENT"), base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
                 api_key=os.getenv("AZURE_OPENAI_API_KEY"), temperature=0, seed=7)

MAX_STEPS = 6                       # the most model turns one request may take

# --------------------------------------------
# STEP 1: The desk's data (made up)
# --------------------------------------------
PATIENTS = {"priya raman": "Ortho 3B", "suresh kumar": "ICU"}
WARDS = {"Ortho 3B": {"hours": "16:00 to 19:00", "max_visitors": 2, "nurse_approval": False},
         "ICU": {"hours": "11:00 to 11:30", "max_visitors": 1, "nurse_approval": True}}
PASSES = []


# --------------------------------------------
# STEP 2: The tools
# --------------------------------------------
@tool
def find_patient(name: str) -> str:
    """Find which ward a patient is in. Give the patient's full name."""
    ward = PATIENTS.get(name.strip().lower())
    if ward is None:
        return f"No patient called {name}. Ask the visitor to check the name."
    return f"{name} is in ward {ward}."


@tool
def ward_rules(ward: str) -> str:
    """Get a ward's visiting rules: the visiting hours, how many visitors at a time, and whether a nurse must approve."""
    # TODO 1: look the ward up in WARDS (unknown ward: say so), then return ONE sentence with
    #         the visiting hours, the most visitors at a time, and whether a nurse must approve.
    #         Example: "ICU: visiting 11:00 to 11:30, at most 1 visitor(s) at a time, a nurse must approve every pass."
    raise NotImplementedError("TODO 1: ward_rules")


@tool
def issue_pass(visitor: str, patient: str, ward: str, time: str, people: int) -> str:
    """Issue a visitor pass. Call it only after checking the ward rules: the time must be inside the visiting
    hours and people must not be more than the ward's limit."""
    # TODO 3: the approval gate - a PERSON decides, not the model.
    #         If WARDS[ward]["nurse_approval"] is True: print the request, read input("Type yes or no: "),
    #         and on anything but "yes" return "The nurse said no. No pass issued: ask the visitor to call the ward."
    #         Set approved = "The nurse approved. " when she says yes, and approved = "" for wards without approval.
    raise NotImplementedError("TODO 3: the approval gate")
    number = f"VP{len(PASSES) + 1:02d}"
    PASSES.append(number)
    return f"{approved}Pass {number}: {visitor} may visit {patient} in {ward} at {time} ({people} people)."


TOOLS = [find_patient, ward_rules, issue_pass]
TOOL_BY_NAME = {}
for desk_tool in TOOLS:
    TOOL_BY_NAME[desk_tool.name] = desk_tool
llm_with_tools = llm.bind_tools(TOOLS)
SYSTEM = ("You are the CityCare visitor desk. Find the patient's ward, read the ward rules, then issue a pass only "
          "if the request fits the rules (issue_pass itself asks the nurse when the ward needs approval). "
          "If it does not fit, say why and suggest a time or number that does. "
          "Reply in at most 2 sentences.")


# --------------------------------------------
# STEP 3: The graph - agent node, tool node, routing with a step limit
# --------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int


def agent(state):
    reply = llm_with_tools.invoke([{"role": "system", "content": SYSTEM}] + state["messages"])
    for call in reply.tool_calls:
        print(f"    [agent] calls {call['name']}({call['args']})")
    return {"messages": [reply], "steps": state["steps"] + 1}


def run_tools(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        output = TOOL_BY_NAME[call["name"]].invoke(call["args"])
        print(f"    [tool]  {output}")
        results.append(ToolMessage(content=output, tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def route(state):
    # TODO 2: return "tools" only if the last message asked for tools AND state["steps"] < MAX_STEPS;
    #         otherwise return END (the model wrote its answer, or the step limit is reached).
    raise NotImplementedError("TODO 2: route")


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", run_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, ["tools", END])
builder.add_edge("tools", "agent")
graph = builder.compile()

# --------------------------------------------
# STEP 4: Three requests - fits, does not fit, needs the nurse
# --------------------------------------------
REQUESTS = ["Hi, I am Anand. Can my wife and I visit Priya Raman at 17:30 today?",
            "I am Meera. Can the four of us see Suresh Kumar at 15:00?",
            "I am Meera. Can I see Suresh Kumar alone at 11:10?"]
for request in REQUESTS:
    print(f"\nVISITOR: {request}")
    result = graph.invoke({"messages": [{"role": "user", "content": request}], "steps": 0})
    print(f"  DESK ({result['steps']} model steps): {result['messages'][-1].content}")
print(f"\nPasses issued: {PASSES}")
