"""
LangGraph Basics 5 - Router: a hospital front desk with many branches

  START, clean_text, classify, find_patient_id, then one of:
      appointments | billing | lab_reports | general | ask_patient_id   , END

A straight line first (prepare the request), then ONE conditional edge with five routes.
"ask_patient_id" is the missing-information path: some requests need a patient ID.
No model: simple keyword rules, so you can see the routing clearly.

Run:
  python basics/lg_05_router.py
"""
import os
import re
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

GRAPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")


def save_picture(graph, name):
    os.makedirs(GRAPHS, exist_ok=True)
    with open(os.path.join(GRAPHS, name + ".mmd"), "w", encoding="utf-8") as f:
        f.write(graph.get_graph().draw_mermaid())
    try:
        with open(os.path.join(GRAPHS, name + ".png"), "wb") as f:
            f.write(graph.get_graph().draw_mermaid_png())
        print(f"Graph picture saved: graphs/{name}.png")
    except Exception:
        print(f"No internet for the PNG; paste graphs/{name}.mmd into https://mermaid.live")


# --------------------------------------------
# STEP 1: State
# --------------------------------------------
class DeskState(TypedDict):
    request: str
    text: str
    topic: str
    patient_id: str
    reply: str


# --------------------------------------------
# STEP 2: The straight line - clean, classify, find the patient ID
# --------------------------------------------
def clean_text(state):
    return {"text": " ".join(state["request"].lower().split())}


def classify(state):
    text = state["text"]
    if "appointment" in text or "book" in text:
        return {"topic": "appointments"}
    if "bill" in text or "payment" in text:
        return {"topic": "billing"}
    if "report" in text or "test result" in text:
        return {"topic": "lab_reports"}
    return {"topic": "general"}


def find_patient_id(state):
    found = re.search(r"p\d{4}", state["text"])
    return {"patient_id": found.group(0).upper() if found else ""}


# --------------------------------------------
# STEP 3: One node per desk
# --------------------------------------------
def appointments(state):
    return {"reply": f"Appointments desk: next free slot for {state['patient_id']} is tomorrow 10:30."}


def billing(state):
    return {"reply": f"Billing desk: {state['patient_id']} has Rs. 2,500 due; pay at counter 3 or online."}


def lab_reports(state):
    return {"reply": f"Lab desk: reports for {state['patient_id']} are ready in the patient portal."}


def general(state):
    return {"reply": "Help desk: visiting hours are 4 PM to 7 PM. Anything else?"}


def ask_patient_id(state):
    return {"reply": "Please share your patient ID (for example P1234) so we can help."}


# --------------------------------------------
# STEP 4: The router - the patient ID is needed for three of the desks
# --------------------------------------------
def route(state):
    if state["topic"] in ("appointments", "billing", "lab_reports") and not state["patient_id"]:
        return "ask_patient_id"
    return state["topic"]


builder = StateGraph(DeskState)
for name, function in [("clean_text", clean_text), ("classify", classify), ("find_patient_id", find_patient_id),
                       ("appointments", appointments), ("billing", billing), ("lab_reports", lab_reports),
                       ("general", general), ("ask_patient_id", ask_patient_id)]:
    builder.add_node(name, function)
builder.add_edge(START, "clean_text")
builder.add_edge("clean_text", "classify")
builder.add_edge("classify", "find_patient_id")
builder.add_conditional_edges("find_patient_id", route,
                              {"appointments": "appointments", "billing": "billing", "lab_reports": "lab_reports",
                               "general": "general", "ask_patient_id": "ask_patient_id"})
for desk in ["appointments", "billing", "lab_reports", "general", "ask_patient_id"]:
    builder.add_edge(desk, END)

graph = builder.compile()
save_picture(graph, "lg_05")

# --------------------------------------------
# STEP 5: Five requests, five paths
# --------------------------------------------
desk_requests = ["I want to book an appointment, my ID is P1023",
             "What is my bill amount? P2045",
             "Are my test results ready?",
             "Lab report for P3310 please",
             "What are the visiting hours?"]
for request in desk_requests:
    result = graph.invoke({"request": request})
    print(f"\n{request}\n  route: {route(result)}\n  reply: {result['reply']}")
