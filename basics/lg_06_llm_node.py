"""
LangGraph Basics 6 - A model call is just another node: a patient-friendly discharge note

  START, collect_facts, build_prompt, write_note, END

collect_facts and build_prompt are plain Python (no model). write_note calls the LLM.
To LangGraph they are all the same: functions that read the state and return what they change.

Run:
  python basics/lg_06_llm_node.py
"""
import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPHS = os.path.join(HERE, "graphs")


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
# STEP 1: Load .env and create the model
# --------------------------------------------
load_dotenv(os.path.join(HERE, "..", ".env"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key)

# Hospital records (made-up)
RECORDS = {"P1023": {"name": "Ravi Kumar", "reason": "chest pain", "findings": "ECG and blood tests normal",
                     "medicines": "aspirin 75 mg once a day for 2 weeks", "follow_up": "cardiology clinic in 1 week"}}


# --------------------------------------------
# STEP 2: State
# --------------------------------------------
class NoteState(TypedDict):
    patient_id: str
    facts: dict
    prompt: str
    note: str


# --------------------------------------------
# STEP 3: Nodes - two plain Python, one LLM
# --------------------------------------------
def collect_facts(state):
    return {"facts": RECORDS[state["patient_id"]]}


def build_prompt(state):
    facts = state["facts"]
    prompt = (f"Write a discharge note of at most 60 words for the patient, in simple words.\n"
              f"Name: {facts['name']}\nAdmitted for: {facts['reason']}\nFindings: {facts['findings']}\n"
              f"Medicines: {facts['medicines']}\nFollow-up: {facts['follow_up']}")
    return {"prompt": prompt}


def write_note(state):
    reply = llm.invoke(state["prompt"])
    return {"note": reply.content}


# --------------------------------------------
# STEP 4: Build, save the picture, run
# --------------------------------------------
builder = StateGraph(NoteState)
builder.add_node("collect_facts", collect_facts)
builder.add_node("build_prompt", build_prompt)
builder.add_node("write_note", write_note)
builder.add_edge(START, "collect_facts")
builder.add_edge("collect_facts", "build_prompt")
builder.add_edge("build_prompt", "write_note")
builder.add_edge("write_note", END)

graph = builder.compile()
save_picture(graph, "lg_06")

note = ""
for step in graph.stream({"patient_id": "P1023"}):          # one run: print each step, keep the note
    for node, update in step.items():
        print(f"[{node}] updated: {list(update)}")
        note = update.get("note", note)
print("\nDISCHARGE NOTE:\n" + note)
