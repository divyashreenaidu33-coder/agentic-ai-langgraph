"""
Phase 4A Module 1, Lab 1 - Routing the desk: one graph, four branches (conditional edges)

Phase 3 built graphs where every step always runs (sequential). Real desks need choices:
a billing question should not go to the booking desk.

  START -> classify -> (appointment | billing | coverage | clinical) -> END

add_conditional_edges("classify", pick_branch) - pick_branch reads the state and returns a branch NAME.

  Part A: classify with keywords (no model): fast and free, but it misses anything it was not told about
  Part B: the model fills a TYPED field - category and urgency can only be the listed values -
          and our code still picks the branch

Run:
  python m1_lab01_routing.py
"""
from typing import TypedDict, Literal
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from m1_shared_desk import llm

MESSAGES = ["Is physiotherapy covered on my plan?",
            "My bill shows the knee scan twice.",
            "Can I get a physio slot on Wednesday?",
            "My knee is swollen and I cannot put weight on it since this morning."]


# --------------------------------------------
# STEP 1: State and the four branches (each one just replies here; later labs make them real)
# --------------------------------------------
class DeskState(TypedDict):
    message: str
    category: str
    urgency: str
    reply: str


def appointment(state):
    return {"reply": "Booking desk: I will find you a physiotherapy slot."}


def billing(state):
    return {"reply": "Billing desk: I will check the duplicate charge and correct your bill."}


def coverage(state):
    return {"reply": "Coverage desk: I will check your plan's physiotherapy limit and co-pay."}


def clinical(state):
    if state["urgency"] == "urgent":
        return {"reply": "Please go to the Emergency Department now (Ground Floor, Gate 1)."}
    return {"reply": "A nurse will call you back today."}


def pick_branch(state):
    return state["category"]                      # a NAME, not True/False


def build(classify):
    builder = StateGraph(DeskState)
    builder.add_node("classify", classify)
    for name, node in [("appointment", appointment), ("billing", billing), ("coverage", coverage), ("clinical", clinical)]:
        builder.add_node(name, node)
        builder.add_edge(name, END)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", pick_branch, ["appointment", "billing", "coverage", "clinical"])
    return builder.compile()


def run(title, graph):
    print(f"=== {title} ===")
    for message in MESSAGES:
        result = graph.invoke({"message": message})
        print(f"  {message}\n    -> {result['category']} ({result['urgency']}): {result['reply']}")
    print()


# --------------------------------------------
# STEP 2: Part A - keyword rules (no model)
# --------------------------------------------
KEYWORDS = {"billing": ["bill", "charge", "refund"], "coverage": ["covered", "plan", "co-pay"],
            "appointment": ["slot", "book", "appointment"]}


def classify_keywords(state):
    text = state["message"].lower()
    for category, words in KEYWORDS.items():
        for word in words:
            if word in text:
                return {"category": category, "urgency": "routine"}
    return {"category": "clinical", "urgency": "routine"}       # anything else: a nurse calls back


run("Part A: keywords", build(classify_keywords))


# --------------------------------------------
# STEP 3: Part B - the model fills a typed field; Literal allows ONLY these values
# --------------------------------------------
class Route(BaseModel):
    category: Literal["appointment", "billing", "coverage", "clinical"]
    urgency: Literal["routine", "urgent"]


router = llm.with_structured_output(Route)


def classify_model(state):
    route = router.invoke("Classify this message to a hospital physiotherapy desk. 'urgent' means it needs "
                          "a doctor today.\nMessage: " + state["message"])
    return {"category": route.category, "urgency": route.urgency}


run("Part B: the model fills a typed field", build(classify_model))
print("Keywords sent the swollen knee to a routine nurse call-back; the typed field caught the urgency.")
