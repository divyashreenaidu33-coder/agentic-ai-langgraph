"""
Phase 4A Module 4, Lab 5 - Main build: a self-correcting RAG that combines Labs 1 to 4

  decide      Lab 1  the model decides IF the question needs the documents (a greeting does not)
  retrieve    Lab 4  hierarchical search: document -> sections -> chunks
  grade       Lab 2  re-rank every chunk 0 to 10; keep those scoring 7 or more
  rewrite     Lab 3  nothing relevant? look up any codes in the question exactly (M17.11, EXCL-22), then
                     rewrite the question in the documents' words and search again (once)
  generate           answer from the kept chunks (and the code look-ups) only, with citations
  check              is every claim in the answer in the sources? if not, write it again without them (once)

  START -> decide --no search--> chat -> END
             decide --search--> retrieve -> grade --relevant--> generate -> check --grounded--> END
                                              grade --nothing, try left--> rewrite -> retrieve       (the correction loop)
                                              grade --nothing, no tries--> not_found -> END
                                                               check --unsupported claims--> generate (once)

Every decision is printed. Decisions are made in code (score >= 7, at most 2 searches, at most 1 rewrite of the
answer) and the model runs with temperature 0, so each question takes the same path on every run.

Run:
  python m4_lab05_self_correcting_rag.py
"""
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
import m4_shared_rag as docs

MAX_SEARCHES = 2
tree = docs.Hierarchy()


class State(TypedDict):
    question: str
    query: str
    searches: int
    found: list
    kept: list
    answer: str
    unsupported: list
    fixes: int
    style: str
    codes: list


# --------------------------------------------
# STEP 1: decide - does this question need the documents at all?
# --------------------------------------------
class Route(BaseModel):
    needs_documents: bool = Field(description="True if answering needs facts from CityCare's policy, patient guide "
                                              "or medicines guide; False for greetings and small talk")


def decide(state):
    route = docs.llm.with_structured_output(Route).invoke(state["question"])
    print(f"  [decide]    needs the documents: {route.needs_documents}")
    return {"query": state["question"] if route.needs_documents else ""}


def chat(state):
    reply = docs.llm.invoke("You are the CityCare patient assistant. Reply in one friendly sentence and offer help "
                            "with the policy, the knee replacement guide or medicines: " + state["question"]).content
    return {"answer": reply}


# --------------------------------------------
# STEP 2: retrieve (hierarchical), grade (re-rank + relevance check) and rewrite (the correction)
# --------------------------------------------
def retrieve(state):
    print(f"  [retrieve]  search {state['searches'] + 1}: '{state['query']}'")
    found = tree.search(state["query"])
    for chunk in found:
        chunk.metadata.pop("score", None)                       # forget scores from an earlier search
    return {"found": found, "searches": state["searches"] + 1}


def grade(state):
    ranked = docs.score_chunks(state["query"], state["found"])  # scored against the query we searched with
    kept = docs.keep_relevant(ranked)
    scores = []
    for chunk in ranked:
        scores.append(f"{docs.cite(chunk)} {chunk.metadata['score']}")
    print(f"  [grade]     scores: {', '.join(scores)}  ->  kept {len(kept)}")
    return {"kept": kept}


def rewrite(state):
    """The correction: look up any codes in the question EXACTLY (keyword search), then rewrite the question
    in the documents' words, using what the documents say about those codes."""
    codes = docs.keyword_search(tree.chunks, state["question"])
    places, meaning = [], ""
    for chunk in codes:
        places.append(docs.cite(chunk))
        meaning += chunk.page_content + "\n"
    print(f"  [rewrite]   keyword search for codes in the question: {places or 'no codes'}")
    hint = ""
    if codes:
        hint = f"What the documents say about the codes in it:\n{meaning}\n"
    query = docs.llm.invoke("This search found nothing useful. Rewrite the question as ONE short search query in the "
                            "words an insurance policy or hospital guide would use, with no codes in it. "
                            f"Reply with the query only.\n{hint}Question: {state['question']}").content.strip()
    print(f"  [rewrite]   new query: '{query}'")
    return {"query": query, "codes": codes}


def not_found(state):
    print(f"  [not_found] no chunk scored {docs.THRESHOLD} or more after {state['searches']} searches")
    return {"answer": "This is not in the CityCare documents. Please call the CityCare helpline."}


# --------------------------------------------
# STEP 3: generate, then check that every claim is in the sources
# --------------------------------------------
class Claim(BaseModel):
    text: str = Field(description="The sentence or phrase from the ANSWER")
    kind: Literal["new fact", "says the sources do not cover something"] = Field(
        description="'new fact': a fact, number, rule or advice the SOURCES do not contain. "
                    "'says the sources do not cover something': the answer admits a gap, which is allowed")


class Grounding(BaseModel):
    claims: list[Claim] = Field(description="Every part of the ANSWER that is not stated in the SOURCES; empty if none")


def sources_of(state):
    """The chunks the answer may use: the code look-ups (if any) and the chunks that passed the grade."""
    chunks = list(state["codes"])
    for chunk in state["kept"]:
        if chunk not in chunks:
            chunks.append(chunk)
    return chunks


def generate(state):
    extra = ""
    if state["unsupported"]:
        extra = "Do NOT include these claims, they are not in the sources: " + "; ".join(state["unsupported"])
    elif state["style"] == "friendly":                         # STEP 5 shows what a 'friendlier' prompt does
        extra = "Be warm and add helpful general tips for the patient."
    text = docs.answer(state["question"], sources_of(state), extra)
    print(f"  [generate]  {'rewritten answer' if state['unsupported'] else 'answer'} written")
    return {"answer": text}


def check(state):
    sources = ""
    for chunk in sources_of(state):
        sources += f"[{docs.cite(chunk)}]\n{chunk.page_content}\n\n"            # labelled the way the answer cites them
    result = docs.llm.with_structured_output(Grounding).invoke(
        "Check the ANSWER against the SOURCES. A claim is supported if the sources state it, or if it only applies "
        "a stated rule to the patient's own case. Citations in square brackets, rewording, and saying that "
        "something is not stated are fine. List only NEW facts, numbers or advice that the sources do not contain.\n\n"
        f"SOURCES:\n{sources}ANSWER:\n{state['answer']}")
    unsupported = []
    for claim in result.claims:
        if claim.kind == "new fact":                    # admitting a gap is allowed: only new facts count (decided in code)
            unsupported.append(claim.text)
    print(f"  [check]     unsupported claims: {unsupported or 'none'}")
    return {"unsupported": unsupported, "fixes": state["fixes"] + (1 if unsupported else 0)}


# --------------------------------------------
# STEP 4: The routing rules - all in code
# --------------------------------------------
def after_decide(state):
    return "retrieve" if state["query"] else "chat"


def after_grade(state):
    if state["kept"]:
        return "generate"
    if state["searches"] < MAX_SEARCHES:
        return "rewrite"
    return "not_found"


def after_check(state):
    if state["unsupported"] and state["fixes"] <= 1:          # rewrite the answer once, then stop
        return "generate"
    return END


builder = StateGraph(State)
for name, node in [("decide", decide), ("chat", chat), ("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                   ("not_found", not_found), ("generate", generate), ("check", check)]:
    builder.add_node(name, node)
builder.add_edge(START, "decide")
builder.add_conditional_edges("decide", after_decide, ["retrieve", "chat"])
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "not_found"])
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", "check")
builder.add_conditional_edges("check", after_check, ["generate", END])
builder.add_edge("chat", END)
builder.add_edge("not_found", END)
graph = builder.compile()

# --------------------------------------------
# STEP 5: Five questions, five different paths through the same graph
# --------------------------------------------
QUESTIONS = [
    ("Hello! What can you help me with?", "plain"),                          # no search at all
    ("How long must I wait before my knee replacement is covered?", "plain"),  # found on the first search
    ("Is M17.11 covered by my plan?", "plain"),                              # found only on the retry (keyword search)
    ("How much is parking at CityCare?", "plain"),                           # not in the documents: says so
    ("What should I bring on admission day?", "friendly"),                   # a 'friendlier' prompt adds tips: the check removes them
]
def self_correcting_rag(question, style="plain"):
    result = graph.invoke({"question": question, "query": "", "searches": 0, "found": [], "kept": [], "answer": "",
                           "unsupported": [], "fixes": 0, "style": style, "codes": []})
    return result["answer"]


for question, style in QUESTIONS:
    print(f"\n=== {question}" + ("   (prompt: 'be warm, add general tips')" if style == "friendly" else "") + " ===")
    print(f"  ANSWER: {self_correcting_rag(question, style)}")

# --------------------------------------------
# STEP 6: Vanilla RAG vs self-correcting RAG (the same comparison code in every lab: m4_shared_rag.compare)
#   A code the first search misses, and a question the documents cannot answer.
# --------------------------------------------
docs.compare("Is M17.11 covered by my plan?", "self-correcting RAG", self_correcting_rag)
docs.compare("How much is parking at CityCare?", "self-correcting RAG", self_correcting_rag)
