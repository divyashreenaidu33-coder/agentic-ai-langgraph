"""
Phase 4A Module 2, Lab 4 - Reflection: draft, critique, improve

The agent writes, then a CRITIC checks the draft against rules, then the agent revises - at most 2 rounds.
(As a workflow pattern this is called evaluator-optimizer; Module 3 meets it again as a reviewer agent.)

  START -> write -> critique -> (passed, or 2 rounds done) -> END
                             -> (problems found)          -> write again, with the critique

The letter: Priya's booking confirmation. The rules:
  - states the day and time of the session          - states what she pays
  - says what to bring (ID, insurance card)         - plain words, no medical jargon
  - under 100 words  <- counted by CODE, not judged by the model (models count words badly)

Run:
  python m2_lab04_reflection.py
"""
from typing import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from m2_shared_desk import llm, book_slot, copay

FACTS = (f"Patient: Priya (M1002). Physiotherapy: {book_slot('M1002', 'Wed', '16:00')} (Wednesday this week, 4 PM). "
         f"Cost: {copay('Silver', 6)}. Sign as: CityCare Physiotherapy Desk.")
RULES = ("1. states the day and time of the session; 2. states what she pays; "
         "3. says to bring a photo ID and the insurance card; 4. plain words, no medical jargon ('physiotherapy' is fine)")
MAX_WORDS = 100


class Critique(BaseModel):
    passed: bool = Field(description="True only if every rule is met")
    problems: list[str] = Field(description="ONLY the rules that are broken, a few words each; empty if passed")


class LetterState(TypedDict):
    letter: str
    problems: list
    rounds: int


# --------------------------------------------
# STEP 1: The writer and the critic
# --------------------------------------------
def write(state):
    request = f"Write a short booking-confirmation letter to the patient. Use only these facts; no placeholders.\nFacts: {FACTS}"
    if state["problems"]:
        request += f"\nYour last draft:\n{state['letter']}\nFix these problems: {state['problems']}"
    letter = llm.invoke(request).content
    print(f"--- draft {state['rounds'] + 1} ({len(letter.split())} words) ---\n{letter}\n")
    return {"letter": letter, "rounds": state["rounds"] + 1}


def critique(state):
    review = llm.with_structured_output(Critique).invoke(f"Check this letter against the rules.\nRules: {RULES}\n"
                                                         f"Facts: {FACTS}\nLetter:\n{state['letter']}")
    problems = review.problems
    words = len(state["letter"].split())
    if words > MAX_WORDS:                                    # what code can check, code checks
        problems = problems + [f"{words} words: must be under {MAX_WORDS}"]
    print(f"[critic] {'PASSED' if not problems else 'problems: ' + '; '.join(problems)}\n")
    return {"problems": problems}


def next_step(state):
    if not state["problems"] or state["rounds"] >= 3:       # the first draft + at most 2 revisions
        return END
    return "write"


builder = StateGraph(LetterState)
builder.add_node("write", write)
builder.add_node("critique", critique)
builder.add_edge(START, "write")
builder.add_edge("write", "critique")
builder.add_conditional_edges("critique", next_step, ["write", END])
graph = builder.compile()

# --------------------------------------------
# STEP 2: Run it
# --------------------------------------------
print(f"FACTS: {FACTS}\nRULES: {RULES}; under {MAX_WORDS} words\n")
result = graph.invoke({"letter": "", "problems": [], "rounds": 0})
print(f"FINAL after {result['rounds']} draft(s): {'passed' if not result['problems'] else 'stopped at the round limit'}")
