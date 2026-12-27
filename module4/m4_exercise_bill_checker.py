"""
Phase 4A Module 4 Exercise - the bill line checker (agentic RAG, one line at a time)

Use case: Priya's final hospital bill has six lines. For each line she wants to know: will the policy pay it?
Bill words are not policy words ("Attendant meals" vs "attendant food", "Robotic assistance" vs EXCL-17), and
one line is not in the policy at all. The checker answers each line from the policy, with the rule it used:

  for each bill line:
     hybrid search: exact words of the line (keyword) + the line rewritten in policy words (Lab 3 rewriting)
     search the policy, re-rank, keep scores >= 7      (Lab 2: re-rank + relevance check)
     nothing kept?  -> "NOT IN THE POLICY: ask the insurer"   (decided in code, no guess)
     else           -> PAID or NOT PAID, with the section or EXCL code   (structured output)
  then add up what the insurer pays (80% of the PAID lines) and what Priya pays

Your tasks - search this file for TODO (the solution is with the trainer):
  TODO 1  rewrite_line: turn a bill line into a short search query in the policy's words
  TODO 2  the relevance check: score the chunks with docs.score_chunks, keep with docs.keep_relevant;
          if none is kept, return the "not in the policy" result without calling the model again
  TODO 3  the LineDecision fields: status (PAID / NOT PAID), rule (section or EXCL code), reason

Assumption: Priya's 24-month waiting period for joint replacement is complete.
Run (from this folder):
  python m4_exercise_bill_checker.py
"""
import os
from typing import Literal
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
import m4_shared_rag as docs                                   # the shared Module 4 helpers

CHUNKS = docs.load_chunks(docs.POLICY)                         # the policy only: the bill is an insurance question
store = docs.build_index(CHUNKS)
COPAY = 0.20
BILL = [("Surgeon and anaesthetist fees", 110000),
        ("Knee implant (cobalt-chrome)", 60000),
        ("Robotic assistance charge", 45000),
        ("Attendant meals, 5 days", 3200),
        ("Multivitamin tonic to take home", 900),
        ("Ambulance from home to hospital", 2500)]


# --------------------------------------------
# STEP 1: rewrite a bill line in the policy's words
# --------------------------------------------
def rewrite_line(line):
    """Policies group expenses by KIND (fees, implants, non-medical items, vitamins...), so the query names the kind."""
    # TODO 1: ask docs.llm for ONE short search query (at most 6 words) in the words an insurance policy uses.
    #         Tell it to name the KIND of expense (surgeon fees, implants, non-medical items, vitamins and tonics...).
    #         Return the reply text, stripped.
    raise NotImplementedError("TODO 1: rewrite_line")


# --------------------------------------------
# STEP 2: the structured decision for one line
# --------------------------------------------
class LineDecision(BaseModel):
    # TODO 3: three fields, each with a Field(description=...) the model will follow:
    #   status: Literal["PAID", "NOT PAID"]
    #   rule:   str - only the EXCL code or the section title, no page numbers
    #   reason: str - one short sentence following the policy
    pass


COMMON = ["charge", "charges", "hospital", "home", "from", "days"]


def word_search(line):
    """Keyword search: chunks that contain a word of the bill line exactly (5+ letters, not a common word).
    A chunk that lists many exclusions has a blurred vector, but its words are still there: 'attendant' finds EXCL-08."""
    hits = []
    for word in line.lower().replace(",", " ").replace("(", " ").replace(")", " ").split():
        if len(word) >= 5 and word not in COMMON:
            for chunk in CHUNKS:
                if word in chunk.page_content.lower() and chunk not in hits:
                    hits.append(chunk)
    return hits


def check_line(line):
    query = rewrite_line(line)
    found = word_search(line)                                # hybrid: exact words of the bill line ...
    for chunk in store.similarity_search(query, k=5):        # ... plus meaning, with the policy's words
        if chunk not in found:
            found.append(chunk)
    for chunk in found:
        chunk.metadata.pop("score", None)
    # TODO 2: re-rank with docs.score_chunks(f"Does the policy pay for: {line}?", found), then keep the good ones
    #         with docs.keep_relevant(...). Store the result in kept (the next lines handle an empty list).
    raise NotImplementedError("TODO 2: the relevance check")
    if not kept:
        return {"status": "NOT IN THE POLICY", "rule": "-", "reason": "No policy text scored 7 or more: ask the insurer.",
                "query": query}
    sources = ""
    for chunk in kept:
        sources += f"[{docs.cite(chunk)}]\n{chunk.page_content}\n\n"
    decision = docs.llm.with_structured_output(LineDecision).invoke(
        f"Using ONLY these policy sources, does the policy pay this hospital bill line?\n\n{sources}Bill line: {line}")
    return {"status": decision.status, "rule": decision.rule, "reason": decision.reason, "query": query}


# --------------------------------------------
# STEP 3: Check every line, then add up who pays what
# --------------------------------------------
insurer = 0
priya = 0
print(f"{'Bill line':<34}{'Rs.':>9}  {'Decision':<18} Rule")
for line, amount in BILL:
    result = check_line(line)
    print(f"{line:<34}{amount:>9,}  {result['status']:<18} {result['rule']}")
    print(f"{'':45}query: '{result['query']}'")
    print(f"{'':45}{result['reason']}")
    if result["status"] == "PAID":
        insurer += amount * (1 - COPAY)
        priya += amount * COPAY
    else:
        priya += amount                               # not paid, or not known yet: Priya pays until the insurer says otherwise
print(f"\nInsurer pays Rs. {insurer:,.0f}; Priya pays Rs. {priya:,.0f} (20% co-pay on paid lines + every other line)")

# --------------------------------------------
# STEP 4: The same question through vanilla RAG and through this checker (m4_shared_rag.compare)
# --------------------------------------------
def checker_answer(question):
    result = check_line(question)
    return f"{result['status']} ({result['rule']}): {result['reason']}"


docs.compare("Robotic assistance charge", "bill checker", checker_answer)
