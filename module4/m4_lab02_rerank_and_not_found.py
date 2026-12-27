"""
Phase 4A Module 4, Lab 2 - Is the result good enough? Re-ranking and a relevance check

Vector search compares two vectors made SEPARATELY (question, chunk): fast, but rough - similar words win.
A re-ranker reads the question and each chunk TOGETHER and gives a score from 0 to 10 (docs.score_chunks).
The same score does two jobs:

  Part A  Re-rank          sort by the score                     fixes the ORDER
  Part B  Relevance check  keep only chunks scoring 7 or more;   if none is left: "not in the documents",
                           decided in code, every time           and the answer call is not even made

  vector search (top 8)  ->  score each chunk  ->  sort  ->  keep scores >= 7  ->  answer, or "not found"

Here the scorer is the chat model (8 calls per question, all at once). In production a cross-encoder re-ranker
does the same job in milliseconds; the threshold stays in your code.

Run:
  python m4_lab02_rerank_and_not_found.py
"""
import m4_shared_rag as docs

store = docs.build_index(docs.load_chunks(*docs.ALL_FILES))          # one index over all three documents


def vector_search(question):
    found = []
    for doc, score in store.similarity_search_with_score(question, k=8):
        doc.metadata["vector"] = round(float(score), 3)
        doc.metadata.pop("score", None)                  # forget a re-rank score from an earlier question
        found.append(doc)
    return found


def show(title, found):
    print(f"  {title}")
    for doc in found[:3]:
        rerank = f"  re-rank {doc.metadata['score']:>2}/10" if "score" in doc.metadata else ""
        print(f"    vector {doc.metadata['vector']}{rerank}  {docs.cite(doc):<26} {doc.metadata['section']}")


def rag_with_check(question):
    found = vector_search(question)
    show("Vector search, top 3:", found)
    ranked = docs.score_chunks(question, found)
    show("After re-ranking, top 3:", ranked)
    kept = docs.keep_relevant(ranked)
    if not kept:
        print(f"  DECISION: no chunk scored {docs.THRESHOLD} or more (best {ranked[0].metadata['score']}/10)"
              " -> 'Not in the CityCare documents.' (no answer call)")
        return "Not in the CityCare documents."
    print(f"  DECISION: {len(kept)} chunk(s) pass the check -> answer from them only")
    reply = docs.answer(question, kept)
    print(f"  ANSWER: {reply}")
    return reply


# --------------------------------------------
# STEP 1: Part A - re-ranking fixes the order (the room TARIFFS look similar; the room-rent RULE answers it)
# --------------------------------------------
print("=== Part A: Who pays if I choose the private room? ===")
rag_with_check("Who pays if I choose the private room?")

# --------------------------------------------
# STEP 2: Part B - near topics and missing topics end in "not found", decided in code
# --------------------------------------------
for question in ["What is the waiting period for knee arthroscopy?",       # a NEAR topic: only replacement is covered
                 "How much is parking at CityCare?"]:                      # not in any document
    print(f"\n=== Part B: {question} ===")
    rag_with_check(question)

# --------------------------------------------
# STEP 3: Control - a question the documents DO answer still gets its answer
# --------------------------------------------
print("\n=== Control: What is the waiting period for knee replacement? ===")
rag_with_check("What is the waiting period for knee replacement?")

# --------------------------------------------
# STEP 4: Vanilla RAG vs re-rank + relevance check (the same comparison code in every lab: m4_shared_rag.compare)
# --------------------------------------------
docs.compare("Who pays if I choose the private room?", "re-rank + check", rag_with_check)
docs.compare("What is the waiting period for knee arthroscopy?", "re-rank + check", rag_with_check)
