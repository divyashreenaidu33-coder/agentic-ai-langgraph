"""
Phase 4A Module 4, Lab 3 - Better questions: rewrite the query before searching

Patients do not write like the documents. Three rewrites, each fixing a different miss:

  1. Follow-up rewrite  "When can I start it again?" - "it" means nothing to a search.
                        Rewrite with the chat history into a standalone question.
  2. HyDE               "Should I skip my sugar tablet on the day of the operation?" - no document word in it.
                        (Hypothetical Document Embeddings) the model writes a GUESSED passage, as the
                        document would say it; we search with the guess. The answer still comes from the document.
  3. Multi-query        "Compare the co-pay, the room-rent limit and the waiting period for my surgery."
                        One search cannot bring back three sections: one query per part.

Each part prints what the plain search found and what the rewritten search found,
then compares vanilla RAG with the rewrite (time, model calls, tokens, answer).

Run:
  python m4_lab03_query_rewriting.py
"""
from pydantic import BaseModel, Field
import m4_shared_rag as docs

store = docs.build_index(docs.load_chunks(*docs.ALL_FILES))


def sections(found):
    names = []
    for doc in found:
        place = f"{docs.cite(doc).split(' ')[0]}: {doc.metadata['section']}"
        if place not in names:
            names.append(place)
    return names


# --------------------------------------------
# STEP 1: Follow-up rewrite - make the question standalone with the chat history
# --------------------------------------------
HISTORY = ("Patient: Which of my tablets do I stop before the knee surgery?\n"
           "Desk: Metformin, your sugar tablet: do not take it on the morning of surgery.")


def follow_up_rag(question):
    standalone = docs.llm.invoke("Rewrite the new question so it can be understood without the chat history. "
                                 f"Reply with the question only.\n\n{HISTORY}\nNew question: {question}").content.strip()
    found = store.similarity_search(standalone, k=3)
    print(f"  rewritten:               {standalone}")
    print(f"  plain search, top 1:     {sections(store.similarity_search(question, k=1))}")
    print(f"  rewritten search, top 1: {sections(found[:1])}")
    return docs.answer(standalone, found)


# --------------------------------------------
# STEP 2: HyDE - search with a guessed passage written like the documents
# --------------------------------------------
def hyde_rag(question):
    guess = docs.llm.invoke("Write 2 sentences as a hospital medicines guide would say it: what happens to this "
                            "medicine around surgery. Name the medicine. Question: " + question).content
    found = store.similarity_search(guess, k=3)
    print(f"  guess (only for searching): {guess[:120]}...")
    print(f"  plain search, top 1: {sections(store.similarity_search(question, k=1))}")
    print(f"  HyDE search, top 1:  {sections(found[:1])}")
    return docs.answer(question, found)                    # the answer comes from the document, not the guess


# --------------------------------------------
# STEP 3: Multi-query - one search per part of the question
# --------------------------------------------
class Queries(BaseModel):
    queries: list[str] = Field(description="One short search query per part of the question")


def multi_query_rag(question):
    queries = docs.llm.with_structured_output(Queries).invoke(
        "Split this question into one search query per part. Each query is 2 to 4 words: the patient's own term "
        "for that part and nothing else (no 'compare', no 'health insurance', no 'knee surgery'):\n" + question).queries
    found = []
    for query in queries:
        for doc in store.similarity_search(query, k=2):     # the best 2 chunks for each part
            if doc not in found:
                found.append(doc)
    print(f"  queries: {queries}")
    print(f"  plain search (top 3): {sections(store.similarity_search(question, k=3))}")
    print(f"  multi-query (2 each): {sections(found)}")
    return docs.answer(question, found)


# --------------------------------------------
# STEP 4: Each rewrite vs vanilla RAG (the same comparison code in every lab: m4_shared_rag.compare)
#   Vanilla RAG has no history, so for the follow-up it searches the bare words "When can I start it again?"
#   HyDE: vanilla may still find the diabetes chunk at 2nd or 3rd place; HyDE brings it to the top.
# --------------------------------------------
print(f"=== 1. Follow-up rewrite ===\n{HISTORY}")
docs.compare("When can I start it again?", "follow-up rewrite", follow_up_rag)

print("\n=== 2. HyDE ===")
docs.compare("Should I skip my sugar tablet on the day of the operation?", "HyDE", hyde_rag)

print("\n=== 3. Multi-query ===")
docs.compare("Compare the co-pay, the room-rent limit and the waiting period for my knee surgery.",
             "multi-query", multi_query_rag)
