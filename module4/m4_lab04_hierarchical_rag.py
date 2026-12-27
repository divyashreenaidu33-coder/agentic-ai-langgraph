"""
Phase 4A Module 4, Lab 4 - Hierarchical RAG: search from the top down (document, then section, then chunk)

Flat search puts every chunk of every document in one pile and takes the closest few. Two problems:
  - a chunk from the WRONG document can win on similar words (room TARIFFS in the patient guide vs the
    room-rent RULE in the policy)
  - a question about a whole document ("what does my policy cover?") has no single chunk that answers it

Hierarchical RAG keeps the structure of the documents, as three levels (docs.Hierarchy):
  Level 1  DOCUMENTS  one entry each: a one-line description and all its section headings
  Level 2  SECTIONS   one entry each: the heading and the whole section text
  Level 3  CHUNKS     the usual 400-character pieces, each remembering its section
A search walks DOWN: best document(s) -> best sections inside them -> best chunks inside those sections only.
Level 1 is chosen by the model from one-line descriptions (temperature 0); levels 2 and 3 by similarity in code.

Run:
  python m4_lab04_hierarchical_rag.py
"""
import m4_shared_rag as docs

tree = docs.Hierarchy()

# --------------------------------------------
# STEP 1: Show how the levels are formed
# --------------------------------------------
print("=== How the three levels are formed ===")
print(f"Level 1: {len(tree.documents)} documents   Level 2: {len(tree.sections)} sections   Level 3: {len(tree.chunks)} chunks\n")
for file, headings in tree.documents.items():
    print(f"[L1] {file.replace('.pdf', '')}")
    for heading in headings:
        pieces = len(tree.sections[(file, heading)])
        print(f"     [L2] {heading:<45} [L3] {pieces} chunk{'s' if pieces > 1 else ''}")
print()


def flat_top(query, k=3):
    """Flat search: the closest chunks from ALL documents, the Phase 2 way."""
    q = docs.embeddings.embed_query(query)
    scored = []
    for chunk in tree.chunks:
        scored.append((docs.cosine(q, tree.chunk_vectors[id(chunk)]), len(scored), chunk))
    scored.sort(reverse=True)
    best = []
    for item in scored[:k]:
        best.append(item[2])
    return best


def hierarchical_rag(question):
    """Hierarchical search (document -> sections -> chunks), then the same answer() as vanilla RAG."""
    return docs.answer(question, tree.search(question))


# --------------------------------------------
# STEP 2: Same question, flat search vs hierarchical search
# --------------------------------------------
for question in ["Who pays if I choose the private room?",
                 "Which antibiotic do I get if I am allergic to penicillin?",
                 "Does my policy pay for a robotic knee replacement?"]:
    print(f"=== {question} ===")
    print("  FLAT search, top 3 chunks from all documents:")
    for chunk in flat_top(question):
        print(f"      {docs.cite(chunk):<26} {chunk.metadata['section']}")
    print("  HIERARCHICAL search, level by level:")
    tree.search(question)
    print()

# --------------------------------------------
# STEP 3: A whole-document question - answered from level 1 (the headings), not from a chunk
# --------------------------------------------
question = "What topics does my insurance policy cover?"
print(f"=== {question} ===")
headings = tree.documents[docs.POLICY]
print("  Level 1 answers it: the policy's section headings ->")
for heading in headings:
    print(f"      {heading}")
print("  (A flat search would return 3 chunks from 3 sections and miss the rest.)")

# --------------------------------------------
# STEP 4: Vanilla RAG vs hierarchical RAG (the same comparison code in every lab: m4_shared_rag.compare)
# --------------------------------------------
docs.compare("Who pays if I choose the private room?", "hierarchical RAG", hierarchical_rag)
docs.compare("Does my policy pay for a robotic knee replacement?", "hierarchical RAG", hierarchical_rag)
