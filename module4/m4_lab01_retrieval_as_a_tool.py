"""
Phase 4A Module 4, Lab 1 - Retrieval as a tool: the core idea of agentic RAG

  Phase 2 RAG:   OUR code searches once, with the user's exact words, in one index, then the model answers.
  Agentic RAG:   the search is a TOOL. The agent decides which document to search, with what words,
                 how many times - or not at all.

Three tools, one per document; the docstring tells the agent what each document holds.
Every search the agent makes is printed with its query and what came back.

Run:
  python m4_lab01_retrieval_as_a_tool.py
"""
from langchain.agents import create_agent
from langchain_core.tools import tool
import m4_shared_rag as docs

STORES = {}
for name in [docs.POLICY, docs.GUIDE, docs.MEDICINES]:
    STORES[name] = docs.build_index(docs.load_chunks(name))


def search(name, query):
    found = STORES[name].similarity_search(query, k=3)
    places = []
    text = ""
    for doc in found:
        places.append(docs.cite(doc))
        text += f"[{docs.cite(doc)}]\n{doc.page_content}\n\n"
    print(f"    [search {name.replace('.pdf', '')}] '{query}' -> {places}")
    return text


# --------------------------------------------
# STEP 1: One search tool per document
# --------------------------------------------
@tool
def search_policy(query: str) -> str:
    """Search Priya's insurance policy wording: what is covered, waiting periods, room rent, co-payment,
    exclusions (EXCL codes), cashless claims."""
    return search(docs.POLICY, query)


@tool
def search_guide(query: str) -> str:
    """Search the hospital's knee replacement patient guide: before surgery, what to bring, the hospital stay
    and room tariffs, recovery, exercises, warning signs."""
    return search(docs.GUIDE, query)


@tool
def search_medicines(query: str) -> str:
    """Search the pharmacy's medicines guide: going-home medicines, antibiotics and allergies,
    clot-prevention injections, diabetes medicines around surgery."""
    return search(docs.MEDICINES, query)


agent = create_agent(docs.llm, tools=[search_policy, search_guide, search_medicines], system_prompt=(
    "You answer questions from CityCare patients using ONLY the search tools; cite sources in square brackets "
    "as given. Search only the documents the question needs; search again with other words if the first search "
    "does not answer it. Answer greetings without "
    "searching. Answer in at most 4 short sentences."))

# --------------------------------------------
# STEP 2: The agent decides: one document, or no search at all
# --------------------------------------------
def agentic_rag(question):
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


for question in ["Can I take enoxaparin with aspirin?", "Hello! What can you help me with?"]:
    print(f"\nQ: {question}")
    print(f"  ANSWER: {agentic_rag(question)}")

# --------------------------------------------
# STEP 3: Vanilla RAG vs agentic RAG (the same comparison code in every lab: m4_shared_rag.compare)
#   A two-document question: vanilla takes the top 3 chunks of one search; the agent searches each document.
#   A greeting: vanilla searches and answers from chunks anyway; the agent does not search at all.
# --------------------------------------------
docs.compare("Is my knee replacement covered by my Silver plan, and what should I bring on admission day?",
             "agentic RAG", agentic_rag)
docs.compare("Hello! What can you help me with?", "agentic RAG", agentic_rag)
