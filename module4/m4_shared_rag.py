"""
CityCare documents - the shared models, the three documents and the search helpers for every Module 4 lab

  POLICY     data/silver_plan_policy.pdf         Priya's insurance policy wording   (8 sections)
  GUIDE      data/knee_replacement_guide.pdf     the knee replacement patient guide  (7 sections)
  MEDICINES  data/citycare_medicines_guide.pdf   the pharmacy's medicines guide      (5 sections)

What is here, in the order the labs use it:
  load_chunks, build_index, cite, answer   the Phase 2 RAG pipeline: PDF -> chunks -> FAISS -> answer with citations
  score_chunks, keep_relevant              Lab 2: a re-ranker score 0 to 10 per chunk, and the relevance check
  Hierarchy                                Lab 4: three levels (document, section, chunk), searched top-down
  keyword_search                           Lab 5: exact matches for codes such as EXCL-22
  vanilla_rag, measure, compare            every lab: Phase 2 RAG vs the lab's method (time, calls, tokens, answer)

Stable results: the chat model runs with temperature 0 and a fixed seed, and every decision that matters
(the score threshold, how many tries, which level is chosen) is made in code.
If the PDFs are missing, run: python data/make_documents.py
"""
import os
import re
import time
from contextvars import ContextVar
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.tracers.context import register_configure_hook
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
POLICY, GUIDE, MEDICINES = "silver_plan_policy.pdf", "knee_replacement_guide.pdf", "citycare_medicines_guide.pdf"
ALL_FILES = [POLICY, GUIDE, MEDICINES]
THRESHOLD = 7                                        # a chunk must score 7 or more out of 10 to be used
DOC_TITLES = {POLICY: "Silver plan health insurance policy: what the insurer pays for and what it excludes",
              GUIDE: "Knee replacement patient guide: the surgery, the hospital stay and recovery at home",
              MEDICINES: "Pharmacy medicines guide: going-home medicines, antibiotics, injections, diabetes"}

# --------------------------------------------
# STEP 1: Load .env, the chat model and the embedding model
# --------------------------------------------
load_dotenv(os.path.join(HERE, "..", ".env"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

if not all([endpoint, api_key, deployment, embedding_deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and both deployments.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key, temperature=0, seed=7)
embeddings = OpenAIEmbeddings(model=embedding_deployment, base_url=endpoint, api_key=api_key)


# --------------------------------------------
# STEP 2: The Phase 2 pipeline - load PDFs, chunk, index, cite, answer
# --------------------------------------------
def load_chunks(*files):
    """Pages -> chunks of about 400 characters; each chunk keeps its file, page and section heading.
    In these PDFs every section starts on a new page, so the first line of a page is its section heading."""
    pages = []
    for name in files:
        for page in PyPDFLoader(os.path.join(DATA, name)).load():
            heading = page.page_content.strip().split("\n")[0].strip()
            page.metadata["section"] = re.sub(r" \(part \d+\)$", "", heading)      # "Exclusions (part 2)" is still Exclusions
            page.metadata["file"] = name
            pages.append(page)
    return RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40).split_documents(pages)


def build_index(chunks):
    return FAISS.from_documents(chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


def cite(doc):
    return f"{doc.metadata['file'].replace('.pdf', '')} p.{doc.metadata['page'] + 1}"


def answer(question, docs, extra=""):
    """Answer from the given chunks only, citing each one."""
    context = ""
    for doc in docs:
        context += f"[{cite(doc)}]\n{doc.page_content}\n\n"
    return llm.invoke("Answer using only the sources below; cite them in square brackets as given. "
                      "Answer only what was asked; if the sources do not answer it, say so. Answer in at most 3 sentences. "
                      f"{extra}\n\n{context}Question: {question}").content


# --------------------------------------------
# STEP 3: The re-ranker (Lab 2) - question and chunk read TOGETHER, a score from 0 to 10
# --------------------------------------------
class Relevance(BaseModel):
    score: int = Field(description="0 to 10: how directly the text answers the question. 10 = answers it. "
                                   "A different topic that only sounds similar is at most 3.")


scorer = llm.with_structured_output(Relevance)


def score_chunks(question, docs):
    """Score every chunk (all calls at the same time) and sort, best first."""
    prompts = []
    for doc in docs:
        prompts.append(f"Question: {question}\n\nText:\n{doc.page_content}")
    for doc, result in zip(docs, scorer.batch(prompts)):
        doc.metadata["score"] = result.score
    return sorted(docs, key=rerank_score, reverse=True)


def rerank_score(doc):
    return doc.metadata["score"]


def keep_relevant(docs, keep=3):
    """The relevance check: the top chunks that score THRESHOLD or more."""
    kept = []
    for doc in docs[:keep]:
        if doc.metadata["score"] >= THRESHOLD:
            kept.append(doc)
    return kept


# --------------------------------------------
# STEP 4: The hierarchy (Lab 4) - document, section, chunk; searched from the top down
# --------------------------------------------
def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class DocumentChoice(BaseModel):
    files: list[str] = Field(description="The file names, exactly as listed, of the documents that can answer the question")


class Hierarchy:
    """Level 1: one entry per DOCUMENT  (its title + all its section headings)
       Level 2: one entry per SECTION   (heading + the whole section text)
       Level 3: the CHUNKS of each section (what is finally sent to the model)
    Levels 2 and 3 are embedded once. A search lets the model pick the document(s) from Level 1, then takes the
    best sections inside them by similarity, then the best chunks inside those sections only."""

    def __init__(self, files=ALL_FILES):
        self.chunks = load_chunks(*files)
        self.documents = {}                                  # level 1: file -> its section headings
        self.sections = {}                                   # level 2: (file, heading) -> its chunks
        for chunk in self.chunks:
            key = (chunk.metadata["file"], chunk.metadata["section"])
            if key not in self.sections:
                self.sections[key] = []
                self.documents.setdefault(key[0], []).append(key[1])
            self.sections[key].append(chunk)

        keys, texts = [], []                                 # embed each section: heading + its whole text
        for key, chunks in self.sections.items():
            text = key[1]
            for chunk in chunks:
                text += "\n" + chunk.page_content
            keys.append(key)
            texts.append(text)
        self.sec_vectors = dict(zip(keys, embeddings.embed_documents(texts)))

        texts = []                                           # embed each chunk (level 3)
        for chunk in self.chunks:
            texts.append(chunk.page_content)
        self.chunk_vectors = {}
        for chunk, vector in zip(self.chunks, embeddings.embed_documents(texts)):
            self.chunk_vectors[id(chunk)] = vector

    def pick_documents(self, query):
        """Level 1 is chosen by the MODEL from the one-line descriptions: it understands 'does my POLICY pay'
        better than word similarity, which is pulled towards any document that says 'knee replacement'."""
        menu = ""
        for file in self.documents:
            menu += f"{file}: {DOC_TITLES.get(file, file)}\n"
        picked = llm.with_structured_output(DocumentChoice).invoke(
            f"Which documents can answer this question? Pick one, or two only if it needs both.\n{menu}\nQuestion: {query}")
        files = []
        for file in picked.files:
            if file in self.documents:
                files.append(file)
        return files or list(self.documents)

    def search(self, query, top_sections=2, top_chunks=4, show=True):
        q = embeddings.embed_query(query)
        files = self.pick_documents(query)                           # level 1: the model picks the document(s)

        scored = []                                                  # level 2: the best sections inside them
        for key in self.sections:
            if key[0] in files:
                scored.append((cosine(q, self.sec_vectors[key]), key))
        scored.sort(reverse=True)
        best_sections = scored[:top_sections]

        scored = []                                                  # level 3: the best chunks inside those sections
        for _, key in best_sections:
            for chunk in self.sections[key]:
                scored.append((cosine(q, self.chunk_vectors[id(chunk)]), len(scored), chunk))
        scored.sort(reverse=True)
        chunks = []
        for item in scored[:top_chunks]:
            chunks.append(item[2])

        if show:
            names, parts = [], []
            for file in files:
                names.append(file.replace(".pdf", ""))
            for score, key in best_sections:
                parts.append(f"{key[1]} ({score:.3f})")
            print(f"      level 1 document : {', '.join(names)}   (chosen by the model)")
            print(f"      level 2 sections : {'; '.join(parts)}")
            print(f"      level 3 chunks   : {len(chunks)} chunks from those sections only")
        return chunks


# --------------------------------------------
# STEP 5: Keyword search (Lab 5) - exact matches for words that contain a digit (codes like EXCL-22, M17.11)
# --------------------------------------------
def keyword_search(chunks, text, limit=2):
    hits = []
    for word in text.replace("?", " ").replace(",", " ").split():
        if re.search(r"\d", word):                      # a word with a digit in it is a code
            for chunk in chunks:
                if word.upper() in chunk.page_content.upper() and chunk not in hits:
                    hits.append(chunk)
    return hits[:limit]


# --------------------------------------------
# STEP 6: Vanilla RAG, and the comparison every lab ends with (the same code in every lab)
# --------------------------------------------
class Meter(UsageMetadataCallbackHandler):
    """Counts every chat-model call made inside measure(), and adds up its tokens."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        super().on_llm_end(response, **kwargs)


_meter = ContextVar("citycare_meter", default=None)
register_configure_hook(_meter, inheritable=True)            # every model call inside measure() reports to the meter


def measure(fn, *args):
    """Run fn(*args); return its result and the cost: seconds, model calls, input and output tokens."""
    meter = Meter()
    token = _meter.set(meter)
    start = time.perf_counter()
    try:
        result = fn(*args)
    finally:
        _meter.reset(token)
    tokens_in = tokens_out = 0
    for usage in meter.usage_metadata.values():
        tokens_in += usage.get("input_tokens", 0)
        tokens_out += usage.get("output_tokens", 0)
    return result, {"seconds": time.perf_counter() - start, "calls": meter.calls, "in": tokens_in, "out": tokens_out}


_vanilla = {}


def vanilla_rag(question):
    """Phase 2 RAG: one index over all documents, the top 3 chunks for the user's exact words, then the answer.
    It uses the SAME answer() as every lab, so a comparison shows only what the retrieval adds."""
    if "store" not in _vanilla:
        _vanilla["store"] = build_index(load_chunks(*ALL_FILES))
    return answer(question, _vanilla["store"].similarity_search(question, k=3))


def compare(question, label, method):
    """Vanilla RAG vs this lab's method, on the same question: time, model calls, tokens and the answers."""
    print(f"\n--- COMPARE: '{question}' ---")
    if "store" not in _vanilla:                                # build the index before the clock starts
        _vanilla["store"] = build_index(load_chunks(*ALL_FILES))
    plain, plain_cost = measure(vanilla_rag, question)
    print(f"  ({label} trace)")
    better, better_cost = measure(method, question)
    print(f"  {'':24}{'seconds':>8}{'calls':>7}{'tokens in':>11}{'tokens out':>12}")
    for name, cost in [("vanilla RAG", plain_cost), (label, better_cost)]:
        print(f"  {name:<24}{cost['seconds']:>8.1f}{cost['calls']:>7}{cost['in']:>11}{cost['out']:>12}")
    print(f"  vanilla RAG answer : {' '.join(plain.split())}")
    print(f"  {label} answer : {' '.join(better.split())}")
    print("  (tokens are chat-model tokens; embedding calls are not counted)")
