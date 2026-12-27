"""
LangGraph Basics 12 - Long-term memory with a Store: remembered across conversations

Short-term memory (Basics 10) lives inside ONE thread. Start a new thread and it is empty.
Long-term memory (also called cross-thread memory) lives in a STORE, outside any thread:

  store.put(namespace, key, value)     - save a memory; namespace is a folder-like tuple, e.g. ("P1023", "facts")
  store.get(namespace, key)            - read one memory
  store.search(namespace, query=...)   - find memories by meaning (the store embeds them, like RAG)

  builder.compile(checkpointer=..., store=...)   - both kinds of memory in one graph
  context=Context(patient_id=...)                - who is talking; nodes read it as runtime.context

Writing memories "in the hot path": a node extracts lasting facts from each message and saves them.
(The other way is "in the background": a separate job reviews conversations later.)

Example: Monday, Priya mentions her allergy and language. Friday, in a NEW conversation, the helpdesk
still knows. A different patient sees none of Priya's memories (namespaces keep them apart).

Run:
  python basics/lg_12_long_term_memory.py
"""
import os
import uuid
from dataclasses import dataclass
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.runtime import Runtime

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------
# STEP 1: Load .env; a chat model and an embedding model (for searching memories)
# --------------------------------------------
load_dotenv(os.path.join(HERE, "..", ".env"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

if not all([endpoint, api_key, deployment, embedding_deployment]):
    raise ValueError("Missing values in .env - check endpoint, key, deployment and embedding deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key)
embeddings = OpenAIEmbeddings(model=embedding_deployment, base_url=endpoint, api_key=api_key)

# --------------------------------------------
# STEP 2: The store - InMemoryStore with a search index (production: PostgresStore)
# --------------------------------------------
dims = len(embeddings.embed_query("size check"))
store = InMemoryStore(index={"embed": embeddings, "dims": dims, "fields": ["text"]})


@dataclass
class Context:
    patient_id: str


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


class Facts(BaseModel):
    facts: list[str] = Field(description="Lasting facts about the patient (allergies, conditions, preferences). Empty if none.")


extractor = llm.with_structured_output(Facts)


def clock(item):
    """The time a memory was saved (the store keeps created_at in UTC; shown in local time)."""
    return item.created_at.astimezone().strftime("%H:%M:%S")


# --------------------------------------------
# STEP 3: Node 1 - remember: save lasting facts from the new message (hot path)
# --------------------------------------------
def remember(state, runtime: Runtime[Context]):
    message = state["messages"][-1].content
    found = extractor.invoke("Extract lasting facts about the patient from this message. "
                             "Ignore one-off questions.\n\nMessage: " + message)
    if not found.facts:
        print("    remember: nothing lasting in this message, nothing saved")
    for fact in found.facts:
        namespace, key = (runtime.context.patient_id, "facts"), str(uuid.uuid4())
        runtime.store.put(namespace, key, {"text": fact})
        print(f"    SAVED at {clock(runtime.store.get(namespace, key))}: {fact}")
    return {}


# --------------------------------------------
# STEP 4: Node 2 - chat: search this patient's memories by meaning, then answer
# --------------------------------------------
def chat(state, runtime: Runtime[Context]):
    question = state["messages"][-1].content
    memories = runtime.store.search((runtime.context.patient_id, "facts"), query=question, limit=3)
    known = ""
    for item in memories:
        known = known + "- " + item.value["text"] + "\n"
        print(f"    RETRIEVED (score {item.score:.2f}, saved at {clock(item)}): {item.value['text']}")
    system = ("You are the CityCare helpdesk. Answer in at most two sentences.\n"
              "What you remember about this patient from earlier conversations:\n" + (known or "- nothing yet\n"))
    reply = llm.invoke([{"role": "system", "content": system}] + state["messages"])
    return {"messages": [reply]}


builder = StateGraph(ChatState, context_schema=Context)
builder.add_node("remember", remember)
builder.add_node("chat", chat)
builder.add_edge(START, "remember")
builder.add_edge("remember", "chat")
builder.add_edge("chat", END)
graph = builder.compile(checkpointer=InMemorySaver(), store=store)


def say(text, thread, patient):
    print(f"\n  [{patient}, thread '{thread}'] {text}")
    result = graph.invoke({"messages": [{"role": "user", "content": text}]},
                          {"configurable": {"thread_id": thread}}, context=Context(patient_id=patient))
    print(f"    reply: {result['messages'][-1].content}")


# --------------------------------------------
# STEP 5: Monday's conversation, Friday's NEW conversation, and a different patient
# --------------------------------------------
print("Monday:")
say("Hi, I am Priya. I am allergic to penicillin and I prefer messages in Tamil.", "monday", "P1023")
print("\nFriday (a new thread: short-term memory is empty, long-term memory is not):")
say("I am collecting a prescription today. Anything I should tell the pharmacist?", "friday", "P1023")
print("\nAnother patient, new thread:")
say("Do I have any allergies on record?", "first-visit", "P1040")

# --------------------------------------------
# STEP 6: Look inside the store
# --------------------------------------------
print("\nEverything in the store:")
for patient in ["P1023", "P1040"]:
    items = store.search((patient, "facts"))
    print(f"  {patient}: {len(items)} memories")
    for item in items:
        print(f"    saved at {clock(item)}: {item.value['text']}")
