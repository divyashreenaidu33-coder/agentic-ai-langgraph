"""
Phase 4A Module 2, Lab 6 - Long-term memory: remembered across conversations, and the MODEL decides

Short-term memory (Lab 5) belongs to one thread. Start a new thread and it is empty.
Long-term memory belongs to a PERSON: it lives in a STORE, outside every thread.

  store.put(namespace, key, value)     save   - namespace is a folder per patient, e.g. ("M1002", "memories")
  store.search(namespace, query=...)   find   - by meaning (the store embeds every memory, like RAG)

Here the agent gets two more tools and decides itself when to use them:
  save_memory(memory)   when it hears something worth keeping (an allergy, a contact)
  search_memory(query)  when it thinks an old fact could matter
Inside a tool, runtime.store is the store and runtime.context.patient_id says who is talking.

Run:
  python m2_lab06_long_term_memory.py
"""
import os
import uuid
from datetime import datetime
from dataclasses import dataclass
from langchain_openai import OpenAIEmbeddings
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
import m2_shared_desk as desk

# --------------------------------------------
# STEP 1: The store, with an embedding model so it can search by meaning
# --------------------------------------------
embeddings = OpenAIEmbeddings(model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
                              base_url=desk.endpoint, api_key=desk.api_key)
store = InMemoryStore(index={"embed": embeddings, "dims": len(embeddings.embed_query("size")), "fields": ["text"]})


@dataclass
class Context:
    patient_id: str


def clock(when=None):
    return (when.astimezone() if when else datetime.now()).strftime("%H:%M:%S")


# --------------------------------------------
# STEP 2: The two memory tools
# --------------------------------------------
@tool
def save_memory(memory: str, runtime: ToolRuntime[Context]) -> str:
    """Save a lasting fact about the patient for future conversations: an allergy, a condition,
    a preference or an emergency contact. Do not save one-off questions."""
    runtime.store.put((runtime.context.patient_id, "memories"), str(uuid.uuid4()), {"text": memory})
    print(f"    [{clock()}] SAVED: {memory}")
    return "Saved."


@tool
def search_memory(query: str, runtime: ToolRuntime[Context]) -> str:
    """Search what you remember about this patient from earlier conversations (allergies, conditions, contacts).
    Always use it before advising on any medicine or treatment."""
    found = runtime.store.search((runtime.context.patient_id, "memories"), query=query, limit=3)
    if not found:
        print(f"    [{clock()}] SEARCHED '{query}': nothing remembered")
    lines = []
    for item in found:
        print(f"    [{clock()}] RETRIEVED (score {item.score:.2f}, saved at {clock(item.created_at)}): {item.value['text']}")
        lines.append(item.value["text"])
    return "\n".join(lines) or "Nothing remembered yet."


agent = create_agent(desk.llm, tools=desk.TOOLS + [save_memory, search_memory], store=store,
                     checkpointer=InMemorySaver(), context_schema=Context,
                     system_prompt=desk.SYSTEM + " Save lasting facts about the patient with save_memory; "
                                                 "use search_memory when an old fact could matter.")


def say(text, thread, patient):
    print(f"\n  [{clock()}] [{patient}, thread '{thread}'] {text}")
    result = agent.invoke({"messages": [{"role": "user", "content": text}]},
                          {"configurable": {"thread_id": thread}}, context=Context(patient_id=patient))
    used = []
    for message in result["messages"]:
        if message.type == "ai":
            for call in message.tool_calls:
                if call["name"] in ("save_memory", "search_memory"):
                    used.append(call["name"])
    if not used:
        print("    (no memory tool used)")
    print(f"    ANSWER: {result['messages'][-1].content}")


# --------------------------------------------
# STEP 3: Monday, then Friday in a NEW thread, then another patient
# --------------------------------------------
print("Monday:")
say("Where is the physiotherapy unit?", "monday", "M1002")
say("By the way, I am allergic to penicillin, and my daughter Meena is my emergency contact.", "monday", "M1002")
print("\nFriday (a new thread: the chat is empty, the store is not):")
say("My doctor prescribed amoxicillin for a throat infection. Is there anything I should check?", "friday", "M1002")
print("\nAnother patient:")
say("Do you have any allergy on record for me?", "first-visit", "M1001")
