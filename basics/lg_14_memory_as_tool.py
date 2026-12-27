"""
LangGraph Basics 14 - Memory as a tool: the MODEL decides when to save and when to look up

In Basics 12 our CODE decided: a remember node ran on every message, and every answer searched memory first.
Here the model gets two tools and decides for itself, like any other tool call (Basics 7 and 8):

  save_memory(memory)    - the model calls it when it hears something worth keeping
  search_memory(query)   - the model calls it when it thinks an old fact could help

Inside a tool, runtime (ToolRuntime) gives the store and the context (which patient is talking).
create_agent(..., store=..., checkpointer=..., context_schema=...) wires it all up.

                     Our code decides (Basics 12)          The model decides (this file)
  When it runs       every message, always                 only when the model thinks it helps
  Cost               one extra call per message            no extra call when nothing is worth saving
  Risk               saves noise; never forgets to save    may forget to save, or save the wrong thing

Libraries such as LangMem offer ready-made memory tools that work the same way.

Run:
  python basics/lg_14_memory_as_tool.py
"""
import os
import uuid
from datetime import datetime
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------
# STEP 1: Load .env; chat model, embeddings and the store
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
store = InMemoryStore(index={"embed": embeddings, "dims": len(embeddings.embed_query("size")), "fields": ["text"]})


@dataclass
class Context:
    patient_id: str


def now():
    return datetime.now().strftime("%H:%M:%S")


# --------------------------------------------
# STEP 2: The two memory tools - the model decides when to call them
# --------------------------------------------
@tool
def save_memory(memory: str, runtime: ToolRuntime[Context]) -> str:
    """Save a lasting fact about the patient for future conversations: an allergy, a condition,
    a preference or an emergency contact. Do not save one-off questions."""
    runtime.store.put((runtime.context.patient_id, "memories"), str(uuid.uuid4()), {"text": memory})
    print(f"    [{now()}] MODEL SAVED: {memory}")
    return "Saved."


@tool
def search_memory(query: str, runtime: ToolRuntime[Context]) -> str:
    """Search what you remember about this patient from earlier conversations."""
    found = runtime.store.search((runtime.context.patient_id, "memories"), query=query, limit=3)
    print(f"    [{now()}] MODEL SEARCHED: '{query}' -> {len(found)} found")
    lines = []
    for item in found:
        saved = item.created_at.astimezone().strftime("%H:%M:%S")
        print(f"        RETRIEVED (score {item.score:.2f}, saved at {saved}): {item.value['text']}")
        lines.append(item.value["text"])
    return "\n".join(lines) or "Nothing remembered yet."


agent = create_agent(llm, tools=[save_memory, search_memory], store=store, checkpointer=InMemorySaver(),
                     context_schema=Context, system_prompt=(
                         "You are the CityCare helpdesk. Answer in at most two sentences. "
                         "Use save_memory for lasting facts about the patient; use search_memory when old facts could matter. "
                         "Medical information is for information only."))


def say(text, thread, patient):
    print(f"\n  [{now()}] [{patient}, thread '{thread}'] {text}")
    used = []
    for step in agent.stream({"messages": [{"role": "user", "content": text}]},
                             {"configurable": {"thread_id": thread}}, context=Context(patient_id=patient),
                             stream_mode="updates"):
        for update in step.values():
            for message in update["messages"]:
                if message.type == "ai" and message.tool_calls:
                    for call in message.tool_calls:
                        used.append(call["name"])
                elif message.type == "ai":
                    print(f"    reply: {message.content}")
    if not used:
        print("    (the model used no memory tool for this message)")


# --------------------------------------------
# STEP 3: Monday - one message with nothing to keep, one with facts worth keeping
# --------------------------------------------
print("Monday:")
say("Where is the cafeteria?", "monday", "P1023")
say("By the way, I am allergic to penicillin, and my daughter Meena is my emergency contact.", "monday", "P1023")

# --------------------------------------------
# STEP 4: Friday - a NEW thread; will the model think of looking in its memory?
# --------------------------------------------
print("\nFriday (a new thread):")
say("My doctor prescribed amoxicillin for a throat infection. Is there anything I should check first?", "friday", "P1023")

# --------------------------------------------
# STEP 5: What the model chose to keep
# --------------------------------------------
print("\nEverything the model saved for P1023:")
for item in store.search(("P1023", "memories")):
    print(f"  saved at {item.created_at.astimezone().strftime('%H:%M:%S')}: {item.value['text']}")
