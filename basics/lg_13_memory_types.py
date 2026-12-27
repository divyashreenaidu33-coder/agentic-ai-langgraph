"""
LangGraph Basics 13 - Three kinds of long-term memory: semantic, episodic, procedural

The LangGraph docs borrow these names from how people remember (the CoALA paper):

  semantic   - FACTS        "Priya is allergic to penicillin"
               two shapes: a PROFILE (one document, updated in place) or a COLLECTION (many small items, Basics 12)
  episodic   - EXPERIENCES  "Last time a patient was upset about a double charge, apologising first and giving
                             the refund date worked (rated 5/5)" - past episodes, used as examples
  procedural - HOW TO ACT   the agent's own instructions, kept in the store and rewritten from feedback

All three live in the same store, in different namespaces. One chat node reads all three before it answers.

Run:
  python basics/lg_13_memory_types.py
"""
import os
import json
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, START, END
from langgraph.store.memory import InMemoryStore
from langgraph.runtime import Runtime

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
store = InMemoryStore(index={"embed": embeddings, "dims": len(embeddings.embed_query("size")), "fields": ["situation"]})

PROFILE = ("P1023", "profile")          # semantic memory, one document per patient
EPISODES = ("helpdesk", "episodes")     # episodic memory, shared by the helpdesk
RULES = ("helpdesk", "instructions")    # procedural memory, the helpdesk's own instructions


def clock(item):
    """When a memory was last written (the store keeps updated_at in UTC; shown in local time)."""
    return item.updated_at.astimezone().strftime("%H:%M:%S")


# --------------------------------------------
# STEP 2: Semantic memory as a PROFILE - one document, merged with every new message
# --------------------------------------------
class Profile(BaseModel):
    name: str = ""
    allergies: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    language: str = ""


def update_profile(message):
    saved = store.get(PROFILE, "profile")
    current = saved.value if saved else {}
    updated = llm.with_structured_output(Profile).invoke(
        f"Current patient profile: {json.dumps(current)}\nNew message: {message}\n"
        "Return the updated profile. Keep old facts unless the message changes them.")
    store.put(PROFILE, "profile", updated.model_dump(), index=False)
    item = store.get(PROFILE, "profile")
    print(f"  SAVED at {clock(item)}: {item.value}")


print("1. Semantic memory (profile), updated from two messages:")
update_profile("Hi, I am Priya. I have type 2 diabetes and I am allergic to penicillin.")
update_profile("Please write to me in simple English. Also, I found out I am allergic to sulfa drugs too.")

# --------------------------------------------
# STEP 3: Episodic memory - past episodes and what worked, searched by situation
# --------------------------------------------
store.put(EPISODES, "e1", {"situation": "Patient angry about being charged twice for one MRI scan",
                           "what_worked": "Apologise first, confirm the duplicate, give the refund date (5 working days)",
                           "rating": 5})
store.put(EPISODES, "e2", {"situation": "Patient asking how to book a physiotherapy session",
                           "what_worked": "Give the three booking channels: portal, app, front desk",
                           "rating": 4})
print(f"\n2. Episodic memory: 2 past episodes SAVED at {clock(store.get(EPISODES, 'e2'))} (situation, what worked, rating)")

# --------------------------------------------
# STEP 4: Procedural memory - the helpdesk's instructions, stored like any other memory
# --------------------------------------------
store.put(RULES, "current", {"text": "You are the CityCare helpdesk. Be polite. Answer in at most 3 sentences."}, index=False)
print(f"3. Procedural memory: instructions v1 SAVED at {clock(store.get(RULES, 'current'))}")


# --------------------------------------------
# STEP 5: One chat node that reads all three kinds of memory
# --------------------------------------------
class ChatState(TypedDict):
    question: str
    answer: str


def chat(state, runtime: Runtime):
    rules_item = runtime.store.get(RULES, "current")
    profile_item = runtime.store.get(PROFILE, "profile")
    episode = runtime.store.search(EPISODES, query=state["question"], limit=1)[0]
    rules, profile = rules_item.value["text"], profile_item.value
    print(f"  RETRIEVED procedural (saved {clock(rules_item)}): '{rules}'")
    print(f"  RETRIEVED semantic   (saved {clock(profile_item)}): allergies {profile['allergies']}, language '{profile['language']}'")
    print(f"  RETRIEVED episodic   (saved {clock(episode)}, score {episode.score:.2f}): {episode.value['situation']}")
    system = (f"{rules}\nPatient profile: {json.dumps(profile)}\n"
              f"A similar past case: {episode.value['situation']}. What worked: {episode.value['what_worked']}.")
    reply = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": state["question"]}])
    return {"answer": reply.content}


builder = StateGraph(ChatState)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile(store=store)

question = "This is ridiculous, my bill shows the blood test twice!"
print(f"\n4. Question: {question}")
print(f"  ANSWER: {graph.invoke({'question': question, 'answer': ''})['answer']}")


# --------------------------------------------
# STEP 6: Feedback rewrites the procedural memory (reflection), then the same question again
# --------------------------------------------
def reflect(feedback):
    old = store.get(RULES, "current").value["text"]
    new = llm.invoke(f"These are a helpdesk assistant's instructions:\n{old}\n\nA supervisor gave this feedback:\n{feedback}\n"
                     "Rewrite the instructions to include the feedback. Return only the new instructions.").content
    store.put(RULES, "current", {"text": new}, index=False)
    print(f"  instructions v2 SAVED at {clock(store.get(RULES, 'current'))}: {new}")


print("\n5. Supervisor feedback, the agent rewrites its own instructions:")
reflect("For any billing problem, always end with the billing helpline 1800-200-3001.")
print("\n6. Same question again:")
print(f"  ANSWER: {graph.invoke({'question': question, 'answer': ''})['answer']}")
