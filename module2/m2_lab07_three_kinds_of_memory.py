"""
Phase 4A Module 2, Lab 7 - Three kinds of long-term memory: semantic, episodic, procedural

  semantic    FACTS          Priya's profile: one document, updated in place as she tells us more
  episodic    EXPERIENCES    past desk cases and what worked; the closest one is used as an example
  procedural  HOW TO ACT     the desk's own instructions; a supervisor's feedback rewrites them

All three live in one store, in different namespaces. OUR code reads them (build_prompt) before every
answer and puts them into the agent's system prompt - here the code decides, not the model (compare Lab 6).

Run:
  python m2_lab07_three_kinds_of_memory.py
"""
import os
import json
from pydantic import BaseModel, Field
from langchain_openai import OpenAIEmbeddings
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore
import m2_shared_desk as desk

embeddings = OpenAIEmbeddings(model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
                              base_url=desk.endpoint, api_key=desk.api_key)
store = InMemoryStore(index={"embed": embeddings, "dims": len(embeddings.embed_query("size")), "fields": ["situation"]})
PROFILE, EPISODES, RULES = ("M1002", "profile"), ("desk", "episodes"), ("desk", "instructions")


def clock(item):
    return item.updated_at.astimezone().strftime("%H:%M:%S")


# --------------------------------------------
# STEP 1: Semantic memory - a profile, merged with each new message by the model
# --------------------------------------------
class Profile(BaseModel):
    name: str = ""
    allergies: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    language: str = ""


def update_profile(message):
    saved = store.get(PROFILE, "profile")
    current = saved.value if saved else {}
    updated = desk.llm.with_structured_output(Profile).invoke(
        f"Current profile: {json.dumps(current)}\nNew message: {message}\nReturn the updated profile; keep old facts.")
    store.put(PROFILE, "profile", updated.model_dump(), index=False)        # index=False: read by key, not searched
    print(f"  SAVED profile at {clock(store.get(PROFILE, 'profile'))}: {updated.model_dump()}")


print("1. Semantic memory (the profile), from two messages:")
update_profile("Hi, I am Priya. I have type 2 diabetes and I am allergic to penicillin.")
update_profile("Please keep things simple for me. Oh, and I am allergic to sulfa drugs too.")

# --------------------------------------------
# STEP 2: Episodic memory - past cases and what worked (searched by situation)
# --------------------------------------------
store.put(EPISODES, "e1", {"situation": "Patient angry that one physiotherapy session was billed twice",
                           "what_worked": "Apologise first, confirm the duplicate, give the refund time (5 working days)"})
store.put(EPISODES, "e2", {"situation": "Patient unsure how to reschedule a session",
                           "what_worked": "Offer the two nearest free slots and book the one they pick"})
print(f"\n2. Episodic memory: 2 past cases SAVED at {clock(store.get(EPISODES, 'e2'))}")

# --------------------------------------------
# STEP 3: Procedural memory - the desk's own instructions
# --------------------------------------------
store.put(RULES, "current", {"text": desk.SYSTEM}, index=False)
print(f"3. Procedural memory: instructions v1 SAVED at {clock(store.get(RULES, 'current'))}")


# --------------------------------------------
# STEP 4: build_prompt - our code reads all three kinds, then the agent answers
# --------------------------------------------
def build_prompt(question):
    rules = store.get(RULES, "current")
    profile = store.get(PROFILE, "profile")
    case = store.search(EPISODES, query=question, limit=1)[0]
    print(f"  RETRIEVED procedural (saved {clock(rules)}): ...{rules.value['text'][-90:]}")
    print(f"  RETRIEVED semantic   (saved {clock(profile)}): allergies {profile.value['allergies']}")
    print(f"  RETRIEVED episodic   (saved {clock(case)}, score {case.score:.2f}): {case.value['situation']}")
    return (f"{rules.value['text']}\nPatient profile: {json.dumps(profile.value)}\n"
            f"A similar past case: {case.value['situation']}. What worked: {case.value['what_worked']}")


def ask(question):
    print(f"  Q: {question}")
    agent = create_agent(desk.llm, tools=desk.TOOLS, system_prompt=build_prompt(question))
    print(f"  ANSWER: {agent.invoke({'messages': [{'role': 'user', 'content': question}]})['messages'][-1].content}")


QUESTION = "I am M1002. My bill shows the same physio session twice! This is ridiculous."
print("\n4. A question - the agent gets all three kinds of memory:")
ask(QUESTION)

# --------------------------------------------
# STEP 5: Feedback rewrites the procedural memory, then the same question again
# --------------------------------------------
old = store.get(RULES, "current").value["text"]
new = desk.llm.invoke(f"Instructions:\n{old}\n\nSupervisor feedback: for any billing problem, always end with the "
                      "billing helpline 1800-200-3001.\nRewrite the instructions to include the feedback. "
                      "Return only the new instructions.").content
store.put(RULES, "current", {"text": new}, index=False)
print(f"\n5. Instructions v2 SAVED at {clock(store.get(RULES, 'current'))} (rewritten from supervisor feedback)")
print("   Same question again:")
ask(QUESTION)
