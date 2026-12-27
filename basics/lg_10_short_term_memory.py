"""
LangGraph Basics 10 - Short-term memory: a checkpointer and a thread_id

A model remembers nothing between calls. A graph without a checkpointer starts empty on every invoke.

Short-term memory (also called thread memory or conversation memory) = the state of ONE conversation:
  checkpointer  - saves the state after every step (InMemorySaver here; SqliteSaver or PostgresSaver in production)
  thread_id     - names the conversation; the same thread_id continues it, a new one starts fresh
  get_state     - read what is saved for a thread (the messages so far)

Example: the CityCare helpdesk talks to two patients at the same time. Each keeps their own history.

Run:
  python basics/lg_10_short_term_memory.py
"""
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------
# STEP 1: Load .env and create the model
# --------------------------------------------
load_dotenv(os.path.join(HERE, "..", ".env"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key)
SYSTEM = {"role": "system", "content": "You are the CityCare helpdesk. Answer in one short sentence."}


# --------------------------------------------
# STEP 2: A one-node chat graph; add_messages APPENDS each new message to the list
# --------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def chat(state):
    reply = llm.invoke([SYSTEM] + state["messages"])
    return {"messages": [reply]}


builder = StateGraph(ChatState)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)


def say(graph, text, thread=None):
    config = {"configurable": {"thread_id": thread}} if thread else None
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, config)
    label = thread or "no memory"
    print(f"  [{label}] {text}\n  {'':>{len(label) + 2}} {result['messages'][-1].content}")


# --------------------------------------------
# STEP 3: Without a checkpointer - every call starts empty
# --------------------------------------------
print("1. No checkpointer:")
forgetful = builder.compile()
say(forgetful, "Hi, I am Priya, patient P1023.")
say(forgetful, "What is my name and patient ID?")

# --------------------------------------------
# STEP 4: With a checkpointer - one thread_id per conversation
# --------------------------------------------
print("\n2. With a checkpointer, two conversations at the same time:")
graph = builder.compile(checkpointer=InMemorySaver())
say(graph, "Hi, I am Priya, patient P1023. I have a knee appointment on Monday.", "priya")
say(graph, "Hello, I am Arjun, patient P1040. I need a blood test.", "arjun")
say(graph, "What is my name, and what did I book?", "priya")
say(graph, "What is my name, and what do I need?", "arjun")

# --------------------------------------------
# STEP 5: Look inside the saved state of one thread
# --------------------------------------------
saved = graph.get_state({"configurable": {"thread_id": "priya"}})
print(f"\n3. Saved for thread 'priya': {len(saved.values['messages'])} messages")
for message in saved.values["messages"]:
    print(f"   {message.type:<6} {message.content[:80]}")
