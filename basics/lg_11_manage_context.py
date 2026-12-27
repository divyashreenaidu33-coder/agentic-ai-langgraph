"""
LangGraph Basics 11 - Keeping short-term memory small: trim, delete or summarise

A thread's messages keep growing. Long histories cost tokens, slow the model and can overflow the
context window. Three ways to keep them small:

  A. trim      - send only the LAST part to the model (trim_messages); the state still keeps everything
  B. delete    - remove old messages FROM THE STATE (RemoveMessage, needs a checkpointer); gone for good
  C. summarise - a model call folds old messages into a short summary key, then deletes them;
                 the chat node puts the summary in front of the remaining messages

Example: a long chat with the CityCare helpdesk. The patient mentioned a penicillin allergy in the FIRST turn.
Then she asks about it again. Which strategy still knows?

Run:
  python basics/lg_11_manage_context.py
"""
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, RemoveMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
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
SYSTEM = "You are the CityCare helpdesk. Answer in one short sentence. If you do not know, say so."

# --------------------------------------------
# STEP 2: A long chat so far (6 turns); the allergy is only in turn 1
# --------------------------------------------
TURNS = [("I am Priya, patient P1023. Please note I am allergic to penicillin.", "Noted, Priya: penicillin allergy recorded."),
         ("Where do I park?", "Use the basement car park; the first hour is free."),
         ("When does the pharmacy open?", "The pharmacy is open from 8 am to 10 pm every day."),
         ("Can I pay my bill online?", "Yes, through the CityCare portal under Billing."),
         ("Is there a canteen?", "Yes, on the ground floor, open 7 am to 9 pm."),
         ("Do you have wheelchairs at the entrance?", "Yes, ask at the main reception.")]
HISTORY = []
for question, answer in TURNS:
    HISTORY.append(HumanMessage(content=question))
    HISTORY.append(AIMessage(content=answer))
QUESTION = "Remind me: which medicine am I allergic to?"


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str


def ask_model(messages, summary=""):
    system = SYSTEM
    if summary:
        system = SYSTEM + "\nSummary of the earlier conversation: " + summary
    return llm.invoke([{"role": "system", "content": system}] + messages)


def build(nodes, checkpointer=None):
    builder = StateGraph(ChatState)
    previous = START
    for name, function in nodes:
        builder.add_node(name, function)
        builder.add_edge(previous, name)
        previous = name
    builder.add_edge(previous, END)
    return builder.compile(checkpointer=checkpointer)


def report(label, graph, config=None):
    inputs = {"messages": HISTORY + [HumanMessage(content=QUESTION)], "summary": ""}
    print(f"\n{label}")
    result = graph.invoke(inputs, config)
    print(f"  answer: {result['messages'][-1].content}")
    print(f"  messages kept in the state: {len(result['messages'])}"
          f"   (about {count_tokens_approximately(result['messages'])} tokens)")
    if result.get("summary"):
        print(f"  summary: {result['summary']}")


# --------------------------------------------
# STEP 3: No strategy - the model sees all 13 messages
# --------------------------------------------
def chat_all(state):
    return {"messages": [ask_model(state["messages"])]}


report("0. Keep everything", build([("chat", chat_all)]))


# --------------------------------------------
# STEP 4: A. trim - only the last ~120 tokens go to the model; the state is untouched
# --------------------------------------------
def chat_trimmed(state):
    recent = trim_messages(state["messages"], strategy="last", max_tokens=120,
                           token_counter=count_tokens_approximately, start_on="human")
    print(f"  (trim: the model sees {len(recent)} of {len(state['messages'])} messages)")
    return {"messages": [ask_model(recent)]}


report("A. Trim", build([("chat", chat_trimmed)]))


# --------------------------------------------
# STEP 5: B. delete - remove all but the last 4 messages from the state, then answer
# --------------------------------------------
def delete_old(state):
    removals = []
    for message in state["messages"][:-4]:
        removals.append(RemoveMessage(id=message.id))
    return {"messages": removals}


report("B. Delete", build([("delete_old", delete_old), ("chat", chat_all)], InMemorySaver()),
       {"configurable": {"thread_id": "delete"}})


# --------------------------------------------
# STEP 6: C. summarise - fold all but the last 2 messages into a summary, delete them, then answer
# --------------------------------------------
def summarise(state):
    old = state["messages"][:-2]
    text = ""
    for message in old:
        text = text + f"{message.type}: {message.content}\n"
    summary = llm.invoke("Summarise this helpdesk chat in at most 40 words. Keep names, IDs and medical facts.\n\n"
                         + text).content
    removals = []
    for message in old:
        removals.append(RemoveMessage(id=message.id))
    return {"summary": summary, "messages": removals}


def chat_with_summary(state):
    return {"messages": [ask_model(state["messages"], state["summary"])]}


report("C. Summarise", build([("summarise", summarise), ("chat", chat_with_summary)], InMemorySaver()),
       {"configurable": {"thread_id": "summary"}})
