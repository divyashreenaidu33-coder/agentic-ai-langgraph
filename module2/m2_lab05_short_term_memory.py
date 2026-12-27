"""
Phase 4A Module 2, Lab 5 - Short-term memory, and keeping it small

The model remembers nothing between calls. Short-term memory = the conversation, saved by a CHECKPOINTER
and sent back to the model on every turn.

  Part A: create_agent(..., checkpointer=InMemorySaver())  +  a thread_id per conversation
          without it, turn 2 has forgotten turn 1; with it, Priya and Arjun each keep their own chat
  Part B: a long chat grows on every turn. ONE extra line keeps it small:
          SummarizationMiddleware(llm, trigger=("messages", 10), keep=("messages", 4))
          when the thread reaches 10 messages, older ones are replaced by a summary; the last 4 stay as they are

Run:
  python m2_lab05_short_term_memory.py
"""
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from m2_shared_desk import llm, TOOLS, SYSTEM, reset


def say(agent, text, thread=None):
    config = {"configurable": {"thread_id": thread}} if thread else None
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"  [{thread or 'no memory'}] {text}\n      {result['messages'][-1].content}")
    return result


# --------------------------------------------
# STEP 1: Part A - without and with a checkpointer
# --------------------------------------------
reset()
print("=== Part A1: no checkpointer - every call starts empty ===")
forgetful = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM)
say(forgetful, "Hi, I am M1002.")
say(forgetful, "Is physiotherapy covered for me?")

print("\n=== Part A2: a checkpointer, one thread_id per conversation ===")
desk = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM, checkpointer=InMemorySaver())
say(desk, "Hi, I am M1002.", "priya")
say(desk, "Hi, I am M1001.", "arjun")
say(desk, "Is physiotherapy covered for me?", "priya")
say(desk, "What would 6 sessions cost me?", "arjun")
saved = desk.get_state({"configurable": {"thread_id": "priya"}})
print(f"  saved for thread 'priya': {len(saved.values['messages'])} messages (questions, tool calls, tool results, answers)\n")

# --------------------------------------------
# STEP 2: Part B - a long chat, summarised automatically
# --------------------------------------------
print("=== Part B: SummarizationMiddleware keeps the thread small ===")
small = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM, checkpointer=InMemorySaver(),
                     middleware=[SummarizationMiddleware(llm, trigger=("messages", 10), keep=("messages", 4))])
config = {"configurable": {"thread_id": "long-chat"}}
for text in ["Hi, I am M1002, and please note I am allergic to penicillin.",
             "Is physiotherapy covered for me?",
             "What free slots are there this week?",
             "What would 6 sessions cost me?",
             "Anything on Friday?",
             "Remind me: which medicine am I allergic to?"]:
    result = small.invoke({"messages": [{"role": "user", "content": text}]}, config)
    messages = small.get_state(config).values["messages"]
    print(f"  {text}\n      {result['messages'][-1].content}\n      (messages kept in the thread: {len(messages)})")

for message in small.get_state(config).values["messages"]:
    if "summary" in str(message.content).lower()[:80]:
        print(f"\n  THE SUMMARY THE MIDDLEWARE WROTE:\n  {str(message.content)[:600]}")
        break
