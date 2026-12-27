"""
Phase 4A Module 2, Lab 2 - ReAct: reason, act, observe, repeat

ReAct (Reason + Act, 2022) is the loop inside create_agent:
  THOUGHT      the model decides what it needs next
  ACTION       it calls one tool
  OBSERVATION  it reads the tool's result ... and thinks again, until it can answer

The model does not plan ahead: every step depends on what the last tool returned.
Here we ask it to write its thought (one line) before each tool call, so we can see the loop.

Request: the first AFTERNOON slot on Thursday or Friday - and if there is none, the cost of 6 sessions.
There is none (Thursday 09:00, Friday 10:00), so the agent must change course after looking.

Run:
  python m2_lab02_react.py
"""
from langchain.agents import create_agent
from m2_shared_desk import llm, TOOLS, SYSTEM

REQUEST = ("I am M1002. Book me the first afternoon physiotherapy slot (after 12:00) on Thursday or Friday. "
           "If there is none, just tell me what 6 sessions would cost me.")

agent = create_agent(llm, tools=TOOLS, system_prompt=SYSTEM + " Before every tool call, write one short line "
                                                              "starting with 'THOUGHT:' saying why you need it.")

# --------------------------------------------
# STEP 1: Run and print the loop: THOUGHT -> ACTION -> OBSERVATION
# --------------------------------------------
print(f"REQUEST: {REQUEST}\n")
turn = 0
for step in agent.stream({"messages": [{"role": "user", "content": REQUEST}]}, stream_mode="updates"):
    for node, update in step.items():
        for message in update["messages"]:
            if message.type == "ai" and message.tool_calls:
                turn += 1
                print(f"--- turn {turn} ---")
                print(f"  {message.content.strip() or 'THOUGHT: (none written)'}")
                for call in message.tool_calls:
                    print(f"  ACTION:      {call['name']}({call['args']})")
            elif message.type == "tool":
                print(f"  OBSERVATION: {message.content}")
            elif message.type == "ai":
                print(f"--- answer ---\n  {message.content}")
