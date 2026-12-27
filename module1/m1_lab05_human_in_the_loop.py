"""
Phase 4A Module 1, Lab 5 - Human in the loop: the agent pauses before it books

Booking changes a record, so how much may the agent do on its own? Three autonomy levels:

  suggest  - the agent may only propose a slot; a person books it
  approve  - the agent pauses (interrupt) and the desk officer types yes or no; then it carries on
  auto     - the agent books by itself

The pause lives INSIDE the book_slot tool:
  answer = interrupt({...})        saves the run (checkpointer) and stops; invoke returns "__interrupt__"
  Command(resume="yes")            continues from that exact point; interrupt() returns "yes"

Run (you will be asked yes/no once):
  python m1_lab05_human_in_the_loop.py
"""
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
import m1_shared_desk as desk

REQUEST = "I am M1002. Book me the first free physiotherapy slot this week."
AUTONOMY = "approve"


# --------------------------------------------
# STEP 1: book_slot with the autonomy check inside
# --------------------------------------------
@tool("book_slot")
def book_slot_checked(member_id: str, day: str, time: str) -> str:
    """Book a physiotherapy slot for a member, for example day 'Wed', time '11:00'."""
    if AUTONOMY == "suggest":
        return f"Not booked: autonomy is 'suggest'. Tell the patient {day} {time} is free; a person books it."
    if AUTONOMY == "approve":
        answer = interrupt(f"Book {day} {time} for {member_id}? (yes/no)")
        if answer != "yes":
            return "The desk officer said no: not booked."
    return desk.book_slot(member_id, day, time)


tools = []
for desk_tool in desk.TOOLS:
    if desk_tool.name != "book_slot":
        tools.append(desk_tool)
tools.append(book_slot_checked)

agent = create_agent(desk.llm, tools=tools, system_prompt=desk.SYSTEM, checkpointer=InMemorySaver())

# --------------------------------------------
# STEP 2: The same request at each autonomy level
# --------------------------------------------
for AUTONOMY in ["suggest", "approve", "auto"]:
    desk.reset()
    config = {"configurable": {"thread_id": AUTONOMY}}
    print(f"=== AUTONOMY = {AUTONOMY} ===")
    result = agent.invoke({"messages": [{"role": "user", "content": REQUEST}]}, config)
    while "__interrupt__" in result:
        print(f"  PAUSED: {result['__interrupt__'][0].value}")
        answer = input("  Desk officer: ").strip().lower() or "yes"
        result = agent.invoke(Command(resume=answer), config)
    print(f"  ANSWER: {result['messages'][-1].content}")
    print(f"  bookings now: {desk.list_bookings('M1002')}\n")
