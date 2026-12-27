"""
Phase 4A Module 3, Lab 5 - Agents as tools: the same discharge request as Lab 4, built a different way

  Lab 4 (supervisor)   the desks are NODES of a graph. A supervisor node picks the next desk; every desk
                       reports back into the shared state; code joins the answers.
  Lab 5 (agents as tools)  there is no graph of desks. ONE coordinator agent gets five TOOLS, and each tool
                       runs a whole desk agent: ask_insurance("...") -> the insurance agent -> its answer comes back
                       as a tool result. The coordinator decides what to ask, may ask several desks at once,
                       and writes the final answer itself.

The printout shows exactly what each desk RECEIVED (only the question the coordinator wrote) and the model calls.

Run:
  python m3_lab06_agents_as_tools.py
"""
from langchain.agents import create_agent
from langchain_core.tools import tool
import m3_shared_care_team as team

REQUEST = ("I am Priya (M1002) and I go home today. Please settle my bill with the insurer, tell me my going-home "
           "medicines, and book my first physiotherapy session - the earliest slot is fine.")
AGENTS = {}
for department in team.DEPARTMENTS:
    AGENTS[department] = team.specialist(department)
DESK_CALLS = {"count": 0}


def ask(department, question):
    print(f"  [{department} desk RECEIVED] {question}")
    result = AGENTS[department].invoke({"messages": [{"role": "user", "content": question}]})
    for message in result["messages"]:
        if message.type == "ai":
            DESK_CALLS["count"] += 1
    print(f"  [{department} desk] tools: {team.tool_calls(result['messages'])}")
    return result["messages"][-1].content


# --------------------------------------------
# STEP 1: Each desk agent wrapped as a tool (the docstring tells the coordinator what the desk does)
# --------------------------------------------
@tool
def ask_insurance(question: str) -> str:
    """Ask the insurance desk: pre-authorization, policy limits, settling the final bill with the insurer."""
    return ask("insurance", question)


@tool
def ask_pharmacy(question: str) -> str:
    """Ask the pharmacy desk: current medicines, going-home medicines, allergy checks."""
    return ask("pharmacy", question)


@tool
def ask_clinical(question: str) -> str:
    """Ask the clinical desk: test results, fitness, warning signs, home care."""
    return ask("clinical", question)


@tool
def ask_appointments(question: str) -> str:
    """Ask the appointments desk: beds, surgery, physiotherapy and follow-up bookings."""
    return ask("appointments", question)


@tool
def ask_billing(question: str) -> str:
    """Ask the billing desk: the itemised bill and what the patient pays."""
    return ask("billing", question)


coordinator = create_agent(team.llm, tools=[ask_insurance, ask_pharmacy, ask_clinical, ask_appointments, ask_billing],
                           system_prompt="You coordinate CityCare's desks for patient Priya (M1002). Ask the right desks, "
                                         "with short, complete questions, then write one short answer for her.")

# --------------------------------------------
# STEP 2: Run it, then compare with Lab 4
# --------------------------------------------
team.reset()
team.request_preauth("M1002", "total knee replacement", 250000)
result = coordinator.invoke({"messages": [{"role": "user", "content": REQUEST}]})
coordinator_calls = 0
for message in result["messages"]:
    if message.type == "ai":
        coordinator_calls += 1
print(f"\nANSWER (written by the coordinator):\n{result['messages'][-1].content}")
print(f"\nBookings: {team.STATE['bookings']}")
print(f"Model calls: coordinator {coordinator_calls} + desks {DESK_CALLS['count']} = {coordinator_calls + DESK_CALLS['count']}")
print("""
                        Lab 4: supervisor (desks are nodes)          Lab 5: agents as tools
  Who decides next      the supervisor node, one desk per turn        the coordinator agent; can ask several at once
  What a desk sees      the task the supervisor wrote                 only the question in the tool call
  Shared state          every desk's answer is kept in the state      desk answers are tool results in one chat
  Final answer          joined in code: nothing can be dropped        written by the coordinator: shorter, may drop a detail
  Best when             you need control, audit, a step limit         you want a quick, flexible assistant""")
