"""
CityCare Physio Desk - the shared model, data and tools for every Module 1 lab

The story: Priya (member M1002, Silver plan) has knee pain. She wants to know if physiotherapy is
covered, what she will pay, and to book a session. Each lab grows the same desk a little further.

Everything here is plain Python with made-up data, so each lab file shows only its new idea.
reset() puts the data back to the start (labs that book or cancel call it first).
"""
import os
import copy
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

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

# --------------------------------------------
# STEP 2: The desk's data (made up)
# --------------------------------------------
SESSION_FEE = 1450                                   # rupees per physiotherapy session
MEMBERS = {"M1002": {"name": "Priya", "plan": "Silver"},
           "M1001": {"name": "Arjun", "plan": "Gold"}}
PLANS = {"Gold": {"sessions": 20, "copay": 0.10},
         "Silver": {"sessions": 10, "copay": 0.20}}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
START_SLOTS = {"Mon": [], "Tue": [], "Wed": ["11:00", "16:00"], "Thu": ["09:00"], "Fri": ["10:00"]}
START_BOOKINGS = {"B7": {"member": "M1002", "day": "Thu", "time": "15:00"}}

SLOTS = copy.deepcopy(START_SLOTS)
BOOKINGS = copy.deepcopy(START_BOOKINGS)
NEXT_ID = {"number": 8}                              # booking IDs: B8, B9, ...


def reset():
    SLOTS.clear()
    SLOTS.update(copy.deepcopy(START_SLOTS))
    BOOKINGS.clear()
    BOOKINGS.update(copy.deepcopy(START_BOOKINGS))
    NEXT_ID["number"] = 8


# --------------------------------------------
# STEP 3: The desk's functions - each one becomes a tool the model can call
# --------------------------------------------
def get_member_plan(member_id: str) -> str:
    """Look up a CityCare member's name and plan (Gold or Silver) by member ID (the letter M and 4 digits). Ask the patient if you do not know it."""
    member = MEMBERS.get(member_id.upper())
    if not member:
        return "Member not found"
    return f"{member['name']}, {member['plan']} plan"


def check_coverage(plan: str) -> str:
    """Check how many physiotherapy sessions a plan (Gold or Silver) covers each year, and its co-pay."""
    rule = PLANS.get(plan.title())
    if not rule:
        return "Unknown plan"
    return f"Physiotherapy covered: {rule['sessions']} sessions a year, {int(rule['copay'] * 100)}% co-pay"


def copay(plan: str, sessions: int) -> str:
    """Work out what the member pays for a number of physiotherapy sessions on a plan. Always use this for money."""
    rule = PLANS.get(plan.title())
    if not rule:
        return "Unknown plan"
    total = sessions * SESSION_FEE
    pays = round(total * rule["copay"])
    return f"{sessions} sessions x Rs. {SESSION_FEE} = Rs. {total}; member pays Rs. {pays} ({int(rule['copay'] * 100)}%)"


def find_slots(day: str = "") -> str:
    """List free physiotherapy slots this week (Mon to Fri). Give a day to see only that day."""
    lines = []
    for name in DAYS:
        if day and name != day.title()[:3]:
            continue
        if SLOTS[name]:
            lines.append(f"{name}: {', '.join(SLOTS[name])}")
    return "; ".join(lines) or "No free slots"


def book_slot(member_id: str, day: str, time: str) -> str:
    """Book a physiotherapy slot for a member, for example day 'Wed', time '11:00'."""
    day = day.title()[:3]
    if time not in SLOTS.get(day, []):
        return f"{day} {time} is not free"
    SLOTS[day].remove(time)
    booking_id = f"B{NEXT_ID['number']}"
    NEXT_ID["number"] += 1
    BOOKINGS[booking_id] = {"member": member_id.upper(), "day": day, "time": time}
    return f"Booked {booking_id}: {day} {time} for {member_id.upper()}"


def list_bookings(member_id: str) -> str:
    """List a member's physiotherapy bookings."""
    lines = []
    for booking_id, booking in BOOKINGS.items():
        if booking["member"] == member_id.upper():
            lines.append(f"{booking_id}: {booking['day']} {booking['time']}")
    return "; ".join(lines) or "No bookings"


def cancel_booking(booking_id: str) -> str:
    """Cancel a physiotherapy booking by its booking ID, for example B7."""
    booking = BOOKINGS.pop(booking_id.upper(), None)
    if not booking:
        return f"No booking {booking_id}"
    SLOTS[booking["day"]].append(booking["time"])
    return f"Cancelled {booking_id.upper()} ({booking['day']} {booking['time']})"


TOOLS = []
for function in [get_member_plan, check_coverage, copay, find_slots, book_slot, list_bookings, cancel_booking]:
    TOOLS.append(tool(function))                     # the docstring becomes the description the model reads

SYSTEM = ("You are the CityCare physiotherapy desk. Use the tools for every fact and every number; "
          "never guess and never do money maths yourself. Answer in at most 3 short sentences.")


def show(step):
    """Print one step of a streamed run: tool calls, tool results and the answer."""
    for node, update in step.items():
        if not update or "messages" not in update:
            continue
        for message in update["messages"]:
            if message.type == "ai" and message.tool_calls:
                for call in message.tool_calls:
                    print(f"  [{node}] calls {call['name']}({call['args']})")
            elif message.type == "tool":
                print(f"  [{node}] {message.name} -> {message.content}")
            elif message.type == "ai":
                print(f"  ANSWER: {message.content}")
