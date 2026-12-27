"""
CityCare care team - the shared models, data, tools and specialist agents for every Module 3 lab

The story: physiotherapy did not fix Priya's knee (member M1002, Silver plan). The surgeon recommends a total
knee replacement. Planned surgery under insurance follows the real cashless process:
  pre-authorization (the insurer approves the cost) -> pre-op checks -> admission and surgery -> discharge

Five departments, each with its OWN tools and rules (all data is made up, for teaching only):
  insurance     check_policy, request_preauth, preauth_status, claim_status, settle_bill
  pharmacy      current_medicines, check_allergy, discharge_medicines, medicine_stock
  clinical      lab_results, fitness_check, home_care_advice, vitals
  appointments  book_bed, book_surgery, book_followup, cancel_booking, preauth_status (read only)
  billing       itemised_bill, patient_share, estimate_cost
Look-alike tools on purpose (as in real systems): preauth_status / claim_status / check_policy,
current_medicines / discharge_medicines, patient_share / estimate_cost / itemised_bill.

A trap in the data: the hospital's standard antibiotic after surgery is cefuroxime (a cephalosporin),
and Priya is allergic to penicillin. The pharmacy rule says: flag possible cross-reactivity for a doctor.
"""
import os
import copy
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------
# STEP 1: Load .env and create the models (the main one, and a small one for Lab 0)
# --------------------------------------------
load_dotenv(os.path.join(HERE, "..", ".env"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
small_deployment = os.getenv("SMALL_DEPLOYMENT", "gpt-5.4-mini")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key)
small_llm = ChatOpenAI(model=small_deployment, base_url=endpoint, api_key=api_key)

# --------------------------------------------
# STEP 2: The data (made up)
# --------------------------------------------
PATIENT = {"name": "Priya", "member_id": "M1002", "plan": "Silver", "allergies": ["penicillin"],
           "conditions": ["type 2 diabetes"],
           "medicines": ["metformin 500 mg twice a day", "aspirin 75 mg once a day"]}
POLICY = {"plan": "Silver", "sum_insured": 300000, "copay": 0.20, "room_rent_limit": 4000,
          "knee_replacement": "covered (2-year waiting period completed)"}
ROOMS = {"general": 2500, "semi-private": 4000, "private": 7000}
SURGERY_DAYS = ["Mon 8 Dec", "Wed 10 Dec", "Fri 12 Dec"]
FOLLOWUP_DAYS = {"physio": ["Tue 16 Dec", "Thu 18 Dec"], "surgeon": ["Mon 22 Dec"]}
BILL = {"surgery": 180000, "knee implant": 60000, "room (3 days)": 12000, "pharmacy": 8000}
DISCHARGE_MEDICINES = ["paracetamol 650 mg every 8 hours for pain", "enoxaparin 40 mg once a day for 14 days (prevents clots)",
                       "pantoprazole 40 mg once a day (protects the stomach)", "cefuroxime 500 mg twice a day for 5 days (antibiotic)"]
DRUG_CLASSES = {"amoxicillin": "penicillin", "cefuroxime": "cephalosporin", "paracetamol": "analgesic",
                "enoxaparin": "anticoagulant", "pantoprazole": "proton pump inhibitor", "aspirin": "antiplatelet"}

START_STATE = {"preauth": None, "bookings": []}
STATE = copy.deepcopy(START_STATE)


def reset():
    STATE.clear()
    STATE.update(copy.deepcopy(START_STATE))


def money(amount):
    return f"Rs. {amount:,}"


# --------------------------------------------
# STEP 3: The tools, by department (the docstring is what the model reads)
# --------------------------------------------
def check_policy(member_id: str) -> str:
    """Insurance: the member's policy - plan, sum insured, co-pay, room-rent limit, whether knee replacement is covered."""
    return (f"{POLICY['plan']} plan: sum insured {money(POLICY['sum_insured'])}, co-pay {int(POLICY['copay'] * 100)}%, "
            f"room-rent limit {money(POLICY['room_rent_limit'])} a day, knee replacement {POLICY['knee_replacement']}")


def request_preauth(member_id: str, procedure: str, estimate: int) -> str:
    """Insurance: ask the insurer to approve a planned procedure before admission. Returns a pre-auth ID."""
    approved = min(estimate, 240000)
    STATE["preauth"] = {"id": "PA-501", "procedure": procedure, "approved": approved}
    return f"Pre-authorization PA-501 approved for {procedure}: {money(approved)}"


def preauth_status(preauth_id: str) -> str:
    """Insurance: the status of an existing pre-authorization request, by its ID (for example PA-501)."""
    if not STATE["preauth"]:
        return "No pre-authorization has been requested yet"
    return f"{STATE['preauth']['id']}: APPROVED, {money(STATE['preauth']['approved'])} for {STATE['preauth']['procedure']}"


def settle_bill(member_id: str) -> str:
    """Insurance: settle the final hospital bill with the insurer at discharge."""
    total = sum(BILL.values())
    insurer = round(240000 * (1 - POLICY["copay"]))
    return f"Settled: total {money(total)}; insurer pays {money(insurer)}; patient pays {money(total - insurer)}"


def current_medicines(member_id: str) -> str:
    """Pharmacy: the medicines the patient takes NOW, before surgery."""
    return "; ".join(PATIENT["medicines"])


def check_allergy(member_id: str, medicine: str) -> str:
    """Pharmacy: check one medicine against the patient's allergies."""
    drug_class = DRUG_CLASSES.get(medicine.lower().split()[0], "unknown")
    if drug_class == "penicillin":
        return f"{medicine}: penicillin class - DO NOT GIVE (patient allergic to penicillin)"
    if drug_class == "cephalosporin":
        return f"{medicine}: cephalosporin - possible cross-reactivity with the penicillin allergy; a doctor must decide"
    return f"{medicine}: no conflict with the patient's allergies"


def discharge_medicines(member_id: str) -> str:
    """Pharmacy: the medicines the patient goes HOME with after knee replacement (the standard list)."""
    return "; ".join(DISCHARGE_MEDICINES)


def lab_results(member_id: str) -> str:
    """Clinical: the latest pre-operative test results."""
    return "HbA1c 7.1% (target for surgery: under 8%); haemoglobin 12.4 g/dL; ECG normal; kidney function normal"


def fitness_check(member_id: str) -> str:
    """Clinical: is the patient fit for surgery, and what must happen first?"""
    return "Fit for surgery if aspirin is stopped 5 days before and blood sugar stays under control on the day"


def home_care_advice(topic: str) -> str:
    """Clinical: home-care advice after knee replacement. Topics: wound, warning signs, exercise, diet."""
    advice = {"wound": "Keep the dressing dry; first dressing change at the follow-up visit",
              "warning signs": "Call at once for fever above 38 C, calf pain or swelling, wound discharge, or breathlessness",
              "exercise": "Walk with the walker 3 to 4 times a day; do the ankle pumps and knee bends from the physio sheet",
              "diet": "Normal diabetic diet; plenty of water; protein helps healing"}
    return advice.get(topic.lower(), "Topics: wound, warning signs, exercise, diet")


def book_bed(member_id: str, room_type: str) -> str:
    """Appointments: book a hospital bed. Room types: general, semi-private, private."""
    rent = ROOMS.get(room_type.lower())
    if not rent:
        return "Room types: general, semi-private, private"
    STATE["bookings"].append(f"{room_type} room")
    note = ""
    if rent > POLICY["room_rent_limit"]:
        note = f" - ABOVE the room-rent limit of {money(POLICY['room_rent_limit'])}: the patient pays the difference"
    return f"Booked a {room_type} room at {money(rent)} a day{note}"


def book_surgery(member_id: str, day: str) -> str:
    """Appointments: book the knee replacement surgery on a day. Free days: Mon 8 Dec, Wed 10 Dec, Fri 12 Dec."""
    for free in SURGERY_DAYS:
        if day.lower() in free.lower():
            booking = f"surgery {free}, 8:00 AM"
            if booking in STATE["bookings"]:
                return f"Surgery on {free} is already booked"
            STATE["bookings"].append(booking)
            return f"Surgery booked: {free}, 8:00 AM"
    return f"{day} is not free. Free days: {', '.join(SURGERY_DAYS)}"


def book_followup(member_id: str, kind: str, day: str) -> str:
    """Appointments: book a follow-up after discharge. kind: physio or surgeon."""
    days = FOLLOWUP_DAYS.get(kind.lower(), [])
    words = day.lower().replace("-", " ").replace(",", " ").split()   # "Tue 16 Dec", "16 Dec" or "2025-12-16"
    for free in days:
        found = False
        for word in words:
            if word in free.lower().split() or word[:3] in free.lower().split():
                found = True
        if found:
            booking = f"{kind} {free}, 10:00 AM"
            if booking in STATE["bookings"]:
                return f"{kind.title()} follow-up on {free} is already booked"
            STATE["bookings"].append(booking)
            return f"{kind.title()} follow-up booked: {free}, 10:00 AM"
    return f"Free {kind} days: {', '.join(days) or 'none'}"


def claim_status(member_id: str) -> str:
    """Insurance: the status of PAST claims already paid or rejected (not pre-authorizations)."""
    return "No past claims on this policy"


def medicine_stock(medicine: str) -> str:
    """Pharmacy: is a medicine in stock at the hospital pharmacy?"""
    return f"{medicine}: in stock"


def vitals(member_id: str) -> str:
    """Clinical: today's pulse, blood pressure, temperature and blood sugar."""
    return "Pulse 78, BP 132/84, temperature 36.8 C, blood sugar 142 mg/dL"


def estimate_cost(procedure: str) -> str:
    """Billing: the hospital's cost ESTIMATE for a procedure, given before admission (not what the patient pays)."""
    return f"Estimate for {procedure}: {money(250000)} (surgery, implant, 3 days in a semi-private room, medicines)"


def cancel_booking(member_id: str, booking: str) -> str:
    """Appointments: cancel a bed, surgery or follow-up booking."""
    return f"Cancelled: {booking}"


def itemised_bill(member_id: str) -> str:
    """Billing: the itemised hospital bill (every charge)."""
    lines = []
    for item, amount in BILL.items():
        lines.append(f"{item} {money(amount)}")
    return "; ".join(lines) + f"; TOTAL {money(sum(BILL.values()))}"


def patient_share(member_id: str) -> str:
    """Billing: what the patient pays out of pocket after the insurer's share."""
    total = sum(BILL.values())
    insurer = round(240000 * (1 - POLICY["copay"]))
    return (f"Patient pays {money(total - insurer)}: 20% co-pay on the approved {money(240000)} "
            f"plus {money(total - 240000)} above the approval")


DEPARTMENTS = {"insurance": [check_policy, request_preauth, preauth_status, claim_status, settle_bill],
               "pharmacy": [current_medicines, check_allergy, discharge_medicines, medicine_stock],
               "clinical": [lab_results, fitness_check, home_care_advice, vitals],
               "appointments": [book_bed, book_surgery, book_followup, cancel_booking, preauth_status],
               "billing": [itemised_bill, patient_share, estimate_cost]}
WHAT_EACH_DESK_DOES = {"insurance": "the insurer: approvals (pre-authorization), policy limits, settling the final bill",
                       "pharmacy": "medicines now, going-home medicines, allergy checks",
                       "clinical": "test results, fitness for surgery, warning signs, home care, today's vitals",
                       "appointments": "booking beds, the surgery, physiotherapy and follow-up visits",
                       "billing": "the hospital bill and what the patient pays"}
RULES = {"insurance": ["Planned surgery needs an approved pre-authorization before admission.",
                       "Pre-authorization questions use preauth_status; claim_status is only for past claims.",
                       "A room above the room-rent limit means the patient pays the difference.",
                       "Never promise an amount the insurer has not approved."],
         "pharmacy": ["Check EVERY medicine with check_allergy before advising.",
                      "Never suggest penicillin-class medicines.",
                      "If a cephalosporin is on the list, flag possible cross-reactivity and say a doctor must decide.",
                      "Current medicines and going-home medicines are different lists: use the right tool.",
                      "Never change a dose; refer dose questions to the doctor."],
         "clinical": ["Aspirin must stop 5 days before surgery; if surgery is sooner, say the surgeon must be told today.",
                      "Always give the warning signs that need a call.",
                      "Blood sugar above 200 on the day means surgery may be postponed.",
                      "Do not diagnose; advise and refer."],
         "appointments": ["Before booking surgery, check with preauth_status that the pre-authorization is approved.",
                          "Warn when a room is above the room-rent limit before booking it.",
                          "Physiotherapy starts within 7 days of discharge.",
                          "Confirm every booking with its day and time."],
         "billing": ["Money only from the tools; never calculate amounts yourself.",
                     "An estimate is not what the patient pays: use patient_share for the patient's amount.",
                     "Show the insurer's share and the patient's share separately."]}

TOOLS = {}
ALL_TOOLS = []
NAMES = []
for department, functions in DEPARTMENTS.items():
    TOOLS[department] = []
    for function in functions:
        TOOLS[department].append(tool(function))
        if function.__name__ not in NAMES:               # preauth_status is shared by two desks: list it once
            NAMES.append(function.__name__)
            ALL_TOOLS.append(TOOLS[department][-1])

BASE = ("You work at CityCare Hospital for patient Priya (member M1002), who is having a total knee replacement. "
        "Use the tools for every fact; never guess. Answer in at most 4 short sentences.")


def specialist(department, model=None):
    """One department's agent: only its own tools, only its own rules."""
    return create_agent(model or llm, tools=TOOLS[department],
                        system_prompt=f"{BASE} You are the {department} desk. Rules: {' '.join(RULES[department])}")


def tool_calls(messages):
    """The names of every tool called in a list of messages (to check and to print)."""
    names = []
    for message in messages:
        if message.type == "ai":
            for call in message.tool_calls:
                names.append(call["name"])
    return names
