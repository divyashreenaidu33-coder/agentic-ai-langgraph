"""
Phase 4A Module 2 Exercise - the meal-order agent that remembers

Use case: on Monday, Lakshmi (patient P07, bed 12) tells the ward assistant about her diet. On Tuesday, in a
NEW conversation, she asks for the vegetable upma. The menu only shows dish names; the kitchen's recipe book
says the upma has roasted groundnuts (peanuts). A kitchen check reads the recipe and the remembered facts,
and sends the order back once if it is unsafe (reflection).

  Monday thread    agent hears the facts      -> save_diet_fact -> STORE (long-term, outside every thread)
  Tuesday thread   agent recalls the facts    -> recall_diet_facts -> picks a dish
                   kitchen_check (the critic) -> not safe? tell the agent why -> it picks again (at most 2 rounds)

Your tasks - search this file for TODO (the solution is with the trainer):
  TODO 1  save_diet_fact: put the fact in the store, in the patient's own namespace
  TODO 2  recall_diet_facts: read every fact back from the store (works in any thread)
  TODO 3  the reflection loop: run kitchen_check; if not safe, send the problem back; stop after MAX_ROUNDS

Run (from this folder):
  python m2_exercise_meal_order.py
"""
import os
import uuid
from dataclasses import dataclass
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, "..", ".env"))
llm = ChatOpenAI(model=os.getenv("AZURE_OPENAI_DEPLOYMENT"), base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
                 api_key=os.getenv("AZURE_OPENAI_API_KEY"), temperature=0, seed=7)

MAX_ROUNDS = 2

# --------------------------------------------
# STEP 1: Today's menu (names only) and the kitchen's recipe book (what the critic reads)
# --------------------------------------------
RECIPES = {"Vegetable upma": "semolina, carrot, beans, curry leaves, mustard seeds, roasted groundnuts",
           "Idli with coconut chutney": "rice and urad dal idli; chutney of coconut, green chilli, salt",
           "Curd rice": "rice, curd, cucumber, mustard seeds, curry leaves",
           "Chicken curry with rice": "chicken, onion, tomato, spices, white rice",
           "Sweet pongal": "rice, moong dal, jaggery, ghee, cashew"}

store = InMemoryStore()                    # long-term memory: lives outside every conversation thread


@dataclass
class Context:
    patient_id: str


# --------------------------------------------
# STEP 2: The tools
# --------------------------------------------
@tool
def save_diet_fact(fact: str, runtime: ToolRuntime[Context]) -> str:
    """Save a lasting diet fact about the patient: an allergy, a diet (vegetarian, diabetic), a dislike."""
    # TODO 1: save the fact in the store, in THIS patient's namespace:
    #         runtime.store.put(namespace, key, value) with namespace (runtime.context.patient_id, "diet"),
    #         a new key from uuid.uuid4(), and the value {"fact": fact}
    raise NotImplementedError("TODO 1: save_diet_fact")
    print(f"    [memory] SAVED: {fact}")
    return "Saved."


@tool
def recall_diet_facts(runtime: ToolRuntime[Context]) -> str:
    """Recall every diet fact saved about this patient in earlier conversations. Use it before choosing food."""
    # TODO 2: read every saved fact back: runtime.store.search((runtime.context.patient_id, "diet"))
    #         returns items; each item.value["fact"] is one fact. Put them in a list called facts.
    raise NotImplementedError("TODO 2: recall_diet_facts")
    print(f"    [memory] RECALLED: {facts or 'nothing'}")
    return "\n".join(facts) or "Nothing saved yet."


@tool
def todays_menu() -> str:
    """Today's lunch menu (dish names only)."""
    return "\n".join(RECIPES)


class Order(BaseModel):
    dish: str = Field(description="The dish exactly as written on the menu, or 'none'")
    message: str = Field(description="One short sentence to the patient")


agent = create_agent(llm, tools=[save_diet_fact, recall_diet_facts, todays_menu], store=store,
                     checkpointer=InMemorySaver(), context_schema=Context, response_format=Order,
                     system_prompt="You are the CityCare ward meal assistant. Save lasting diet facts the patient tells "
                                   "you. Before choosing food, recall the saved facts and read the menu. Choose ONE dish "
                                   "from the menu that is closest to what the patient asked for.")


# --------------------------------------------
# STEP 3: The critic - reads the recipe and the remembered facts
# --------------------------------------------
class Check(BaseModel):
    safe: bool = Field(description="True only if no ingredient conflicts with any diet fact")
    problem: str = Field(description="Which ingredient conflicts with which fact; empty if safe")


def kitchen_check(dish, patient_id):
    facts = []
    for item in store.search((patient_id, "diet")):
        facts.append(item.value["fact"])
    recipe = RECIPES.get(dish, "not on the menu")
    result = llm.with_structured_output(Check).invoke(
        f"Diet facts: {facts}\nDish: {dish}\nIngredients: {recipe}\nIs this dish safe for the patient?")
    print(f"    [kitchen_check] {dish}: {'SAFE' if result.safe else 'NOT SAFE - ' + result.problem}")
    return result


def ask(text, thread, patient_id="P07"):
    config = {"configurable": {"thread_id": thread}}
    return agent.invoke({"messages": [{"role": "user", "content": text}]}, config=config,
                        context=Context(patient_id))["structured_response"]


# --------------------------------------------
# STEP 4: Monday - the patient tells her diet (thread 'monday')
# --------------------------------------------
print("=== Monday, thread 'monday' ===")
first = ask("Hi, I am Lakshmi. Please note I am vegetarian and I am allergic to peanuts. Nothing today, thanks.", "monday")
print(f"  ASSISTANT: {first.message}")

# --------------------------------------------
# STEP 5: Tuesday - a new thread; the facts come from the store, and the critic checks the order
# --------------------------------------------
print("\n=== Tuesday, thread 'tuesday' (a new conversation: no Monday messages in it) ===")
order = ask("Can I have the vegetable upma for lunch today?", "tuesday")
print(f"  ORDER (round 1): {order.dish} - {order.message}")
# TODO 3: the reflection loop.
#   rounds = 1 and check = kitchen_check(order.dish, "P07").
#   While the check is not safe AND rounds < MAX_ROUNDS: add 1 to rounds, send the problem back to the agent in the
#   SAME thread ("tuesday") asking for another dish, print the new order, and check it again.
raise NotImplementedError("TODO 3: the reflection loop")
if check.safe:
    print(f"\nSENT TO THE KITCHEN: {order.dish} for P07 (after {rounds} round(s))")
else:
    print(f"\nNOT SENT: still unsafe after {rounds} rounds - the dietitian will call the patient")
