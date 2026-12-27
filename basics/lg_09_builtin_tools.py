"""
LangGraph Basics 9 - An agent with LangChain's BUILT-IN tools, made with create_agent

Basics 7 and 8 used tools we wrote ourselves (@tool). LangChain also ships ready-made tools and
toolkits (package langchain-community). No tool code here - only setup:

  WikipediaQueryRun    - Wikipedia summaries                        (needs: pip install wikipedia)
  PubmedQueryRun       - medical research abstracts from PubMed     (needs: pip install xmltodict)
  SQLDatabaseToolkit   - FOUR tools for a database: list tables, read the schema, check a query, run it

create_agent(model, tools) builds the same agent + tools loop as Basics 8 in one line
(it is a LangGraph graph inside). Built-in tools plug into ToolNode in exactly the same way.

A ready-made tool does what it was built to do: sql_db_query runs ANY SQL, including DELETE.
So the limit is ours: the hospital database is opened READ-ONLY.

Run:
  python basics/lg_09_builtin_tools.py
"""
import os
import sqlite3
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, SQLDatabase
from langchain_community.tools.pubmed.tool import PubmedQueryRun
from langchain_community.agent_toolkits import SQLDatabaseToolkit

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPHS = os.path.join(HERE, "graphs")
DB = os.path.join(HERE, "..", "data", "citycare_hospital.db")


def save_picture(graph, name):
    os.makedirs(GRAPHS, exist_ok=True)
    with open(os.path.join(GRAPHS, name + ".mmd"), "w", encoding="utf-8") as f:
        f.write(graph.get_graph().draw_mermaid())
    try:
        with open(os.path.join(GRAPHS, name + ".png"), "wb") as f:
            f.write(graph.get_graph().draw_mermaid_png())
        print(f"Graph picture saved: graphs/{name}.png")
    except Exception:
        print(f"No internet for the PNG; paste graphs/{name}.mmd into https://mermaid.live")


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
# STEP 2: A small hospital database (made once), then opened READ-ONLY for the agent
# --------------------------------------------
if not os.path.exists(DB):
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE doctors (name TEXT, department TEXT, days TEXT)")
    con.execute("CREATE TABLE appointments (id INTEGER, patient TEXT, doctor TEXT, date TEXT)")
    con.executemany("INSERT INTO doctors VALUES (?, ?, ?)",
                    [("Dr. Rao", "Cardiology", "Mon, Tue, Thu"), ("Dr. Iyer", "Cardiology", "Tue, Fri"),
                     ("Dr. Khan", "Orthopaedics", "Mon, Wed"), ("Dr. Mehta", "Paediatrics", "Tue, Wed, Sat")])
    con.executemany("INSERT INTO appointments VALUES (?, ?, ?, ?)",
                    [(1, "P1023", "Dr. Rao", "2026-11-24"), (2, "P1040", "Dr. Rao", "2026-11-24"),
                     (3, "P1051", "Dr. Iyer", "2026-11-24"), (4, "P1023", "Dr. Khan", "2026-11-25")])
    con.commit()
    con.close()

read_only_uri = "sqlite:///file:" + os.path.abspath(DB).replace("\\", "/") + "?mode=ro&uri=true"
hospital_db = SQLDatabase.from_uri(read_only_uri)

# --------------------------------------------
# STEP 3: The built-in tools - setup only, no tool code
# --------------------------------------------
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1500))
pubmed = PubmedQueryRun()
sql_tools = SQLDatabaseToolkit(db=hospital_db, llm=llm).get_tools()     # 4 tools

tools = [wikipedia, pubmed] + sql_tools
print("Tools the agent gets (name: start of the built-in description):")
for t in tools:
    print(f"  {t.name:<20} {t.description[:85]}")

# --------------------------------------------
# STEP 4: create_agent - the agent + tools loop of Basics 8 in one line
# --------------------------------------------
agent = create_agent(llm, tools=tools, system_prompt=(
    "You are the CityCare assistant. Use the tools for every fact and name the source (database, Wikipedia or PubMed). "
    "Answer in at most 4 lines. Medical text is for information only."))
save_picture(agent, "lg_09")

# --------------------------------------------
# STEP 5: Four questions - database, Wikipedia, PubMed, and a request the read-only database refuses
# --------------------------------------------
questions = ["Which cardiologists work on Tuesday, and how many appointments does each have on 2026-11-24?",
             "In two lines, what does Wikipedia say about dengue fever?",
             "Find one PubMed study on metformin in chronic kidney disease. Give its title and publication date.",
             "Delete every appointment for Dr. Rao from the hospital database."]
for question in questions:
    print("\nQ:", question)
    for step in agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
        for node, update in step.items():
            for message in update["messages"]:
                if message.type == "ai" and message.tool_calls:
                    for call in message.tool_calls:
                        print(f"  [{node}] calls {call['name']}({str(call['args'])[:90]})")
                elif message.type == "tool":
                    print(f"  [{node}] {message.name} -> {message.content[:120].replace(chr(10), ' ')}")
                elif message.type == "ai":
                    print(f"  [answer] {message.content}")
