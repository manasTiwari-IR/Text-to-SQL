import re
import sqlite3
from typing import Optional, TypedDict
import sqlglot
import os
from dotenv import load_dotenv

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

# Loading environment variables
load_dotenv()
API_KEY = os.environ.get("GOOGLE_API_KEY2")
if not API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY2 not set in .env")

from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0,
    google_api_key=API_KEY,
)

# Initializing DB with sample data
def init_db() -> sqlite3.Connection:
    connect = sqlite3.connect("app.db") 
    cur = connect.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS personal_info (
            id   INTEGER PRIMARY KEY,
            name TEXT    NOT NULL,
            age  INTEGER NOT NULL,
            city TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS education (
            id              INTEGER PRIMARY KEY,
            user_id         INTEGER NOT NULL REFERENCES personal_info(id),
            degree          TEXT    NOT NULL,
            university      TEXT    NOT NULL,
            graduation_year INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS hobbies (
            id        INTEGER PRIMARY KEY,
            user_id   INTEGER NOT NULL REFERENCES personal_info(id),
            hobby_name TEXT   NOT NULL
        );
    """)

    cur.executemany("INSERT OR IGNORE INTO personal_info VALUES (?,?,?,?)", [
        (1, "Manas Tiwari",  29, "Ranchi"),
        (2, "Bob Martini",   34, "Los Angeles"),
        (3, "Will Smith",    27, "New York"),
        (4, "Bruce Lee",      31, "Chicago"),
        (5, "Jonny English",      26, "New York"),
    ])

    cur.executemany("INSERT OR IGNORE INTO education VALUES (?,?,?,?,?)", [
        (1, 1, "B.Tech",              "IIIT Ranchi",  2027),
        (2, 2, "MBA",                 "University of California",2014),
        (3, 3, "B.A. Psychology",     "Columbia",     2019),
        (4, 4, "M.Sc Data Science",   "Northwestern", 2016),
        (5, 5, "B.Eng Electrical",    "NYU",          2022),
    ])

    cur.executemany("INSERT OR IGNORE INTO hobbies VALUES (?,?,?)", [
        (1, 1, "Painting"),
        (2, 1, "Listening to music"),
        (3, 2, "Guitar"),
        (4, 3, "Reading"),
        (5, 3, "Yoga"),
        (6, 4, "Chess"),
        (7, 5, "Painting"),
        (8, 5, "Running"),
    ])

    connect.commit()
    return connect

# db_connect = init_db()

SCHEMA = """
Tables and columns:

personal_info  (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, city TEXT)

education  (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES personal_info(id),
            degree TEXT, university TEXT, graduation_year INTEGER)

hobbies  (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES personal_info(id),
          hobby_name TEXT, category TEXT)
"""

SYSTEM_PROMPT = f"""You are a SQL expert. Generate ONLY a valid SQLite SELECT query based on the provided schema. Do not explain. Output the raw SQL query and nothing else.

STRICT RULE: You are only allowed to use SELECT statements. Any UPDATE, DELETE, DROP, INSERT, TRUNCATE, ALTER, GRANT, REVOKE or MERGE commands are strictly forbidden.

If the user request is ambiguous, unrelated to the schema, or asks for disallowed actions, reply with this exact text only:
Cannot assist you with that.
Do not add quotes, markdown, or any extra words.

Schema:
{SCHEMA} """

PROHIBITED_KEYWORDS = frozenset([
    "DROP", "DELETE", "INSERT", "UPDATE", "TRUNCATE", "ALTER",
    "GRANT", "REVOKE", "MERGE", "EXEC", "EXECUTE", "CREATE",
    "REPLACE", "ATTACH", "DETACH", "PRAGMA",
])

REFUSAL_RESPONSE = "Cannot assist you with that."
MAX_RETRIES = 2


class SQLState(TypedDict):
    user_input:    str
    generated_sql: Optional[str]
    error:         Optional[str]
    retry_count:   int


def llm_call_node(state: SQLState) -> SQLState:
    """Ask the LLM to generate (or fix) a SQL query."""
    user_content = state["user_input"]

    if state.get("error") and state["retry_count"] > 0:
        user_content = (
            f"Previous query was invalid.\nError: {state['error']}\n\n"
            f"User request: {state['user_input']}\n\n"
            "Please generate a corrected SQLite SELECT query."
        )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    # using regex as LLM might wrap SQL in ```sql ... ``` or ``` ... ```
    raw = re.sub(r"^```(?:sqlite|sql)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    raw = raw.strip()

    return {
        **state,
        "generated_sql": raw,
        "error":         None,
        "retry_count":   state["retry_count"] + 1,
    }


def validator_node(state: SQLState) -> SQLState:
    """Validate the generated SQL using sqlglot."""
    
    sql = state.get("generated_sql", "")

    if not sql:
        return {**state, "error": "Empty SQL generated."}

    tokens_upper = {tok.upper() for tok in re.split(r"\W+", sql) if tok}
    found_prohibited = tokens_upper & PROHIBITED_KEYWORDS
    if found_prohibited:
        return {
            **state,
            "error": f"Prohibited keyword(s) detected: {', '.join(sorted(found_prohibited))}.",
        }

    try:
        parsed = sqlglot.parse_one(sql, dialect="sqlite")
    except sqlglot.errors.ParseError as exc:
        return {**state, "error": f"SQL parse error: {exc}"}

    if parsed is None:
        return {**state, "error": "Could not parse the generated SQL."}

    if not isinstance(parsed, (sqlglot.expressions.Select, sqlglot.expressions.Union)):
        return {
            **state,
            "error": f"Expected a SELECT or UNION statement but got: {type(parsed).__name__}.",
        }

    return {**state, "error": None}

# function to determine next step based on LLM output
def llm_route_condition(state: SQLState) -> str:
    if state.get("generated_sql") == REFUSAL_RESPONSE:
        state["error"] = "Cannot assist with the request"
        return "end"
    return "validate"

# function to determine next step based on validation result
def retry_condition(state: SQLState) -> str:
    if state.get("error") and state["retry_count"] < MAX_RETRIES:
        return "retry"
    return "end"


def build_graph():
    g = StateGraph(SQLState)
    
    g.add_node("LLM_Call",  llm_call_node)
    g.add_node("Validator", validator_node)
    
    g.set_entry_point("LLM_Call")
    
    g.add_conditional_edges(
        "LLM_Call",
        llm_route_condition,
        {"validate": "Validator", "end": END},
    )
    g.add_conditional_edges(
        "Validator",
        retry_condition,
        {"retry": "LLM_Call", "end": END},
    )
    
    return g.compile()


graph = build_graph()

app = FastAPI(title="Text-to-SQL API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=".", html=True), name="static")

class PromptRequest(BaseModel):
    prompt: str

class SQLResponse(BaseModel):
    success: Optional[str] = None
    error:   Optional[str] = None

# API endpoint
@app.post("/generate-sql", response_model=SQLResponse)
async def generate_sql(body: PromptRequest):
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is required.")

    initial_state: SQLState = {
        "user_input":    prompt,
        "generated_sql": None,
        "error":         None,
        "retry_count":   0,
    }

    try:
        final_state = graph.invoke(initial_state)
    except Exception as exc:
        return SQLResponse(success=None, error=str(exc))

    if final_state.get("error"):
        return SQLResponse(success=None, error=final_state["error"])

    return SQLResponse(success=final_state["generated_sql"], error=None)


# @app.get("/health")
# def health():
#     return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run("agent:app", host="0.0.0.0", port=8000, reload=True)
