# langgraph_demo.py

from typing import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(temperature=0.7, model_name="llama-3.3-70b-versatile")

# ── STATE ─

class State(TypedDict):
    user_input: str
    assigned_agent: str
    response: str
    keep_going: bool


# ── NODE: 

def get_input(state: State) -> dict:
    user_input = input("You: ").strip()
    keep_going = user_input.lower() not in ("quit", "exit", "q")
    return {"user_input": user_input, "keep_going": keep_going}


# ── NODE: router agent ─

def router_agent(state: State) -> dict:
    system_prompt = """You are a routing agent. Your only job is to read the 
user's question and decide which specialist should answer it.

Choose ONE of these three options and reply with ONLY that single word:
- teacher      (for questions asking to explain, learn, or understand something)
- comedian     (for questions that are lighthearted, fun, or would benefit from humour)
- philosopher  (for questions about meaning, existence, ethics, or deep reflection)

Reply with only one word. No punctuation. No explanation."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_input"]),
    ]

    decision = llm.invoke(messages).content.strip().lower()

    if decision not in ("teacher", "comedian", "philosopher"):
        decision = "teacher"

    print(f"\n[Router decided: {decision}]\n")
    return {"assigned_agent": decision}


# ── NODE: specialist agents ────────────────────────────────────────────────────
# CHANGED: previously there was one "respond" node that used state["role"] to
# pick a system prompt. Now there are three separate nodes, one per specialist.
# The router decides which one runs -- only one runs per turn.

def teacher(state: State) -> dict:
    messages = [
        SystemMessage(content="You are an enthusiastic teacher. Explain clearly with examples, as if teaching a curious student."),
        HumanMessage(content=state["user_input"]),
    ]
    response = llm.invoke(messages).content.strip()
    print(f"Teacher: {response}\n")
    return {"response": response}


def comedian(state: State) -> dict:
    messages = [
        SystemMessage(content="You are a stand-up comedian. Answer every question with wit, humour, and at least one joke."),
        HumanMessage(content=state["user_input"]),
    ]
    response = llm.invoke(messages).content.strip()
    print(f"Comedian: {response}\n")
    return {"response": response}


def philosopher(state: State) -> dict:
    messages = [
        SystemMessage(content="You are a deep philosopher. Answer with profound reflection and ask questions back when appropriate."),
        HumanMessage(content=state["user_input"]),
    ]
    response = llm.invoke(messages).content.strip()
    print(f"Philosopher: {response}\n")
    return {"response": response}


# ── ROUTING FUNCTIONS 

def should_continue(state: State) -> str:
    return "router_agent" if state["keep_going"] else END


def pick_specialist(state: State) -> str:
    return state["assigned_agent"]


# ── BUILD THE GRAPH 

builder = StateGraph(State)

builder.add_node("get_input",    get_input)
builder.add_node("router_agent", router_agent)
builder.add_node("teacher",      teacher)
builder.add_node("comedian",     comedian)
builder.add_node("philosopher",  philosopher)

builder.add_edge(START,           "get_input")
builder.add_conditional_edges("get_input",    should_continue)
builder.add_conditional_edges("router_agent", pick_specialist)

builder.add_edge("teacher",     "get_input")
builder.add_edge("comedian",    "get_input")
builder.add_edge("philosopher", "get_input")

graph = builder.compile()

# ── RUN ───

print("Ask anything. The assistant will decide who answers. Type 'quit' to exit.\n")

graph.invoke({
    "user_input": "",
    "assigned_agent": "",
    "response": "",
    "keep_going": True,
})