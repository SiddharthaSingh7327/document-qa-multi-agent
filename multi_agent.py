from typing import TypedDict, List
from dotenv import load_dotenv
from loguru import logger  # new: structured logging instead of plain print for debug info
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from duckduckgo_search import DDGS
import rag

load_dotenv()

# new: log to file with 10MB rotation so every session is saved persistently
logger.add("multi_agent.log", rotation="10 MB", level="DEBUG")

llm= ChatGroq(temperature=0.2, model_name="llama-3.3-70b-versatile")

# Below we are going to have the state:

class AgentState(TypedDict):
    question:str
    route:str
    answer:str
    sources: list[dict]
    answered_from_documents: bool
    agent_used:str

# Now we will have below node 1, the router
'''
The logic over here is that if there is no document, we will do a web search, if given document with a general question, we will
do webs search, if there is a document with a question on the document we will do a rag search  
'''
def router_node(state: AgentState)->dict:
    has_docs= rag.has_active_documents()
    if not has_docs:
        logger.info("No documents uploaded — routing to web_search")  # 
        return {"route":"web_search"}
    system_prompt= """ You are a routing agent. Documents have been uploaded.
    You will decide if the question should be answerd from those documents or through a web search.

    You should only reply with one word:
    - rag (this question is about the content of the uplaoded document)
    - web_search (question is general knowledge, current events, or unrelated to the document that has been provided)

    Reply with one word. No explanation
"""

    messages= [
        SystemMessage(content=system_prompt), HumanMessage(content=state["question"]),]
    decision= llm.invoke(messages).content.strip().lower()

    if decision not in ("rag", "web_search"):
        logger.warning("Router returned unexpected value '{d}' — defaulting to rag", d=decision)  #
        decision= "rag"
    # can use log, if there error it can show error    
    logger.info("Router decided: {d}", d=decision)  # 
    return {"route": decision}

# Nowe will have below node 2, the rag agent
'''
Here we will be calling the existing rag.py file that we made for the previus project  
'''
def rag_node(state: AgentState) -> dict:
    logger.debug("RAG agent handling question: {q}", q=state["question"])  # 
    result = rag.run_chat(state["question"])
    logger.success("RAG agent answered successfully")  # 
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "answered_from_documents": result["answered_from_documents"],
        "agent_used": "rag_agent",
    }

# Now we will be working on Node 3 which will be a our web search agent
'''
This will bascially be the DuckDuckGo search which feed results to the LLM and summarizes content
'''

def web_search_node(state: AgentState) -> dict:
    logger.debug("Web search agent handling question: {q}", q=state["question"])  
    with DDGS() as ddgs:
        result= list(ddgs.text(state["question"], max_results=4))
    if not result:
        logger.warning("No web search results found for: {q}", q=state["question"])  
        context= "no search results were found"
        sources=[]
    else:
        logger.debug("Web search returned {n} results", n=len(result))  
        context= "\n\n".join(
            f"[{r['title']}]\n{r['body']}"
            for r in result
        )
        sources=[
            {"filename": r["title"], "page":0, "preview": r["body"][:150]}
            for r in result
        ]
    messages=[
        SystemMessage(content=(
            "You are a helpful assistant. Answer the question using only the "
            "web search results provided below. Be thorough and factual.\n\n"
            f"Search results:\n{context}"
        )),
        HumanMessage(content=state["question"]),
    ]
    answer = llm.invoke(messages).content.strip()
    logger.success("Web search agent answered successfully")  

    return {
        "answer": answer,
        "sources": sources,
        "answered_from_documents": False,
        "agent_used": "web_search_agent",
    }


# this si the formatter and will be our 4th node
# Normalises output from both agents to the same display format.
# Both rag_node and web_search_node write to the same state keys,
# so formatter always sees the same shape regardless of which ran.

def format_node(state: AgentState) -> dict:
    logger.info("Agent used: {a}", a=state["agent_used"])  
    print(f"\nAnswer:\n{state['answer']}\n")

    if state["sources"]:
        print(f"Sources ({len(state['sources'])}):")
        for s in state["sources"]:
            print(f"  - {s['filename']}, page {s['page']}")
            print(f"    {s['preview'][:100]}")
        logger.debug("Returned {n} sources", n=len(state["sources"]))  
    print()

    return {}


#this is for the conditional edge function

def pick_agent(state: AgentState) -> str:
    return state["route"]


#Now over here we are going to be building the graph

builder = StateGraph(AgentState)

builder.add_node("router",           router_node)
builder.add_node("rag_agent",        rag_node)
builder.add_node("web_search_agent", web_search_node)
builder.add_node("formatter",        format_node)

builder.add_edge(START,              "router")
builder.add_conditional_edges("router", pick_agent, {
    "rag":        "rag_agent",
    "web_search": "web_search_agent",
})
builder.add_edge("rag_agent",        "formatter")
builder.add_edge("web_search_agent", "formatter")
builder.add_edge("formatter",        END)

graph = builder.compile()


# These are the public function

def run(question: str) -> dict:
    logger.info("New question received: {q}", q=question)  
    return graph.invoke({
        "question": question,
        "route": "",
        "answer": "",
        "sources": [],
        "answered_from_documents": False,
        "agent_used": "",
    })


if __name__ == "__main__":
    logger.info("Multi-agent system starting up") 
    print("Multi-agent system ready.")
    print("Upload PDFs via your RAG API first if you want document answers.")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            logger.info("User exited the session")  
            break
        run(question)