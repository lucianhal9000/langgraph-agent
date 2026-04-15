import os
import logging
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun

logger = logging.getLogger(__name__)

# ---------- State ----------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    search_results: str
    final_answer: str
    needs_search: bool


# ---------- LLM & Tools ----------

def get_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

search_tool = DuckDuckGoSearchRun()


# ---------- Nodes ----------

def decide_node(state: AgentState) -> AgentState:
    """Decide whether the question needs a web search or can be answered directly."""
    llm = get_llm()
    question = state["question"]

    system = SystemMessage(content=(
        "You are a router. Given a question, decide if it needs a web search "
        "for current/factual information, or if it can be answered from general knowledge.\n"
        "Reply with ONLY one word: 'search' or 'answer'."
    ))
    response = llm.invoke([system, HumanMessage(content=question)])
    decision = response.content.strip().lower()

    needs_search = "search" in decision
    logger.info(f"Decision node: needs_search={needs_search}")

    return {
        **state,
        "needs_search": needs_search,
        "messages": state["messages"] + [response],
    }


def search_node(state: AgentState) -> AgentState:
    """Run a web search and store the results."""
    question = state["question"]
    logger.info(f"Search node: searching for '{question}'")

    try:
        results = search_tool.run(question)
    except Exception as e:
        results = f"Search failed: {str(e)}"
        logger.error(f"Search error: {e}")

    return {
        **state,
        "search_results": results,
    }


def answer_node(state: AgentState) -> AgentState:
    """Generate the final answer using LLM, with or without search results."""
    llm = get_llm()
    question = state["question"]
    search_results = state.get("search_results", "")

    if search_results:
        system = SystemMessage(content=(
            "You are a helpful research assistant. "
            "Answer the question using the search results provided. "
            "Be concise and factual. Cite key points from the results."
        ))
        user_msg = HumanMessage(content=(
            f"Question: {question}\n\n"
            f"Search Results:\n{search_results}\n\n"
            "Please provide a clear, concise answer."
        ))
    else:
        system = SystemMessage(content=(
            "You are a helpful assistant. "
            "Answer the question clearly and concisely from your knowledge."
        ))
        user_msg = HumanMessage(content=question)

    response = llm.invoke([system, user_msg])
    logger.info("Answer node: generated final answer.")

    return {
        **state,
        "final_answer": response.content,
        "messages": state["messages"] + [response],
    }


# ---------- Routing ----------

def route_after_decision(state: AgentState) -> str:
    """Conditional edge: route to search or directly to answer."""
    return "search" if state["needs_search"] else "answer"


# ---------- Build Graph ----------

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("decide", decide_node)
    graph.add_node("search", search_node)
    graph.add_node("answer", answer_node)

    graph.set_entry_point("decide")

    graph.add_conditional_edges(
        "decide",
        route_after_decision,
        {
            "search": "search",
            "answer": "answer",
        },
    )

    graph.add_edge("search", "answer")
    graph.add_edge("answer", END)

    return graph.compile()


# Compiled graph — imported by main.py
agent_graph = build_graph()


def run_agent(question: str) -> dict:
    """Run the agent and return the final answer and metadata."""
    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "search_results": "",
        "final_answer": "",
        "needs_search": False,
    }

    result = agent_graph.invoke(initial_state)

    return {
        "question": question,
        "answer": result["final_answer"],
        "used_search": result["needs_search"],
        "search_results_preview": result["search_results"][:300] if result["search_results"] else None,
    }
