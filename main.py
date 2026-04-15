import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from agent import run_agent

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LangGraph Research Agent API starting up...")
    yield
    logger.info("LangGraph Research Agent API shutting down.")


app = FastAPI(
    title="LangGraph Research Agent",
    description=(
        "An agentic workflow using LangGraph that decides whether to search "
        "the web or answer directly, then generates a final response."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Schemas ----------

class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    used_search: bool
    search_results_preview: str | None


# ---------- Routes ----------

@app.get("/health")
async def health():
    """Health check."""
    return {"status": "ok", "agent": "LangGraph Research Agent"}


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    """
    Submit a question to the agent.
    The agent will:
    1. Decide if a web search is needed
    2. Search the web if required (DuckDuckGo, no API key needed)
    3. Generate a final answer using Groq LLaMA 3
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = run_agent(request.question)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
