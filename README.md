# LangGraph Research Agent

An agentic workflow built with **LangGraph**, **FastAPI**, and **Groq (LLaMA 3)** that intelligently decides whether to search the web or answer directly.

## Architecture

```
User Question
      │
      ▼
 [decide node] ── needs search? ──► [search node] ── DuckDuckGo
      │                                    │
      │ no search needed                   │
      ▼                                    ▼
 [answer node] ◄────────────────────────────
      │
      ▼
 Final Answer
```

## LangGraph Concepts Demonstrated

- **StateGraph** — immutable state passed between nodes
- **Nodes** — `decide`, `search`, `answer`
- **Conditional routing** — routes to `search` or `answer` based on LLM decision
- **Agentic loop** — agent reasons before acting
- **add_messages** — proper message accumulation pattern

## Endpoints

| Method | Route    | Description                        |
|--------|----------|------------------------------------|
| GET    | `/health`| Health check                       |
| POST   | `/ask`   | Submit a question to the agent     |

## Stack

- **LangGraph** — agentic state machine
- **FastAPI** — async REST backend
- **Groq API** — free LLaMA 3 inference
- **DuckDuckGo Search** — free web search, no API key needed
- **LangChain Core** — messages, prompts, runnables

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/lucianhal9000/langgraph-agent.git
cd langgraph-agent

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
cp env.example .env
# Edit .env and paste your key from https://console.groq.com

# 5. Run the server
python -m uvicorn main:app --reload
```

Open `http://localhost:8000/docs` for the interactive API explorer.

## Example

### Request
```json
POST /ask
{
  "question": "What is LangGraph used for?"
}
```

### Response
```json
{
  "question": "What is LangGraph used for?",
  "answer": "LangGraph is used for building stateful, multi-step agentic workflows...",
  "used_search": false,
  "search_results_preview": null
}
```

### With web search triggered
```json
POST /ask
{
  "question": "What is the latest version of Python?"
}
```
```json
{
  "question": "What is the latest version of Python?",
  "answer": "As of 2025, the latest stable version of Python is...",
  "used_search": true,
  "search_results_preview": "Python 3.13 was released..."
}
```
