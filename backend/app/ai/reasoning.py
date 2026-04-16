"""
reasoning.py

The RAG pipeline — retrieves relevant chunks and sends them
to the LLM to generate answers.

Flow:
  question → embed → search ChromaDB → build prompt → LLM → answer
"""

from app.embeddings.embedder import embed_text
from app.embeddings.vector_store import search
from app.ai.prompt_templates import (
    question_answer_prompt,
    repo_summary_prompt,
    code_review_prompt,
    explain_function_prompt,
    bug_analysis_prompt,
)
from app.config import get_settings
from app.utils.logger import logger


TOP_K = 5  # number of chunks to retrieve per query


def ask(repo_id: str, question: str, history: list[dict] = None) -> dict:
    """
    Main entry point — answer a question about a repo.

    Args:
        repo_id:  the repo ID from clone_repo()
        question: natural language question from the user
        history:  optional list of previous messages for multi-turn chat

    Returns:
        dict with answer, sources, and metadata
    """
    logger.info(f"Question received for repo '{repo_id}': {question}")

    # Step 1 — embed the question
    query_vector = embed_text(question)

    # Step 2 — retrieve relevant chunks
    chunks = search(repo_id, query_vector, top_k=TOP_K)
    logger.info(f"Retrieved {len(chunks)} chunks")

    if not chunks:
        return {
            "answer": "I couldn't find relevant code for your question. Try rephrasing or make sure the repo is fully ingested.",
            "sources": [],
            "question": question,
        }

    # Step 3 — build prompt
    prompt = question_answer_prompt(chunks, question)

    # Step 4 — call LLM
    answer = _call_llm(prompt, history or [])

    # Step 5 — build response with sources
    sources = _extract_sources(chunks)

    return {
        "answer":   answer,
        "sources":  sources,
        "question": question,
        "chunks_used": len(chunks),
    }


def summarize_repo(repo_id: str) -> dict:
    """Generate a summary of what a repository does."""
    logger.info(f"Summarizing repo '{repo_id}'")

    # For summary, retrieve chunks with a broad query
    query_vector = embed_text("main application entry point overview architecture")
    chunks = search(repo_id, query_vector, top_k=8)

    prompt = repo_summary_prompt(chunks, repo_id)
    summary = _call_llm(prompt, [])

    return {
        "summary": summary,
        "repo_id": repo_id,
        "sources": _extract_sources(chunks),
    }


def review_code(repo_id: str, focus: str = "general") -> dict:
    """Run a code review on the most relevant parts of a repo."""
    logger.info(f"Code review for repo '{repo_id}', focus: {focus}")

    focus_queries = {
        "general":     "functions classes main logic",
        "security":    "authentication authorization input validation password token",
        "performance": "loops database queries caching computation",
        "style":       "functions classes documentation naming",
    }
    query = focus_queries.get(focus, focus_queries["general"])
    query_vector = embed_text(query)
    chunks = search(repo_id, query_vector, top_k=6)

    prompt = code_review_prompt(chunks, focus)
    review = _call_llm(prompt, [])

    return {
        "review":  review,
        "focus":   focus,
        "sources": _extract_sources(chunks),
    }


def explain_function(repo_id: str, function_name: str) -> dict:
    """Explain what a specific function does."""
    logger.info(f"Explaining function '{function_name}' in repo '{repo_id}'")

    query_vector = embed_text(f"function {function_name}")
    chunks = search(repo_id, query_vector, top_k=3)

    prompt = explain_function_prompt(chunks, function_name)
    explanation = _call_llm(prompt, [])

    return {
        "explanation": explanation,
        "function":    function_name,
        "sources":     _extract_sources(chunks),
    }


def analyze_bug(repo_id: str, description: str) -> dict:
    """Help debug an issue in a repo."""
    logger.info(f"Bug analysis for repo '{repo_id}': {description}")

    query_vector = embed_text(description)
    chunks = search(repo_id, query_vector, top_k=5)

    prompt = bug_analysis_prompt(chunks, description)
    analysis = _call_llm(prompt, [])

    return {
        "analysis":    analysis,
        "description": description,
        "sources":     _extract_sources(chunks),
    }


# ── LLM Caller ────────────────────────────────────────────────────────────────

def _call_llm(prompt: str, history: list[dict]) -> str:
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "openai":
        return _call_openai(prompt, history, settings)
    elif provider == "anthropic":
        return _call_anthropic(prompt, history, settings)
    elif provider == "groq":
        return _call_groq(prompt, history, settings)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
    
def _call_groq(prompt: str, history: list[dict], settings) -> str:
    """Call Groq API — free, fast, OpenAI-compatible."""
    try:
        from groq import Groq
        client = Groq(api_key=settings.groq_api_key)

        messages = _build_messages(prompt, history)

        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.2,
            max_tokens=1500,
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"Groq call failed: {e}")
        return f"LLM call failed: {str(e)}"


def _call_openai(prompt: str, history: list[dict], settings) -> str:
    """Call OpenAI API."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)

        messages = _build_messages(prompt, history)

        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.2,  # low temp for factual code answers
            max_tokens=1500,
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"OpenAI call failed: {e}")
        return f"LLM call failed: {str(e)}"


def _call_anthropic(prompt: str, history: list[dict], settings) -> str:
    """Call Anthropic (Claude) API."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

        messages = _build_messages(prompt, history)

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1500,
            messages=messages,
        )
        return response.content[0].text

    except Exception as e:
        logger.error(f"Anthropic call failed: {e}")
        return f"LLM call failed: {str(e)}"


def _build_messages(prompt: str, history: list[dict]) -> list[dict]:
    """
    Build the messages array for the LLM call.
    Includes conversation history for multi-turn chat.
    """
    messages = []

    # Add conversation history
    for msg in history[-6:]:  # keep last 6 messages to stay within context
        messages.append({
            "role":    msg["role"],
            "content": msg["content"],
        })

    # Add current prompt
    messages.append({
        "role":    "user",
        "content": prompt,
    })

    return messages


def _extract_sources(chunks: list[dict]) -> list[dict]:
    """Extract clean source references from chunks for the response."""
    sources = []
    seen = set()

    for chunk in chunks:
        file_path = str(chunk.get("file", ""))
        name      = chunk.get("name", "")
        key       = f"{file_path}:{name}"

        if key not in seen:
            seen.add(key)
            sources.append({
                "file":       file_path,
                "name":       name,
                "start_line": chunk.get("start_line"),
                "end_line":   chunk.get("end_line"),
                "score":      chunk.get("score"),
            })

    return sources