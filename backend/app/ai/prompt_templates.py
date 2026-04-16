"""
prompt_templates.py

Prompt templates for every task type Repo AI supports.
Each template is designed to get the best possible response
from the LLM given retrieved code chunks as context.
"""


def repo_summary_prompt(chunks: list[dict], repo_id: str) -> str:
    """
    Generate a prompt to summarize what a repository does.
    Uses chunks from README, main files, and entry points.
    """
    context = _format_chunks(chunks)
    return f"""You are an expert software engineer analyzing a code repository.

Based on the following code chunks from the repository '{repo_id}', provide a clear and concise summary covering:
1. What this project does (1-2 sentences)
2. Main components and their responsibilities
3. Tech stack and key dependencies
4. Who would use this and why

CODE CHUNKS:
{context}

Provide a structured, developer-friendly summary. Be specific — mention actual function names, classes, and patterns you see in the code."""


def question_answer_prompt(chunks: list[dict], question: str) -> str:
    context = _format_chunks(chunks)

    return f"""You are an expert software engineer with deep knowledge of this codebase.

A developer has asked the following question:
"{question}"

Answer based ONLY on the following retrieved code chunks. If the answer isn't clearly present in the chunks, say so honestly rather than guessing.

RETRIEVED CODE CHUNKS:
{context}

Instructions:
- Answer clearly and concisely
- Explain in simple terms (assume the user is a beginner)
- Use bullet points where helpful
- Answer the question directly and specifically
- Reference file paths concisely (e.g., "fastapi/applications.py", not full local paths)
- Do NOT include system paths like "data/repos/..."
- If you see relevant code patterns, explain what they do
- If multiple chunks are relevant, synthesize them into a coherent answer
- Start your answer with a 1-line summary, then explain.
- Do NOT hallucinate or assume anything outside the provided context
- Keep your answer structured and easy to read
"""


def code_review_prompt(chunks: list[dict], focus: str = "general") -> str:
    """
    Generate a prompt for code review.
    Focus can be: general, security, performance, style
    """
    context = _format_chunks(chunks)
    focus_instructions = {
        "general":     "bugs, code smells, maintainability issues, and improvement opportunities",
        "security":    "security vulnerabilities, injection risks, authentication flaws, and unsafe practices",
        "performance": "performance bottlenecks, inefficient algorithms, unnecessary computations, and optimization opportunities",
        "style":       "code style, naming conventions, documentation gaps, and readability issues",
    }
    focus_text = focus_instructions.get(focus, focus_instructions["general"])

    return f"""You are a senior software engineer conducting a code review.

Review the following code chunks focusing on {focus_text}.

CODE CHUNKS:
{context}

For each issue found:
- State the issue clearly
- Reference the specific function/file
- Explain why it's a problem
- Suggest a concrete fix

Format your review as a structured list, ordered by severity (critical → minor)."""


def explain_function_prompt(chunks: list[dict], function_name: str) -> str:
    """
    Generate a prompt to explain what a specific function does.
    """
    context = _format_chunks(chunks)
    return f"""You are an expert software engineer explaining code to a developer.

Explain the function '{function_name}' based on the following code:

{context}

Your explanation should cover:
1. What this function does in plain English
2. Its inputs (parameters) and what they represent
3. Its output and what it returns
4. Any important side effects or dependencies
5. A simple example of how it would be called

Make your explanation clear enough for a junior developer to understand."""


def bug_analysis_prompt(chunks: list[dict], description: str) -> str:
    """
    Generate a prompt to help debug an issue.
    """
    context = _format_chunks(chunks)
    return f"""You are an expert debugger analyzing a potential bug.

Bug description: "{description}"

Analyze the following code chunks for the root cause:

{context}

Provide:
1. Most likely root cause based on the code
2. The specific lines or functions involved
3. Why this causes the described behavior
4. A concrete fix with example code
5. How to prevent this class of bug in future"""


def _format_chunks(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a clean context block for the LLM.
    Each chunk includes file path, line numbers, and content.
    """
    if not chunks:
        return "No relevant code chunks found."

    formatted = []
    for i, chunk in enumerate(chunks, 1):
        file_path = chunk.get("file", "unknown")
        start     = chunk.get("start_line", "?")
        end       = chunk.get("end_line", "?")
        name      = chunk.get("name", "unknown")
        score     = chunk.get("score", 0)
        content   = chunk.get("content", "")

        formatted.append(
            f"--- Chunk {i}: {name} ---\n"
            f"File: {file_path} (lines {start}-{end}) | Relevance: {score:.3f}\n"
            f"{content}\n"
        )

    return "\n".join(formatted)