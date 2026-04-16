from app.ai.reasoning import ask, summarize_repo

# We'll use the test_repo we already have in ChromaDB from Phase 3
# It only has 2 chunks so answers will be limited — that's fine for testing

# Test 1 — ask a question
print("TEST 1 — Ask a question")
print("=" * 50)
result = ask("test_repo", "how does authentication work?")
print("Answer:", result["answer"])
print("Sources:", result["sources"])
print("Chunks used:", result["chunks_used"])

# Test 2 — summarize
print("\nTEST 2 — Summarize repo")
print("=" * 50)
summary = summarize_repo("test_repo")
print("Summary:", summary["summary"])