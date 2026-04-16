import requests

BASE = "http://localhost:8000/api/v1"

# ── Test 1: Health ─────────────────────────────────────────────
print("TEST 1 — Health")
r = requests.get(f"{BASE}/health")
print(r.status_code, r.json())

# ── Test 2: Ingest ─────────────────────────────────────────────
print("\nTEST 2 — Ingest")
r = requests.post(f"{BASE}/ingest", json={
    "repo_url": "https://github.com/tiangolo/fastapi"
})
print(r.status_code, r.json())

# ── Test 3: Ask ────────────────────────────────────────────────
print("\nTEST 3 — Ask")
r = requests.post(f"{BASE}/ask", json={
    "repo_name": "tiangolo_fastapi",
    "question": "How does dependency injection work?",
    "history": []
})
print(r.status_code, r.json())

# ── Test 4: Summarize ──────────────────────────────────────────
print("\nTEST 4 — Summarize")
r = requests.post(f"{BASE}/summarize", json={
    "repo_name": "tiangolo_fastapi"
})
print(r.status_code, r.json())