# 🚀 RepoAI — AI-Powered GitHub Repository Analyzer

> Ask questions about any GitHub repository — get intelligent, source-backed answers.

---

## 🧠 Overview

**RepoAI** is an AI-powered system that transforms any GitHub repository into a searchable knowledge base using **Retrieval-Augmented Generation (RAG)**.

It ingests codebases, converts them into semantic embeddings using a fine-tuned transformer model, stores them in a vector database, and allows developers to query the code using natural language.

---

## ⚡ Features

* 🔍 **Semantic Code Search** — Understand code beyond keywords
* 🧠 **AI-Powered Q&A** — Ask questions about any repo
* 📦 **Vector Database (ChromaDB)** — Efficient similarity search
* 🤖 **LLM Integration (Groq)** — Fast and accurate responses
* 📚 **Source Grounding** — Answers include file paths & line references
* 🧩 **Code Chunking (AST-based)** — Smart parsing of functions & classes
* ⚙️ **FastAPI Backend** — Scalable API system

---

## 🏗️ Architecture

```
GitHub Repo
    ↓
Clone + Parse (AST)
    ↓
Chunking
    ↓
Embeddings (Fine-tuned model)
    ↓
ChromaDB (Vector Store)
    ↓
Query → Retrieval
    ↓
LLM (Groq)
    ↓
Answer + Sources
```

---

## 🛠️ Tech Stack

* **Backend:** FastAPI
* **Embeddings:** Sentence Transformers (fine-tuned)
* **Vector DB:** ChromaDB
* **LLM:** Groq (LLaMA 3.3)
* **Language:** Python

---

## 🚀 Getting Started

### 1️⃣ Clone the repo

```bash
git clone https://github.com/Sirohi0/repo-ai.git
cd repo-ai
```

### 2️⃣ Create virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run server

```bash
cd backend
uvicorn app.main:app --reload
```

---

## 📡 API Endpoints

### 🔹 Health Check

```
GET /api/v1/health
```

### 🔹 Ingest Repository

```
POST /api/v1/ingest
```

```json
{
  "repo_url": "https://github.com/tiangolo/fastapi"
}
```

### 🔹 Ask Questions

```
POST /api/v1/ask
```

```json
{
  "repo_name": "repo_id",
  "question": "How does routing work?"
}
```

### 🔹 Summarize Repo

```
POST /api/v1/summarize
```

---

## 💡 Example

**Question:**

> How does FastAPI routing work?

**Answer:**

* Uses `APIRouter` to define routes
* `include_router()` mounts routes with prefixes
* Supports modular architecture

📍 Source: `fastapi/applications.py`

---

## 🎯 Use Cases

* 📖 Understand large codebases quickly
* 🧑‍💻 Developer onboarding
* 🔍 Code exploration & debugging
* 🧠 AI-powered documentation

---

## 📌 Future Improvements

* 🌐 Frontend UI (React)
* 🐞 Bug detection module
* 🔎 Function-level explanations
* 📊 Code analytics

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork and improve.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Sanchit Sirohi**

---

## ⭐ If you like this project

Give it a star ⭐ — it helps a lot!
