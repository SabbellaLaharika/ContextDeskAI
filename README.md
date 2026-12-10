# Context-Aware IT Helpdesk Agent with Token Budgets & Pinned Memory

A production-grade conversational IT Helpdesk AI Agent API built with **FastAPI**, **tiktoken**, and **Docker**. The agent solves the "context amnesia" problem in long conversations through **explicit context engineering**:

1. **Pinned Memory (`pinned`)**: Permanent key-value facts (like Ticket IDs matching `IT-XXXX`) that bypass token eviction policies.
2. **Rolling Window (`recent`)**: Conversation message history managed via exact Byte-Pair Encoding (`cl100k_base` / `tiktoken`) with First-In-First-Out (FIFO) eviction when total tokens exceed `TOKEN_BUDGET_LIMIT`.
3. **Dynamic Topic Tracking (`active_topic`)**: Real-time semantic topic categorization (`general`, `ticket_inquiry`, `wifi_support`).
4. **State Observability & File Persistence**: Explicit JSON dumps to `./logs/context_{session_id}.json` after every turn.
5. **Atomic Transactional Error Handling**: Upstream LLM failures trigger HTTP 500 without corrupting or mutating conversation state on disk.

---

## 🎥 Project Demo

[![Watch the ContextDeskAI Demo on YouTube](https://img.youtube.com/vi/xyVI5-uJwlo/maxresdefault.jpg)](https://youtu.be/xyVI5-uJwlo)

---

## 🧠 Why Explicit Context Engineering? (The Problem & Solution)

In long-running AI helpdesk conversations, naive chat histories either **exceed the LLM's context window** or **silently drop early turns**, causing **context amnesia** (forgetting a user's ticket ID mid-conversation).

<p align="center">
  <img src="docs/images/token_eviction_pinned_memory.jpg" alt="How Pinned Memory Solves Context Amnesia Under Token Budgets" width="850" />
  <br />
  <em>Figure 1: Pinned memory preserves critical ticket IDs even when older turns are evicted from the rolling window.</em>
</p>

`ContextDeskAI` separates conversation state into three explicit layers:
1. **Pinned Memory (`pinned.ticket_id`)** — Critical facts (`IT-XXXX` ticket IDs) are extracted via regex and permanently injected into the system prompt, bypassing token eviction.
2. **Rolling Window (`recent`)** — Conversational turns are measured with `tiktoken` (`cl100k_base`) and pruned via strict **FIFO** whenever `total_recent_tokens` exceeds `TOKEN_BUDGET_LIMIT`.
3. **Dynamic Topic Tracking (`active_topic`)** — Real-time semantic keyword classification tracks topic shifts (`general` → `ticket_inquiry` → `wifi_support` → `password_reset`, etc.).

> **Real-World Use Case:** In an enterprise or campus IT helpdesk, a user often opens a chat with their ticket ID (`IT-9921`), switches to troubleshooting an urgent WiFi or VPN drop for several turns, and then returns to ask *"What's the status of my ticket?"* Pinned memory guarantees the agent remembers `IT-9921` even after the earlier turn is evicted from the rolling window.

---

## 🏗️ Architecture & Pipeline

<p align="center">
  <img src="docs/images/context_architecture.jpg" alt="ContextDeskAI Architecture" width="850" />
  <br />
  <em>Figure 2: End-to-end request pipeline with atomic staging, tiktoken FIFO eviction, and dual-outcome persistence.</em>
</p>

<details>
<summary>View Interactive Mermaid System Workflow Diagram</summary>

```mermaid
flowchart TD
    subgraph ContextEngine ["Context Engine"]
        Router["FastAPI API Router"]
        Hydrate["Hydrate State from Memory / JSON"]
        Extractor["Topic & Ticket ID Extractor (IT-XXXX)"]
        Pinned["pinned.ticket_id & active_topic"]
        Eviction["tiktoken Eviction Engine (FIFO)"]
        PromptBuilder["System Prompt Builder"]

        Router -->|"2. Load Session State"| Hydrate
        Hydrate -->|"3. Extract Entities & Topic"| Extractor
        Extractor -->|"4. Update Pinned Facts"| Pinned
        Extractor -->|"5. Token Budget Check"| Eviction
        Eviction -->|"6. Prune Recent History"| PromptBuilder
    end

    LLM["Upstream LLM (OpenAI API)"]
    Rollback["Atomic Rollback (HTTP 500 & State Preserved)"]
    Persist["Persist to ./logs/context_session_id.json"]
    Client["Client / Evaluation Script"]

    PromptBuilder -->|"7. Generate Response"| LLM
    LLM -->|"Failure: Raise Exception"| Rollback
    LLM -->|"Success: Return Reply"| Persist

    Rollback -->|"HTTP 500 Error"| Client
    Persist -->|"8. HTTP 200 OK"| Client
    Client -->|"1. POST /v1/chat"| Router

    classDef api fill:#0284c7,stroke:#38bdf8,color:#ffffff,stroke-width:2px
    classDef engine fill:#4f46e5,stroke:#818cf8,color:#ffffff,stroke-width:1.5px
    classDef llm fill:#7c3aed,stroke:#c084fc,color:#ffffff,stroke-width:2px
    classDef success fill:#059669,stroke:#34d399,color:#ffffff,stroke-width:2px
    classDef error fill:#dc2626,stroke:#f87171,color:#ffffff,stroke-width:2px

    class Client,Router api
    class Hydrate,Extractor,Pinned,Eviction,PromptBuilder engine
    class LLM llm
    class Persist success
    class Rollback error
```

</details>

### Request Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Client as Client / Eval Script
    participant API as FastAPI Router
    participant Engine as Context Engine
    participant Evictor as Token Budget (tiktoken)
    participant LLM as OpenAI LLM API
    participant Disk as Local File Storage

    Client->>API: POST /v1/chat {session_id, message}
    API->>Engine: load_context(session_id)
    Engine-->>API: AgentContext object
    API->>Engine: extract_ticket_id & infer_active_topic
    Note over API,Engine: Ticket ID (e.g. IT-9921) saved to pinned.ticket_id
    API->>Evictor: apply_token_budget(recent, TOKEN_BUDGET_LIMIT)
    Evictor-->>API: pruned_recent history (FIFO eviction)
    API->>LLM: generate_llm_response(SystemPrompt + Pinned + Recent)
    alt Upstream LLM Success
        LLM-->>API: Generated response text
        API->>Engine: Commit assistant reply & re-prune
        API->>Disk: save_context() -> write ./logs/context_session_id.json
        API-->>Client: HTTP 200 OK {response, active_topic}
    else Upstream LLM Failure
        LLM--xAPI: Error / Timeout / Bad API Key
        Note over API,Disk: State mutation rolled back. Disk state uncorrupted.
        API-->>Client: HTTP 500 Internal Server Error
    end
```


---

## 🛡️ Atomic Context Staging & Error Rollback

If an upstream LLM call fails (e.g., network timeout or invalid API key), the user's failed message must **never** corrupt the session history or disk log. `src/api.py` stages all mutations in an in-memory copy (`staged_context`) and only commits to `SESSION_STORE` and `./logs/context_{session_id}.json` after the LLM responds successfully.

<p align="center">
  <img src="docs/images/atomic_rollback_flow.jpg" alt="Atomic Context Staging and Error Rollback" width="850" />
  <br />
  <em>Figure 3: Atomic staging ensures upstream LLM failures return HTTP 500 without corrupting session state or disk logs.</em>
</p>

---

## 📁 Project Structure

```text
ContextDeskAI/
├── src/
│   ├── api.py              # FastAPI routes, request validation, & atomic staging/rollback
│   ├── context_engine.py   # AgentContext Pydantic models, SESSION_STORE, & JSON persistence
│   ├── extractor.py        # Regex IT-XXXX extraction, 80-char window filter, & topic inference
│   ├── token_budget.py     # tiktoken (cl100k_base) token counting & FIFO eviction
│   ├── llm_client.py       # Dynamic system prompt builder, OpenAI/Groq routing, & mock fallback
│   └── static/index.html   # Interactive real-time debugging Web UI
├── tests/
│   ├── test_api.py         # Endpoint, schema, 404, & HTTP 500 rollback tests
│   ├── test_eviction.py    # FIFO token budget enforcement tests
│   └── test_extraction.py  # Regex ticket extraction & topic classification tests
├── docs/images/            # Architecture & concept diagrams for documentation
├── eval_5_turns.py         # Standalone 5-turn eviction + pinned memory verification script
├── docker-compose.yml      # One-command containerized deployment (port 8000, ./logs volume)
├── Dockerfile              # Python 3.12 container image definition
├── .env.example            # Environment variable template (TOKEN_BUDGET_LIMIT, API keys)
└── requirements.txt        # FastAPI, Uvicorn, Pydantic, tiktoken, OpenAI, dotenv, requests
```

---

## 📋 API Reference

### 1. `POST /v1/chat`
Conversational chat endpoint.

* **Request Body:**
  ```json
  {
    "session_id": "session_123",
    "message": "My ticket is IT-9921."
  }
  ```
* **Response (200 OK):**
  ```json
  {
    "response": "I have checked your ticket IT-9921...",
    "active_topic": "ticket_inquiry"
  }
  ```

### 2. `GET /v1/context/{session_id}`
Retrieves current context JSON for a session.

* **Response (200 OK):**
  ```json
  {
    "session_id": "session_123",
    "active_topic": "ticket_inquiry",
    "pinned": {
      "ticket_id": "IT-9921"
    },
    "recent": [
      { "role": "user", "content": "My ticket is IT-9921." },
      { "role": "assistant", "content": "I have checked your ticket IT-9921..." }
    ],
    "total_recent_tokens": 42
  }
  ```
* **Response (404 Not Found):** If `session_id` does not exist.

### 3. `GET /health`
Health check endpoint.

* **Response (200 OK):** `{"status": "ok"}`

---

## 🚀 One-Command Docker Setup

Start the service using Docker Compose:

```bash
docker-compose up -d
```

Verify health check:
```bash
curl http://localhost:8000/health
```

---

## 🧪 Running Automated Tests & 5-Turn Evaluation

### Run Unit & Integration Test Suite:
```bash
python -m pytest
```

### Run 5-Turn Context Engineering Script:
```bash
python eval_5_turns.py
```

The script verifies:
1. Turn 1 greeting (`active_topic` generic).
2. Turn 2 ticket ID entry (`IT-9921` -> `pinned.ticket_id`).
3. Turn 3 WiFi issue (forces token eviction of Turn 2 from `recent` rolling window).
4. Turn 4 WiFi troubleshooting steps.
5. Turn 5 ticket status query (proves agent remembers `IT-9921` via `pinned` memory despite eviction).

---

## ⚙️ Environment Variables

Copy `.env.example` to `.env`:

```env
TOKEN_BUDGET_LIMIT=4000
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

---

## ⚖️ Design Decisions & Trade-offs

| Decision | Why We Chose It | Trade-off Considered |
| :--- | :--- | :--- |
| **Strict FIFO Eviction (`tiktoken`)** vs. LLM Summarization | Deterministic, zero extra API latency/cost, and preserves exact `user`/`assistant` message boundaries. | Old conversational nuance is dropped once evicted, so critical facts must be explicitly pinned. |
| **Atomic In-Memory Staging** vs. Direct Mutation | Guarantees an upstream LLM failure (`HTTP 500`) never leaves orphaned user turns in `SESSION_STORE` or `./logs/`. | Slight memory overhead of copying `recent` per request, negligible at typical chat window sizes. |
| **80-Char Window Filter** on Assistant Replies | Prevents false-positive pinning when the LLM mentions example IDs (e.g., `"for example, IT-1234"`). | Relies on localized phrasing heuristics (`"created"`, `"issued"`) rather than a second LLM extraction call. |
| **Deterministic Ticket Append Fallback** | Ensures `100%` reliability when the user asks about ticket status, even if the upstream LLM drifts from the system prompt. | Appends a standardized `(Referencing Ticket ID: ...)` suffix only when the LLM omits the pinned ID. |

---

## 🔭 Limitations & Future Scope

* **Distributed State Hydration:** Replace the single-process `SESSION_STORE` dictionary and synchronous JSON disk writes with **Redis / Redis JSON** and asynchronous background logging for multi-worker concurrency.
* **Structured Entity & Topic Extraction:** Upgrade keyword/regex heuristics to **OpenAI Function Calling / Structured Outputs** to support multi-entity domains (e.g., pinning user OS, department, and priority alongside `ticket_id`).
* **Observability & Telemetry:** Add **OpenTelemetry** tracing to monitor per-turn `tiktoken` budget utilization, eviction frequency, and upstream LLM latency.
