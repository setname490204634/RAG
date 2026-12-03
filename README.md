# Local RAG Project with cross validation

## System design
The system combines a normal conversational chat with an agentic RAG pipeline for questions that require information from internal documents.

```text
User
 ↓
Normal Chat
 ↓
RAG Router
 ├── Normal question → LLM → Answer
 │
 └── Knowledge question
        ↓
   Research Planner
        ↓
   Search Queries
        ↓
   Existing RAG
   (BGE-M3 + Qdrant + Reranker)
        ↓
      Evidence
        ↓
   Claim Builder
        ↓
      Claims
        ↓
         Claim-specific retrieval
         (configurable top-N per claim)
          ↓
   Claim Verification
        (claim-specific evidence)
              ↓
     Verified Claims
            ↓
     Answer Generator
        (claim evidence only)
            ↓
        User Chat
            ↓
           User
```

## Workflow

1. **User Chat**
   Handles the normal conversation with the user.

2. **RAG Router**
   Determines whether the user's question requires information from the document knowledge base. Normal conversational questions bypass RAG.

3. **Research Planner**
   For RAG questions, the LLM creates a research plan containing multiple search queries designed to find the necessary information.

4. **RAG Search**
   Each query is executed through the existing RAG pipeline using BGE-M3, Qdrant, and the reranker. The results are collected as structured evidence.

5. **Claim Builder**
   The LLM receives the original question and the complete initial retrieval evidence (`E1.x`) and creates 2-5 concrete claims that could be used to answer the question. Each claim records the initial evidence IDs supporting it.

6. **Claim-specific retrieval**
   Each generated claim is searched independently. These new results use the `E2.x` ID namespace. The number of results is configurable using `agentic.verification_retrieval_limit` in the config (default: `5`). The original planner retrieval is not passed to verification or answer generation.

7. **Claim Verification**
   The verifier receives only the claim-specific `E2.x` evidence and evaluates whether the claim is:

   * `SUPPORTED`
   * `CONTRADICTED`
   * `PARTIALLY_SUPPORTED`
   * `UNVERIFIED`

8. **Answer Generator**
   The LLM receives the original question, verified claims, and only the claim-specific retrieval evidence. It should only use verified information and that evidence.

9. **User Chat**
   The generated answer is returned to the normal chat layer and presented to the user.

## Key Principle

The LLM should not directly answer legal or knowledge-based questions from its own memory.

Instead, the system follows:

```text
Question
   ↓
Research
   ↓
Evidence
   ↓
Claims
   ↓
Verification
   ↓
Verified Claims
   ↓
Answer
```

This provides better reliability and traceability because every important claim can be connected back to the original document, page, section, and other available source metadata.

## Architecture

The system uses a single local Qwen model (Qwen3-8B-GGUF) for the different reasoning roles, with different prompts for each role. Retrieval remains handled by the specialized RAG components.

```text
                 Local Qwen
                     │
       ┌─────────────┼──────────────┐
       ↓             ↓              ↓
    Router        Planner        Verifier
       │             │              │
       └─────────────┼──────────────┘
                     ↓
              Answer Generator

          Retrieval Layer
       ┌─────────────────────┐
       │ BGE-M3              │
       │ Qdrant              │
       │ BGE Reranker        │
       └─────────────────────┘
```

The architecture is modular, so individual components such as the planner, verifier, prompts, or retrieval strategy can be improved independently without replacing the entire RAG system.

## Run the Chat Application

The project has a FastAPI backend and a Vite React frontend. The easiest way to start both is with the `rungui` command.

### 1. Prepare the environment

From the repository root:

```powershell
conda env create -f environment.yml
conda activate rag
python -m pip install -e .
```

If the `rag` environment already exists, use only:

```powershell
conda activate rag
python -m pip install -e .
```

The application reads its profiles from [config/app_config.json](config/app_config.json). The default `local` profile expects Qdrant at `http://localhost:6333` and the configured local LLM server.

### 2. Start Qdrant

```powershell
docker compose up -d qdrant
```

### 3. Load documents

Load the documents into Qdrant before asking knowledge-base questions:

```powershell
python src/main.py load
```

### 4. Start the chat GUI

From the repository root, run:

```powershell
python src/main.py rungui
```

This command starts the FastAPI backend, starts the Vite frontend on an available port, opens the chat GUI in your browser, and stops the processes when you press `Ctrl+C`.

The API health check is available at <http://127.0.0.1:8000/health>.

### 5. Start the services manually

For development, you can also run the backend and frontend separately in two PowerShell terminals.

#### Backend

In the repository root, start the API on port `8000`:

```powershell
python -m uvicorn rag.api:app --app-dir src --host 127.0.0.1 --port 8000
```

#### Frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite, normally <http://127.0.0.1:5173/>. If that port is already in use, Vite selects another port. The frontend uses `http://localhost:8000` by default; set `VITE_API_URL` in `frontend/.env` to use a different API URL.

The chat interface stores conversations through the backend. RAG and verification settings are sent with every message as `auto`, `on`, or `off`.


## MCP Server (Claude Code / Claude Desktop)

The index is exposed as an MCP server with three tools:

| Tool | What it does | Speed |
| --- | --- | --- |
| `search_documents(query, limit=5, filename, language, doc_set)` | BGE-M3 + Qdrant + reranker, returns chunks with source/page/section/chunk_index | ~0.3 s (after warm-up) |
| `list_documents()` | Indexed files with chunk count, language and document set | <1 s |
| `read_document(filename, start_chunk=0, max_chunks=10)` | Consecutive chunks of one file, in document order | <1 s |
| `ask_rag(question, verification="auto", language, doc_set)` | Full local agentic pipeline on Qwen (starts llama.cpp if needed) | ~1 min |

**Claude Code picks it up automatically** from [.mcp.json](.mcp.json): start `claude` in this folder and approve the `rag` server once.
Qdrant is started through `docker compose` if it is not running. Adjust the Python path in `.mcp.json` if your conda env lives elsewhere.

Run it manually:

```powershell
python src/mcp_server.py                          # stdio
python src/mcp_server.py --transport http --port 8765   # http://127.0.0.1:8765/mcp
python src/main.py serve                           # same as the first line
```

To make it available in every Claude Code session (any folder):

```powershell
claude mcp add --scope user rag -- C:/Users/Jakub/miniconda3/envs/rag/python.exe C:/Users/Jakub/Desktop/RAG/RAG/src/mcp_server.py
```

# Tips & Commands

## 1. Start Qdrant

Start the Qdrant service using Docker Compose:

```bash
docker compose up -d qdrant
```

## 2. Initial Document Loading

Run this command before performing your first search or using Agentic Search:

```bash
python src/main.py load
```

This loads and indexes the documents into Qdrant.

## 3. Standard RAG Search

Perform a standard RAG search with a specified result limit:

```bash
python src/main.py search "What are the best rewards for learning?" --limit 5
```

The `--limit` parameter specifies the maximum number of retrieved results.

## 4. Agentic Search

Run Agentic Search with:

```bash
python src/main.py agentic "What are the best rewards for learning?"
```

## 5. Optional: Standalone `llama.cpp` Tester

`myliltester.py` is only a standalone tester and is **not part of Agentic Search**.

It uses its own copy of the `llama.cpp` server startup logic:

```bash
python src/rag/myliltester.py
```

Use this script only when you want to test the `llama.cpp` setup independently.

## 6. Load a Specific File or Directory

You can load either a specific file or an entire directory.

## 7. Persistent Chat Archives

Each new interactive chat is stored automatically under `.rag/chats/chatN/chat.json`.
The number increases for every new chat and is not reused after deletion.

Start a new chat:

```bash
python src/main.py chat --useRAG on --verifyRAG on
```

List saved chats:

```bash
python src/main.py chat-list
```

Resume a chat by folder or file:
* expects the chats to be stored in default location
```bash
python src/main.py chat --load chat1
```

Delete a chat:

```bash
python src/main.py chat-delete chat1
```

The file-based `ChatArchive` API can be used by a GUI:

```python
from rag.agentic_search import ChatArchive

archive = ChatArchive()
chats = archive.list_chats()
chat = archive.load_chat("chat1")
archive.delete_chat("chat1")
```

### Load a directory (or several)

```bash
python src/main.py load ./documents ./documentsStorage
```

Loading is incremental: unchanged files are skipped (by content hash) and a changed file replaces its previous chunks.
Every chunk stores its language (`*.cs.md` / `*.en.md` or detected), its document set (the first folder below
`documents_dir`, e.g. `documents/law-cz/...` -> `law-cz`) and its position in the document.

### Load a specific PDF

```bash
python src/main.py load ./documents/file.pdf
```

## 7. Reset the Collection and Re-index

Reset the current Qdrant collection and recreate it from scratch:

```bash
python src/main.py reset
```

`reset` reloads the given paths (default: `documents_dir`), so pass every folder you want indexed:

```bash
python src/main.py reset ./documents ./documentsStorage
```

> **Warning:** Resetting the collection deletes the currently indexed data from Qdrant.

## 8. Watch Mode

Keep the index in sync with one or more folders (new and changed files are indexed, deleted files are removed):

```bash
python src/main.py watch ./documents ./documentsStorage --interval 5
```

## Language and document sets

`search`, `agentic` and `chat` accept `--lang cs|en` and `--doc-set NAME`. The GUI has the same selectors.
Without `--lang`, the answer is written in the language of the question and evidence in that language is preferred
(falling back to all languages when nothing matches).

```bash
python src/main.py agentic "Co je BIA?" --lang cs --doc-set documentsStorage
```

## Local LLM settings

The `llm` section of the profile holds the llama.cpp path, model path, context size (`16384`), extra server
arguments (flash attention + q8 KV cache) and `no_thinking_roles`: the pipeline roles that run without Qwen3's
reasoning block and with grammar-constrained JSON. The `agentic` section holds retrieval limits and
`max_evidence_chars` (evidence budget per prompt). Settings that affect the server only apply when llama.cpp is
(re)started.

## 9. Use a Different Configuration Profile

You can specify a different configuration profile using the `--profile` option.

For example:

```bash
python src/main.py --profile docker search "How does it work?"
```

The available profiles and their configuration are defined in the project's configuration files.

## 10. Debug Modes

Debugging is configured in:

```text
config/app_config.json
```

Debug settings are defined separately for each configuration profile.

### Enable debugging

Set:

```json
"debug": {
  "enabled": true
}
```

When `enabled` is set to `true`, debugging is enabled globally.

### Debug groups

Individual debug groups can also be enabled separately:

| Group           | Description                                             |
| --------------- | ------------------------------------------------------- |
| `agentic`       | Router, planner, claims, verification, and final answer |
| `retrieval`     | Search queries, result counts, and evidence             |
| `llm`           | LLM requests and responses                              |
| `serialization` | JSON parsing                                            |

For example, to enable debugging for the `local` profile, set:

```json
"debug": {
  "enabled": true,
  "groups": {
    "agentic": true,
    "retrieval": true
  }
}
```

This enables general debugging as well as detailed logs for Agentic Search and retrieval.

## 12. Run Tests

Run the complete test suite with:

```bash
python -m pytest -q
```

The `-q` option enables quiet output, showing a more concise test report.
