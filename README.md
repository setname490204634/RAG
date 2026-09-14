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
   Each generated claim is searched independently. These new results use the `E2.x` ID namespace. The number of results is configurable using `verification_retrieval_limit` (default: `2`). The original planner retrieval is not passed to verification or answer generation.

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

```bash
python src/main.py chat --load .rag/chats/chat1
python src/main.py chat --load .rag/chats/chat1/chat.json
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

### Load a directory

```bash
python src/main.py load ./documents
```

### Load a specific PDF

```bash
python src/main.py load ./documents/file.pdf
```

## 7. Reset the Collection and Re-index

Reset the current Qdrant collection and recreate it from scratch:

```bash
python src/main.py reset
```

After resetting, load the documents again:

```bash
python src/main.py load
```

> **Warning:** Resetting the collection deletes the currently indexed data from Qdrant.

## 8. Watch Mode

Start Watch Mode with a 5-second polling interval:

```bash
python src/main.py watch --interval 5
```

Watch Mode monitors the configured documents and can be used to automatically detect changes.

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
