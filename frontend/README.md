# RAG Chat Frontend

This is the Phase 1 React chat client. It expects a REST API at `VITE_API_URL` (default: `http://localhost:8000`) with these endpoints:

- `GET /api/conversations`
- `POST /api/conversations`
- `GET /api/conversations/{id}`
- `PATCH /api/conversations/{id}`
- `DELETE /api/conversations/{id}`
- `GET /api/conversations/{id}/messages`
- `POST /api/conversations/{id}/messages`

Message requests always include `content`, `rag_mode`, and `verification_mode`. Start the Python API before sending messages.

```powershell
# terminal 1, from the repository root
C:/Users/Jakub/miniconda3/envs/rag/python.exe -m uvicorn rag.api:app --app-dir src --host 127.0.0.1 --port 8000

# terminal 2, from frontend/
npm install
npm run dev
```