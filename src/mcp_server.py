"""Standalone launcher for the RAG MCP server (works without `pip install -e .`).

    python src/mcp_server.py                 # stdio (used by Claude Code via .mcp.json)
    python src/mcp_server.py --transport http --port 8765
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag.mcp.server import main  # noqa: E402

if __name__ == "__main__":
    main()
