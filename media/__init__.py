"""MCP server package: probe, scenes, frames, OCR, and delegated transcription.

Purpose:
    Package root for the media-mcp server. Re-exports the public tool surface
    so MCP clients and tests import from one stable namespace.

Data & Logic Flow:
    stdio JSON-RPC request -> server.py facade -> server_work_* handlers ->
    analysis/processing modules -> artifact cache -> JSON-RPC response.

Key Components:
    - ``media.server``: stdio entrypoint and tool registry facade
    - ``media.media``: public re-export facade
    - ``media.proc``: the single subprocess boundary
"""
