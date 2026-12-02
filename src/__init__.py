"""Trash sorting lab app."""
import sys

# Scripts print Vietnamese; the default Windows console code page (cp1252) cannot encode it.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
