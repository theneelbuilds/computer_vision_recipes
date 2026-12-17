"""Serve the browser demo locally: /r2/pdf-parser/* is mapped to this folder.

  python serve.py [port]        # http://127.0.0.1:8000
  open http://127.0.0.1:8000/?wasm   # force the CPU (WASM) backend
"""

import http.server
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def translate_path(self, path):
        if path.startswith("/r2/pdf-parser/"):
            path = path[len("/r2/pdf-parser") :]
        return super().translate_path(path)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"http://127.0.0.1:{port}  (Ctrl+C to stop)")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
