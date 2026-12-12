"""Serve the local browser demo. Requires only the Python standard library."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SITE = Path(__file__).resolve().parent / "docs"


class SiteHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def translate_path(self, path):
        return self.server.model_files.get(urlsplit(path).path) or super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, help="Файл ONNX и одноимённый JSON рядом с ним")
    args = parser.parse_args()
    model_files = {}
    if args.model:
        for ext in (".onnx", ".json"):
            path = args.model.resolve().with_suffix(ext)
            if not path.is_file():
                parser.error(f"Отсутствует {path}")
            model_files[f"/model/model{ext}"] = str(path)
    handler = partial(SiteHandler, directory=str(SITE))
    with ThreadingHTTPServer(("localhost", args.port), handler) as server:
        server.model_files = model_files
        print(f"http://localhost:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
