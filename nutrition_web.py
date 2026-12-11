"""Serve the local Human Nutrition assistant and open it in a browser."""

import argparse
import json
import logging
import shutil
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import nutrition_rag as rag

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_QUESTION_LENGTH = 1200


def answer_question(question):
    options = SimpleNamespace(
        question=question, device=None, top_k=12, index_file=rag.DEFAULT_INDEX
    )
    source, passages = rag.retrieve(options)
    answer, drafts, closest_excerpt = rag.generate_answer(
        question, passages, rag.DEFAULT_CHAT_MODEL, rag.DEFAULT_RANKER_MODEL, None, 256
    )
    accepted = bool(drafts and drafts[0].support >= rag.MIN_SUPPORT_SCORE)
    return {
        "answer": answer,
        "accepted": accepted,
        "source": source,
        "minimumSupport": rag.MIN_SUPPORT_SCORE,
        "closestExcerpt": closest_excerpt,
        "drafts": [
            {
                "answer": draft.answer, "page": draft.page, "score": draft.support,
                "excerpt": draft.excerpt, "similarity": draft.similarity,
                "rankScore": draft.rank_score,
            }
            for draft in drafts
        ],
        "passages": passages,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        logging.info("%s - %s", self.address_string(), format % args)
    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/textbook.pdf" and rag.DEFAULT_PDF.is_file():
            with rag.DEFAULT_PDF.open("rb") as pdf:
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(rag.DEFAULT_PDF.stat().st_size))
                self.end_headers()
                shutil.copyfileobj(pdf, self.wfile)
            return
        asset = ASSETS.get(self.path)
        if asset is None:
            self.send_error(404)
            return
        filename, content_type = asset
        body = (rag.ROOT / "web" / filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/ask":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        allowed_origin = f"http://127.0.0.1:{self.server.server_port}"
        if origin and origin != allowed_origin:
            self.send_json(403, {"error": "Open the assistant from its local browser address."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send the question as JSON."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16000:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            question = payload.get("question") if isinstance(payload, dict) else None
            if not isinstance(question, str) or not 0 < len(question.strip()) <= MAX_QUESTION_LENGTH:
                raise ValueError
            question = question.strip()
        except (ValueError, UnicodeError):
            self.send_json(400, {"error": "Enter a question of 1 to 1,200 characters."})
            return

        try:
            response = answer_question(question)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            logging.exception("Question failed")
            self.send_json(503, {"error": str(exc)})
            return
        self.send_json(200, response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Local: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
