"""Serve the local VAMICA GPT chat interface and inference API."""

import argparse
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

from model import CharacterTokenizer, GPTConfig, GPTLanguageModel


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "models" / "vamica_gpt.pt"
MAX_MESSAGE_LENGTH = 500
MAX_REQUEST_BYTES = 16_384
MAX_NEW_TOKENS = 160


def load_model(checkpoint_path):
    if not checkpoint_path.is_file():
        return None, None, {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    tokenizer = CharacterTokenizer.from_dict(checkpoint["tokenizer"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, checkpoint.get("metadata", {})


def generate_reply(model, tokenizer, message):
    prefix = f"User: {message}\nAssistant: "
    input_ids = torch.tensor([tokenizer.encode(prefix)], dtype=torch.long)
    if next(model.parameters()).is_cuda:
        input_ids = input_ids.cuda()
    prompt_length = input_ids.size(1)

    output = model.generate(
        input_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=1.0,
        top_k=1,
    )
    reply = tokenizer.decode(output[0, prompt_length:].tolist())
    for stop_marker in ("\n",):
        if stop_marker in reply:
            reply = reply.split(stop_marker, maxsplit=1)[0]
    return reply.strip()


class VamicaRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            model = self.server.model
            self.send_json(
                200,
                {
                    "ready": model is not None,
                    "model": "VAMICA character-level GPT",
                    "device": self.server.device,
                    "training_steps": self.server.metadata.get("training_steps"),
                    "best_step": self.server.metadata.get("best_step"),
                    "best_validation_loss": self.server.metadata.get("best_validation_loss"),
                    "training_characters": self.server.metadata.get("training_characters"),
                },
            )
            return
        if path.startswith("/api/"):
            self.send_json(404, {"error": "API route not found."})
            return
        super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/chat":
            self.send_json(404, {"error": "API route not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid Content-Length header."})
            return
        if content_length < 1 or content_length > MAX_REQUEST_BYTES:
            self.send_json(413, {"error": "Request body is missing or too large."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), str):
            self.send_json(400, {"error": "Include a string message in the request."})
            return

        message = payload["message"].strip()
        if not message or len(message) > MAX_MESSAGE_LENGTH:
            self.send_json(
                400,
                {"error": f"Message must contain 1 to {MAX_MESSAGE_LENGTH} characters."},
            )
            return

        if self.server.model is None:
            self.send_json(
                503,
                {"error": "No trained model is available. Run python train.py first."},
            )
            return

        reply = generate_reply(self.server.model, self.server.tokenizer, message)
        if not reply:
            reply = "The model generated an empty reply. Train it for longer or try another prompt."
        self.send_json(200, {"reply": reply})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer, metadata = load_model(args.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    server = ThreadingHTTPServer((args.host, args.port), VamicaRequestHandler)
    server.model = model
    server.tokenizer = tokenizer
    server.metadata = metadata
    server.device = device

    if model is None:
        print(f"No model checkpoint found at {args.checkpoint}. Train one with python train.py.")
    else:
        print(f"Loaded VAMICA GPT ({device}) from {args.checkpoint}.")
    print(f"Open http://{args.host}:{server.server_port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping VAMICA GPT server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
