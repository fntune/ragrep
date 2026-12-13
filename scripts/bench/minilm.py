"""Serve a pinned MiniLM model on loopback for the SciFact benchmark only."""

import argparse
import hashlib
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_SHA256 = "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("prefix", choices=["passage", "query"])
    parser.add_argument("--port", type=int, default=18987)
    args = parser.parse_args()
    model = args.snapshot / "onnx/model_quantized.onnx"
    with model.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Unexpected MiniLM model digest")
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def embed(text: str) -> list[float]:
        # One unpadded sequence per inference matches the app's dynamic quantization.
        tokens = tokenizer.encode(f"{args.prefix}: {text}")
        inputs = {
            "input_ids": tokens.ids,
            "attention_mask": tokens.attention_mask,
            "token_type_ids": tokens.type_ids,
        }
        hidden = session.run(None, {k: np.array([v], dtype=np.int64) for k, v in inputs.items()})[0]
        vector = hidden[0].mean(axis=0)
        return (vector / np.linalg.norm(vector)).tolist()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if self.path != "/v1/embeddings" or not 0 < length <= 2_000_000:
                self.send_error(400)
                return
            body = json.loads(self.rfile.read(length))
            texts = body.get("input")
            if (
                body.get("model") != "all-MiniLM-L6-v2-q"
                or not isinstance(texts, list)
                or not 1 <= len(texts) <= 64
                or not all(isinstance(t, str) for t in texts)
            ):
                self.send_error(400)
                return
            data = [{"embedding": embed(t), "index": i} for i, t in enumerate(texts)]
            payload = json.dumps({"data": data}, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        logging.info("MiniLM %s ready at port %d, PID %d", args.prefix, args.port, os.getpid())
        server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
