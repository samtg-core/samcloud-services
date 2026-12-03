#!/usr/bin/env python
"""SigLIP child process — one model, one box, one embed at a time.

Run by the gateway, not by hand:

    $EMBED_PYTHON ollama/embed_server.py \
        --model ~/var/obelisk-services/models/siglip-so400m-patch14-384 \
        --host 127.0.0.1 --port 8806 \
        --spool ~/var/obelisk-services/spool/embed \
        --revision 9fdffc58afc957d1a03a25b10dba0329ab15c2a3

`$EMBED_PYTHON` is a DIFFERENT interpreter from the one running the gateway —
the one that has transformers and torch in it. That is why this file imports
nothing from its own package: it is executed as a script by an interpreter that
has never heard of `ollama/`, so a relative import here is an ImportError at
startup rather than at review time.

Two endpoints:

    GET  /health   {"status": "ok", "model": ..., "revision": ..., "busy": bool}
    POST /embed    {"paths": [...], "texts": [...]}
                   -> {"paths": [[float, ...], ...], "texts": [[float, ...], ...]}

The model is loaded AND run once (one text, one image) before uvicorn binds the
port, so a 200 from /health means "ready to embed", not "process started". The
gateway polls exactly that.
"""

import argparse
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [embed-child] %(levelname)s: %(message)s",
)
log = logging.getLogger("embed-child")

# Set by main() before the app serves.
MODEL_DIR: Path = Path()
SPOOL_DIR: Path = Path()
REVISION: str = ""

# One model on one box: two concurrent embeds would double the peak the gateway
# leases for one. Requests queue on this rather than racing.
_lock = threading.Lock()


class EmbedRequest(BaseModel):
    paths: Optional[list[str]] = None
    texts: Optional[list[str]] = None


def resolve_in_spool(raw: str) -> Path:
    """The path the gateway named, or a refusal.

    The gateway spool-writes each image and hands over its path, so this process
    reads a filename it was given rather than a body it parsed. That is only
    safe while "given" means "inside the spool": resolve the path (following
    any symlink) and require the result to sit under SPOOL_DIR.
    Asserted by test_embed_child.py cases [escape] and [symlink].
    """
    p = Path(raw).resolve()
    root = SPOOL_DIR.resolve()
    if not p.is_relative_to(root):
        raise HTTPException(status_code=400, detail=f"path is not inside {root}")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="no such file in the spool")
    return p


# The model and its processor, set by main() before the app serves.
_model = None
_processor = None


def load_model(model_dir: Path):
    global _model, _processor
    import torch
    from transformers import AutoModel, AutoProcessor

    log.info(f"loading {model_dir} (revision {REVISION or 'unrecorded'})")
    _model = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    _model.eval()
    _processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)


def embed_images(paths: list[str]) -> list[list[float]]:
    import torch
    from PIL import Image

    out = []
    with _lock:
        for p in paths:
            image = Image.open(p).convert("RGB")
            inputs = _processor(images=image, return_tensors="pt")
            with torch.no_grad():
                outputs = _model.get_image_features(**inputs)
            emb = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
            out.append(emb.detach().float().cpu().numpy().reshape(-1).tolist())
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    import torch

    out = []
    with _lock:
        for t in texts:
            inputs = _processor(text=t, return_tensors="pt", padding="max_length")
            with torch.no_grad():
                outputs = _model.get_text_features(**inputs)
            emb = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
            out.append(emb.detach().float().cpu().numpy().reshape(-1).tolist())
    return out


def warmup():
    """Run one text and one image before the port opens.

    The first real request pays for more than the weights: tokenizer tables,
    attention masks, the first kernel launch. The whole run takes seconds and
    /health must not go green before it is paid.
    """
    from PIL import Image

    t0 = time.time()
    embed_texts(["warmup"])
    img = SPOOL_DIR / ".warmup.png"
    try:
        Image.new("RGB", (384, 384), (0, 0, 0)).save(img)
        embed_images([str(img)])
    finally:
        img.unlink(missing_ok=True)
    log.info(f"model ready in {time.time() - t0:.1f}s")


def main():
    global MODEL_DIR, SPOOL_DIR, REVISION

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to the SigLIP model directory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8806)
    ap.add_argument("--spool", required=True, help="the only directory paths may name")
    ap.add_argument("--revision", default="", help="HF revision recorded in /health")
    args = ap.parse_args()

    MODEL_DIR = Path(args.model).expanduser().resolve()
    SPOOL_DIR = Path(args.spool).expanduser()
    SPOOL_DIR.mkdir(parents=True, exist_ok=True)
    REVISION = args.revision or ""

    log.info(f"loading {MODEL_DIR} (pid {os.getpid()})")
    load_model(MODEL_DIR)
    warmup()

    import uvicorn

    app = FastAPI(title="SigLIP child")

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model": str(MODEL_DIR),
            "revision": REVISION,
            "busy": _lock.locked(),
        }

    @app.post("/embed")
    async def embed(req: EmbedRequest):
        paths = [str(resolve_in_spool(p)) for p in (req.paths or [])]
        texts = list(req.texts or [])

        def _run():
            images = embed_images(paths) if paths else []
            emb_texts = embed_texts(texts) if texts else []
            return {"paths": images, "texts": emb_texts}

        try:
            return await run_in_threadpool(_run)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
