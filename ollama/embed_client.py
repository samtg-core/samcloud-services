#!/usr/bin/env python
"""Client for the SigLIP child process (embed_server.py).

The child is on loopback, started and stopped by `ModelManager`, and speaks two
calls: `/health` and `/embed`. This file is the gateway's half.

Both a sync and an async method, on purpose:

  - `health()` is sync because its caller is `load_embed_model`, which is a
    blocking spawn-and-poll loop run off the event loop with `asyncio.to_thread`.
  - `embed()` is async because its caller is a request handler, and an embed
    runs for a second or two per item. A blocking httpx call there would freeze
    every other route for the length of it.
"""

import httpx
from typing import Optional

from . import config


class EmbedUnavailable(Exception):
    """The child is not answering; this alone does not establish backend end."""


class EmbedFailed(Exception):
    """The child answered with a refusal. Carries its status and detail."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class EmbedClient:
    def __init__(
        self,
        host: str = config.EMBED_HOST,
        port: int = config.EMBED_PORT,
        timeout: int = config.EMBED_REQUEST_TIMEOUT,
    ):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def health(self, timeout: float = 2.0) -> Optional[dict]:
        """The child's readiness, or None if it is not answering yet."""
        try:
            r = httpx.get(f"{self.base}/health", timeout=timeout)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return None

    async def embed(
        self,
        paths: list[str] = None,
        texts: list[str] = None,
        service_owned: bool = False,
    ) -> dict:
        """One embed call. Runs on the event loop's thread for an owned child."""
        body = {"paths": paths or [], "texts": texts or []}
        try:
            timeout = (httpx.Timeout(None, connect=10, write=10, pool=10)
                       if service_owned else self.timeout)
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{self.base}/embed", json=body)
        except Exception as e:
            raise EmbedUnavailable(f"{self.base} did not answer: {e}") from e

        if r.status_code == 200:
            return r.json()

        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise EmbedFailed(str(detail), r.status_code)
