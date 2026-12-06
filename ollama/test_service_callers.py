"""A listed service reaches the gateway on its own token (ticket 1238).

The group gate (SC_REQUIRED_SCOPE) refuses a service token, because a service
token is scoped to its own service. SC_ALLOWED_SERVICES names the services let
in anyway; the plane's unscoped verify says which service a bearer is.

Run: python -m unittest -v ollama.test_service_callers
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from . import server
from .inference_api import owner

EXPLORER = {"valid": True, "token_type": "service", "owner_id": "wafer-claude/explorer",
            "username": None, "scopes": ["service:self", "service:heartbeat"]}
OTHER = dict(EXPLORER, owner_id="wafer-claude/other")
PERSON = {"valid": True, "token_type": "user", "owner_id": "user:7",
          "username": "someone", "scopes": ["group:projects"]}
MEMBER = {"valid": True, "token_type": "agent", "owner_id": "user:9",
          "username": "a-seat", "scopes": ["group:services"]}
TOKENS = {"Bearer explorer": EXPLORER, "Bearer other": OTHER,
          "Bearer person": PERSON, "Bearer member": MEMBER}


class FakePlane:
    """Answers /auth/verify like the plane: 403 without the scope asked for."""
    calls = []

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, headers):
        FakePlane.calls.append(url)
        who = TOKENS.get(headers["Authorization"])
        if who is None:
            return SimpleNamespace(status_code=401, json=lambda: {})
        if "?scope=" in url and url.split("?scope=")[1] not in who["scopes"]:
            return SimpleNamespace(status_code=403, json=lambda: {})
        return SimpleNamespace(status_code=200, json=lambda: dict(who))


def gateway(allowed):
    app = FastAPI()
    app.add_middleware(server.SamcloudAuthMiddleware,
                       verify_url="https://plane.test/auth/verify",
                       required_scope="group:services", allowed_services=allowed)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        return {"owner": owner(request)}

    return TestClient(app)


class ServiceCallers(unittest.TestCase):
    def setUp(self):
        FakePlane.calls = []
        p = patch.object(server.httpx, "AsyncClient", FakePlane)
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(server.inference_bindings, "resolve", lambda *a: None)
        p.start()
        self.addCleanup(p.stop)

    def call(self, client, token):
        return client.post("/v1/embeddings", headers={"Authorization": token})

    def test_a_listed_service_is_admitted_and_owns_its_calls(self):
        r = self.call(gateway({"wafer-claude/explorer"}), "Bearer explorer")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"owner": "wafer-claude/explorer"})

    def test_an_unlisted_service_stays_out(self):
        r = self.call(gateway({"wafer-claude/explorer"}), "Bearer other")
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["detail"], "Token valid but out of scope")

    def test_a_person_outside_the_group_stays_out(self):
        # The list names services; a user token can't pass as one.
        r = self.call(gateway({"user:7", "someone"}), "Bearer person")
        self.assertEqual(r.status_code, 403)

    def test_no_list_means_no_second_verify(self):
        r = self.call(gateway(frozenset()), "Bearer explorer")
        self.assertEqual(r.status_code, 403)
        self.assertEqual(len(FakePlane.calls), 1)

    def test_a_group_member_is_unchanged(self):
        r = self.call(gateway({"wafer-claude/explorer"}), "Bearer member")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"owner": "a-seat"})
        self.assertEqual(len(FakePlane.calls), 1)

    def test_a_bad_token_is_still_401(self):
        r = self.call(gateway({"wafer-claude/explorer"}), "Bearer nobody")
        self.assertEqual(r.status_code, 401)

    def test_admission_is_cached(self):
        client = gateway({"wafer-claude/explorer"})
        self.call(client, "Bearer explorer")
        self.call(client, "Bearer explorer")
        self.assertEqual(len(FakePlane.calls), 2)  # scoped + unscoped, once


if __name__ == "__main__":
    unittest.main()
