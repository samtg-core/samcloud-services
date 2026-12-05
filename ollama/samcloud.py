"""SAMcloud API client for service registration and resource/lease management."""

import httpx
import time
from dataclasses import dataclass, field
from typing import Optional

from . import config


@dataclass
class SamcloudClient:
    token: str
    base: str = field(default_factory=lambda: config.SC_BASE)
    device: str = field(default_factory=lambda: config.SC_DEVICE)
    _http: httpx.Client = field(default=None, repr=False)

    def __post_init__(self):
        self._http = httpx.Client(
            base_url=self.base,
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=30,
        )

    # -- Resources --

    def api_index(self) -> dict:
        """Read the registry's advertised contract without creating a lease."""
        r = self._http.get('/')
        r.raise_for_status()
        return r.json()

    def list_resources(self, **filters) -> list[dict]:
        r = self._http.get("/resources", params=filters)
        r.raise_for_status()
        return r.json()

    def get_resource(self, resource_id: str) -> dict:
        r = self._http.get(f"/resources/{resource_id}")
        r.raise_for_status()
        return r.json()

    def resource_dashboard(self) -> list[dict]:
        r = self._http.get("/resources/dashboard")
        r.raise_for_status()
        return r.json()

    def push_stats(self, resource_id: str, stats: dict) -> dict:
        r = self._http.post(f"/resources/{resource_id}/stats", json=stats)
        r.raise_for_status()
        return r.json()

    # -- Leases --

    def request_lease(
        self,
        resource_id: str,
        service_id: Optional[str] = None,
        memory_mb: Optional[int] = None,
        ttl_seconds: int = 3600,
        exclusive: bool = False,
        max_total_s: Optional[int] = None,
        wait_s: Optional[int] = None,
        wait: bool = False,
        priority: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        """Request a lease. Returns `{"status_code": int, ...body}`.

        Does NOT raise on 409. A conflict is an *answer* this caller has to
        read — the body carries the current holder and its `expires_at`, which
        is the only way to tell a caller when to come back — so raising here
        would throw away the useful half of the response. Genuine faults (5xx,
        network, 404 on an unregistered resource) still raise.

        `memory_mb=None` omits the field entirely rather than sending a zero,
        and that distinction is load-bearing on a resource that leases no
        bytes.
        A request beyond the declared total receives 409 exceeds_capacity. A
        request within that total can queue while other leases occupy it.
        An instance-style resource such as exo-pool declares no byte capacity,
        so its caller omits memory_mb and requests ownership of the resource.

        `exclusive=True` asks for the resource itself rather than a slice of
        its memory. Passing `service_id` is worth doing even though it is
        optional: the registry renders a 409's `held_by` from the holder's
        `service_id`, so a lease taken without one reports as "held by None"
        to whoever collides with it.
        """
        # Explicit registry queue opt-in. This is a metadata wait allowance,
        # not a duration limit on provider work; omit it for existing callers.
        if wait_s is not None and (type(wait_s) is not int or wait_s < 0):
            raise ValueError('wait_s must be a non-negative integer or None')
        if type(wait) is not bool:
            raise ValueError('wait must be a boolean')
        payload: dict = {"ttl_seconds": ttl_seconds}
        if model is not None:
            payload["model"] = model
        if wait:
            payload['wait'] = True
        if wait_s is not None:
            payload['wait_s'] = wait_s
        if max_total_s is not None:
            # The ceiling, counted by the registry from granted_at (#827 P3a/#34).
            # Sent explicitly rather than left to the registry default, because
            # when a lease lapses the ceiling is the first thing a reader checks
            # and it should be visible in the call that made the lease.
            payload["max_total_s"] = max_total_s
        if service_id is not None:
            payload["service_id"] = service_id
        if memory_mb is not None:
            payload["memory_mb"] = memory_mb
        if exclusive:
            payload["exclusive"] = True
        if priority is not None:
            # Registry queue order is priority, then arrival. Omitted means
            # the registry's own default ('normal').
            if priority not in ('low', 'normal', 'high'):
                raise ValueError('priority must be low, normal or high')
            payload["priority"] = priority

        r = self._http.post(f"/resources/{resource_id}/leases", json=payload)
        if r.status_code not in (200, 201, 202, 409):
            r.raise_for_status()
        try:
            body = r.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {"detail": body}
        # `status_code` last: the HTTP status is the load-bearing half of this
        # return value, and a body field of the same name must not shadow it.
        # A 409 read as a 200 is the exact failure this function exists to stop.
        return {**body, "status_code": r.status_code}

    def renew_lease(self, lease_id: str, ttl_seconds: int) -> dict:
        """Extend a lease IN PLACE. Never release-and-reacquire (#827).

        The distinction is the whole point. Releasing and re-requesting opens a
        window in which the resource is unheld, and on an exclusive single-slot
        pool another caller can take it inside that window — which is the class
        of fault #827 exists to remove, so reintroducing it as the renewal
        mechanism would be self-defeating. See `_renew_leases` in manager.py for
        the shape NOT to copy.

        `ttl_seconds` is required by the endpoint and has no default, on purpose:
        defaulting it would mean either silently shortening a long lease whose
        holder omitted the field, or inferring the original span, which is lost
        after the first renewal. The holder says what it wants, every time.

        The reply carries `extended_by_s` and `capped`. Both matter to the
        caller: the ceiling is computed from `granted_at`, so a renewal can be
        accepted and extend nothing, and "accepted" alone does not mean the
        lease moved.
        """
        r = self._http.post(f"/leases/{lease_id}/renew",
                            json={"ttl_seconds": ttl_seconds})
        r.raise_for_status()
        return r.json()

    def rollover_lease(self, lease_id: str, *, key: str, ttl_seconds: int) -> dict:
        """Explicit same-allocation handover, not renew or release/reacquire.

        The caller persists this operation key before sending and reuses it
        after an unknown reply. Errors propagate; there is no fallback to a
        fresh lease or changed key. A200 replay may report an already-ended
        replacement, so callers must validate current status/expiry before
        treating the returned id as physical ownership. Not enabled by the
        legacy manager's renewal loop.
        """
        if not isinstance(key, str) or not key.strip() or len(key) > 512:
            raise ValueError('persisted rollover key required')
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError('positive rollover TTL required')
        r = self._http.post(f"/leases/{lease_id}/rollover",
                            json={"key": key, "ttl_seconds": ttl_seconds})
        r.raise_for_status()
        return r.json()

    def release_lease(self, lease_id: str) -> dict:
        r = self._http.delete(f"/leases/{lease_id}")
        r.raise_for_status()
        return r.json()

    def list_leases(self, **filters) -> list[dict]:
        r = self._http.get("/leases", params=filters)
        r.raise_for_status()
        return r.json()

    # -- Services --

    def create_service(
        self,
        name: str,
        port: int,
        description: str,
        health_endpoint: str = "/health",
        subdomain: Optional[str] = None,
        capabilities: Optional[list[str]] = None,
        version: Optional[str] = None,
    ) -> dict:
        # `description` is required by the API and was missing here — POST /services
        # answers 422 {"loc": ["body", "description"], "msg": "Field required"} without
        # it. No caller on either box, so it had drifted unnoticed; measured against the
        # live plane on #760.
        payload = {
            "name": name,
            "device_id": self.device,
            "port": port,
            "description": description,
            "health_endpoint": health_endpoint,
        }
        if subdomain:
            payload["subdomain"] = subdomain
        if capabilities:
            payload["capabilities"] = capabilities
        if version:
            payload["version"] = version
        r = self._http.post("/services", json=payload)
        r.raise_for_status()
        return r.json()

    def update_service(self, service_id: str, **fields) -> dict:
        r = self._http.patch(f"/services/{service_id}", json=fields)
        r.raise_for_status()
        return r.json()

    def report_health(self, service_id: str) -> dict:
        r = self._http.post(f"/services/{service_id}/health")
        r.raise_for_status()
        return r.json()

    def verify_token(self) -> dict:
        """Who this client's bearer actually is.

        Used at startup to log the gateway's identity (#845). `SC_TOKEN source:
        file <path>` proves a file was read, not that it held the right bearer —
        and the wrong bearer here is a seat token with wider scopes than the
        service is entitled to, which fails no check and shows up in no log.
        This is the call that makes it visible.
        """
        r = self._http.get("/auth/verify")
        r.raise_for_status()
        return r.json()

    def get_service(self, service_id: str) -> dict:
        r = self._http.get(f"/services/{service_id}")
        r.raise_for_status()
        return r.json()

    def list_services(self) -> list[dict]:
        r = self._http.get("/services")
        r.raise_for_status()
        return r.json()

    def delete_service(self, service_id: str) -> dict:
        r = self._http.delete(f"/services/{service_id}")
        r.raise_for_status()
        return r.json()
