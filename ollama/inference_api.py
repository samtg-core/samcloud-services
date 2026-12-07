"""Opt-in durable inference API. Not mounted by server.py yet.

Uses the gateway's already-verified caller. All resource/model mapping and call
validation are injected by the service, never supplied by a consumer. HTTP
requests return promptly; they do not own the worker or its inference lifetime.
"""
import json
import os
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .inference_bindings import permits_direct_model
from .inference_arbiter import Conflict, NotFound, LifecycleStale


class GrantRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    key: str = Field(min_length=1, max_length=512)
    model: str = Field(min_length=1, max_length=512)
    lifetime: Literal['work_session', 'execution'] = 'work_session'


class CallRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    key: str = Field(min_length=1, max_length=512)
    request: dict[str, Any]
    yield_grant_keys: list[str] = Field(default_factory=list, max_length=32)


class OwnerGone(BaseModel):
    model_config = ConfigDict(extra='forbid')
    grant_keys: list[str] = Field(min_length=1, max_length=64)


class LifecycleYield(BaseModel):
    model_config = ConfigDict(extra='forbid')
    grant_key: str = Field(min_length=1, max_length=512)
    expected_call_key: str = Field(min_length=1, max_length=512)
    terminal_turn: bool = Field(default=False, strict=True)


def owner(request):
    binding = getattr(request.state, 'inference_binding', None)
    if binding is not None:
        return binding['subject']
    caller = getattr(getattr(request, 'state', None), 'caller', None)
    name = caller.get('username') if isinstance(caller, dict) else None
    if name is None and isinstance(caller, dict) and caller.get('token_type') == 'service':
        # A service admitted by SC_ALLOWED_SERVICES has no username; its id
        # (device/name, never a username) owns its queued calls.
        name = caller.get('owner_id')
    if not isinstance(name, str) or not name.strip():
        # Even a development gateway with AUTH_ENABLED=False may not expose
        # private queue records without an authenticated owner.
        raise HTTPException(401, 'Verified identity required')
    return name


def public_grant(row):
    result = dict(row)
    offering = result.pop('offering', None)
    result.pop('worker_assigned', None)
    requested = result.pop('requested_model', None)
    if offering:
        result['model'] = requested or offering
    return result


def public_call(row):
    # Input prompts remain in the private journal, not incidental status reads.
    result = {k: row[k] for k in ('id', 'grant_id', 'state', 'created', 'updated')}
    result['wait_reason'] = row['wait_reason']
    result['result'] = json.loads(row['result']) if row['result'] is not None else None
    return result


def build_router(supervisor, resolve_model, validate_call, *, binding_required=()):
    """resolve_model(model)->(resource, canonical_model); validation is local.

    Neither callback may perform inference. Model loading belongs after admission.
    validate_call(model, request) returns a validated, canonical request dict.
    """
    router = APIRouter(prefix='/v1/inference')

    def invoke(fn, *args):
        try:
            return fn(*args)
        except NotFound:
            raise HTTPException(404, 'Not found') from None
        except LifecycleStale:
            raise HTTPException(409, {'code': 'stale_lifecycle_event'}) from None
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError:
            raise HTTPException(422, 'Invalid inference request') from None

    def checked_owner(request, **selector):
        identity = owner(request)
        policy = getattr(request.state, 'inference_binding', None)
        invoke(lambda: supervisor.journal.check_binding(identity, policy, **selector))
        return identity

    @router.get('/capabilities')
    async def capabilities(request: Request):
        owner(request)
        policy = supervisor.journal.stint_policy
        binding = getattr(request.state, 'inference_binding', None)
        attribution = {'runtime_binding': binding} if binding else {}
        return {**attribution, 'stints': {'version': 1, 'enabled': policy is not None,
                          'dependency_yield': True,
                          'lifecycle_yield': True,
                          'terminal_turn_yield': True,
                          'idle_grace_seconds': policy.idle_grace_seconds if policy else None,
                          'fairness_seconds': policy.fairness_seconds if policy else None}}

    @router.post('/grants', status_code=202)
    async def submit(body: GrantRequest, request: Request):
        identity = owner(request)
        resource, model = invoke(resolve_model, body.model)
        binding = getattr(request.state, 'inference_binding', None)
        def permitted(name):
            if binding is not None:
                return name in binding['models']
            return name not in binding_required or permits_direct_model(
                request, os.environ.get('SC_INFERENCE_BINDINGS_DIRECTORY'), name)

        if not permitted(model):
            raise HTTPException(403, 'Model outside inference binding')
        policy = supervisor.journal.stint_policy
        member_offering = next((name for name, members in policy.worker_groups
                                if model in members[1:] and permitted(name)), None) if policy else None
        attribution = {k: binding[k] for k in ('issuer', 'subject_id', 'binding')} if binding else None
        grant = invoke(lambda: supervisor.journal.submit(identity, body.key, resource, model,
                                                         body.lifetime, runtime_binding=attribution,
                                                         member_offering=member_offering))
        if grant.get('requested_model') and not permitted(grant['offering']):
            raise HTTPException(403, 'Model outside inference binding')
        grant = public_grant(grant)
        return {**grant, 'runtime_binding': binding} if binding else grant

    @router.post('/yield')
    async def lifecycle_yield(body: LifecycleYield, request: Request):
        identity = checked_owner(request, client_key=body.grant_key)
        grant = invoke(lambda: supervisor.yield_by_key(identity, body.grant_key, body.expected_call_key,
                                                       terminal_turn=body.terminal_turn))
        return public_grant(grant)

    @router.post('/grants/yield')
    async def owner_gone(body: OwnerGone, request: Request):
        # The owning client process ended (its launcher saw the exit). Each key
        # is checked like any key-addressed call; unknown keys are reported.
        identity = owner(request)
        for key in body.grant_keys:
            checked_owner(request, client_key=key)
        return {'grants': invoke(supervisor.yield_by_keys, identity, body.grant_keys)}

    @router.get('/grants/{grant_id}')
    async def grant(grant_id: str, request: Request):
        return public_grant(invoke(supervisor.journal.get, grant_id, checked_owner(request, grant_id=grant_id)))

    @router.post('/grants/{grant_id}/release')
    async def release(grant_id: str, request: Request):
        return public_grant(invoke(supervisor.release, grant_id, checked_owner(request, grant_id=grant_id)))

    @router.post('/grants/{grant_id}/yield')
    async def yield_grant(grant_id: str, request: Request):
        return public_grant(invoke(supervisor.yield_grant, grant_id, checked_owner(request, grant_id=grant_id)))

    @router.post('/grants/{grant_id}/executions', status_code=202)
    async def enqueue(grant_id: str, body: CallRequest, request: Request):
        identity = checked_owner(request, grant_id=grant_id)
        for key in body.yield_grant_keys:
            checked_owner(request, client_key=key)
        grant = invoke(supervisor.journal.get, grant_id, identity)
        request_body = body.request
        if grant.get('requested_model'):
            if request_body.get('model') != grant['requested_model']:
                raise HTTPException(422, 'Request model differs from grant')
            request_body = dict(request_body, model=grant['offering'])
        canonical = invoke(validate_call, grant.get('offering') or grant['model'], request_body)
        call = invoke(lambda: supervisor.journal.enqueue(grant_id, identity, body.key, canonical,
                                                        yield_grant_keys=body.yield_grant_keys))
        supervisor.pump(grant['resource'])
        return public_call(supervisor.journal.execution(call['id'], identity))

    @router.get('/executions/{execution_id}')
    async def execution(execution_id: str, request: Request):
        identity = checked_owner(request, execution_id=execution_id)
        return public_call(invoke(supervisor.journal.execution, execution_id, identity))

    @router.get('/executions/{execution_id}/events')
    async def events(execution_id: str, request: Request,
                     after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000)):
        identity = checked_owner(request, execution_id=execution_id)
        return invoke(lambda: supervisor.journal.events(execution_id, identity, after=after, limit=limit))

    return router
