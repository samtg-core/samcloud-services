"""Local service capacity observations, not caller permission or compute timers.

Cold admission checks the configured reservation against fresh free memory.
Resident admission reuses its exact confirmed reservation, checks current host
headroom and aggregate device use, and does NOT credit cached provider sizes.
These are admission observations, not a guarantee of future allocation peaks.
"""
import asyncio
from dataclasses import dataclass
from datetime import datetime
import logging
import time

from . import capacity
from .inference_events import source_call
from .inference_bootstrap import cold_capacity

log = logging.getLogger(__name__)

# Unavailability that freeing an idle resident worker on the same resource can cure.
CAPACITY_BLOCKED = frozenset({'physical_capacity', 'registry_queued', 'registry_capacity',
                              'exclusive_holder', 'host_headroom',
                              'device_usage_exceeds_reservation'})


def _label(row):
    who = str(row.get('service_id') or row.get('agent_id') or 'another holder')
    mb = row.get('memory_mb')
    # An exclusive blocks the whole pool, whatever its size.
    return (f'{who} (exclusive)' if row.get('exclusive') else
            f'{who} ({mb} MB)' if type(mb) is int else who)


def _holders(registry,own_service):
    """Labels for what a queued lease of ours waits on: the active leases that
    are not ours, and the queued requests ahead of our first place in line."""
    active = [_label(row) for row in registry.get('leases') or []
              if isinstance(row,dict) and row.get('status') == 'active'
              and row.get('service_id') != own_service]
    ahead = []
    for row in registry.get('queue') or []:
        if not isinstance(row,dict):
            continue
        if row.get('service_id') == own_service:
            break
        ahead.append(_label(row))
    return active, ahead



@dataclass(frozen=True)
class ExternalHead:
    queued_at: float


def registry_head(registry, *, service, owner, reservations, releasable_leases, include_external=False):
    """Return the queued model, or an ExternalHead when requested, that our leases can unblock.

    reservations: {model: initial reservation row} for models on this resource;
    releasable_leases: lease IDs this gateway frees on its own: our native
    workers' (resident or mid-turn; the idle release frees them) and the exact
    leases of our Ollama-resident models on this resource (the resource
    handoff unloads and releases them, ticket 1876).
    Returns None whenever the answer is not proved, so the arbiter keeps its
    ordinary rules. A reservation the registry already granted (`reserved`)
    must run first: refusing it is the head_wait deadlock of 4 Dec (aae2a3d),
    and so is any blocker this gateway cannot free (a foreign lease, an own
    lease outside releasable_leases, or an unsettled HOLD the head cannot fit
    beside).
    """
    if not isinstance(registry, dict):
        return None
    queue = registry.get('queue')
    head = next((row for row in queue if isinstance(row, dict) and row.get('position') == 1),
                None) if isinstance(queue, list) else None
    if head is None or not head.get('lease_id'):
        return None
    if any(row and row.get('state') == 'reserved' for row in reservations.values()):
        return None
    if head.get('service_id') == service:
        if head.get('agent_id') != owner:
            return None
        candidate = next((name for name, row in reservations.items()
                          if row and row.get('state') == 'queued' and row.get('lease_id') == head['lease_id']), None)
    else:
        if not include_external or not head.get('agent_id'):
            return None
        # External jobs have no local journal grant. Use their recorded queue
        # arrival, including across reconnects, never the time we noticed them.
        try:
            queued = datetime.fromisoformat(head['queued_at'].replace('Z', '+00:00'))
            if queued.tzinfo is None:
                return None
            candidate = ExternalHead(queued.timestamp())
        except (KeyError, ValueError, AttributeError, OverflowError):
            return None
    leases, unsettled = registry.get('leases'), registry.get('unsettled', [])
    if candidate is None or not isinstance(leases, list) or not isinstance(unsettled, list):
        return None
    if unsettled and (head.get('exclusive') or any(
            not isinstance(row, dict) or row.get('exclusive') or type(row.get('memory_mb')) is not int
            or row['memory_mb'] <= 0 for row in unsettled)):
        # An expired-but-unsettled HOLD keeps its bytes until it settles. An
        # exclusive head cannot be admitted before then, and an exclusive or
        # unsized debt is not evidence a sized head fits. Well-formed shared
        # debt is already charged in available_memory_mb, checked below.
        return None
    active = [row for row in leases if isinstance(row, dict) and row.get('status') == 'active']
    own = [row for row in active if row.get('service_id') == service and row.get('agent_id') == owner]
    foreign = [row for row in active if row not in own]
    if not own or any(row.get('id') not in releasable_leases for row in own):
        return None
    if head.get('exclusive'):
        return None if foreign else candidate
    if any(row.get('exclusive') for row in foreign):
        return None  # a foreign exclusive holds the whole pool, whatever available says
    need, available = head.get('memory_mb'), registry.get('available_memory_mb')
    if isinstance(candidate, ExternalHead) and 'memory_mb' in head and need is None:
        need = 0  # an unsized shared request can still wait behind an exclusive
    if type(need) is not int or type(available) is not int:
        return None
    if isinstance(candidate, ExternalHead) and available >= need and not any(row.get('exclusive') for row in own):
        return None  # these resident workers and the external job can coexist
    freeable = 0
    for row in own:
        mb = row.get('memory_mb')
        if row.get('exclusive'):
            # The registry does not charge an active exclusive with a null
            # size in available_memory_mb (Obelisk, 5 Dec: 131072 available
            # beside our BF16 exclusive), so releasing it frees nothing more.
            if mb is not None:
                return None  # sized exclusive: whether it is charged is unproved
            continue
        if type(mb) is not int:
            return None
        freeable += mb
    return candidate if available + freeable >= need else None


def manager_residents(runtime, resource):
    """{model: lease ID} for our manager-resident (Ollama and other managed) models on this resource."""
    models = runtime.settings.models
    return {name: getattr(mm, 'lease_id', None)
            for name, mm in getattr(runtime.manager, 'models', {}).items()
            if models.get(name) == resource}


def observed_registry_head(runtime, lifecycles, resource, registry, *, include_external=False):
    """Return the proved queue head and the reservations used to identify it.

    lifecycles: (model, native lifecycle) pairs on the resource. Their resident
    and mid-turn leases, and our manager-resident models' exact leases, are
    the ones this gateway can free itself.
    """
    initial = getattr(runtime.manager, 'initial_reservations', None)
    if initial is None or registry is None:
        return None, {}
    releasable = set()
    for _, lifecycle in lifecycles:
        if lifecycle.resident is not None:
            releasable.add(lifecycle.resident.lease)
        releasable.update(lease for lease, _ in lifecycle.active.values())
    releasable.update(lease for lease in manager_residents(runtime, resource).values() if lease)
    reservations = {model: initial.snapshot(model)
                    for model, target in runtime.settings.models.items() if target == resource}
    head = registry_head(registry, service=initial.service, owner=initial.owner,
                         reservations=reservations, releasable_leases=releasable, include_external=include_external)
    return head, reservations


def catalogue_size(model):
    """The size a catalogued backend's own loader reserves, or None.

    Whisper, the embed encoder and the pinned VLMs reserve their catalogue
    size (`load_whisper_model`, `load_embed_model`, `load_vlm_model`). The
    queue must stage the same number, because `InitialReservations` refuses a
    reservation whose dimensions change between stage and load. SigLIP fell
    through to the Ollama name guess (4000 against 4096) and fenced Slice
    (ticket 1251).
    """
    from .manager import VLM_MODELS, match_embed_model, match_whisper_model
    catalogued = match_whisper_model(model) or match_embed_model(model)
    if catalogued is not None:
        return catalogued[2]
    vlm = next((info for info in VLM_MODELS.values() if info['default'] == model), None)
    return vlm['memory_mb'] if vlm is not None else None


def staged_requirement(model, settings):
    """What the queue sizes a cold model at, before load_requirement; None asks Ollama.

    An explicit reservation can raise a catalogued size on both sides of the
    handoff, never lower it below what the loader will reserve.
    """
    required = settings.reservation_mb.get(model)
    if model in settings.cold_load_mb:
        required = None  # Include current provider weight estimate in the cold fit.
    size = catalogue_size(model)
    if size is not None:
        required = max(size, required or 0)
    return required

class ManagerCapacitySource:
    def __init__(self,runtime,binding,*,work_permitted=None):
        if work_permitted is not None and type(work_permitted) is not bool:
            raise ValueError('explicit work permission required')
        self.runtime,self.binding = runtime,binding
        self.permission = work_permitted
        self.revision = 0
        self.workers = set()
        self.paused = False
        self.last = {}
        self.last_model = {}
        self._excess_lease = {}  # Last device budget crossing per configured model.
        self.observed_residency = {}
        self.native_leases = {}
        self.registry_views = {}
        self.observed_cold_reservations = {}
        self.held_for_memory = set()  # (resource, model, lease) logged as waiting for host memory
        self.epoch = 0
        self.external = {}
        self.lock = asyncio.Lock()
        runtime.capacity.guard = self.guard
        if hasattr(runtime,'queue'):
            runtime.queue.supervisor.permitted_model = self.permitted_model

            runtime.queue.supervisor.permitted_pair = self.permitted_pair
            from .omlx_client import QueuedWorker
            for model, provider in getattr(runtime.queue, 'providers', {}).items():
                if isinstance(provider, QueuedWorker):
                    provider.lifecycle.turn_held = (
                        lambda model=model: runtime.queue.supervisor.journal.turn_held(
                            runtime.settings.models[model], model=model))
                    provider.lifecycle.on_resident = (
                        lambda model=model: self.native_resident(model))

    def native_lifecycles(self, resource):
        settings = getattr(self.runtime, 'settings', None)
        for model, target in (getattr(settings, 'models', None) or {}).items():
            lifecycle = self.native_lifecycle(model) if target == resource else None
            if lifecycle is not None:
                yield model, lifecycle

    def turn_hold(self, resource, *, for_service=False):
        """Whether this gateway's turn still holds the resource.

        The queue holds the lease for a turn: every call, tool round and
        dependency (compaction, vision) until the turn yields, is released or
        its stint idle grace lapses. In-flight provider work always holds.
        Keep-alive residency alone does not: once no turn holds the device, a
        queued foreign service may take it. for_service: a turn parked on its
        own external job does not hold against that service (ticket 1206).
        """
        manager = self.runtime.manager
        models = self.runtime.settings.models
        if any(getattr(mm, 'in_flight', 0) > 0 for name, mm in manager.models.items()
               if models.get(name, resource) == resource):
            return True
        if any(lifecycle.active for _, lifecycle in self.native_lifecycles(resource)):
            return True
        queue = getattr(self.runtime, 'queue', None)
        if queue is None:
            return False
        if getattr(queue, 'held_claims', None):
            return True
        journal = queue.supervisor.journal
        return journal.turn_held(resource, for_service=True) if for_service else journal.turn_held(resource)

    def native_resident(self, model):
        """A native worker just went idle-resident after a confirmed call.

        Publish that before the supervisor pumps: the stale active state would
        otherwise read as lost capacity and requeue the owner's grant
        (capacity_changed) between two calls of the same turn.
        """
        resource = self.runtime.settings.models.get(model)
        native = self.native_lifecycle(model)
        if (self.paused or resource is None or native is None or native.resident is None
                or self.last_model.get((resource, model), {}).get('reason') != 'native_worker_active'):
            return
        lease, expiry, _ = self.native_leases.get((resource, model), (None, None, None))
        if lease != native.resident.lease or expiry is None or expiry <= time.time():
            return
        self.native_leases[resource, model] = (lease, expiry, None)
        self.observed_residency[resource, model] = (model, None, None)
        self.publish(resource, 'available', 'native_worker_resident', model=model)

    def release_idle_for_blocked_demand(self, resource):
        """Retire idle resident native workers when another model of ours waits on capacity.

        A held turn keeps its worker unless the blocked model is that turn's
        own dependency (a vision or compaction child cannot wait on its parent).
        """
        residents = [(model, lifecycle) for model, lifecycle in self.native_lifecycles(resource)
                     if lifecycle.resident is not None]
        if not residents:
            return
        journal = self.runtime.queue.supervisor.journal
        pending = set(journal.pending_models(resource))
        blocked = {name for name in pending
                   if self.last_model.get((resource, name), {}).get('state') == 'unavailable'
                   and self.last_model[resource, name].get('reason') in CAPACITY_BLOCKED}
        if not blocked:
            return
        if self.turn_hold(resource):
            blocked &= set(journal.dependency_models(resource))
            handoff = getattr(self.runtime, 'shared_resource', None)
            if (blocked and handoff is not None and handoff.resource == resource
                    and not getattr(self.runtime, '_external_quiesce', False)
                    and (handoff.task is None or handoff.task.done())
                    and handoff.snapshot()['phase'] == 'idle'):
                # Rule 3b: the parent's own worker suffices, so only it goes.
                lend = self.dependency_lend(resource, blocked)
                if lend is not None:
                    handoff.begin(lend=lend)
                    return
            # A child whose parent already lent its worker has had its turn's
            # share; it must not stop a worker another turn holds.
            lent = getattr(handoff, 'lent', None)
            if lent:
                blocked -= {child for child, worker, grant in journal.dependency_lenders(resource)
                            if lent.get(worker) == grant}
        for model, lifecycle in residents:
            if blocked - {model}:
                lifecycle.request_release('capacity_for_other_model')

    def _own_lease_mb(self, registry, lifecycle):
        """The exact memory of an idle-resident native worker's confirmed lease, or None."""
        resident = lifecycle.resident
        if (resident is None or lifecycle.active
                or not lifecycle.worker.running(resident.execution)):
            return None
        try:
            self.native_expiry(registry, lifecycle, resident.lease)
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        return lifecycle.memory_mb

    def _lender(self, resource, registry, workers, shortfall):
        """The first of `workers` (in queue order) whose own idle lease covers `shortfall`.

        Rule 3b: a turn lends its own engine to its own tool. Only a worker
        that is idle-resident, owns exactly its confirmed lease and has no
        call dispatched to it qualifies. None when none suffices.
        """
        journal = self.runtime.queue.supervisor.journal
        for worker in dict.fromkeys(workers):
            lifecycle = self.native_lifecycle(worker)
            if (lifecycle is None or self.runtime.settings.models.get(worker) != resource
                    or journal.has_active_model(resource, worker)
                    or journal.shares_worker(resource, worker)):  # another turn holds a slot
                continue
            mb = self._own_lease_mb(registry, lifecycle)
            if mb is not None and shortfall <= mb:
                return worker
        return None

    @staticmethod
    def _registry_room(registry):
        """available_memory_mb when no exclusive or unsettled debt makes it unreliable, else None."""
        if not isinstance(registry, dict) or not isinstance(registry.get('leases'), list):
            return None
        available = registry.get('available_memory_mb')
        if (type(available) is not int or available < 0 or registry.get('unsettled')
                or any(not isinstance(row, dict) or (row.get('status') == 'active' and row.get('exclusive'))
                       for row in registry['leases'])):
            return None
        return available

    def service_lend(self, resource, registry, foreign):
        """Lend a parked turn's worker to the queued foreign lease it waits on (rule 3b).

        Asked only when a turn still holds the device against that service,
        so the whole-device handoff does not apply. The foreign lease is the
        registry head; it fits once one parked turn's exact worker lease is
        released, and the registry promotes it then. None leaves today's
        behaviour: the service waits for the turns to end.
        """
        need = foreign.get('memory_mb') if isinstance(foreign, dict) else None
        available = self._registry_room(registry)
        if foreign.get('exclusive') or type(need) is not int or need <= 0 or available is None:
            return None
        if need <= available:
            return None  # the registry grants it without us
        lenders = {}
        for worker, grant in self.runtime.queue.supervisor.journal.tool_lenders(resource):
            lenders.setdefault(worker, grant)
        worker = self._lender(resource, registry, lenders, need - available)
        if worker is None:
            return None
        return {'models': (worker,), 'contender': foreign['id'], 'grant': lenders[worker]}

    def dependency_lend(self, resource, blocked):
        """Lend a parked parent's worker to its own queued child (rule 3b), or None.

        The child (vision, or a model on another worker) took its parent's
        place and is blocked on capacity. Its own staged reservation either
        waits in the registry, first in line, and fits once the parent's
        worker lease goes; or the registry granted it and only the host's
        memory is short. Physically the child is admitted by the ordinary
        cold fit, read fresh after the worker is gone.
        """
        registry = self.registry_views.get(resource)
        available = self._registry_room(registry)
        if available is None:
            return None
        initial = getattr(self.runtime.manager, 'initial_reservations', None)
        journal = self.runtime.queue.supervisor.journal
        for child, worker, grant in journal.dependency_lenders(resource):
            if child not in blocked or initial is None:
                continue
            intent = initial.snapshot(child)
            if intent is None or not intent.get('lease_id') or intent.get('exclusive'):
                continue
            if intent['state'] == 'reserved':
                shortfall = 0  # granted; the host's memory is what is short
            elif intent['state'] == 'queued':
                if not self._registry_first(registry, intent['lease_id']):
                    continue  # memory freed now would go to whoever is first
                shortfall = intent['memory_mb'] - available
            else:
                continue
            if self._lender(resource, registry, (worker,), shortfall) == worker:
                return {'models': (worker,), 'contender': child, 'grant': grant}
        return None

    def lend_state(self, resource, model):
        """'away' while `model` is lent and its turn is parked, 'returning' once
        that turn has a call queued for it again, None when no lend is live."""
        handoff = getattr(self.runtime, 'shared_resource', None)
        lent = getattr(handoff, 'lent', None)
        if not lent or model not in lent or self.runtime.settings.models.get(model) != resource:
            return None
        journal = self.runtime.queue.supervisor.journal
        native = self.native_lifecycle(model)
        state = journal.lent_turn(lent[model])
        if state is None or native is None or native.active or native.resident is not None:
            lent.pop(model, None)  # the lend is over: the turn ended, or its worker is back
            return None
        return state

    def returning_lend(self, resource, model):
        """Whether `model` is a lent worker whose turn has a call queued for it again."""
        return self.lend_state(resource, model) == 'returning'

    @staticmethod
    def _registry_first(registry, lease_id):
        """Whether `lease_id` is first in the registry queue (or its sole waiter)."""
        if not isinstance(registry, dict) or not isinstance(registry.get('leases'), list):
            return False
        queue = registry.get('queue') if isinstance(registry.get('queue'), list) else []
        head = next((row.get('lease_id') for row in queue
                     if isinstance(row, dict) and row.get('position') == 1), None)
        if head is not None:
            return head == lease_id
        queued = [row for row in registry['leases']
                  if isinstance(row, dict) and row.get('status') == 'queued']
        return len(queued) == 1 and queued[0].get('id') == lease_id

    def return_lend(self, resource, physical=None):
        """An idle managed VLM the lent worker's return cannot fit beside gives way first.

        The returning turn reloads its worker before any other waiter (its
        kept place). When that reload is held for capacity and an idle
        managed vision model, typically the one its tool just used, is what
        is in the way, unload it through the normal exact unload path.
        Never an in-flight model.
        """
        from .manager import VLM_MODELS
        handoff = getattr(self.runtime, 'shared_resource', None)
        if handoff is None or not getattr(handoff, 'lent', None):
            return None
        registry = self.registry_views.get(resource)
        journal = self.runtime.queue.supervisor.journal
        vision = {info['default'] for info in VLM_MODELS.values()}
        initial = self.runtime.manager.initial_reservations
        for worker in list(handoff.lent):
            if not self.returning_lend(resource, worker):
                continue
            verdict = self.last_model.get((resource, worker), {})
            if (verdict.get('state') != 'unavailable'
                    or verdict.get('reason') not in ('physical_capacity', 'registry_queued')):
                continue
            intent = initial.snapshot(worker)
            if (intent is None or not intent.get('lease_id') or type(intent.get('memory_mb')) is not int
                    or intent.get('state') not in ('queued', 'reserved')):
                continue
            queued = intent['state'] == 'queued'
            if queued and not self._registry_first(registry, intent['lease_id']):
                continue  # memory freed now would go to whoever is first
            free = physical.get('memory_available_mb') if isinstance(physical, dict) else None
            for model, mm in self.runtime.manager.models.items():
                if (model not in vision or self.runtime.settings.models.get(model) != resource
                        or not getattr(mm, 'managed', False) or getattr(mm, 'in_flight', 0)
                        or journal.has_active_model(resource, model)):
                    continue
                if queued:
                    # Registry-short: the model's exact lease must cover the rest.
                    available = self._registry_room(registry)
                    rows = [row for row in (registry or {}).get('leases', [])
                            if isinstance(row, dict) and row.get('id') == mm.lease_id
                            and row.get('status') == 'active']
                    if (available is None or len(rows) != 1 or type(rows[0].get('memory_mb')) is not int
                            or intent['memory_mb'] > available + rows[0]['memory_mb']):
                        continue
                elif (type(free) is not int or type(getattr(mm, 'memory_mb', None)) is not int
                        or not capacity.fits(intent['memory_mb'], free + mm.memory_mb)):
                    continue  # granted but host-short: its memory must cover the rest
                return {'models': (model,), 'contender': worker, 'grant': None}
        return None

    def publish_registry_head(self, resource):
        """Publish the registry head we can unblock so the arbiter can order fresh turns."""
        journal = self.runtime.queue.supervisor.journal
        head, _ = observed_registry_head(self.runtime, self.native_lifecycles(resource), resource,
                                         self.registry_views.get(resource), include_external=True)
        if isinstance(head, ExternalHead):
            journal.set_registry_head(resource, None, foreign_at=head.queued_at)
        else:
            if head != journal.registry_heads.get(resource):
                log.info('Registry head resource=%s model=%s', resource, head)
            journal.set_registry_head(resource, head)

    def external_head_release(self, resource, view):
        """Use the same queue and fit proof before drain and before physical release."""
        natives = dict(self.native_lifecycles(resource))
        head, _ = observed_registry_head(self.runtime, natives.items(), resource, view, include_external=True)
        if not isinstance(head, ExternalHead):
            return False
        residents = set(manager_residents(self.runtime, resource))
        residents.update(model for model, lifecycle in natives.items() if lifecycle.resident or lifecycle.active)
        journal = self.runtime.queue.supervisor.journal
        return not journal.earlier_resident_work(resource, residents, head.queued_at)

    def resident_head_release(self, resource, registry):
        """The registry head that only our Ollama residency keeps out, when freeing it passes nobody.

        Returns (head model, its queued lease ID), or None when any of these
        is not proved from this registry view and the journal: our model is
        first in the registry queue and fits once our own leases go
        (`registry_head`); the head model is not itself resident; one of our
        manager models is resident on the resource; no turn holds the device
        (strict: in-flight calls, active native work, held claims, a granted
        turn, not only against a foreign service); and no call of a model the
        handoff would retire, nor a parked turn, was placed before the head's
        call. The handoff retires every manager resident and every resident
        native worker on the resource (`ResourceHandoff._retire_natives`), so
        all of them are checked, not only the manager models (codex review,
        PR 213). Only then may the resource handoff drain and release the
        residency: no timer, and a granted (`reserved`) reservation is never
        refused (aae2a3d). `ResourceHandoff._run` calls this again after
        quiescence, so the post-drain proof checks the same set.
        """
        residents = manager_residents(self.runtime, resource)
        if not residents:
            return None
        natives = dict(self.native_lifecycles(resource))
        head, reservations = observed_registry_head(self.runtime, natives.items(), resource, registry)
        if head is None or head in residents:
            return None
        native = natives.get(head)
        if native is not None and (native.active or native.resident is not None):
            return None
        if self.turn_hold(resource):
            return None
        retired = set(residents) | {model for model, lifecycle in natives.items()
                                    if lifecycle.resident is not None or lifecycle.active}
        journal = self.runtime.queue.supervisor.journal
        if not journal.registry_head_first(resource, head, retired):
            return None
        return head, reservations[head]['lease_id']

    def release_resident_for_registry_head(self, resource):
        """Start the resource handoff when our Ollama residency alone keeps the published head out.

        Returns True when the handoff was started (it pauses this source).
        One handoff at a time: a running one is left to finish, and
        `ResourceHandoff._run` re-proves the condition after it drains.
        """
        handoff = getattr(self.runtime, 'shared_resource', None)
        journal = self.runtime.queue.supervisor.journal
        published = journal.registry_heads.get(resource)
        if (handoff is None or handoff.resource != resource or published is None
                or getattr(self.runtime, '_external_quiesce', False)
                or (handoff.task is not None and not handoff.task.done())
                or handoff.snapshot()['phase'] != 'idle'):
            return False
        release = self.resident_head_release(resource, self.registry_views.get(resource))
        if release is None or release[0] != published:
            return False
        log.info('Registry head waits on our residency; releasing it resource=%s model=%s lease=%s '
                 'residents=%s', resource, release[0], release[1],
                 sorted(manager_residents(self.runtime, resource)))
        handoff.begin()
        return True

    def native_lifecycle(self, model):
        from .omlx_client import QueuedWorker
        provider = getattr(getattr(self.runtime, 'queue', None), 'providers', {}).get(model)
        return provider.lifecycle if isinstance(provider, QueuedWorker) else None

    @staticmethod
    def native_expiry(registry, lifecycle, lease):
        rows = [row for row in registry['leases'] if row.get('id') == lease]
        if len(rows) != 1:
            raise ValueError('Native lease observation unknown')
        row = rows[0]
        expiry = datetime.fromisoformat(row['expires_at'].replace('Z', '+00:00'))
        if (row.get('agent_id') != lifecycle.reservations.owner
                or row.get('service_id') != lifecycle.service_id
                or row.get('resource_id') != lifecycle.resource
                or row.get('status') != 'active' or row.get('exclusive') != 0
                or type(row.get('memory_mb')) is not int or row['memory_mb'] != lifecycle.memory_mb
                or expiry.tzinfo is None or expiry.timestamp() <= time.time()):
            raise ValueError('Native lease ownership unconfirmed')
        return expiry.timestamp()

    def _reserved_cold_native(self, resource, model, lifecycle, observation):
        lease, expiry, execution = observation
        key = (resource, model)
        if (execution is not None or lifecycle.active or lifecycle.resident is not None
                or lifecycle.worker.execution is not None or lifecycle.worker.process is not None
                or expiry <= time.time() or self.last_model.get(key, {}).get('reason') != 'cold_fit'
                or self.observed_cold_reservations.get(key) != (lease, expiry)
                or self.permitted_model(resource, model) is not True):
            return False
        try:
            intent = lifecycle.reservations.snapshot(model)
        except (OSError, RuntimeError):
            return False
        return bool(intent and intent.get('state') == 'reserved' and intent.get('lease_id') == lease)

    def permitted_native_beside_resident(self, resource, native, other):
        """A native worker and an already-resident vision model with its own lease.

        Each runs in its own process under its own exact reservation (a Splash
        engine and mlx-vlm on Obelisk), so running both adds no memory. This is
        what lets a turn's vision tool run while the other engine's turn holds
        its worker. The native side needs a confirmed lease, running or
        resident; the vision side must be resident with an exact lease and
        currently permitted. A cold model never loads beside a native worker
        here, and other resident models keep the stricter rule.
        """
        from .manager import match_vlm_model
        if self.paused or not match_vlm_model(other):
            return False
        held = self.native_leases.get((resource, native))
        observed = self.observed_residency.get((resource, other))
        if not held or not observed or held[1] <= time.time():
            return False
        if observed[1] is None:
            return self._cold_dependency_beside(resource, native, other, held)
        if not observed[2] or held[0] == observed[2]:
            return False
        return self.permitted_model(resource, other) is True

    def _cold_dependency_beside(self, resource, native, model, held):
        """A cold vision child of a parked turn loads on its own granted reservation.

        Rule 3b: the turn lent its worker (or there was room), so the child's
        exact staged reservation is granted and the cold fit read the host
        fresh. Only a queued dependency call qualifies; any other cold model
        still waits for the stricter pair rule. The native must already be
        loaded (running or resident): a staged cold native is not in the
        memory reading either fit was checked against. A call counts if it
        yielded its own turn, with or without a continuation row
        (own_tool_models).
        """
        if self.last_model.get((resource, native), {}).get('reason') not in (
                'native_worker_active', 'native_worker_resident'):
            return False
        claim = self.observed_cold_reservations.get((resource, model))
        if (claim is None or claim[1] <= time.time() or claim[0] == held[0]
                or model not in self.runtime.queue.supervisor.journal.own_tool_models(resource)):
            return False
        try:
            intent = self.runtime.manager.initial_reservations.snapshot(model)
        except (OSError, RuntimeError, AttributeError):
            return False
        if not intent or intent.get('state') != 'reserved' or intent.get('lease_id') != claim[0]:
            return False
        return self.permitted_model(resource, model) is True

    def permitted_native_pair(self, resource, first, second, incumbent, candidate):
        running = self.native_leases.get((resource, first))
        staged = self.native_leases.get((resource, second))
        if (self.paused or incumbent is None or candidate is None or not running or not staged
                or self.permitted_model(resource, second) is not True):
            return False
        lease, expiry, execution = running
        next_lease, next_expiry, next_execution = staged
        worker = incumbent.worker
        reason = self.last_model.get((resource, first), {}).get('reason')
        if reason == 'cold_fit':
            # A cold peer holds a reservation across tools. Its partner may
            # still need to load, or may already be serving the same turn.
            if (lease == next_lease or worker.binding.port == candidate.worker.binding.port
                    or not self._reserved_cold_native(resource, first, incumbent, running)
                    or self.runtime.queue.supervisor.journal.has_active_model(resource, first)):
                return False
            if self.last_model.get((resource, second), {}).get('reason') == 'native_worker_resident':
                resident = candidate.resident
                return (next_expiry > time.time() and next_execution is None and not candidate.active
                        and resident is not None and resident.lease == next_lease
                        and resident.binding is candidate.worker.binding
                        and resident.execution == candidate.worker.execution and candidate.resident_ready())
            return self._reserved_cold_native(resource, second, candidate, staged)
        if reason == 'native_worker_active':
            # With engine slots the process passes between the calls sharing
            # it (doc 1205 I-3); the observed lease and binding still decide.
            owner = worker.execution if getattr(incumbent, 'slots', 1) > 1 else execution
            owns = (owner is not None and incumbent.active.get(owner) == (lease, worker.binding)
                    and worker.execution == owner)
        elif reason == 'native_worker_resident':
            resident = incumbent.resident
            owns = (execution is None and not incumbent.active and resident is not None
                    and resident.lease == lease and resident.binding is worker.binding
                    and resident.execution == worker.execution and incumbent.resident_ready()
                    and self.permitted_model(resource, first) is True)
        else:
            return False
        next_resident = getattr(candidate, 'resident', None)
        return (owns and expiry > time.time() and next_expiry > time.time() and lease != next_lease
                and next_execution is None and worker.process is not None
                and worker.process.returncode is None and not candidate.active
                and (candidate.worker.execution is None
                     or (next_resident is not None and next_resident.lease == next_lease
                         and next_resident.binding is candidate.worker.binding
                         and candidate.worker.execution == next_resident.execution))
                and worker.binding.port != candidate.worker.binding.port)

    def permitted_pair(self, resource, first, second):
        incumbent = self.native_lifecycle(first)
        candidate = self.native_lifecycle(second)
        if (incumbent is None) != (candidate is None):
            return self.permitted_native_beside_resident(
                resource, first if incumbent is not None else second,
                second if incumbent is not None else first)
        if incumbent is not None or candidate is not None:
            return self.permitted_native_pair(resource, first, second, incumbent, candidate)
        if any(self.permitted_model(resource, name) is not True for name in (first, second)):
            return False
        manager = self.runtime.manager
        client = manager.ollama
        if client._backend(first) == client._backend(second):
            return False
        policy = getattr(getattr(self.runtime, 'settings', None), 'stint_policy', None)
        allow_cold = bool(policy and policy.capacity_parallel)
        leases = []
        for model in (first, second):
            observed = self.observed_residency.get((resource, model))
            if observed and getattr(observed[1], 'backend', None) == 'ollama' and observed[2]:
                leases.append(observed[2])
                continue
            if not allow_cold or not observed or observed[1] is not None:
                return False
            from . import config
            from .manager import match_exo_tier, match_vlm_model, match_whisper_model
            if (config.AUTO_EVICT or client._model_key(model) not in client.model_backends
                    or match_exo_tier(model) or match_vlm_model(model) or match_whisper_model(model)):
                return False
            claim = self.observed_cold_reservations.get((resource, model))
            if claim is None or claim[1] <= time.time():
                return False
            try:
                intent = manager.initial_reservations.snapshot(model)
            except (OSError, RuntimeError):
                return False
            if not intent or intent['state'] != 'reserved' or intent['lease_id'] != claim[0]:
                return False
            leases.append(claim[0])
        return len(set(leases)) == len(leases)

    def guard(self,resource):
        """Recheck exact ownership/expiry at dispatch, without network I/O."""
        return any(self.permitted_model(resource,model) is True for model,target in
                   self.runtime.settings.models.items() if target==resource)

    def permitted_model(self,resource,model):
        """True permits dispatch, False confirms unavailability, None is unknown.

        Observation gaps withdraw admission but do not revoke an idle client's
        stint. Ownership drift likewise needs reconciliation, not a guessed
        capacity-loss event. Only an affirmative unavailable observation rotates
        affinity for capacity reasons.
        """
        key=(resource,model)
        if self.paused:
            return None
        provider = self.external.get(model)
        if provider is not None:
            return provider.permitted(resource)
        host_rank = getattr(self.runtime, 'host_rank', None)
        if host_rank is not None and host_rank.owns_local_capacity:
            return False  # Group-owned host cannot run an ordinary local load.
        boundaries = [provider.local_permission() for provider in self.external.values()]
        if any(value is False for value in boundaries):
            return False
        if any(value is None for value in boundaries):
            return None
        native = self.native_lifecycle(model)
        reason = self.last_model.get(key, {}).get('reason')
        if native is not None and reason in ('native_worker_active', 'native_worker_resident'):
            # Ownership was confirmed by the last observation; residency is live state.
            if native.resident is not None:
                return True if native.resident_ready() else None
            if reason == 'native_worker_resident':
                return False if native.active else None
            if native.active and getattr(native, 'slots', 1) > 1:
                # Engine slots (doc 1205 I-3): a running worker takes another
                # call in a free slot with no new memory. Full or unconfirmed
                # is not lost capacity, so it never reads as unavailable.
                return True if native.joinable() else None
        state = self.last_model.get(key,{}).get('state')
        if state == 'unavailable':
            return False
        if state != 'available' or key not in self.observed_residency:
            return None
        model,observed,lease = self.observed_residency[key]
        current = self.runtime.manager.models
        if set(current)-set(self.runtime.settings.models):
            return None
        if observed is None:
            return True if model not in current else None
        return (True if current.get(model) is observed and
                observed.lease_id==lease and self.binding.ready(model) else None)

    def _observe_budget(self, resource, model, lease, device, budget, coverage):
        """Record exact comparison inputs without mistaking device use for model size."""
        key = resource, model
        if device > budget:
            if self._excess_lease.get(key) == lease:
                return
            self._excess_lease[key] = lease
            crossing = 'exceeded'
        else:
            if self._excess_lease.pop(key, None) != lease:
                return
            crossing = 'within'
        try:
            log.info('Resident budget %s resource=%s model=%s lease=%s device_mb=%d budget_mb=%d coverage_mb=%d',
                     crossing, resource, model, lease, device, budget, coverage)
        except Exception:
            # A failed log sink must not invalidate a published capacity decision.
            pass

    def publish(self,resource,state,reason,*,model=None):
        self.revision += 1
        names=[model] if model is not None else [name for name,target in
                    self.runtime.settings.models.items() if target==resource]
        queue=getattr(self.runtime,'queue',None)
        journal=getattr(getattr(queue,'supervisor',None),'journal',None)
        host_rank = getattr(self.runtime, 'host_rank', None)
        value={'state':state,'reason':reason,'revision':self.revision}
        for name in names:
            selected_state, selected_reason = state, reason
            if (state == 'available' and host_rank is not None and host_rank.owns_local_capacity
                    and name not in self.external):
                selected_state, selected_reason = 'unavailable', 'exo_host_rank_owned'
            value={'state':selected_state,'reason':selected_reason,'revision':self.revision}
            if journal is not None:
                journal.capacity_event(resource,name,selected_state,selected_reason)
            self.last_model[resource,name]=value
        self.last[resource]=value
        states=[self.last_model.get((resource,name),{}).get('state','unknown')
                for name,target in self.runtime.settings.models.items() if target==resource]
        aggregate=('available' if 'available' in states else
                   'unknown' if 'unknown' in states else 'unavailable')
        self.runtime.capacity.observe(resource,self.revision,aggregate)

    def pause(self):
        self.paused = True
        for provider in self.external.values():
            provider.invalidate('source_paused')
        self.invalidate('source_paused')

    def invalidate(self,reason='observing'):
        """Withdraw admission before collection, including failed collectors."""
        self.epoch += 1
        self.native_leases.clear()
        for resource in set(self.runtime.settings.models.values()):
            self.publish(resource,'unknown',reason)

    def resume(self):
        self.paused = False  # permission stays unknown until a new observation
        for provider in self.external.values():
            provider.wake()

    async def refresh(self,physical):
        if self.paused:
            handoff = getattr(self.runtime, 'shared_resource', None)
            if (handoff is not None and handoff.snapshot()['phase'] != 'idle'
                    and not getattr(self.runtime, '_external_quiesce', False)):
                handoff.begin()  # reconcile owned metadata, not a compute retry
            return
        # The manager calls this after an actual collect, not its offer cache.
        self.invalidate()
        task = asyncio.create_task(self._serial_refresh(dict(physical),self.epoch))
        self.workers.add(task)
        def finished(done):
            self.workers.discard(done)
            if not done.cancelled():
                done.exception()
        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _serial_refresh(self,physical,epoch):
        async with self.lock:
            if epoch == self.epoch and not self.paused:
                await self._refresh(physical,epoch)

    async def drain(self):
        while pending := tuple(t for t in self.workers if not t.done()):
            await asyncio.shield(asyncio.gather(*pending,return_exceptions=True))

    async def _refresh(self,physical,epoch):
        manager,settings = self.runtime.manager,self.runtime.settings
        self.registry_views = {}
        for model,resource in settings.models.items():
            def publish(state,reason):
                self.publish(resource,state,reason,model=model)
            publish('unknown','observing')
            if self.permission is not True:
                publish('unavailable' if self.permission is False else 'unknown',
                             'work_mode' if self.permission is False else 'work_permission_unknown')
                continue
            provider = self.external.get(model)
            if provider is not None:
                provider.observe_manager()
                provider.publish()
                continue
            boundaries = [provider.local_permission() for provider in self.external.values()]
            if any(value is None for value in boundaries) and not any(value is False for value in boundaries):
                publish('unknown', 'exo_group_ownership_unconfirmed')
                continue
            mm = manager.models.get(model)
            lease = getattr(mm,'lease_id',None)
            try:
                registry = await source_call(manager.sc.get_resource,resource)
                if self.paused or epoch != self.epoch:
                    return
                self.registry_views[resource] = registry
                handoff = getattr(self.runtime, 'shared_resource', None)
                if handoff is not None:
                    foreign = handoff._foreign(registry)  # verifies hold policy and snapshot scope
                    own_debt = any(row.get('service_id') == handoff.initial.service for row in
                                   registry.get('unsettled', []) if isinstance(row, dict))
                    resident = manager.models or any(
                        lifecycle.active or lifecycle.resident is not None
                        for _, lifecycle in self.native_lifecycles(resource))
                    if (foreign is not None and resident
                            and not self.turn_hold(resource, for_service=True)) or own_debt:
                        handoff.begin()  # pause before any available publication
                        return
                    lend = (self.service_lend(resource, registry, foreign)
                            if foreign is not None and resident else None)
                    if lend is not None:
                        # Another turn still holds the device: lend only the
                        # parked turn's own worker to its tool (rule 3b).
                        handoff.begin(lend=lend)
                        return
                    from .manager import VLM_MODELS
                    if mm is not None and any(info['default'] == model for info in VLM_MODELS.values()):
                        child = getattr(mm, 'vlm_process', None)
                        if not getattr(mm, 'managed', False) or child is None:
                            publish('unknown', 'vision_process_ownership_unknown')
                            continue
                        ended = await source_call(child.poll)
                        if self.paused or epoch != self.epoch:
                            return
                        if ended is not None:
                            journal = self.runtime.queue.supervisor.journal
                            if (not getattr(mm, 'in_flight', 0) and self.turn_hold(resource)
                                    and not journal.has_active_model(resource, model)):
                                # A turn holds the device: settle only the dead
                                # vision model's exact lease, not the engines.
                                handoff.begin(lend={'models': (model,), 'contender': None,
                                                    'grant': None})
                            else:
                                handoff.begin()
                            return
                if any(value is False for value in boundaries):
                    # Still run the existing foreign-queue handoff above: a
                    # queued group member must let local residency drain.
                    publish('unavailable', 'exo_group_ownership')
                    continue
                native = self.native_lifecycle(model)
                if native is not None and native.active:
                    # A native worker owns the initial reservation directly.
                    # Its absence from manager.models is expected during a turn.
                    worker = native.worker
                    execution = worker.execution
                    lease, binding = native.active.get(execution, (None, None))
                    if (lease and binding is worker.binding and handoff is not None
                            and (foreign is None or self.turn_hold(resource))
                            and worker.process is not None
                            and worker.process.returncode is None):
                        expiry = self.native_expiry(registry, native, lease)
                        self.native_leases[resource, model] = (lease, expiry, execution)
                        publish('unavailable', 'native_worker_active')
                    else:
                        publish('unknown', 'native_worker_ownership_unconfirmed')
                    continue
                if native is not None and native.resident is not None:
                    # Idle-resident between calls: the worker keeps its exact
                    # lease, like a resident Ollama model. Never the cold path,
                    # whose saved handed_off intent would start a handoff.
                    resident = native.resident
                    if handoff is None or not native.worker.running(resident.execution):
                        publish('unknown', 'native_worker_ownership_unconfirmed')
                        continue
                    expiry = self.native_expiry(registry, native, resident.lease)
                    self.native_leases[resource, model] = (resident.lease, expiry, None)
                    self.observed_residency[resource, model] = (model, None, None)
                    publish('available', 'native_worker_resident')
                    continue
                staged_native = None
                if mm is None:
                    self.observed_cold_reservations.pop((resource,model), None)
                    cold_claim = None
                    from .inference_arbiter import Conflict
                    store=self.binding.actor.store
                    try:
                        former=store.snapshot(self.binding.allocation(model))
                    except Conflict:
                        former=None
                    initial = getattr(manager, 'initial_reservations', None)
                    prior_intent = (await source_call(initial.snapshot,model)
                                    if initial is not None else None)
                    if self.paused or epoch != self.epoch:
                        return
                    needs_initial_retirement = (handoff is not None and former is not None and prior_intent is not None
                        and prior_intent['state'] == 'handed_off')
                    if former is not None and (former['state']!='retired' or needs_initial_retirement):
                        # A cold load owns its claim before it appears in either
                        # model inventory. The old residency row cannot prove the
                        # newly dispatched load absent.
                        if (handoff is not None and self.runtime.queue.supervisor.journal
                                .has_active_model(resource, model)):
                            publish('unknown', 'provider_execution_owns_capacity')
                            continue
                        ended=await source_call(lambda:manager.sc.list_leases(
                            resource_id=resource,service_id=store.service))
                        from .manager import VLM_MODELS, match_whisper_model
                        vision_model=any(info['default']==model for info in VLM_MODELS.values())
                        if vision_model:
                            from .inference_shared_resource import cold_vision_absent
                            absent=await source_call(cold_vision_absent)
                            running=[] if absent is True else None
                        elif match_whisper_model(model) is not None:
                            from .whisper_lifecycle import cold_whisper_absent
                            absent=await source_call(cold_whisper_absent)
                            running=[] if absent is True else None
                        else:
                            running=await source_call(manager.ollama.list_running)
                        if self.paused or epoch!=self.epoch:
                            return
                        if (model in manager.models or not isinstance(running,list)
                                or any(not isinstance(item,dict) or not isinstance(item.get('name'),str)
                                    or item['name'].removesuffix(':latest')==model.removesuffix(':latest')
                                    for item in running)):
                            publish('unknown','previous_residency_unconfirmed')
                            continue
                        matches=[item for item in ended if isinstance(item,dict)
                                 and item.get('id')==former['lease_id']] if isinstance(ended,list) else []
                        if len(matches)!=1:
                            publish('unknown','previous_allocation_unconfirmed')
                            continue
                        store.retire(self.binding.allocation(model),matches[0])
                        if needs_initial_retirement:
                            # Renewal can replace the residency lease while the
                            # initial intent still names its original lease.
                            # Reconcile both exact pointers independently; the
                            # initial actor checks its own saved lease and sizing
                            # successors, not the residency receipt above. Fresh
                            # absence and exact registry evidence remain required; no
                            # foreign-service handoff or resident text drain is
                            # needed to reconcile an already released allocation.
                            await source_call(lambda:initial.reconcile_absent(
                                model, confirm_absent=handoff._absent))
                            if self.paused or epoch != self.epoch:
                                return
                    # Run 3 keeps the existing demand-driven model estimate.
                    # A deployment may explicitly override it, but starting a
                    # queue does not require a fixed whole-machine reservation.
                    required = staged_requirement(model, settings)
                    if required is None:
                        required = await source_call(manager.ollama.memory_estimate_mb,model)
                        if self.paused or epoch != self.epoch:
                            return
                        if type(required) is not int or required <= 0:
                            raise ValueError('model estimate unknown')
                    if model in manager.models:
                        publish('unknown','residency_changed')
                        continue
                    locked_memory = None
                    uses_locked_memory = model in settings.locked_memory_models
                    if uses_locked_memory:
                        from .exo_groups.load_capacity import metal_policy
                        locked_memory = await source_call(metal_policy, physical)
                        if self.paused or epoch != self.epoch:
                            return
                    exclusive = model in settings.exclusive_models
                    owned = None
                    if handoff is not None:
                        initial = manager.initial_reservations
                        required = initial.load_requirement(model, required)
                        pending = self.runtime.queue.supervisor.journal.pending_models(resource)
                        saved = await source_call(initial.snapshot,model)
                        if self.paused or epoch != self.epoch:
                            return
                        journal = self.runtime.queue.supervisor.journal
                        # Rule 3b: a lent worker belongs to its turn. While the
                        # turn is away nobody else stages it, so no older waiter
                        # takes the memory the tool was lent and no row can hold
                        # a place ahead of the turn. Said whether or not anyone
                        # waits for it: a plain cold verdict would leave the
                        # parked turn the group's owner and hold up a new turn
                        # on the other, free engine. An unused row still retires.
                        lent = self.lend_state(resource, model)
                        unused = (model not in pending and saved is not None
                                  and saved['state'] in ('queued', 'reserved'))
                        if lent == 'away' and not unused:
                            publish('unavailable', 'lent_to_tool')
                            continue
                        if model in pending:
                            if saved is not None and saved['state'] in ('unknown','handed_off','retiring'):
                                handoff.begin()
                                return
                            from .inference_arbiter import CapacityDeferred
                            from .inference_reservation import (ReservationExceedsCapacity,
                                SavedReservationEnded, matches_claim)
                            from .manager import LEASE_TTL
                            # Demand takes its place in the registry queue whatever
                            # the host reads now: the queue is first come, first
                            # served for every consumer, and a place in line holds
                            # no bytes. The physical check below gates the load.
                            # A lent worker's returning turn asks first.
                            ahead = {'priority': 'high'} if lent == 'returning' else {}
                            try:
                                owned = await source_call(lambda:initial.stage(model,
                                    resource=resource, service_id=initial.service,
                                    memory_mb=required, ttl_seconds=LEASE_TTL, **ahead))
                            except ReservationExceedsCapacity:
                                publish('unavailable', 'reservation_exceeds_capacity')
                                continue
                            except SavedReservationEnded:
                                # The saved lease ended outside this process (an
                                # admin release, a settled TTL expiry). The handoff
                                # retires that exact id after fresh absence; the
                                # next refresh stages a new place in line.
                                handoff.begin()
                                return
                            except CapacityDeferred:
                                # The lease waits in the resource queue. Say
                                # whose leases hold the memory, from the same
                                # registry read; ours are not a reason.
                                active,ahead = _holders(registry,initial.service)
                                journal.memory_wait(resource,model,required,active,ahead)
                                publish('unavailable','registry_queued')
                                continue
                            if self.paused or epoch != self.epoch:
                                return
                            # Specs-minus-leases includes our reserved-but-not-
                            # loaded grant. Credit only that exact fresh row,
                            # not cached model memory or another service's claim.
                            registry = await source_call(manager.sc.get_resource,resource)
                            handoff._foreign(registry)
                            matches = [row for row in registry['leases'] if row.get('id') == owned]
                            if len(matches) != 1:
                                raise ValueError('staged grant observation unknown')
                            row = matches[0]
                            expiry = datetime.fromisoformat(row['expires_at'].replace('Z','+00:00'))
                            if (row.get('agent_id') != initial.owner or row.get('service_id') != initial.service
                                    or row.get('resource_id') != resource or row.get('status') != 'active'
                                    or not matches_claim({'exclusive': exclusive, 'memory_mb': required}, row)
                                    or expiry.tzinfo is None
                                    or expiry.timestamp() <= time.time()
                                    or type(registry.get('available_memory_mb')) is not int
                                    or registry['available_memory_mb'] < 0):
                                raise ValueError('staged grant is not current exact ownership')
                            if native is not None and handoff._foreign(registry) is None:
                                staged_native = (owned, self.native_expiry(registry, native, owned), None)
                            cold_claim = (owned, expiry.timestamp())
                            if not exclusive:
                                registry = dict(registry, available_memory_mb=registry['available_memory_mb'] + required)
                            physical = await source_call(manager._collect_stats)
                            if uses_locked_memory:
                                locked_memory = await source_call(metal_policy, physical)
                            if self.paused or epoch != self.epoch:
                                return
                        elif saved is not None and saved['state'] in ('queued','reserved'):
                            if journal.has_active_model(resource, model):
                                # A dispatched call has not loaded yet and will
                                # consume this row; nothing to release.
                                publish('unknown', 'provider_execution_owns_capacity')
                                continue
                            else:
                                # Unused reservation (its demand ended or went
                                # elsewhere): retire only that exact row after a
                                # fresh absence read. Running calls continue.
                                handoff.begin(lend={'retire': (model,), 'contender': None,
                                                    'grant': None})
                            return
                    verdict = cold_capacity(resource,required,
                        physical=physical, registry=registry, work_permitted=True,
                        locked_memory=locked_memory, exclusive=exclusive, owned_lease=owned)
                    if handoff is not None:
                        reservation = None
                        if verdict['reason'] == 'physical_capacity' and model in pending:
                            reservation = await source_call(initial.snapshot,model)
                            if self.paused or epoch != self.epoch:
                                return
                        held = (resource, model,
                                reservation['lease_id'] if reservation is not None else None)
                        if reservation is not None and reservation['state'] == 'reserved':
                            # Granted, never handed to a provider, and the host
                            # has not freed the bytes yet. Keep the grant: giving
                            # it back would send this demand behind later
                            # arrivals. The load waits here for the memory, and
                            # the lease's own TTL bounds the wait. Memory held
                            # outside any lease is the fault to fix, not this
                            # demand's place in line.
                            if held not in self.held_for_memory:
                                self.held_for_memory.add(held)
                                log.info(
                                    "Holding granted reservation until host memory frees "
                                    "lease=%s resource=%s model=%s required_mb=%s "
                                    "physical_usable_mb=%s registry_available_mb=%s",
                                    held[2], resource, model, verdict['required_mb'],
                                    verdict['physical_usable_mb'], verdict['registry_available_mb'],
                                )
                        else:
                            self.held_for_memory = {h for h in self.held_for_memory
                                                    if h[:2] != (resource, model)}
                        if verdict['reason'] == 'physical_capacity':
                            journal.memory_wait(resource,model,required)
                        elif verdict['state'] == 'available':
                            journal.memory_wait(resource,model,None)
                    if verdict['state'] == 'available':
                        if cold_claim is not None:
                            self.observed_cold_reservations[resource,model] = cold_claim
                        self.observed_residency[resource,model] = (model,None,None)
                        if staged_native is not None:
                            self.native_leases[resource, model] = staged_native
                    publish(verdict['state'],verdict['reason'])
                    continue
                rows = await source_call(lambda: manager.sc.list_leases(
                    resource_id=resource,service_id=self.binding.actor.store.service,status='active'))
                if self.paused or epoch != self.epoch:
                    return
                if manager.models.get(model) is not mm or mm.lease_id != lease:
                    publish('unknown','residency_changed')
                    continue
                if (not isinstance(registry,dict) or registry.get('id') != resource or
                        registry.get('allocation_mode') != 'shared' or
                        not isinstance(registry.get('leases'),list)):
                    publish('unknown','registry_resource_unknown')
                    continue
                leases = registry['leases']
                if any(not isinstance(row,dict) or row.get('status') not in ('active','queued') or
                       row.get('exclusive') not in (0,1) for row in leases):
                    publish('unknown','registry_leases_unknown')
                    continue
                active = [row for row in leases if row['status'] == 'active']
                if model in settings.exclusive_models:
                    if len(active) != 1 or active[0].get('id') != lease or active[0]['exclusive'] != 1:
                        publish('unknown', 'exclusive_ownership_unconfirmed')
                        continue
                elif any(row['exclusive'] == 1 for row in active):
                    publish('unavailable','exclusive_holder')
                    continue
                if not isinstance(rows,list):
                    raise ValueError('lease observation unknown')
                matches = [row for row in rows if isinstance(row,dict) and row.get('id') == lease]
                if len(matches) != 1:
                    raise ValueError('exact lease unknown')
                receipt = matches[0]
                coverage = self.binding.actor.store.register(model,resource=resource,model=mm.name,receipt=receipt)
                if not self.binding.ready(model):
                    publish('unknown','residency_unconfirmed')
                    continue
                if settings.exclusive_models and model not in settings.reservation_mb:
                    # Existing serving policy reuses a resident model. Keep
                    # measured use/free/reserved bytes separate in telemetry;
                    # do not add the draft's new resident physical-size gate.
                    self.observed_residency[resource,model] = (model,mm,lease)
                    publish('available','resident_existing_policy')
                    continue
                device_budget = coverage['memory_mb']
                # An exclusive holder was proved the only active lease above;
                # its budget is the exclusive coverage, not a sum of shared
                # claims (it has none, so the sum would be zero).
                if (model not in settings.exclusive_models and
                        getattr(getattr(settings, 'stint_policy', None), 'capacity_parallel', False)):
                    # Device use is aggregate. Compare it with the service's
                    # current claims on this pool, while sizing each model
                    # against its own receipt below.
                    now = time.time()
                    own_claims = {
                        row['id']: row['memory_mb'] for row in leases
                        if row.get('service_id') == receipt['service_id']
                        and row.get('agent_id') == receipt['agent_id']
                        and row.get('resource_id') == resource
                        and row['status'] == 'active' and row['exclusive'] == 0
                        and type(row.get('memory_mb')) is int and row['memory_mb'] > 0
                        and datetime.fromisoformat(row['expires_at']).timestamp() > now
                    }
                    if own_claims.get(lease) != receipt['memory_mb']:
                        publish('unknown','aggregate_reservation_unconfirmed')
                        continue
                    device_budget = sum(own_claims.values())
                free,device = physical.get('memory_available_mb'),physical.get('memory_device_inuse_mb')
                if type(free) is not int or free < 0 or type(device) is not int or device < 0:
                    publish('unknown','physical_capacity_unknown')
                elif coverage['memory_mb'] < settings.reservation_mb.get(model,0):
                    publish('unknown','reservation_under_budget')
                elif capacity.usable_mb(free) <= 0:
                    publish('unavailable','host_headroom')
                elif device > device_budget:
                    # Aggregate includes foreign/OS device use: withdraw, but
                    # do not attribute the excess to a model or cancel its work.
                    publish('unavailable','device_usage_exceeds_reservation')
                    self._observe_budget(resource, model, lease, device, device_budget, coverage['memory_mb'])
                else:
                    self.observed_residency[resource,model] = (model,mm,lease)
                    publish('available','resident_reserved_with_headroom')
                    self._observe_budget(resource, model, lease, device, device_budget, coverage['memory_mb'])
            except Exception:
                if epoch == self.epoch:
                    publish('unknown','observation_unconfirmed')
        if epoch == self.epoch and not self.paused and getattr(self.runtime, 'queue', None) is not None:
            for resource in set(settings.models.values()):
                try:
                    self.publish_registry_head(resource)
                except Exception:
                    self.runtime.queue.supervisor.journal.set_registry_head(resource, None)
                    log.warning('Registry head check incomplete resource=%s', resource)
                try:
                    self.release_idle_for_blocked_demand(resource)
                except Exception:
                    log.warning('Idle native worker release check incomplete resource=%s', resource)
                try:
                    handoff = getattr(self.runtime, 'shared_resource', None)
                    lend = None
                    if (handoff is not None and handoff.resource == resource and not self.paused
                            and not getattr(self.runtime, '_external_quiesce', False)
                            and (handoff.task is None or handoff.task.done())
                            and handoff.snapshot()['phase'] == 'idle'):
                        lend = self.return_lend(resource, physical)
                    if lend is not None:
                        handoff.begin(lend=lend)
                        return
                except Exception:
                    log.warning('Lent worker return check incomplete resource=%s', resource)
                try:
                    if self.release_resident_for_registry_head(resource):
                        return  # the handoff paused this source; nothing more to publish
                except Exception:
                    log.warning('Resident release check for registry head incomplete resource=%s', resource)
