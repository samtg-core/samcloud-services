"""Service-owned physical handoff, separate from requester/tool affinity.

Not automatically installed. A fresh registry snapshot/event reconciliation may
ask this actor to yield; the registry remains the only allocation authority.
The local journal stores recovery identities, never another capacity budget.
"""
import asyncio
import json
import logging
import time
import subprocess

from .inference_arbiter import Conflict
from .inference_events import source_call
from .inference_reservation import matches_claim, needs_settlement

log = logging.getLogger(__name__)


def cold_vision_absent():
    """Cold recovery only: process inventory AND refused backend connection.

    This never terminates a process or qualifies live VLM unload. A failed or
    unreadable inventory is unknown; a closed port alone is not absence.
    """
    from .config import VLM_HOST, VLM_PORT
    from .inference_bootstrap import vision_backend_absent
    try:
        result = subprocess.run(['/bin/ps','-axo','command='], capture_output=True,
                                text=True, timeout=5)
        if result.returncode or not result.stdout.strip():
            return False
        for line in result.stdout.splitlines():
            # ps renders command text, not a shell-quoted round-trip. Quoting
            # in an unrelated process must not invalidate the whole inventory.
            args = line.split()
            if (any(args[i:i+2] == ['-m','mlx_vlm.server'] for i in range(len(args)))
                    or any(part.rsplit('/',1)[-1] == 'mlx_vlm.server' for part in args)):
                return False
        return vision_backend_absent(VLM_HOST, VLM_PORT) is True
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


class ResourceHandoff:
    def __init__(self, runtime):
        self.runtime = runtime
        self.initial = runtime.manager.initial_reservations
        resources = set(runtime.settings.models.values())
        if len(resources) != 1:
            raise ValueError('one physical resource per manager handoff required')
        self.resource = resources.pop()
        self.db = runtime.queue.supervisor.journal.db
        self.db.execute('''CREATE TABLE IF NOT EXISTS service_handoffs (
            resource TEXT PRIMARY KEY, phase TEXT NOT NULL, contender TEXT,
            allocations TEXT NOT NULL, updated REAL NOT NULL)''')
        self.task = None
        self.followup = None
        # Rule 3b: worker -> grant of the turn that lent it to its own tool.
        # Advisory scheduling memory only (registry priority, giving way on
        # return); losing it on restart costs that preference, not a lease.
        self.lent = {}
        if self.snapshot()['phase'] != 'idle':
            self._pause()  # restart cannot resurrect stale dispatch permission

    def snapshot(self):
        row = self.db.execute('SELECT * FROM service_handoffs WHERE resource=?',
                              (self.resource,)).fetchone()
        return ({**dict(row), 'allocations':json.loads(row['allocations'])} if row else
                {'resource':self.resource,'phase':'idle','contender':None,'allocations':[]})

    def _save(self, phase, *, contender=None, allocations=None):
        old = self.snapshot()
        # A contender belongs to one handoff. It is kept across that handoff's
        # phases and dropped when the resource leaves or returns to idle, so a
        # later handoff that names none does not report one long gone. Only
        # telemetry and /status read it; no scheduling decision does. Task
        # 1931: lease_ad7ffdcefbd779d5, released 9 Dec, labelled all 77
        # Obelisk handoffs from 9 Dec 19:56 to 10 Dec 18:50 UTC.
        if phase == 'idle' or old['phase'] == 'idle':
            selected = contender
        else:
            selected = contender if contender is not None else old['contender']
        pointers = old['allocations'] if allocations is None else allocations
        now = time.time()
        with self.runtime.queue.supervisor.journal.transaction():
            self.db.execute('INSERT OR REPLACE INTO service_handoffs VALUES(?,?,?,?,?)',
                (self.resource, phase, selected, json.dumps(pointers), now))
            if (phase, selected, pointers) != (old['phase'], old['contender'], old['allocations']):
                self.db.execute('''INSERT INTO metadata_events(kind,at,resource,state,reason)
                    VALUES('service_handoff',?,?,?,?)''', (now,self.resource,phase,selected))

    def _pause(self):
        self.runtime.capacity.pause()
        if self.runtime.capacity_source is not None:
            self.runtime.capacity_source.pause()

    def begin(self, lend=None):
        """Internal wakeup hint, not permission to unload or release.

        Withdraw dispatch synchronously before an await. The service owns the
        returned task; an HTTP/event observer must shield it, not cancel it.
        Repeated hints coalesce, including hints while a handoff is uncertain.

        lend: {'models': (...), 'contender': str, 'grant': id or None} frees
        only those idle models (rule 3b) instead of the whole device.
        {'retire': (...)} retires only those models' unused staged
        reservations. Only an idle handoff can lend; anything else
        reconciles the whole device.
        """
        if self.task is not None and not self.task.done():
            return self.task
        if getattr(self.runtime, '_external_quiesce', False):
            raise RuntimeError('Physical handoff is paused by service quiescence')
        if lend is not None and (self.snapshot()['phase'] != 'idle'
                                 or not (lend.get('models') or lend.get('retire'))):
            lend = None
        self._pause()
        self.task = asyncio.create_task(self._run() if lend is None else self._lend(lend))
        return self.task

    def _foreign(self, view):
        if (not isinstance(view, dict) or view.get('id') != self.resource or
                view.get('expiry_policy') != 'hold' or not isinstance(view.get('leases'), list)):
            raise Conflict('shared resource observation unknown')
        for row in view['leases']:
            if not isinstance(row, dict) or row.get('resource_id') != self.resource:
                raise Conflict('shared lease observation unknown')
        waiting = [r for r in view['leases'] if r.get('status') == 'queued']
        queue = view.get('queue', [])
        if not isinstance(queue, list):
            raise Conflict('shared queue observation unknown')
        first = next((r for r in queue if isinstance(r, dict) and r.get('position') == 1), None)
        if first is None:
            # Older snapshots only listed waiting leases. A sole waiter is
            # unambiguous even without a position or a comparable arrival.
            return waiting[0] if len(waiting) == 1 and waiting[0].get('service_id') != self.initial.service else None
        if first.get('service_id') == self.initial.service:
            return None
        candidate = next((r for r in waiting if r.get('id') == first.get('lease_id')
                          and r.get('agent_id') == first.get('agent_id')
                          and r.get('service_id') == first.get('service_id')), None)
        if candidate is not None and first.get('queued_at'):
            source = getattr(self.runtime, 'capacity_source', None)
            if source is None or not source.external_head_release(self.resource, view):
                return None
        return candidate

    def _allocation(self, rows, model, lease_id):
        matches = [row for row in rows if isinstance(row, dict) and row.get('id') == lease_id]
        if len(matches) != 1:
            raise Conflict('exact physical allocation unknown')
        saved = self.initial.snapshot(model)
        if saved and saved['lease_id'] == lease_id:
            allocation = {key: saved[key] for key in ('model', 'lease_id', 'memory_mb', 'exclusive')}
        else:
            # Only shared grants have sizing/rollover successors. Exclusive
            # ownership always has the original journaled ID and a null size.
            allocation = dict(model=model, lease_id=lease_id, exclusive=0,
                              memory_mb=matches[0].get('memory_mb'))
        self._exact(rows, allocation)
        return allocation

    def _exact(self, rows, allocation):
        matches = [row for row in rows if isinstance(row, dict) and
                   row.get('id') == allocation['lease_id']] if isinstance(rows, list) else []
        if len(matches) != 1:
            raise Conflict('exact physical allocation observation unknown')
        row = matches[0]
        if (row.get('agent_id') != self.initial.owner or
                row.get('service_id') != self.initial.service or
                row.get('resource_id') != self.resource or
                not matches_claim({'exclusive': 0, **allocation}, row)):
            raise Conflict('physical allocation ownership differs')
        return row

    def _native_map(self):
        from .omlx_client import QueuedWorker
        providers = getattr(self.runtime.queue, 'providers', {})
        return {model: provider.lifecycle for model, provider in providers.items()
                if isinstance(provider, QueuedWorker)
                and self.runtime.settings.models.get(model) == self.resource}

    def _natives(self):
        return list(self._native_map().values())

    def _turn_hold(self):
        source = getattr(self.runtime, 'capacity_source', None)
        return source is not None and source.turn_hold(self.resource, for_service=True)

    def _own_head(self, view):
        """(model, lease) of our registry head that only our residency keeps out, or None.

        Recomputed from the fresh view after quiescence, with the strict turn
        hold (ticket 1876). An incomplete check is not proof: None.
        """
        source = getattr(self.runtime, 'capacity_source', None)
        if source is None:
            return None
        try:
            return source.resident_head_release(self.resource, view)
        except Exception:
            log.warning('Registry head check incomplete during handoff resource=%s', self.resource)
            return None

    async def _retire_natives(self):
        """Idle-resident native workers end through their own stop -> reconcile path."""
        for lifecycle in self._natives():
            await lifecycle.release_resident('resource_handoff')
            if lifecycle.active or lifecycle.resident is not None:
                raise Conflict('native worker still owns the resource')

    def _absent(self, model):
        from .manager import VLM_MODELS
        if model in self.runtime.manager.models:
            return False
        if any(info['default'] == model for info in VLM_MODELS.values()):
            # Only cold recovery can reach this branch: live VLM unload still
            # refuses durable accounting and admission remains fail-closed.
            return cold_vision_absent()
        from .manager import match_whisper_model
        if match_whisper_model(model) is not None:
            from .whisper_lifecycle import cold_whisper_absent
            return cold_whisper_absent()
        running = self.runtime.manager.ollama.list_running()
        return (isinstance(running, list) and all(isinstance(row, dict) and
            isinstance(row.get('name'), str) and row['name'].removesuffix(':latest') !=
            model.removesuffix(':latest') for row in running))

    async def _run(self):
        manager = self.runtime.manager
        try:
            # This task outlives its observers. Unknown native work prevents
            # unloading even if there is no remaining Python worker task.
            self._save('draining')
            if (await self.runtime.quiesce(_resource_handoff=True)).get('drained') is not True:
                self._save('uncertain')
                return self.snapshot()
            saved = self.snapshot()
            view = await source_call(manager.sc.get_resource, self.resource)
            foreign = self._foreign(view)
            own_debt = any(row.get('service_id') == self.initial.service for row in
                           view.get('unsettled', []) if isinstance(row, dict))
            allocations = saved['allocations']
            if not allocations:
                from .manager import VLM_MODELS
                vision = {info['default'] for info in VLM_MODELS.values()}
                ended_child = any(model in vision and getattr(mm,'managed',False)
                    and getattr(mm,'vlm_process',None) is not None
                    and mm.vlm_process.poll() is not None
                    for model,mm in manager.models.items())
                natives = self._natives()
                resident = manager.models or any(
                    lifecycle.active or lifecycle.resident is not None for lifecycle in natives)
                # A queued foreign lease waits for the turn holding this device
                # to end; unsettled debt or a dead vision child cannot wait.
                foreign_wins = foreign is not None and not self._turn_hold()
                # Our own registry head, kept out only by our residency, waits
                # likewise, but for any turn: the strict hold, not only one
                # held against a foreign service (ticket 1876).
                head = None
                if not foreign_wins and resident and not own_debt and not ended_child:
                    head = self._own_head(view)
                    if head is None:
                        return self._finish()
                await self._retire_natives()
                rows = await source_call(lambda:manager.sc.list_leases(
                    resource_id=self.resource, service_id=self.initial.service))
                for model, mm in list(manager.models.items()):
                    if self.runtime.settings.models.get(model) != self.resource:
                        raise Conflict('unconfigured residency prevents handoff')
                    allocations.append(self._allocation(rows, model, mm.lease_id))
                # An expired owner can outlive manager inventory or a restart.
                # Recover ONLY exact pointers already in this service's journals,
                # never a latest identity-wide lease or a similar byte count.
                pending = set(self.runtime.queue.supervisor.journal.pending_models(self.resource))
                for model in self.runtime.settings.models:
                    if model in manager.models:
                        continue
                    known_ids = set()
                    intent = await source_call(self.initial.snapshot,model)
                    if intent is not None and intent['state'] == 'unknown' and not intent['lease_id']:
                        raise Conflict('initial allocation identity is still unknown')
                    if intent is not None and intent['state'] != 'retired' and intent['lease_id']:
                        known_ids.add(intent['lease_id'])
                    actor = getattr(self.runtime, 'residency_actor', None)
                    if actor is not None:
                        try:
                            prior = actor.store.snapshot(model)
                        except Conflict:
                            prior = None
                        if prior is not None and prior['state'] != 'retired':
                            known_ids.add(prior['lease_id'])
                    for lease_id in sorted(known_ids):
                        allocation = self._allocation(rows, model, lease_id)
                        row = self._exact(rows, allocation)
                        # A cleanup can promote a waiting reservation while it
                        # is draining. Leave that demand in the registry's
                        # original position, also when another service waits:
                        # the queue is first come, first served for every
                        # consumer, so a later foreign lease waits behind it.
                        if (model in pending and intent is not None
                                and intent['lease_id'] == lease_id
                                and intent['state'] in ('queued', 'reserved')
                                and row['status'] in ('queued', 'active')):
                            continue
                        allocations.append(allocation)
                # Save exact IDs BEFORE unloading can erase manager inventory.
                contender = foreign['id'] if foreign else head[1] if head else None
                self._save('unloading', contender=contender, allocations=allocations)
            await self._retire_natives()
            for allocation in allocations:
                await self._settle(allocation)
            return self._finish()
        except asyncio.CancelledError:
            self._save('uncertain')
            raise  # cancellation never resumes or declares physical settlement
        except Exception:
            return self._failed()

    def _failed(self):
        self._save('uncertain')
        # A failed unload may still own residency. Keep metadata renewal
        # available while dispatch remains paused and reconciliation waits.
        manager = self.runtime.manager
        binding = getattr(manager, 'residency_renewal', None)
        if manager.models and binding is not None:
            binding.resume()
        return self.snapshot()

    async def _settle(self, allocation):
        """Unload one exact manager allocation, confirm absence, then release it."""
        manager = self.runtime.manager
        model = allocation['model']
        mm = manager.models.get(model)
        if mm is not None:
            if mm.lease_id != allocation['lease_id']:
                raise Conflict('residency pointer changed during handoff')
            await source_call(lambda:manager.unload(model, require_confirmed=True))
        if await source_call(self._absent, model) is not True:
            raise Conflict('provider absence unconfirmed')
        # Retire initial/sizing intents too, including their expired
        # hold-policy charges. This operation reconfirms backend absence.
        if await source_call(self.initial.snapshot,model) is not None:
            await source_call(lambda:self.initial.reconcile_absent(
                model, confirm_absent=self._absent))
        rows = await source_call(lambda:manager.sc.list_leases(
            resource_id=self.resource, service_id=self.initial.service))
        row = self._exact(rows, allocation)
        if row.get('status') == 'active' or needs_settlement(row):
            if await source_call(self._absent, model) is not True:
                raise Conflict('provider absence changed before settlement')
            await source_call(manager.sc.release_lease, allocation['lease_id'])
            rows = await source_call(lambda:manager.sc.list_leases(
                resource_id=self.resource, service_id=self.initial.service))
            row = self._exact(rows, allocation)
        if row.get('status') not in ('released', 'expired', 'cancelled') or needs_settlement(row):
            raise Conflict('physical release unconfirmed')

    def _lendable(self, lend):
        """Synchronous recheck after dispatch paused; any change declines the lend."""
        journal = self.runtime.queue.supervisor.journal
        natives = self._native_map()
        grant = lend.get('grant')
        if grant is not None and journal.lent_turn(grant) != 'away':
            return False  # the turn called again, ended or runs: its worker stays
        for model in lend.get('models', ()):
            if self.runtime.settings.models.get(model) != self.resource:
                return False
            if journal.has_active_model(self.resource, model) or journal.shares_worker(self.resource, model):
                return False
            lifecycle = natives.get(model)
            if lifecycle is not None:
                if lifecycle.active or lifecycle.resident is None:
                    return False
                continue
            mm = self.runtime.manager.models.get(model)
            if mm is None or getattr(mm, 'in_flight', 0) or not getattr(mm, 'managed', False):
                return False
        pending = set(journal.pending_models(self.resource)) if lend.get('retire') else ()
        for model in lend.get('retire', ()):
            lifecycle = natives.get(model)
            saved = self.initial.snapshot(model)
            if (self.runtime.settings.models.get(model) != self.resource or model in pending
                    or journal.has_active_model(self.resource, model)
                    or model in self.runtime.manager.models
                    or (lifecycle is not None and (lifecycle.active or lifecycle.resident is not None))
                    or saved is None or saved['state'] not in ('queued', 'reserved')):
                return False
        return True

    async def _lend(self, lend):
        """Rule 3b: free only the named idle worker or model; the rest keep running.

        No quiescence: running calls on the other worker carry on, and only
        dispatch waits while the lent worker stops. Each native worker ends
        through its own stop -> absence -> exact reservation reconciliation;
        a managed model through the same exact unload and release as _run.
        A 'retire' entry releases only a staged reservation nothing will use,
        after a fresh absence read. Anything unconfirmed leaves the handoff
        uncertain, as _run does.
        """
        manager = self.runtime.manager
        try:
            self._save('lending', contender=lend.get('contender'), allocations=[])
            source = getattr(self.runtime, 'capacity_source', None)
            if source is not None:
                await source.drain()
            if not self._lendable(lend):
                # Work reached the model before dispatch paused: no lend.
                result = self._finish()
                self._observe()
                return result
            natives = self._native_map()
            # Exact pointers, taken before any await can change inventory.
            leases = {model: manager.models[model].lease_id
                      for model in lend.get('models', ()) if model not in natives}
            rows = None
            for model in lend.get('models', ()):
                lifecycle = natives.get(model)
                if lifecycle is not None:
                    log.info('Lending native worker resource=%s model=%s to=%s',
                             self.resource, model, lend.get('contender'))
                    await lifecycle.release_resident('resource_lend')
                    if lifecycle.active or lifecycle.resident is not None:
                        raise Conflict('native worker still owns the resource')
                    continue
                if rows is None:
                    rows = await source_call(lambda:manager.sc.list_leases(
                        resource_id=self.resource, service_id=self.initial.service))
                log.info('Unloading idle model resource=%s model=%s for=%s',
                         self.resource, model, lend.get('contender'))
                await self._settle(self._allocation(rows, model, leases[model]))
            for model in lend.get('retire', ()):
                log.info('Retiring unused reservation resource=%s model=%s', self.resource, model)
                result = await source_call(lambda:self.initial.reconcile_absent(
                    model, confirm_absent=self._absent))
                if result.get('state') != 'retired':
                    raise Conflict('unused reservation retirement unconfirmed')
            if lend.get('grant') is not None:
                for model in lend.get('models', ()):
                    self.lent[model] = lend['grant']
            result = self._finish()
            self._observe()
            return result
        except asyncio.CancelledError:
            self._save('uncertain')
            raise
        except Exception:
            return self._failed()

    def _observe(self):
        """A fresh observation after a lend, so the other worker's next call need not wait."""
        source = getattr(self.runtime, 'capacity_source', None)
        manager = self.runtime.manager
        if source is None or source.paused or not hasattr(manager, '_collect_stats'):
            return
        async def observe():
            await source.refresh(await source_call(manager._collect_stats))
        def observed(task):
            if not task.cancelled() and task.exception() is not None:
                log.warning('Observation after lend incomplete resource=%s: %s',
                            self.resource, type(task.exception()).__name__)
        self.followup = asyncio.create_task(observe())
        self.followup.add_done_callback(observed)

    def _finish(self):
        self._save('idle', allocations=[])
        if not getattr(self.runtime, '_external_quiesce', False):
            self.runtime.resume()  # requires fresh capacity; never directly pumps
        return self.snapshot()
