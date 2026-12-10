"""Durable single-resource grants, independent of transport and lease policy.

No elapsed-work deadline: a grant explicitly spans one execution or a work
session. The service releases execution grants only after confirmed backend end;
owners release work-session grants at safe boundaries. Disconnect changes nothing.
The service must enforce this journal on EVERY backend-dispatch path before it
can be used as an arbiter; this module alone is not a deployed queue.

Owners passed here must come from verified authentication, not request bodies.
Only the service execution supervisor calls finish/quarantine, never clients.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import time
import uuid



# A writer that meets a reader's lock waits; it does not drop committed-to-be
# work (#1803). On 3 Dec a read-only `sqlite3` query held a SHARED lock on the
# rollback-journal queue for ~4 min; `append_event`'s COMMIT failed with
# `database is locked` after the 10 s busy timeout, the transaction rolled back,
# the supervisor task died, and the call stayed `running` with no worker.
# WAL (below) removes reader/writer blocking; this bound covers a journal that
# could not be switched to WAL, or a writer-writer collision.
COMMIT_BUSY_CEILING_S = 60.0


def _busy(error):
    code = getattr(error, 'sqlite_errorcode', None)
    if code is not None:
        return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or (code & 0xff) in (
            sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(error).lower()
    return 'database is locked' in message or 'database is busy' in message


class NotFound(Exception):
    """Same answer for nonexistent and other-owner records."""


class Conflict(Exception):
    pass


class LifecycleStale(Conflict):
    """The event names older work, not the current scheduling boundary."""


class CapacityDeferred(Exception):
    """Trusted pre-provider refusal, not a timeout or ambiguous backend result.

    The adapter must establish no provider operation started or remains running.
    Never translate a socket failure into this claim. A fresh authoritative
    capacity event, not another consumer request or elapsed time, permits retry.
    """
    def __init__(self, reason):
        if reason not in ('capacity_unavailable', 'work_mode'):
            raise ValueError('typed pre-provider wait reason required')
        self.reason = reason
        super().__init__(reason)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def required(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError("nonempty identifier of at most 512 characters required")
    return value


@dataclass(frozen=True)
class StintPolicy:
    """Service configuration, not consumer-selected execution deadlines.

    Event-driven by default: explicit dependency/tool yields drive handoff.
    Optional experimental clock bounds apply only between confirmed backend
    executions, never as compute deadlines. No policy is enabled implicitly.
    """
    idle_grace_seconds: float | None = None
    fairness_seconds: float | None = None
    parallel_models: tuple[str, ...] = ()
    capacity_parallel: bool = False
    # Head-of-line bound (ticket 1242). A queued call that capacity keeps out
    # (another model is resident) may be passed by other models' turns for at
    # most this long. After it, no other model's turn starts past it and an
    # incumbent that started after it began waiting hands off at its next call
    # boundary, so the resident goes idle and the existing idle-eviction path
    # makes room. Ranked by `priority`: a lower-priority head never holds back
    # higher-priority work. None (the default) keeps the old skip-past rule.
    head_wait_seconds: float | None = None
    priority: tuple[tuple[str, str], ...] = ()

    # A public offering may use any of these independently configured backends.
    worker_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()

    # Doc 1205 I-3: each worker of a worker group serves up to this many calls
    # at once, and a turn holds one slot, not the whole worker. A parked turn
    # (its own tool round, its dependency child, a return) keeps its slot and
    # its KV cache while another turn runs in another slot. 1 is exactly the
    # one-holder-per-worker scheduling. Workers outside worker groups always
    # have one slot. Slots add no memory: the worker's one reservation covers
    # every slot (Splash gives each of its --max-concurrent-requests the full
    # context inside --max-memory).
    slots_per_worker: int = 1

    PRIORITY_RANK = {'low': 0, 'normal': 1, 'high': 2}
    MAX_SLOTS_PER_WORKER = 8

    def rank(self, model):
        return self.PRIORITY_RANK[dict(self.priority).get(model, 'normal')]

    @property
    def parallel_enabled(self):
        return self.capacity_parallel or bool(self.parallel_models)

    def slots(self, model):
        """How many calls and parked turns this worker can hold at once."""
        if self.slots_per_worker > 1 and any(model in members for _, members in self.worker_groups):
            return self.slots_per_worker
        return 1

    def __post_init__(self):
        if type(self.capacity_parallel) is not bool or (self.capacity_parallel and self.parallel_models):
            raise ValueError("choose either capacity-based or legacy model-pair scheduling")
        if (type(self.slots_per_worker) is not int
                or not 1 <= self.slots_per_worker <= self.MAX_SLOTS_PER_WORKER):
            raise ValueError(f'slots_per_worker must be an integer from 1 to {self.MAX_SLOTS_PER_WORKER}')
        if self.slots_per_worker > 1 and not self.worker_groups:
            raise ValueError('slots_per_worker above 1 requires capacity-managed worker groups')
        groups = self.worker_groups.items() if isinstance(self.worker_groups, Mapping) else self.worker_groups
        normalized = []
        claimed = set()
        for offering, workers in groups:
            if (not self.capacity_parallel or not isinstance(workers, (list, tuple))
                    or not workers or workers[0] != offering
                    or any(not isinstance(name, str) or not name.strip() for name in workers)
                    or len(set(workers)) != len(workers) or claimed.intersection(workers)):
                raise ValueError('worker groups require distinct capacity-managed workers headed by the offering')
            normalized.append((offering, tuple(workers)))
            claimed.update(workers)
        object.__setattr__(self, 'worker_groups', tuple(normalized))
        names = self.parallel_models
        if not isinstance(names, (tuple, list)) or (names and
                (len(names) != 2 or any(not isinstance(n, str) or not n.strip() for n in names)
                 or names[0] == names[1])):
            raise ValueError('parallel scheduling requires two distinct model names')
        object.__setattr__(self, 'parallel_models', tuple(names))
        priority = self.priority.items() if isinstance(self.priority, Mapping) else self.priority
        try:
            priority = tuple(sorted((str(m), str(v)) for m, v in priority))
        except (TypeError, ValueError):
            raise ValueError('stint priority must map model names to low, normal or high') from None
        if any(not m.strip() or v not in self.PRIORITY_RANK for m, v in priority):
            raise ValueError('stint priority must map model names to low, normal or high')
        object.__setattr__(self, 'priority', priority)
        for value in (self.idle_grace_seconds, self.fairness_seconds, self.head_wait_seconds):
            if value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or value <= 0):
                raise ValueError('positive finite stint policy bounds required')


class Arbiter:
    def __init__(self, path, *, stint_policy=None):
        if stint_policy is not None and not isinstance(stint_policy, StintPolicy):
            raise TypeError('stint_policy must be service-owned StintPolicy')
        self.stint_policy = stint_policy
        # resource -> model the capacity source reports first in the registry
        # queue and held back only by this service's native workers.
        self.registry_heads = {}
        self.foreign_head_arrivals = {}
        path = Path(path)
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(fd).st_mode & 0o077:
                raise PermissionError("inference journal must be private (0600)")
        finally:
            os.close(fd)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        # WAL: readers (queue-watch, turn-hold-report, health reports, an
        # operator's sqlite3) never block this writer, and it never blocks them.
        # The mode is persistent in the file; switching needs a moment with no
        # other connection mid-transaction, so a refusal is logged and retried
        # on the next open rather than failing the service (#1803).
        try:
            mode = self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        except sqlite3.OperationalError as error:
            if not _busy(error):
                raise
            mode = 'busy'
        self.journal_mode = str(mode).lower()
        if self.journal_mode != 'wal':
            logging.getLogger(__name__).warning(
                'Inference journal stays in %s mode; readers can delay commits until the next open',
                self.journal_mode)
        # FULL, not WAL's usual NORMAL: an acknowledged grant, call or terminal
        # result is the durable record clients reattach to after a crash, and
        # NORMAL may lose the last commits on power loss.
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS grants (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                owner TEXT NOT NULL,
                client_key TEXT NOT NULL,
                resource TEXT NOT NULL,
                model TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN
                    ('queued','granted','uncertain','released','cancelled')),
                release_requested INTEGER NOT NULL DEFAULT 0,
                active_execution TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL,
                UNIQUE(owner,client_key)
            );
            CREATE TABLE IF NOT EXISTS inference_grant_bindings (
                grant_id TEXT PRIMARY KEY REFERENCES grants(id),
                issuer TEXT NOT NULL, subject_id TEXT NOT NULL, binding TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS executions (
                id TEXT PRIMARY KEY,
                grant_id TEXT NOT NULL REFERENCES grants(id),
                client_key TEXT NOT NULL,
                request TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN
                    ('queued','running','uncertain','complete','failed','cancelled')),
                result TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL,
                UNIQUE(grant_id,client_key)
            );
            -- State follows the potentially very large saved request. Without
            -- a covering index, metadata-only scheduling/health reads traverse
            -- historical request overflow pages on the asyncio event loop.
            CREATE INDEX IF NOT EXISTS executions_state_grant_created
                ON executions(state,grant_id,created);
            CREATE TABLE IF NOT EXISTS execution_events (
                execution_id TEXT NOT NULL REFERENCES executions(id),
                seq INTEGER NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('delta','terminal')),
                data TEXT NOT NULL,
                PRIMARY KEY(execution_id,seq)
            );
            -- Metadata-only transitions, committed with the state they describe.
            -- No synthetic backfill: old journals lack historical timing.
            CREATE TABLE IF NOT EXISTS execution_lifecycle (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                execution_id TEXT NOT NULL REFERENCES executions(id),
                state TEXT NOT NULL,
                at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS resource_waits (
                resource TEXT PRIMARY KEY,
                reason TEXT NOT NULL,
                since REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dependency_continuations (
                execution_id TEXT PRIMARY KEY REFERENCES executions(id),
                parent_grant_id TEXT NOT NULL REFERENCES grants(id),
                parent_queue_order INTEGER NOT NULL,
                phase TEXT NOT NULL CHECK(phase IN ('pending','active','returned','closed'))
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_parent_continuation
                ON dependency_continuations(parent_grant_id) WHERE phase!='closed';
            CREATE INDEX IF NOT EXISTS lifecycle_execution
                ON execution_lifecycle(execution_id,seq);
            CREATE TRIGGER IF NOT EXISTS lifecycle_insert AFTER INSERT ON executions
            BEGIN
                INSERT INTO execution_lifecycle(execution_id,state,at)
                VALUES(NEW.id,NEW.state,NEW.created);
            END;
            CREATE TRIGGER IF NOT EXISTS lifecycle_change AFTER UPDATE OF state ON executions
            WHEN NEW.state != OLD.state
            BEGIN
                INSERT INTO execution_lifecycle(execution_id,state,at)
                VALUES(NEW.id,NEW.state,NEW.updated);
            END;
        """)
        # Existing offline journals used work-session semantics. Serialize the
        # additive migration so independent callers cannot race ALTER TABLE.
        with self.transaction():
            columns = {row['name'] for row in self.db.execute('PRAGMA table_info(grants)')}
            if 'lifetime' not in columns:
                self.db.execute("ALTER TABLE grants ADD COLUMN lifetime TEXT NOT NULL "
                    "DEFAULT 'work_session' CHECK(lifetime IN ('work_session','execution'))")
            for name, declaration in (
                ('requested_model', 'TEXT'), ('offering', 'TEXT'), ('worker_assigned', 'INTEGER NOT NULL DEFAULT 1'),
                ('queue_order', 'INTEGER'), ('stint_started', 'REAL'),
                ('idle_since', 'REAL'), ('yield_requested', 'INTEGER NOT NULL DEFAULT 0'),
                ('handoff_reason', 'TEXT'),
            ):
                if name not in columns:
                    self.db.execute(f'ALTER TABLE grants ADD COLUMN {name} {declaration}')
            if 'parallel_slot' not in columns:
                self.db.execute("ALTER TABLE grants ADD COLUMN parallel_slot INTEGER NOT NULL DEFAULT 0 "
                                "CHECK(parallel_slot IN (0,1))")
            if stint_policy and stint_policy.capacity_parallel:
                self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_primary_owner ON grants(resource) "
                                "WHERE state IN ('granted','uncertain') AND parallel_slot=0")
                if stint_policy.slots_per_worker > 1:
                    # Several owners share one worker; dispatch counts them
                    # against its slots (doc 1205 I-3).
                    self.db.execute('DROP INDEX IF EXISTS one_owner_per_model')
                elif self.db.execute("""SELECT 1 FROM grants WHERE state IN ('granted','uncertain')
                        GROUP BY resource,model HAVING COUNT(*)>1 LIMIT 1""").fetchone():
                    # Back from engine slots with two owners still on one
                    # worker: dispatch admits no further one (one slot each),
                    # and the index returns on the first open after they end.
                    logging.getLogger(__name__).warning(
                        'Inference journal has several owners on one worker; '
                        'one_owner_per_model waits until they end')
                else:
                    self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_owner_per_model ON grants(resource,model) "
                                    "WHERE state IN ('granted','uncertain')")
                self.db.execute('DROP INDEX IF EXISTS one_owner_per_slot')
                self.db.execute('DROP INDEX IF EXISTS one_resource_owner')
            elif stint_policy and stint_policy.parallel_models:
                self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_owner_per_slot ON grants(resource,parallel_slot) "
                                "WHERE state IN ('granted','uncertain')")
                self.db.execute('DROP INDEX IF EXISTS one_resource_owner')
            else:
                # Refuse an incompatible downgrade while two live owners need reconciliation.
                self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_resource_owner ON grants(resource) "
                                "WHERE state IN ('granted','uncertain')")
            self.db.execute('UPDATE grants SET queue_order=seq WHERE queue_order IS NULL')
            self.db.execute("""UPDATE grants SET stint_started=COALESCE(stint_started,updated),
                idle_since=COALESCE(idle_since,updated)
                WHERE state='granted' AND active_execution IS NULL""")
            execution_columns = {row['name'] for row in self.db.execute('PRAGMA table_info(executions)')}
            if 'yield_grant_keys' not in execution_columns:
                self.db.execute("ALTER TABLE executions ADD COLUMN yield_grant_keys TEXT NOT NULL DEFAULT '[]'")
            if 'wait_reason' not in execution_columns:
                self.db.execute('ALTER TABLE executions ADD COLUMN wait_reason TEXT')
            if stint_policy and stint_policy.worker_groups:
                # Older journals could leave a pooled child unassigned when its
                # admitted parent requested a physical replica by name.
                dependencies = self.db.execute("""
                    SELECT g.id,g.offering,p.model AS worker FROM dependency_continuations h
                    JOIN executions e ON h.execution_id=e.id JOIN grants g ON g.id=e.grant_id
                    JOIN grants p ON p.id=h.parent_grant_id
                    WHERE h.phase IN ('pending','active') AND e.state='queued'
                      AND g.state='queued' AND g.worker_assigned=0 AND g.lifetime='execution'
                      AND p.owner=g.owner AND p.resource=g.resource AND p.worker_assigned=1
                      AND (p.state='granted' OR (p.state='queued' AND p.handoff_reason='dependency_wait'))
                """).fetchall()
                for row in dependencies:
                    self._inherit_worker(row['id'], row['offering'], row['worker'])
                # Turns that ended before turn-end release existed still hold
                # their worker (Obelisk, 9 Dec: queued explicit_yield and
                # parallel_call_ended grants, all assigned). Release them once.
                for row in self.db.execute("""SELECT * FROM grants WHERE state='queued'
                        AND lifetime='work_session' AND worker_assigned=1 AND release_requested=0
                        AND handoff_reason IN ('explicit_yield','idle_grace','parallel_call_ended')""").fetchall():
                    if self._turn_over(row):
                        self._release_worker(row['id'])
        from .inference_telemetry import install, notify
        install(self.db)
        self._telemetry_seq = self.db.execute('SELECT COALESCE(MAX(seq),0) FROM metadata_events').fetchone()[0]
        notify(self.path,self._telemetry_seq)

    def close(self):
        self.db.close()

    def _commit(self, ceiling=None):
        """COMMIT, waiting out a lock rather than discarding the work.

        A COMMIT that fails with SQLITE_BUSY leaves the transaction open and may
        be retried (sqlite.org/lang_transaction.html). Each attempt already waits
        the connection's busy timeout; this loop retries until the ceiling, then
        raises so the caller rolls back. Any other error raises at once.
        """
        deadline = time.monotonic() + (COMMIT_BUSY_CEILING_S if ceiling is None else ceiling)
        delay = 0.05
        while True:
            try:
                self.db.execute("COMMIT")
                return
            except sqlite3.OperationalError as error:
                if not _busy(error) or time.monotonic() >= deadline:
                    raise
                logging.getLogger(__name__).warning('Inference journal commit waiting on a lock')
                time.sleep(delay)
                delay = min(delay * 2, 1.0)

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._commit()
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        if hasattr(self,'_telemetry_seq'):
            latest=self.db.execute('SELECT COALESCE(MAX(seq),0) FROM metadata_events').fetchone()[0]
            if latest != self._telemetry_seq:
                self._telemetry_seq=latest
                from .inference_telemetry import notify
                notify(self.path,latest)

    def capacity_event(self,resource,model,state,reason):
        """Trusted capacity source only; metadata committed before dispatch wake."""
        if state not in ('available','unavailable','unknown'):
            raise ValueError('explicit observation state required')
        with self.transaction():
            self.db.execute('''INSERT INTO metadata_events(kind,at,resource,model,state,reason)
                VALUES('capacity',?,?,?,?,?)''',(time.time(),resource,model,state,reason))

    def _owned(self, grant_id, owner):
        row = self.db.execute("SELECT * FROM grants WHERE id=? AND owner=?",
                              (grant_id, owner)).fetchone()
        if row is None:
            raise NotFound()
        return row

    def _next_order(self):
        # Called inside a write transaction, including across journal connections.
        return self.db.execute('SELECT COALESCE(MAX(queue_order),0)+1 FROM grants').fetchone()[0]

    def _ready_grant(self, resource, excluding='', permitted_model=None, skip_models=(), *, external_arrival=None):
        rows = self.db.execute("""SELECT g.* FROM grants g
            WHERE g.resource=? AND g.state='queued' AND g.id!=? AND EXISTS
            (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued')
            ORDER BY g.queue_order""", (resource, excluding)).fetchall()
        if external_arrival is None:
            external_arrival = self.foreign_head_arrivals.get(resource)
        slotted = self._slotted
        if slotted:
            holders = self._slot_holders(resource, excluding)
        else:
            parked = self._parked_workers(resource, excluding)
        for row in rows:
            if self._passes_external_head(external_arrival, row):
                continue
            for worker in (self._slot_order(row, holders) if slotted else self._workers_for(row)):
                if worker in skip_models:
                    continue
                if slotted:
                    if not self._has_slot(row, worker, holders):
                        continue
                elif not self._past_parked_worker(row, worker, parked):
                    continue
                if permitted_model is None or permitted_model(resource, worker) is True:
                    return dict(row, model=worker)
        return None

    def set_registry_head(self, resource, model, *, foreign_at=None):
        """Capacity source: our model is first in the registry queue (or None).

        The registry grants strictly first come, first served. While our own
        model is first there and only leases we can free keep it out (our
        native workers', or our resident Ollama models'), no other model's
        turn may start past its queued call: running turns finish (every tool
        round included), then the device goes idle and the idle release or
        the resource handoff frees it. Turns placed before it still start.
        Keyed to journal and registry order, with no priority exception and
        no timer (tickets 1242 and 1876; head_wait_seconds stays off on
        Obelisk after aae2a3d).
        """
        required(resource)
        if foreign_at is None:
            self.foreign_head_arrivals.pop(resource, None)
        else:
            self.foreign_head_arrivals[resource] = foreign_at
        if model is None:
            self.registry_heads.pop(resource, None)
        else:
            self.registry_heads[resource] = required(model)

    def _registry_head(self, resource, model=None):
        model = self.registry_heads.get(resource) if model is None else model
        if model is None:
            return None
        if self.stint_policy and self.stint_policy.worker_groups:
            return next((dict(row, model=worker)
                         for row, worker in self._pending_worker_assignments(resource)
                         if row['state'] == 'queued' and worker == model), None)
        return self.db.execute("""SELECT g.* FROM grants g WHERE g.resource=? AND g.model=?
            AND g.state='queued' AND EXISTS (SELECT 1 FROM executions e WHERE e.grant_id=g.id
            AND e.state='queued') ORDER BY g.queue_order LIMIT 1""", (resource, model)).fetchone()

    def registry_head_first(self, resource, model, models):
        """Whether `model`'s queued call is placed before every waiting turn of `models`.

        The capacity source asks this before releasing the resident `models`
        for its registry head (ticket 1876). False when the head model has no
        queued call, when a grant of `models` placed before it still has a
        queued call, or when a parked turn placed before it keeps its place
        (the head could not start past it anyway). Whether a turn holds the
        device is turn_held's question, asked separately. Order only: no
        priority and no timer.
        """
        head = self._registry_head(resource, required(model))
        if head is None:
            return False
        names = sorted(set(models))
        if names and self.db.execute(f"""SELECT 1 FROM grants g WHERE g.resource=?
                AND g.model IN ({','.join('?' for _ in names)}) AND g.release_requested=0
                AND g.state IN ('queued','granted') AND g.queue_order<? AND EXISTS
                (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued')
                LIMIT 1""", (resource, *names, head['queue_order'])).fetchone():
            return False
        place = self._parked_place(resource)
        return place is None or place >= head['queue_order']

    def _aged_head(self, resource, now):
        """The call that has waited past the head-of-line bound, if any.

        The oldest-placed grant with a queued call among the highest waiting
        priority. Returned only once that call has waited head_wait_seconds;
        the caller then refuses to start another model's turn past it.
        """
        policy = self.stint_policy
        if policy is None or policy.head_wait_seconds is None:
            return None
        rows = self.db.execute("""SELECT g.*, (SELECT MIN(e.created) FROM executions e
                WHERE e.grant_id=g.id AND e.state='queued') AS waiting_since
            FROM grants g WHERE g.resource=? AND g.state='queued' AND EXISTS
            (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued')
            ORDER BY g.queue_order""", (resource,)).fetchall()
        if not rows:
            return None
        top = max(policy.rank(row['model']) for row in rows)
        head = next(row for row in rows if policy.rank(row['model']) == top)
        if now - head['waiting_since'] < policy.head_wait_seconds:
            return None
        return head

    def _aged_waiter(self, resource, incumbent, now):
        """Whether any other grant's call has waited past the bound at >= the incumbent's priority."""
        policy = self.stint_policy
        if policy is None or policy.head_wait_seconds is None:
            return False
        rows = self.db.execute("""SELECT g.model FROM grants g WHERE g.resource=? AND g.state='queued'
            AND g.id!=? AND EXISTS (SELECT 1 FROM executions e WHERE e.grant_id=g.id
            AND e.state='queued' AND e.created<=?)""",
            (resource, incumbent['id'], now - policy.head_wait_seconds)).fetchall()
        return any(policy.rank(row['model']) >= policy.rank(incumbent['model']) for row in rows)

    def _passes_aged_head(self, candidate, aged):
        """Whether starting `candidate` would pass a head that has waited too long."""
        return (aged is not None and candidate is not None and candidate['id'] != aged['id']
                and candidate['model'] != aged['model']
                and self.stint_policy.rank(candidate['model']) <= self.stint_policy.rank(aged['model']))

    def earlier_resident_work(self, resource, models, external_arrival):
        """Can a waiting turn use an existing worker before this outside job?

        With engine slots an occupied worker still has room until its slots
        are held, which _ready_grant counts itself.
        """
        occupied = () if self._slotted else {r[0] for r in self.db.execute(
            "SELECT model FROM grants WHERE resource=? AND state IN ('granted','uncertain')", (resource,))}
        return self._ready_grant(resource, permitted_model=lambda _, model: model in models,
                                 skip_models=occupied, external_arrival=external_arrival) is not None

    def _passes_external_head(self, arrival, candidate):
        if arrival is None or self._has_return_credit(candidate['id']):
            return False
        # A queued execution may be the admitted turn's own compaction call.
        # Its parent already lent it the worker and place before parking.
        if candidate['lifetime'] == 'execution' and self.db.execute("""
            SELECT 1 FROM dependency_continuations h
            JOIN executions e ON e.id=h.execution_id
            JOIN grants p ON p.id=h.parent_grant_id
            WHERE e.grant_id=? AND e.state='queued' AND h.phase='active'
              AND p.state='queued' AND p.handoff_reason='dependency_wait'
              AND p.owner=? AND p.resource=? AND p.model=?
              AND h.parent_queue_order=?""",
            (candidate['id'], candidate['owner'], candidate['resource'],
             candidate['model'], candidate['queue_order'])).fetchone():
            return False
        # A grant can belong to one conversation for days. Its creation
        # predates most external jobs even when its next turn is brand new.
        first = self.db.execute("SELECT MIN(created) FROM executions WHERE grant_id=? AND state='queued'",
                                (candidate['id'],)).fetchone()[0]
        return first is not None and first > arrival

    def _passes_registry_head(self, resource, candidate):
        """Whether starting `candidate` would start a turn placed after the registry head.

        Order only: no priority exception and no timer. A turn placed before
        the head, and the head's own model, are never held back.
        """
        head = self._registry_head(resource)
        return (head is not None and candidate is not None and candidate['model'] != head['model']
                and candidate['queue_order'] > head['queue_order'])

    def _parked_cutoff(self, now=None):
        grace = self.stint_policy.idle_grace_seconds if self.stint_policy is not None else None
        if grace is None:
            return None
        return (time.time() if now is None else now) - grace

    def _parked_workers(self, resource, excluding=''):
        # On a capacity-parallel host, a turn whose dependency is running on
        # another model (a vision tool) holds its own worker for the tool's
        # duration, like a turn on its own job: tool waits still hold. A
        # same-worker child occupies that worker itself; a child still waiting
        # for capacity holds nothing.
        cutoff = self._parked_cutoff()
        held = bool(self.stint_policy and self.stint_policy.capacity_parallel)
        return self.db.execute("""SELECT queue_order,model FROM grants g WHERE resource=? AND id!=?
            AND state='queued' AND release_requested=0 AND (
                (handoff_reason='external_wait'
                 AND (? IS NULL OR (idle_since IS NOT NULL AND idle_since>?)))
                OR (? AND handoff_reason='dependency_wait' AND EXISTS (
                    SELECT 1 FROM dependency_continuations h
                    JOIN executions e ON e.id=h.execution_id JOIN grants c ON c.id=e.grant_id
                    WHERE h.parent_grant_id=g.id AND h.phase='active' AND c.model!=g.model
                    AND c.active_execution IS NOT NULL)))
            ORDER BY queue_order""", (resource, excluding, cutoff, cutoff, held)).fetchall()

    def _parked_place(self, resource, excluding=''):
        workers = self._parked_workers(resource, excluding)
        return workers[0]['queue_order'] if workers else None

    def _past_parked_worker(self, row, worker, parked):
        """A parked turn keeps its worker. A sibling of the same offering can serve independently."""
        for holder in parked:
            if holder['queue_order'] >= row['queue_order']:
                break
            groups = self.stint_policy.worker_groups if self.stint_policy else ()
            if worker == holder['model'] or not any(
                    worker in members and holder['model'] in members for _, members in groups):
                return False
        return True

    def _workers_for(self, row):
        """The workers a queued grant may start on, in order of preference.

        A grant with an assigned worker has exactly that worker. A grant of a
        worker group without one may use any member: first the worker it last
        ran on (grants.model, which a turn-end release keeps), where its prefix
        cache is, then the rest in group order. A new grant's model is the
        offering, which heads its group, so it takes the plain group order.
        """
        if not (row['offering'] and not row['worker_assigned'] and self.stint_policy):
            return (row['model'],)
        group = dict(self.stint_policy.worker_groups).get(row['offering'])
        if not group:
            return (row['model'],)
        return tuple(dict.fromkeys((row['model'], *group))) if row['model'] in group else group

    @property
    def _slotted(self):
        """Engine slots are on (doc 1205 I-3): workers are counted, not taken."""
        return bool(self.stint_policy and self.stint_policy.slots_per_worker > 1)

    def _slot_holders(self, resource, excluding=''):
        """worker -> ids of the grants holding one of its slots (doc 1205 I-3).

        An owner holds a slot whether its call runs, it sits between calls or
        it is quarantined (uncertain). So does a turn parked within its turn,
        which keeps its worker's KV cache: on its own tool round
        (external_wait inside the idle grace, or external_return with its
        next call queued) or on its dependency (dependency_wait or
        dependency_return with an open continuation). A parent whose child
        runs on the parent's own worker has handed its slot to that child, so
        the pair holds one slot. Engine slots only; without them a parked turn
        is _parked_workers' business.
        """
        cutoff = self._parked_cutoff()
        holders = {}
        for row in self.db.execute("""SELECT id,model FROM grants g WHERE resource=? AND id!=? AND (
                state IN ('granted','uncertain')
                OR (state='queued' AND release_requested=0 AND worker_assigned=1
                    AND lifetime='work_session' AND (
                    (handoff_reason='external_wait'
                     AND (? IS NULL OR (idle_since IS NOT NULL AND idle_since>?)))
                    OR handoff_reason='external_return'
                    OR (handoff_reason IN ('dependency_wait','dependency_return')
                        AND EXISTS (SELECT 1 FROM dependency_continuations h WHERE h.parent_grant_id=g.id
                                    AND h.phase IN ('pending','active','returned'))
                        AND NOT EXISTS (SELECT 1 FROM dependency_continuations h
                            JOIN executions e ON e.id=h.execution_id JOIN grants c ON c.id=e.grant_id
                            WHERE h.parent_grant_id=g.id AND h.phase='active' AND c.model=g.model
                            AND c.state IN ('granted','uncertain'))))))""",
                (resource, excluding, cutoff, cutoff)):
            holders.setdefault(row['model'], set()).add(row['id'])
        return holders

    def _slot_parents(self, grant_id):
        """Parked parents whose place this grant's queued call took: their slot is the call's."""
        return {row[0] for row in self.db.execute("""SELECT h.parent_grant_id FROM dependency_continuations h
            JOIN executions e ON e.id=h.execution_id WHERE e.grant_id=? AND e.state='queued'
            AND h.phase IN ('pending','active')""", (grant_id,))}

    def _has_slot(self, row, worker, holders):
        """Whether `row` can run on `worker`: its own slot, its parent's, or a free one."""
        others = set(holders.get(worker, ())) - {row['id']}
        if others:
            others -= self._slot_parents(row['id'])
        return len(others) < self.stint_policy.slots(worker)

    def shares_worker(self, resource, worker):
        """Engine slots: more than one grant holds a slot on this worker.

        Rule 3b lends a worker only when the lending turn is its sole holder;
        another turn running or parked in a second slot keeps it loaded.
        Always False without engine slots, where nothing else changes.
        """
        required(resource)
        return self._slotted and len(self._slot_holders(resource).get(worker, ())) > 1

    def _slot_order(self, row, holders):
        """The grant's workers in order of preference, with engine slots.

        A grant that has run keeps I-4's soft affinity: the worker it last ran
        on first (its prefix cache is there), then the group order; the first
        with a free slot wins. Except when a call is running on that worker
        and another member stands empty (no slot holder at all, so nothing
        running): then the empty one comes first. Sharing a running engine
        slows every remaining call of both turns to about 0.6 to 0.7 of its
        speed, while a cold prompt on the empty one is paid once (median
        14.65 s, 45 to 62 s near 100K tokens; #251 review). A last worker
        that is only held by parked or idle turns keeps the cache preference.

        A grant that never ran has no cache anywhere, so it takes the
        least-held worker first (ties in group order) instead of filling the
        first worker's slots while another stands empty: one Splash engine's
        total output is 120.7 tok/s alone and 98.7 to 104.5 tok/s shared by
        2 to 4 calls (doc 1205 §9, 7 Dec).
        """
        workers = self._workers_for(row)
        if len(workers) < 2:
            return workers
        if self.db.execute("SELECT 1 FROM executions WHERE grant_id=? AND state!='queued' LIMIT 1",
                           (row['id'],)).fetchone():
            empty = tuple(worker for worker in workers[1:] if not holders.get(worker))
            if empty and self.has_active_model(row['resource'], workers[0]):
                return (*empty, *(worker for worker in workers if worker not in empty))
            return workers
        return tuple(sorted(workers, key=lambda worker: len(holders.get(worker, ()))))

    def _release_worker(self, grant_id):
        """Turn end: the grant's next call may start on any free worker of its group.

        Within a turn the worker stays assigned: tool rounds (external_wait,
        external_return) and dependency waits (dependency_wait,
        dependency_return) keep it, because that worker holds the turn's KV
        cache. Measured on Obelisk 9 Dec 10:53 UTC (doc 1205 I-4, task 1928):
        calls of grants still assigned to worker A after their turn ended
        waited 20-27 min while worker B was free. grants.model is kept as the
        preference for the next call (_workers_for).

        A grant opened on a worker's own name has no offering. On Obelisk
        every live one predates worker groups (created before 7 Dec), among
        them 8973b3c3 from the 10:53 case. One opened on the group's own name
        joins the group here: that is what submit opens for that name today,
        for any caller, and its public name and binding check are unchanged.
        One opened on another member's name (the -b engine) joins only when
        its owner resubmits with permission for the group (submit's
        member_offering), because a caller permitted only that member keeps a
        grant pinned to it on purpose, and the journal cannot see permissions.
        """
        if not (self.stint_policy and self.stint_policy.worker_groups):
            return
        groups = dict(self.stint_policy.worker_groups)
        row = self.db.execute('SELECT * FROM grants WHERE id=?', (grant_id,)).fetchone()
        if row is None or row['state'] != 'queued' or row['lifetime'] != 'work_session':
            return
        if row['offering'] in groups:
            self.db.execute('UPDATE grants SET worker_assigned=0 WHERE id=?', (grant_id,))
        elif row['offering'] is None and row['requested_model'] is None and row['model'] in groups:
            self.db.execute('UPDATE grants SET offering=model,worker_assigned=0 WHERE id=?', (grant_id,))

    def _turn_over(self, row):
        """A queued work-session grant whose turn has ended (it may still hold its worker)."""
        if row['state'] != 'queued' or row['lifetime'] != 'work_session' or row['release_requested']:
            return False
        if row['handoff_reason'] == 'idle_grace':
            return True
        if row['handoff_reason'] == 'explicit_yield':
            return not self._dependency_outstanding(row)
        return row['handoff_reason'] == 'parallel_call_ended' and self._answered(row)

    def _dependency_outstanding(self, grant):
        """A call of this owner that yielded this grant (yield_grant_keys) has not ended."""
        return self.db.execute("""SELECT 1 FROM executions e JOIN grants c ON c.id=e.grant_id
            WHERE c.owner=? AND c.resource=? AND c.id!=? AND e.state IN ('queued','running','uncertain')
            AND EXISTS (SELECT 1 FROM json_each(e.yield_grant_keys) WHERE value=?) LIMIT 1""",
            (grant['owner'], grant['resource'], grant['id'], grant['client_key'])).fetchone() is not None

    def _answered(self, grant):
        """The grant's last call completed with a final answer, not tool calls, and no dependency returned to it."""
        last = self.db.execute("SELECT id,state FROM executions WHERE grant_id=? AND state!='queued' "
                               "ORDER BY rowid DESC LIMIT 1", (grant['id'],)).fetchone()
        return (last is not None and last['state'] == 'complete'
                and not self._ended_with_tool_calls(last['id']) and not self._has_return_credit(grant['id']))

    def _expire_parked(self, resource, now):
        """A parked turn whose grace lapsed loses its place, like any idle turn."""
        cutoff = self._parked_cutoff(now)
        if cutoff is None:
            return
        for row in self.db.execute("""SELECT id FROM grants WHERE resource=? AND state='queued'
                AND handoff_reason='external_wait' AND (idle_since IS NULL OR idle_since<=?)
                ORDER BY queue_order""", (resource, cutoff)).fetchall():
            self.db.execute("""UPDATE grants SET queue_order=?,stint_started=NULL,idle_since=NULL,
                handoff_reason='idle_grace',updated=? WHERE id=?""", (self._next_order(), now, row['id']))
            self._release_worker(row['id'])

    def _pending_worker_assignments(self, resource):
        """Project queued demand onto physical reservations in arrival order."""
        groups = dict(self.stint_policy.worker_groups)
        rows = self.db.execute("""SELECT g.* FROM grants g
                WHERE g.resource=? AND g.release_requested=0 AND g.state IN ('queued','granted')
                AND EXISTS (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued')
                ORDER BY g.queue_order,g.seq""", (resource,)).fetchall()
        if self._slotted:
            # Each projected call takes a slot, so later waiters spread to
            # the worker that still has one.
            holders = self._slot_holders(resource)
            for row in rows:
                worker = row['model']
                if not row['worker_assigned'] and row['offering'] in groups:
                    worker = next((name for name in self._slot_order(row, holders)
                                   if self._has_slot(row, name, holders)), worker)
                holders.setdefault(worker, set()).add(row['id'])
                yield row, worker
            return
        occupied = {r[0] for r in self.db.execute(
            "SELECT model FROM grants WHERE resource=? AND state IN ('granted','uncertain')",
            (resource,))}
        parked = self._parked_workers(resource)
        for row in rows:
            worker = row['model']
            if not row['worker_assigned'] and row['offering'] in groups:
                worker = next((name for name in self._workers_for(row) if name not in occupied
                               and self._past_parked_worker(row, name, parked)), worker)
            occupied.add(worker)
            yield row, worker

    def pending_models(self, resource):
        """Actual saved inference demand, not an idle requester's affinity."""
        if self.stint_policy and self.stint_policy.worker_groups:
            return list(dict.fromkeys(worker for _, worker in self._pending_worker_assignments(resource)))
        return [row['model'] for row in self.db.execute('''SELECT g.model, MIN(e.created) AS first
            FROM executions e JOIN grants g ON g.id=e.grant_id
            WHERE g.resource=? AND e.state='queued' AND g.state IN ('queued','granted')
                AND g.release_requested=0 GROUP BY g.model ORDER BY first,g.model''', (resource,))]

    def has_active_model(self, resource, model):
        """An exact durable owner may still be loading an unlisted model."""
        return self.db.execute(
            """SELECT 1 FROM grants WHERE resource=? AND model=?
               AND state IN ('granted','uncertain') AND active_execution IS NOT NULL LIMIT 1""",
            (resource, model),
        ).fetchone() is not None

    def dependency_models(self, resource):
        """Models of queued dependency calls (compaction, vision) whose parent turn waits on them."""
        return [row['model'] for row in self.db.execute(
            """SELECT DISTINCT g.model FROM dependency_continuations h
               JOIN executions e ON e.id=h.execution_id JOIN grants g ON g.id=e.grant_id
               WHERE g.resource=? AND h.phase IN ('pending','active') AND e.state='queued'""",
            (resource,))]

    def own_tool_models(self, resource):
        """Models of queued calls that are a turn's own tool call, linked or not.

        dependency_models, plus queued calls whose yield_grant_keys name a live
        work-session turn of the same owner on this resource. A turn can be
        handed off between creating its vision grant and enqueuing the call.
        The parent is then no longer granted, so no continuation is written,
        but the call is still that turn's own tool call (Obelisk, 9 Dec
        18:56:29: the parent went capacity_changed 47 ms before the vision
        call was enqueued). Only the cold-vision-beside rule reads this; the
        idle-release path keeps dependency_models, because it may retire
        workers other turns hold.
        """
        unlinked = [row['model'] for row in self.db.execute(
            """SELECT DISTINCT g.model FROM executions e JOIN grants g ON g.id=e.grant_id
               WHERE e.state='queued' AND e.yield_grant_keys!='[]' AND g.resource=?
                 AND EXISTS (SELECT 1 FROM json_each(e.yield_grant_keys) k JOIN grants p
                             ON p.owner=g.owner AND p.client_key=k.value
                             WHERE p.resource=g.resource AND p.id!=g.id AND p.lifetime='work_session'
                               AND p.release_requested=0 AND p.state IN ('queued','granted'))""",
            (resource,))]
        return list(dict.fromkeys([*self.dependency_models(resource), *unlinked]))

    def turn_held(self, resource, now=None, *, for_service=False, model=None):
        """Whether a conversation turn on this resource still holds it.

        A turn holds the device across all its calls, tool rounds and
        dependency waits, and lets go when it yields, is released, or has been
        idle for the stint idle grace. Running and uncertain work always holds.
        A parent waiting on its dependency (compaction, vision) is held: its
        continuation is pending or active until the child returns it.
        Without an idle grace a granted turn holds until it yields or ends.

        for_service: asked on behalf of a queued foreign service lease. A turn
        parked on its own external job (its lifecycle yield came between tool
        calls) does not hold the device against that service; it keeps its
        queue place against other conversations instead.
        """
        required(resource)
        now = time.time() if now is None else now
        grace = self.stint_policy.idle_grace_seconds if self.stint_policy is not None else None
        cutoff = now - grace if grace is not None else None
        return self.db.execute(
            """SELECT 1 FROM grants g WHERE g.resource=? AND (? IS NULL OR g.model=?) AND (
                   g.state='uncertain'
                   OR (? AND g.state='queued' AND g.release_requested=0
                       AND g.handoff_reason IN ('external_wait','external_return')
                       AND (g.idle_since IS NULL OR ? IS NULL OR g.idle_since > ?))
                   OR (g.state='granted' AND g.active_execution IS NOT NULL)
                   OR (g.state='granted' AND g.lifetime='work_session'
                       AND g.release_requested=0 AND g.yield_requested=0
                       AND NOT (? AND g.handoff_reason IS 'external_wait')
                       AND (g.idle_since IS NULL OR ? IS NULL OR g.idle_since > ?))
                   OR (g.state IN ('queued','granted') AND g.release_requested=0 AND EXISTS
                       (SELECT 1 FROM dependency_continuations h WHERE h.parent_grant_id=g.id
                        AND h.phase IN ('pending','active'))))
               LIMIT 1""",
            (resource, model, model, model is not None and not for_service, cutoff, cutoff,
             1 if for_service else 0, cutoff, cutoff),
        ).fetchone() is not None

    def tool_lenders(self, resource):
        """(worker, grant) of turns parked on their own external job, in queue order (rule 3b).

        A turn whose lifecycle yield came between tool calls (external_wait)
        and has no call running or queued. It may lend its own worker, and
        only that worker, to the queued service lease its tool waits on. A
        granted turn's next call leaves external_wait in place, so a queued
        call is checked directly: that turn is back and needs its worker.
        """
        required(resource)
        cutoff = self._parked_cutoff()
        return [(row['model'], row['id']) for row in self.db.execute(
            """SELECT model,id FROM grants g WHERE resource=? AND release_requested=0
               AND lifetime='work_session' AND worker_assigned=1
               AND handoff_reason='external_wait' AND active_execution IS NULL
               AND NOT EXISTS (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued')
               AND (state='queued' OR (state='granted' AND yield_requested=0))
               AND (? IS NULL OR (idle_since IS NOT NULL AND idle_since>?))
               ORDER BY queue_order""", (resource, cutoff, cutoff))]

    def dependency_lenders(self, resource):
        """(child model, parent worker, parent grant) for parked parents whose own child waits.

        The child is a queued execution-lifetime call that took its parent's
        place; the parent is in dependency_wait on the same resource and owner.
        A child naming another owner's grant, or a grant on another resource,
        never got a continuation (enqueue), so it lends nothing.
        """
        required(resource)
        return [tuple(row) for row in self.db.execute(
            """SELECT c.model, p.model, p.id FROM dependency_continuations h
               JOIN executions e ON e.id=h.execution_id JOIN grants c ON c.id=e.grant_id
               JOIN grants p ON p.id=h.parent_grant_id
               WHERE c.resource=? AND h.phase IN ('pending','active') AND e.state='queued'
                 AND c.state='queued' AND c.lifetime='execution' AND c.release_requested=0
                 AND p.state='queued' AND p.handoff_reason='dependency_wait'
                 AND p.release_requested=0 AND p.worker_assigned=1
                 AND NOT EXISTS (SELECT 1 FROM executions q WHERE q.grant_id=p.id AND q.state='queued')
                 AND p.owner=c.owner AND p.resource=c.resource AND c.model!=p.model
               ORDER BY p.queue_order""", (resource,))]

    def lent_turn(self, grant_id):
        """Where a turn that lent its worker stands: 'returning', 'away' or None.

        'returning': it has a call queued for its worker. 'away': it is still
        parked on its tool, or back from it with no call yet. None: it ended,
        yielded, lost its place or is running, so the lend is over.
        """
        row = self.db.execute(
            """SELECT g.state, g.release_requested, g.active_execution,
                   g.handoff_reason IN ('external_wait','external_return','dependency_wait','dependency_return')
                   OR EXISTS (SELECT 1 FROM dependency_continuations h
                              WHERE h.parent_grant_id=g.id AND h.phase='returned') AS kept,
                   EXISTS (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued') AS ready
               FROM grants g WHERE g.id=?""", (grant_id,)).fetchone()
        if (row is None or row['state'] not in ('queued', 'granted') or row['release_requested']
                or row['active_execution'] or not row['kept']):
            return None
        return 'returning' if row['ready'] else 'away'

    def _handoff(self, grant, reason, now):
        """Yield scheduling preference, not residency, saved results or executions."""
        if grant['active_execution'] or grant['state'] != 'granted':
            raise Conflict('cannot hand off running or uncertain work')
        cutoff = self._parked_cutoff(now)
        if (reason == 'capacity_changed' and not grant['yield_requested']
                and grant['handoff_reason'] == 'external_wait'
                and (cutoff is None or (grant['idle_since'] is not None
                                        and grant['idle_since'] > cutoff))):
            # The device went to the turn's own job. Keep the place and the
            # park; with a grace configured, _expire_parked ends it when it lapses.
            self.db.execute("UPDATE grants SET state='queued',updated=? WHERE id=?", (now, grant['id']))
            return
        if (reason == 'capacity_changed' and not grant['yield_requested']
                and self._has_return_credit(grant['id'])):
            # Physical admission may disappear during handback. Let available
            # work proceed without spending the parent's logical queue place.
            self.db.execute("UPDATE grants SET state='queued',yield_requested=0,"
                "handoff_reason=?,updated=? WHERE id=?", (reason, now, grant['id']))
            self._release_worker(grant['id'])  # its worker is busy: a peer may serve it (task 1931)
            return
        # The turn is over when its owner yielded it (unless the yield came from
        # a dependency call that is still outstanding: the turn waits for it),
        # when it sat idle past the grace, or when a second-lane call ended with
        # a final answer. fair_share and head_wait can fall between two calls
        # of one turn, so they keep the worker; the turn's later yield releases
        # it (_request_yield).
        #
        # capacity_changed releases it too. The turn's worker was found
        # unavailable, so keeping the pin keeps the turn on a worker it cannot
        # use while a peer of its offering may stand idle. grants.model stays
        # its first preference, so it returns to its cache when that worker is
        # free, and pays a cold prefill on the peer only instead of waiting.
        # Obelisk, 9 Dec 18:47-18:56 UTC: the producer's turn, pinned to A,
        # was handed off capacity_changed three times while B was resident
        # and idle (task 1931).
        turn_ended = (reason == 'idle_grace'
                      or (reason == 'explicit_yield' and not self._dependency_outstanding(grant))
                      or (reason == 'parallel_call_ended' and self._answered(grant)))
        self._close_parent_continuations(grant['id'])
        self.db.execute("""UPDATE grants SET state='queued',queue_order=?,
            stint_started=NULL,idle_since=NULL,yield_requested=0,handoff_reason=?,updated=?
            WHERE id=?""", (self._next_order(), reason, now, grant['id']))
        if turn_ended or reason == 'capacity_changed':
            self._release_worker(grant['id'])

    def _has_return_credit(self, parent_id):
        return self.db.execute("SELECT 1 FROM dependency_continuations "
            "WHERE parent_grant_id=? AND phase='returned'", (parent_id,)).fetchone() is not None

    def _close_parent_continuations(self, parent_id):
        self.db.execute("UPDATE dependency_continuations SET phase='closed' "
                        "WHERE parent_grant_id=? AND phase!='closed'", (parent_id,))

    def _dispatch_dependency(self, parent, permitted_model, now):
        """Transfer an incumbent's scheduling position, never its backend claim.

        Called only after the parent has no running/uncertain execution. The
        immutable saved execution owns the relationship across reconnects.
        """
        link = self.db.execute("SELECT h.*,e.grant_id FROM dependency_continuations h "
            "JOIN executions e ON e.id=h.execution_id WHERE h.parent_grant_id=? "
            "AND h.phase='pending' AND e.state='queued'", (parent['id'],)).fetchone()
        if link is None:
            return None
        child = self.db.execute('SELECT * FROM grants WHERE id=?', (link['grant_id'],)).fetchone()
        if child['state'] != 'queued' or child['release_requested']:
            return None
        permission = True if permitted_model is None else permitted_model(child['resource'], child['model'])
        if permission is not True:
            if permission is False:
                self._close_parent_continuations(parent['id'])
                return None
            return False
        self.db.execute("UPDATE grants SET state='queued',yield_requested=0,idle_since=NULL,"
                        "handoff_reason='dependency_wait',updated=? WHERE id=?", (now, parent['id']))
        self.db.execute('UPDATE grants SET queue_order=? WHERE id=?',
                        (link['parent_queue_order'], child['id']))
        self.db.execute("UPDATE dependency_continuations SET phase='active' WHERE execution_id=?",
                        (link['execution_id'],))
        return self.db.execute('SELECT * FROM grants WHERE id=?', (child['id'],)).fetchone()

    def _inherit_worker(self, child_id, offering, parent_worker):
        groups = dict(self.stint_policy.worker_groups) if self.stint_policy else {}
        if parent_worker in groups.get(offering, ()):
            self.db.execute('UPDATE grants SET model=?,worker_assigned=1 WHERE id=?',
                            (parent_worker, child_id))

    def _return_dependency(self, execution_id, now):
        """Hand an ended execution's position back before the next client POST."""
        link = self.db.execute(
            "SELECT h.*,g.model AS child_worker,g.parallel_slot AS child_slot,g.state AS child_state "
            "FROM dependency_continuations h JOIN executions e ON e.id=h.execution_id "
            "JOIN grants g ON g.id=e.grant_id WHERE h.execution_id=?",
            (execution_id,)).fetchone()
        if link is None or link['phase'] not in ('pending', 'active'):
            return
        parent = self.db.execute('SELECT * FROM grants WHERE id=?', (link['parent_grant_id'],)).fetchone()
        if parent['release_requested'] or parent['state'] not in ('queued', 'granted'):
            self._close_parent_continuations(parent['id'])
            return
        if link['phase'] == 'pending':
            # A cancelled, never-dispatched child never displaced the parent.
            if parent['state'] == 'granted':
                self.db.execute('UPDATE grants SET yield_requested=0 WHERE id=?', (parent['id'],))
            self._close_parent_continuations(parent['id'])
            return
        if parent['state'] != 'queued' or parent['handoff_reason'] != 'dependency_wait':
            self._close_parent_continuations(parent['id'])
            return
        peers = self.db.execute("SELECT state,model,parallel_slot FROM grants WHERE resource=? "
            "AND state IN ('granted','uncertain')", (parent['resource'],)).fetchall()
        if peers and not (self.stint_policy and self.stint_policy.capacity_parallel):
            self._close_parent_continuations(parent['id'])
            return
        # Return a released dependency's slot before an unrelated turn can
        # borrow it, whether the child ran on the parent's worker or on another
        # model while the parent's worker was held for it. The parent's next
        # POST still needs admission.
        slot = parent['parallel_slot']
        state = 'queued' if peers else 'granted'
        if (peers and link['child_state'] == 'released'
                and all(peer['state'] == 'granted' and peer['model'] != parent['model']
                        and (link['child_slot'] or peer['parallel_slot']) for peer in peers)):
            state, slot = 'granted', link['child_slot']
        self.db.execute("UPDATE grants SET state=?,parallel_slot=?,queue_order=?,yield_requested=0,"
            "handoff_reason='dependency_return',idle_since=?,updated=? WHERE id=?",
            (state, slot, link['parent_queue_order'], now, now, parent['id']))
        self.db.execute("UPDATE dependency_continuations SET phase='returned' WHERE execution_id=?",
                        (execution_id,))

    def _restore_ended_dependencies(self, resource, now):
        # A separately audited recovery may have terminalized the child while
        # this supervisor was fenced. Terminal state AND an ended grant are
        # required; an uncertain child never reaches this path.
        links = self.db.execute("SELECT h.execution_id FROM dependency_continuations h "
            "JOIN executions e ON e.id=h.execution_id JOIN grants g ON g.id=e.grant_id "
            "WHERE h.phase='active' AND g.resource=? AND g.active_execution IS NULL "
            "AND g.state IN ('released','cancelled') "
            "AND e.state IN ('complete','failed','cancelled')", (resource,)).fetchall()
        for link in links:
            if self.db.execute("SELECT 1 FROM grants WHERE resource=? "
                               "AND state IN ('granted','uncertain')", (resource,)).fetchone():
                break
            self._return_dependency(link['execution_id'], now)

    def next_handoff_at(self, resource):
        """Advisory scheduler wake-up; dispatch rechecks authority transactionally."""
        policy = self.stint_policy
        if policy is None:
            return None
        row = self.db.execute("SELECT * FROM grants WHERE resource=? AND state='granted'",
                              (resource,)).fetchone()
        if row is None and policy.idle_grace_seconds is not None:
            parked = self.db.execute("""SELECT MIN(idle_since) FROM grants WHERE resource=?
                AND state='queued' AND handoff_reason='external_wait' AND release_requested=0
                AND idle_since IS NOT NULL""", (resource,)).fetchone()[0]
            if parked is not None:
                return parked + policy.idle_grace_seconds
        if (row is None or row['active_execution'] or row['release_requested'] or
                row['lifetime'] != 'work_session' or self._ready_grant(resource, row['id']) is None):
            return None
        returning = self.db.execute("SELECT 1 FROM dependency_continuations "
            "WHERE parent_grant_id=? AND phase='returned'", (row['id'],)).fetchone()
        bounds = [stamp + interval for stamp, interval in (
            (row['idle_since'], policy.idle_grace_seconds),
            (row['stint_started'], None if returning else policy.fairness_seconds))
            if stamp is not None and interval is not None]
        return min(bounds) if bounds else None

    def submit(self, owner, client_key, resource, model, lifetime='work_session', *, runtime_binding=None, member_offering=None):
        """Retrying the same key finds the same grant; changing its ask conflicts."""
        for value in (owner, client_key, resource, model):
            required(value)
        if lifetime not in ('work_session', 'execution'):
            raise ValueError('invalid grant lifetime')
        with self.transaction():
            old = self.db.execute("SELECT * FROM grants WHERE owner=? AND client_key=?",
                                  (owner, client_key)).fetchone()
            if old:
                if (old['resource'], old['requested_model'] or old['offering'] or old['model'], old['lifetime']) != (resource, model, lifetime):
                    raise Conflict("idempotency key already names another request")
                attribution = self.db.execute(
                    'SELECT issuer, subject_id, binding FROM inference_grant_bindings WHERE grant_id=?',
                    (old['id'],)).fetchone()
                if (dict(attribution) if attribution else None) != runtime_binding:
                    raise Conflict('Grant runtime attribution changed')
                groups = dict(self.stint_policy.worker_groups) if self.stint_policy else {}
                joined = (member_offering if model in groups.get(member_offering, ())[1:]
                          else model if model in groups else None)
                if (joined and old['offering'] is None and old['requested_model'] is None
                        and old['model'] == model and old['lifetime'] == 'work_session'):
                    # A grant opened on a worker's own name before worker
                    # groups joins the group as submit would open it today.
                    # Within a turn it keeps its worker; between turns it is free.
                    self.db.execute('UPDATE grants SET offering=?,requested_model=? WHERE id=?',
                                    (joined, None if joined == model else model, old['id']))
                    if self._turn_over(old):
                        self.db.execute('UPDATE grants SET worker_assigned=0 WHERE id=?', (old['id'],))
                    return dict(self._owned(old['id'], owner))
                return dict(old)
            now = time.time()
            grant_id = uuid.uuid4().hex
            groups = dict(self.stint_policy.worker_groups) if self.stint_policy else {}
            if member_offering is not None and model not in groups.get(member_offering, ())[1:]:
                raise ValueError('Requested model is not a member of the offering')
            route = member_offering or model
            pooled = route in groups
            self.db.execute("""INSERT INTO grants
                (id,owner,client_key,resource,model,state,created,updated,lifetime,queue_order,offering,worker_assigned,requested_model)
                VALUES (?,?,?,?,?,'queued',?,?,?,?,?,?,?)""",
                (grant_id, owner, client_key, resource, route, now, now, lifetime, self._next_order(),
                 route if pooled else None, int(not pooled), model if member_offering else None))
            if runtime_binding is not None:
                self.db.execute('INSERT INTO inference_grant_bindings VALUES (?, ?, ?, ?)',
                                (grant_id, runtime_binding['issuer'], runtime_binding['subject_id'],
                                 runtime_binding['binding']))
            return dict(self._owned(grant_id, owner))

    def check_binding(self, owner, policy, *, grant_id=None, client_key=None, execution_id=None):
        """Check immutable journal attribution before serving a caller-facing operation."""
        selectors = [('g.id', grant_id), ('g.client_key', client_key), ('e.id', execution_id)]
        supplied = [(field, value) for field, value in selectors if value is not None]
        if len(supplied) != 1:
            raise ValueError('Expected exactly one grant selector')
        field, value = supplied[0]
        join = 'JOIN executions e ON e.grant_id=g.id' if execution_id is not None else ''
        row = self.db.execute(f"""SELECT COALESCE(g.offering,g.model) AS model, g.requested_model, b.issuer, b.subject_id, b.binding FROM grants g
            {join} LEFT JOIN inference_grant_bindings b ON b.grant_id=g.id
            WHERE g.owner=? AND {field}=?""", (owner, value)).fetchone()
        if row is None and client_key is not None:
            return  # An unsubmitted parent is valid for the existing dependency protocol.
        if row is None or any(row[k] != (policy[k] if policy else None)
                              for k in ('issuer', 'subject_id', 'binding')):
            raise NotFound()
        if policy and any(m not in policy['models'] for m in (row['model'], row['requested_model']) if m):
            raise NotFound()

    def get(self, grant_id, owner):
        return dict(self._owned(grant_id, owner))

    def execution(self, execution_id, owner):
        row = self.db.execute("""SELECT e.* FROM executions e
            JOIN grants g ON g.id=e.grant_id WHERE e.id=? AND g.owner=?""",
            (execution_id, owner)).fetchone()
        if row is None:
            raise NotFound()
        return dict(row)

    def append_event(self, execution_id, data, *, terminal=False):
        """Supervisor only: persist output before making it observable.

        Terminal frames remain hidden until finish commits complete. A provider
        can emit a finish frame and subsequently fail; partial output is not a
        successful result. No consumer route may append to this journal.
        """
        if not isinstance(data, str):
            raise ValueError('event must be text')
        with self.transaction():
            row = self.db.execute('SELECT state FROM executions WHERE id=?',
                                  (execution_id,)).fetchone()
            if row is None:
                raise NotFound()
            if row['state'] != 'running':
                raise Conflict('only running work can append output')
            if not terminal and self.db.execute("SELECT 1 FROM execution_events "
                    "WHERE execution_id=? AND kind='terminal' LIMIT 1", (execution_id,)).fetchone():
                raise Conflict('output after a terminal frame must remain provisional')
            seq = self.db.execute('SELECT COALESCE(MAX(seq),0)+1 FROM execution_events '
                                  'WHERE execution_id=?', (execution_id,)).fetchone()[0]
            self.db.execute('INSERT INTO execution_events VALUES (?,?,?,?)',
                            (execution_id, seq, 'terminal' if terminal else 'delta', data))
            return seq

    def events(self, execution_id, owner, *, after=0, limit=100):
        """Owner-scoped cursor read; polling/reconnecting never dispatches work.

        State and events are one snapshot. A terminal state may still have more
        pages: callers drain has_more before treating the stream as complete.
        """
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('invalid event cursor or page size')
        with self.transaction():
            call = self.execution(execution_id, owner)
            rows = self.db.execute('SELECT seq,kind,data FROM execution_events '
                "WHERE execution_id=? AND seq>? AND (kind='delta' OR ?) ORDER BY seq LIMIT ?",
                (execution_id, after, call['state'] == 'complete', limit + 1)).fetchall()
            page = [dict(row) for row in rows[:limit]]
            return {'execution_id': execution_id, 'state': call['state'], 'events': page,
                    'wait_reason': call['wait_reason'],
                    'next_cursor': page[-1]['seq'] if page else after, 'has_more': len(rows) > limit}

    def existing_execution(self, grant_id, owner, client_key, request, *, yield_grant_keys=()):
        """Owner-scoped retry check before installing a durable input.

        Advisory only: enqueue repeats it inside its write transaction.
        """
        required(client_key)
        body = encoded(request)
        self._owned(grant_id,owner)
        old = self.db.execute('SELECT * FROM executions WHERE grant_id=? AND client_key=?',
                              (grant_id,client_key)).fetchone()
        if old is not None:
            if old['request']!=body or old['yield_grant_keys'] != encoded(list(yield_grant_keys)):
                raise Conflict('execution key already names another request')
            return dict(old)
        return None

    def enqueue(self, grant_id, owner, client_key, request, *, yield_grant_keys=()):
        """Persist a call while its grant waits; reconnect never submits twice.

        One pending/active call per grant. The grant can span multiple sequential
        calls; this is not a per-request lease policy. Queue wait has no deadline.
        """
        required(client_key)
        if not isinstance(yield_grant_keys, (tuple, list)) or len(yield_grant_keys) > 32:
            raise ValueError('bounded dependency grant keys required')
        for key in yield_grant_keys:
            required(key)
        yield_grant_keys = tuple(sorted(set(yield_grant_keys)))
        body = encoded(request)
        with self.transaction():
            grant = self._owned(grant_id, owner)
            old = self.existing_execution(grant_id,owner,client_key,request,
                                          yield_grant_keys=yield_grant_keys)
            if old is not None:
                return old
            parents = []
            if yield_grant_keys and self.stint_policy is None:
                raise Conflict('dependency handoff requires automatic stint policy')
            for key in yield_grant_keys:
                parent = self.db.execute('SELECT * FROM grants WHERE owner=? AND client_key=?',
                                         (owner, key)).fetchone()
                # Absent or other-owner keys are indistinguishable. A locally
                # allocated parent may never have been submitted before preflight.
                if parent is None:
                    continue
                if parent['id'] == grant_id or parent['lifetime'] != 'work_session':
                    raise Conflict('dependency parent must be another work session')
                if parent['resource'] == grant['resource']:
                    parents.append(parent)
            pending = self.db.execute("SELECT 1 FROM executions WHERE grant_id=? "
                                      "AND state='queued'", (grant_id,)).fetchone()
            if (grant['state'] not in ('queued', 'granted') or
                    grant['release_requested'] or grant['active_execution'] or pending):
                raise Conflict("grant cannot accept another execution")
            execution_id, now = uuid.uuid4().hex, time.time()
            self.db.execute("""INSERT INTO executions
                (id,grant_id,client_key,request,state,created,updated,yield_grant_keys)
                VALUES (?,?,?,?,'queued',?,?,?)""",
                (execution_id, grant_id, client_key, body, now, now, encoded(list(yield_grant_keys))))
            grace = self.stint_policy.idle_grace_seconds if self.stint_policy is not None else None
            if (grant['state'] == 'granted' and grant['idle_since'] is not None
                    and (grace is None or now - grant['idle_since'] < grace)):
                # The owner returned within its grace: it is no longer idle, so
                # a follow-up that waits (e.g. behind a parallel borrower) does
                # not keep burning grace. A return after the grace stays late.
                self.db.execute('UPDATE grants SET idle_since=NULL WHERE id=?', (grant_id,))
            parked = (self.stint_policy is not None and grant['state'] == 'queued'
                      and grant['handoff_reason'] == 'external_wait' and not grant['release_requested'])
            if parked:
                cutoff = self._parked_cutoff(now)
                if cutoff is None or (grant['idle_since'] is not None and grant['idle_since'] > cutoff):
                    # Back from its own job inside the grace: the turn resumes in
                    # its kept place, and its admission wait is now unbounded.
                    self.db.execute("UPDATE grants SET handoff_reason='external_return',updated=? "
                                    "WHERE id=?", (now, grant_id))
                else:
                    self.db.execute("UPDATE grants SET queue_order=?,stint_started=NULL,idle_since=NULL,"
                                    "handoff_reason='idle_grace',updated=? WHERE id=?",
                                    (self._next_order(), now, grant_id))
                    self._release_worker(grant_id)
            elif self.stint_policy is not None and grant['state'] == 'queued':
                # Empty grants don't bank a place while their tools run. A
                # returning conversation joins when it actually has ready work.
                returning = self._has_return_credit(grant_id)
                grace = self.stint_policy.idle_grace_seconds
                if (returning and grace is not None and grant['idle_since'] is not None
                        and now - grant['idle_since'] >= grace):
                    # A capacity wait cannot bank an unused continuation forever.
                    # Once a call is accepted in time, its admission wait is unbounded.
                    self._close_parent_continuations(grant_id)
                    returning = False
                if not returning:
                    self.db.execute('UPDATE grants SET queue_order=? WHERE id=?',
                                    (self._next_order(), grant_id))
            # Commit dependency intent and parent yield together. Replaying a
            # saved call returns above and cannot yield a later foreground stint.
            for parent in parents:
                if parent['state'] == 'granted' and not parent['release_requested']:
                    if grant['lifetime'] == 'execution':
                        # One admitted parent position can fund one dependency.
                        # Concurrent additional dependencies retain ordinary FIFO.
                        self.db.execute("UPDATE dependency_continuations SET phase='closed' "
                            "WHERE parent_grant_id=? AND phase='returned'", (parent['id'],))
                        if self.db.execute("SELECT 1 FROM dependency_continuations "
                                "WHERE parent_grant_id=? AND phase!='closed'", (parent['id'],)).fetchone() is None:
                            # Preserve the parent's physical worker for a same-offering tool.
                            # Record it before the capacity source stages the child's demand.
                            if not grant['worker_assigned'] and parent['worker_assigned']:
                                self._inherit_worker(grant_id, grant['offering'], parent['model'])
                            self.db.execute('INSERT INTO dependency_continuations VALUES(?,?,?,?)',
                                (execution_id, parent['id'], parent['queue_order'], 'pending'))
                    self.db.execute('UPDATE grants SET yield_requested=1 WHERE id=?', (parent['id'],))
            return self.execution(execution_id, owner)

    def _handoff_reason(self, grant, now, model_permission, permitted_model):
        resource = grant['resource']
        reason = 'explicit_yield' if grant['yield_requested'] else None
        if model_permission is False:
            # Running/unknown work returned above. Only an idle
            # preference can yield to another model's available fit.
            reason = 'capacity_changed'
        policy = self.stint_policy
        if (reason is None and policy is not None and
                grant['lifetime'] == 'work_session' and
                self._ready_grant(resource, grant['id'],permitted_model) is not None):
            if (policy.idle_grace_seconds is not None and grant['idle_since'] is not None
                    and now - grant['idle_since'] >= policy.idle_grace_seconds):
                reason = 'idle_grace'
            elif (not self._has_return_credit(grant['id'])
                    and policy.fairness_seconds is not None and grant['stint_started'] is not None
                    and now - grant['stint_started'] >= policy.fairness_seconds):
                reason = 'fair_share'
        if (reason is None and self._aged_waiter(resource, grant, now)
                and not self._has_return_credit(grant['id'])):
            # Another call at equal or higher priority has waited past
            # the bound while this turn kept the device: hand off
            # between calls, whatever model either is on. A turn that
            # never yields must not hold the device for ever (Obelisk,
            # 4 Dec: one 90-minute lane-B turn kept a same-model owner
            # waiting 87 min and lane A 37 min).
            reason = 'head_wait'
        return reason

    def _idle_completed_call(self, owner):
        if owner['state'] != 'granted' or owner['lifetime'] != 'work_session' or owner['active_execution']:
            return None
        last = self.db.execute("SELECT id,state FROM executions WHERE grant_id=? "
                               "AND state!='queued' ORDER BY rowid DESC LIMIT 1", (owner['id'],)).fetchone()
        return last['id'] if last and last['state'] == 'complete' else None

    def _held_tool_call(self, owner):
        last = self._idle_completed_call(owner)
        return last if last and (self._ended_with_tool_calls(last) or self._has_return_credit(owner['id'])) else None

    def _parallel_candidate(self, owners, permitted_pair, *, continuation=None, permitted_model=None):
        """Another call beside the running owners: a second lane, or with engine slots a free slot.

        Without engine slots each owner takes its worker, so the call must go
        to a worker no owner is on, and the capacity source's pair permission
        decides whether both fit. With engine slots (doc 1205 I-3) the same
        lanes become counts: the call may join a worker an owner is already
        on while that worker has a free slot. That adds no memory (one
        reservation covers every slot), so it needs only the worker's own
        permission, not a pair. A worker no owner is on still needs the pair.
        """
        policy = self.stint_policy
        if not policy or not policy.parallel_enabled or permitted_pair is None:
            return None
        if any(owner['state'] != 'granted'
               or owner['release_requested'] or owner['yield_requested'] for owner in owners):
            return None
        resource = owners[0]['resource']
        active_models = {owner['model'] for owner in owners}
        slotted = self._slotted
        # Task 1931: with engine slots, a head the capacity check refuses keeps
        # first claim on new memory but does not block a call that needs none.
        passing = continuation is None and slotted and policy.capacity_parallel
        if continuation is not None:
            if not policy.capacity_parallel and self._ready_grant(resource) is not None:
                return None
            if (continuation['active_execution'] or continuation['release_requested']
                    or continuation['yield_requested'] or continuation['state'] != 'granted'):
                return None
            if self.db.execute("SELECT 1 FROM dependency_continuations WHERE parent_grant_id=? "
                               "AND phase IN ('pending','active')", (continuation['id'],)).fetchone():
                return None
            head = continuation
        else:
            # A grant waiting on a model that is already running cannot start
            # until that model's owner hands off. It keeps its place for that
            # model, and the first ready grant on another model may borrow
            # capacity past it. Order holds within each model, and a candidate
            # that fails the capacity check below is not skipped.
            head = self._ready_grant(resource, skip_models=() if slotted else active_models)
            aged = self._aged_head(resource, time.time())
            if ((aged is not None and aged['model'] not in active_models and self._passes_aged_head(head, aged))
                    or self._passes_registry_head(resource, head)):
                return None
        if head is None or (head['model'] in active_models and not slotted) or head['release_requested']:
            return None
        models = active_models | {head['model']}
        if not policy.capacity_parallel and not models <= set(policy.parallel_models):
            return None
        if not self._beside_owners(owners, head, continuation):
            return None
        # Preference comes from the saved grant, not the worker _ready_grant chose.
        saved = self.db.execute('SELECT * FROM grants WHERE id=?', (head['id'],)).fetchone()
        if slotted:
            holders = self._slot_holders(resource)
            for candidate in self._slot_order(saved, holders):
                if not self._has_slot(head, candidate, holders):
                    continue
                if candidate in active_models:
                    # Joins a worker already loaded and serving: no new memory.
                    if permitted_model is None or permitted_model(resource, candidate) is True:
                        return dict(head, model=candidate)
                elif all(permitted_pair(resource, model, candidate) is True for model in active_models):
                    return dict(head, model=candidate)
            return self._pass_without_memory(owners, permitted_model, permitted_pair, head) if passing else None
        candidates = self._workers_for(saved)
        parked = self._parked_workers(resource) if continuation is None else ()
        for candidate in candidates:
            if candidate not in active_models and self._past_parked_worker(head, candidate, parked) and all(
                    permitted_pair(resource, model, candidate) is True for model in active_models):
                return dict(head, model=candidate)
        return None

    def _beside_owners(self, owners, head, continuation=None):
        """Whether `head`'s queued call may run beside `owners`: each owner has its call, all chat."""
        policy = self.stint_policy
        executions = [owner['active_execution'] for owner in owners]
        if policy.capacity_parallel:
            # An idle owner whose last call completed counts as holding its
            # call, whether that call asked for tools or gave the answer. A
            # turn keeps its place until it calls again or yields (ticket
            # 1206: no clock), so an answered turn whose seat never yields
            # stays an owner; others still run beside it. Task 1931, Obelisk
            # 10 Dec 08:06-10:30 UTC: hermes-obelisk's turn answered at
            # 08:06:12 and stayed the only owner, and four calls on A, B and
            # the VLM waited 2 h 24 min until its next call.
            executions = [call or self._idle_completed_call(owner) for owner, call in zip(owners, executions)]
        if not all(executions):
            return False
        placeholders = ','.join('?' for _ in executions)
        # An active execution-scoped child takes its parked parent's place and
        # FIFO position, on its parent's offering or another model (a vision
        # tool). It replaces the parent, so the pair is still two owners; the
        # capacity source's pair permission decides whether both can run.
        rows = self.db.execute(f"""SELECT json_extract(e.request, '$.operation') AS operation
            FROM executions e JOIN grants g ON g.id=e.grant_id
            WHERE (e.id IN ({placeholders}) OR (e.grant_id=? AND e.state='queued'))
            AND NOT EXISTS (
                SELECT 1 FROM dependency_continuations h LEFT JOIN grants p ON p.id=h.parent_grant_id
                WHERE h.execution_id=e.id AND h.phase!='closed' AND NOT (
                    ? AND h.phase='active' AND g.lifetime='execution' AND p.state IS 'queued'
                    AND p.handoff_reason IS 'dependency_wait'
                    AND p.resource=g.resource AND p.owner=g.owner
                    AND g.queue_order=h.parent_queue_order))""",
            (*executions, head['id'], policy.capacity_parallel)).fetchall()
        return len(rows) == len(owners) + 1 and all(row['operation'] == 'chat' for row in rows)

    def _pass_without_memory(self, owners, permitted_model, permitted_pair, head):
        """A later call that needs no new memory, when the capacity check refuses the parallel lane's head.

        Task 1931 (claude-producer, 10 Dec, refined on the #258 review): a
        head refused for a reason joins cannot affect (its pair permission,
        or a pin to a cold worker) keeps first claim on new memory but no
        longer blocks work that needs none. With engine slots that is a call
        that joins a worker an owner runs on, while it has a free slot, or a
        call whose turn (or parked parent) already holds a slot on its worker.
        A call that needs a new reservation still waits behind the head. On
        Obelisk on 9 Dec, a vision call that could not start held every
        pooled turn from 18:56 to 23:03 UTC while engine A ran one call.

        Nothing passes while the device must drain: an aged head (ticket
        1242), our own registry-first head (ticket 1876), or a foreign lease
        queued at the registry (one that fits is granted and is never a
        head). Those heads get their memory by the running turns ending, and
        steady joins would keep the device held for ever.

        A pass never joins a worker that could be lent now: one whose only
        slot holder is a turn parked on its own tool (tool_lenders) or on its
        own dependency child (dependency_lenders). A worker another turn also
        holds cannot be lent (shares_worker), so joining it costs the head
        nothing. The worker's own permission still decides, and a worker no
        owner runs on also needs the pair permission, which a cold worker
        without a granted reservation does not get.
        """
        resource = owners[0]['resource']
        if (self.foreign_head_arrivals.get(resource) is not None
                or self._registry_head(resource) is not None
                or self._aged_head(resource, time.time()) is not None):
            return None
        active_models = {owner['model'] for owner in owners}
        holders = self._slot_holders(resource)
        lenders = {*self.tool_lenders(resource),
                   *((worker, grant) for _, worker, grant in self.dependency_lenders(resource))}
        lendable = {worker for worker, grant in lenders if holders.get(worker, set()) <= {grant}}
        for row in self.db.execute("""SELECT g.* FROM grants g
                WHERE g.resource=? AND g.state='queued' AND g.id!=? AND g.release_requested=0
                AND g.queue_order>? AND EXISTS
                (SELECT 1 FROM executions e WHERE e.grant_id=g.id AND e.state='queued')
                ORDER BY g.queue_order""", (resource, head['id'], head['queue_order'])).fetchall():
            parents = self._slot_parents(row['id'])
            for worker in self._slot_order(row, holders):
                held = holders.get(worker, set())
                own = row['id'] in held or bool(parents & held)
                if worker in lendable or not self._has_slot(row, worker, holders):
                    continue
                if worker not in active_models and not own:
                    continue
                if permitted_model is not None and permitted_model(resource, worker) is not True:
                    continue
                if worker not in active_models and not all(
                        permitted_pair(resource, model, worker) is True for model in active_models):
                    continue
                if self._beside_owners(owners, row):
                    return dict(row, model=worker)
                break
        return None

    def dispatch_next(self, resource, *, permitted_model=None, permitted_pair=None):
        """Supervisor only: atomically own one persisted call before dispatch.

        Capacity/permission must be checked first. Work-session affinity survives
        short gaps; an optional service policy hands it off only between calls.
        A running or uncertain call always blocks handoff regardless of its age.
        Queued grants without a call do not reserve the runner prematurely.
        """
        with self.transaction():
            if self.db.execute('SELECT 1 FROM resource_waits WHERE resource=?', (resource,)).fetchone():
                return None
            now = time.time()
            self._expire_parked(resource, now)
            self._restore_ended_dependencies(resource, now)
            owners = self.db.execute("SELECT * FROM grants WHERE resource=? "
                                     "AND state IN ('granted','uncertain') ORDER BY parallel_slot",
                                     (resource,)).fetchall()
            policy = self.stint_policy
            capacity_parallel = policy is not None and policy.capacity_parallel
            # Each dependent call inherits its own parent's place. Park idle
            # parents together before selecting a worker. This avoids two
            # held tool turns each waiting for the other lane to give way.
            # Dispatch below still checks the child's actual model permission.
            if capacity_parallel and len(owners) > 1:
                for owner in owners[:]:
                    if (owner['state'] == 'granted' and owner['yield_requested']
                            and not owner['release_requested'] and not owner['active_execution']
                            and self._dispatch_dependency(owner, None, now) is not None):
                        owners.remove(owner)
            if capacity_parallel and len(owners) > 1:
                for owner in owners[:]:
                    if owner['state'] != 'granted' or owner['active_execution'] or owner['release_requested']:
                        continue
                    permission = True if permitted_model is None else permitted_model(resource, owner['model'])
                    reason = self._handoff_reason(owner, now, permission, permitted_model)
                    if reason is not None:
                        self._handoff(owner, reason, now)
                        owners.remove(owner)
            # Recover idle borrowers unless an unfinished tool turn still holds that lane.
            for owner in owners[:]:
                if (owner['parallel_slot'] and owner['state'] == 'granted'
                        and not owner['active_execution'] and not owner['release_requested']
                        and not (capacity_parallel and self._held_tool_call(owner))):
                    self._handoff(owner, 'parallel_call_ended', now)
                    owners.remove(owner)
            named_pair = policy is not None and policy.parallel_enabled and not policy.capacity_parallel
            if capacity_parallel and len(owners) > 1:
                # An idle owner's own next call resumes beside the others:
                # a held tool turn first, then a turn that answered.
                for incumbent in sorted(owners, key=lambda owner: self._held_tool_call(owner) is None):
                    if self._idle_completed_call(incumbent):
                        peers = [owner for owner in owners if owner['id'] != incumbent['id']]
                        if (self._parallel_candidate(peers, permitted_pair, continuation=incumbent,
                                                     permitted_model=permitted_model) is not None
                                and (permitted_model is None or permitted_model(resource, incumbent['model']) is True)):
                            return self._start_queued_call(incumbent, incumbent['parallel_slot'], now)
            if named_pair and len(owners) == 2:
                primary = self._parallel_candidate(owners[1:], permitted_pair, continuation=owners[0])
                if primary is None or (permitted_model is not None and
                        permitted_model(resource, primary['model']) is not True):
                    return None
                return self._start_queued_call(primary, 0, now)
            grant = owners[0] if owners else None
            slot = 0
            if len(owners) > 1 or (grant is not None and grant['active_execution']):
                grant = self._parallel_candidate(owners, permitted_pair, permitted_model=permitted_model)
                if grant is None:
                    return None
                if named_pair and owners[0]['parallel_slot']:
                    self.db.execute('UPDATE grants SET parallel_slot=0 WHERE id=?', (owners[0]['id'],))
                slot = 1
            elif grant is not None and (grant['state'] == 'uncertain' or grant['release_requested']):
                return None
            dependency_selected = False
            if grant is not None and not slot:
                dependent = self._dispatch_dependency(grant, permitted_model, now)
                if dependent is False:
                    return None
                if dependent is not None:
                    grant, dependency_selected = dependent, True
            if grant is not None and not slot and not dependency_selected:
                model_permission = (True if permitted_model is None else
                                    permitted_model(resource,grant['model']))
                reason = self._handoff_reason(grant, now, model_permission, permitted_model)
                if reason is not None:
                    self._handoff(grant, reason, now)
                    grant = None
                elif model_permission is not True:
                    # A partial/failed observation is not capacity loss. Keep
                    # affinity, but never dispatch the incumbent on UNKNOWN.
                    return None
            if grant is None:
                grant = self._ready_grant(resource,permitted_model=permitted_model)
                if (self._passes_aged_head(grant, self._aged_head(resource, now))
                        or self._passes_registry_head(resource, grant)):
                    # Leave the device idle so the resident can be evicted for
                    # the head, instead of letting another turn pass it again.
                    return None
            if grant is None:
                return None
            item = self._start_queued_call(grant, slot, now)
            if item is None and capacity_parallel and len(owners) == 1 and grant['id'] == owners[0]['id']:
                candidate = self._parallel_candidate(owners, permitted_pair, permitted_model=permitted_model)
                if candidate is not None and (permitted_model is None or permitted_model(resource, candidate['model']) is True):
                    return self._start_queued_call(candidate, 1, now)
            return item

    def _start_queued_call(self, grant, slot, now):
        call = self.db.execute("SELECT * FROM executions WHERE grant_id=? AND state='queued'",
                               (grant['id'],)).fetchone()
        if call is None:
            return None
        started = (grant['stint_started'] if grant['state'] == 'granted'
                   or self._has_return_credit(grant['id']) else now)
        if grant['handoff_reason'] in ('external_wait', 'external_return') and grant['state'] == 'queued':
            started = grant['stint_started']  # the same turn resumes in its place
        self.db.execute("""UPDATE grants SET state='granted',model=?,worker_assigned=1,active_execution=?,updated=?,parallel_slot=?,
            stint_started=?,idle_since=NULL,handoff_reason=CASE WHEN handoff_reason='external_wait'
            THEN 'external_return' ELSE handoff_reason END WHERE id=?""",
                        (grant['model'], call['id'], now, slot, started if started is not None else now, grant['id']))
        self.db.execute("UPDATE executions SET state='running',wait_reason=NULL,updated=? WHERE id=?", (now, call['id']))
        # Exactly one resumed call gets the return credit. Subsequent calls
        # retain the existing stint/fairness policy, including explicit yields.
        self.db.execute("UPDATE dependency_continuations SET phase='closed' "
                        "WHERE parent_grant_id=? AND phase='returned'", (grant['id'],))
        return {'grant': dict(self._owned(grant['id'], grant['owner'])),
                'execution': self.execution(call['id'], grant['owner'])}

    def admit_next(self, resource):
        """FIFO admission only after the supervisor establishes capacity/permission.

        Does not load a model or infer availability from a missing status read.
        An uncertain existing execution keeps its resource occupied.
        """
        if self.stint_policy is not None:
            raise Conflict('stint scheduling requires atomic dispatch_next')
        with self.transaction():
            if self.db.execute('SELECT 1 FROM resource_waits WHERE resource=?', (resource,)).fetchone():
                return None
            held = self.db.execute("SELECT 1 FROM grants WHERE resource=? "
                                   "AND state IN ('granted','uncertain')", (resource,)).fetchone()
            if held:
                return None
            row = self.db.execute("SELECT * FROM grants WHERE resource=? AND state='queued' "
                                  "ORDER BY seq LIMIT 1", (resource,)).fetchone()
            if row is None:
                return None
            self.db.execute("UPDATE grants SET state='granted',updated=? WHERE id=?",
                            (time.time(), row['id']))
            return dict(self.db.execute("SELECT * FROM grants WHERE id=?", (row['id'],)).fetchone())

    def start(self, grant_id, owner, client_key, request):
        """Persist execution intent BEFORE dispatch. Only new=True permits dispatch.

        A retry returns its existing execution/result, even after release. It must
        never cause another provider call. A crash after this commit is uncertain,
        not permission to replay an inference whose outcome is unknown.
        """
        if self.stint_policy is not None:
            raise Conflict('stint scheduling requires atomic dispatch_next')
        required(client_key)
        body = encoded(request)
        with self.transaction():
            grant = self._owned(grant_id, owner)
            old = self.db.execute("SELECT * FROM executions WHERE grant_id=? AND client_key=?",
                                  (grant_id, client_key)).fetchone()
            if old:
                if old['request'] != body:
                    raise Conflict("execution key already names another request")
                return dict(old), False
            pending = self.db.execute("SELECT 1 FROM executions WHERE grant_id=? AND state='queued'",
                                      (grant_id,)).fetchone()
            if grant['state'] != 'granted' or grant['release_requested'] or grant['active_execution'] or pending:
                raise Conflict("grant is not available for a new execution")
            execution_id, now = uuid.uuid4().hex, time.time()
            self.db.execute("""INSERT INTO executions
                (id,grant_id,client_key,request,state,created,updated)
                VALUES (?,?,?,?,'running',?,?)""",
                (execution_id, grant_id, client_key, body, now, now))
            self.db.execute("UPDATE grants SET active_execution=?,updated=? WHERE id=?",
                            (execution_id, now, grant_id))
            return dict(self.db.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()), True

    def request_release(self, grant_id, owner):
        """Release idle/queued grants; active work drains without admitting another."""
        with self.transaction():
            row = self._owned(grant_id, owner)
            self._close_parent_continuations(grant_id)
            if row['state'] == 'queued':
                state = 'released' if row['handoff_reason'] == 'parallel_call_ended' else 'cancelled'
            elif row['active_execution']:
                state = row['state']
            elif row['state'] in ('released', 'cancelled'):
                return dict(row)
            else:
                state = 'released'
            self.db.execute("UPDATE grants SET state=?,release_requested=1,updated=? WHERE id=?",
                            (state, time.time(), grant_id))
            self.db.execute("UPDATE executions SET state='cancelled',updated=? "
                            "WHERE grant_id=? AND state='queued'", (time.time(), grant_id))
            for call in self.db.execute("SELECT id FROM executions WHERE grant_id=? AND state='cancelled'",
                                        (grant_id,)).fetchall():
                self._return_dependency(call['id'], time.time())
            return dict(self._owned(grant_id, owner))

    def yield_by_key(self, owner, grant_key, expected_call_key, *, terminal_turn=False):
        """A delayed lifecycle event cannot yield a later native call.

        Grant/call keys are durable intent IDs, not model finish reasons. This
        event changes scheduling preference only; it proves no backend ended.
        """
        required(grant_key)
        required(expected_call_key)
        with self.transaction():
            row = self.db.execute('SELECT * FROM grants WHERE owner=? AND client_key=?',
                                  (owner, grant_key)).fetchone()
            if row is None:
                raise NotFound()
            latest = self.db.execute('SELECT id,client_key,state FROM executions WHERE grant_id=? '
                                     'ORDER BY rowid DESC LIMIT 1', (row['id'],)).fetchone()
            if latest is None or latest['client_key'] != expected_call_key:
                raise LifecycleStale('lifecycle event does not name the current call boundary')
            if (not terminal_turn and self.stint_policy is not None and row['state'] == 'granted'
                    and row['lifetime'] == 'work_session'
                    and not row['active_execution'] and not row['release_requested']
                    and latest['state'] == 'complete' and self._ended_with_tool_calls(latest['id'])):
                # The model asked for tools, so this turn is not over. A tool
                # waiting on another service (an image job, sc-queue-wait) is a
                # tool round: the turn keeps its place until it calls again or
                # yields (or, with an idle grace configured, until that
                # lapses). Yielding at once sent the turn to the back of the
                # queue even when the tool returned in a second (ticket 1192,
                # Obelisk 2026-12-01 21:56). It is parked, not held: a
                # queued service lease (the job it waits on) may take the device
                # meanwhile (ticket 1206), and other conversations still wait.
                self.db.execute("UPDATE grants SET handoff_reason='external_wait',updated=? WHERE id=?",
                                (time.time(), row['id']))
                return dict(self.db.execute('SELECT * FROM grants WHERE id=?', (row['id'],)).fetchone())
            # A late lifecycle event for a call that asked for tools, on a turn
            # already handed off between its calls, does not end the turn.
            turn_end = terminal_turn or not (latest['state'] == 'complete'
                                             and self._ended_with_tool_calls(latest['id']))
            return self._request_yield(row, turn_end=turn_end)

    def yield_by_keys(self, owner, grant_keys):
        """The owner's process is gone: hand off every stint it holds by key.

        Sent once, on the event of the owning client process ending (its
        launcher saw it exit), never on a clock. There is no call-key fence:
        the dead owner cannot name its current call, and nothing it could
        still submit is outstanding. There is no parking either: a gone
        process is not waiting on its own job, so a parked place is given up
        too. Running or uncertain work is never cancelled; it drains and then
        hands off (yield_requested). Unknown keys, another owner's keys and
        grants already yielded or ended are reported, not refused, so a
        repeated or late event is harmless.
        """
        required(owner)
        if not isinstance(grant_keys, (tuple, list)) or len(grant_keys) > 64:
            raise ValueError('bounded grant keys required')
        for key in grant_keys:
            required(key)
        results = []
        with self.transaction():
            for key in dict.fromkeys(grant_keys):
                row = self.db.execute('SELECT * FROM grants WHERE owner=? AND client_key=?',
                                      (owner, key)).fetchone()
                if row is None:
                    # Same answer for nonexistent and other-owner keys.
                    results.append({'grant_key': key, 'outcome': 'unknown'})
                    continue
                if row['lifetime'] != 'work_session':
                    outcome = 'not_a_stint'  # execution grants end with their call
                elif row['state'] in ('released', 'cancelled') or row['release_requested']:
                    outcome = 'ended'
                elif (row['state'] == 'queued'
                        and row['handoff_reason'] in ('external_wait', 'external_return')):
                    # A parked place is kept for an owner coming back from its
                    # own job. This owner will not come back.
                    self._close_parent_continuations(row['id'])
                    self.db.execute("""UPDATE grants SET queue_order=?,stint_started=NULL,
                        idle_since=NULL,yield_requested=0,handoff_reason='explicit_yield',updated=?
                        WHERE id=?""", (self._next_order(), time.time(), row['id']))
                    self._release_worker(row['id'])
                    outcome = 'yielded'
                elif row['state'] == 'queued' and row['handoff_reason'] == 'explicit_yield':
                    outcome = 'already_yielded'
                else:
                    # Idle goes to the back; running/uncertain drains first.
                    self._request_yield(row)
                    after = self._owned(row['id'], owner)
                    if after['yield_requested']:
                        outcome = 'yield_requested'
                    elif row['state'] == 'granted' or after['queue_order'] != row['queue_order']:
                        outcome = 'yielded'
                    else:
                        outcome = 'queued'  # waiting for admission; holds nothing
                row = self._owned(row['id'], owner)
                results.append({'grant_key': key, 'outcome': outcome, 'id': row['id'],
                                'resource': row['resource'], 'state': row['state'],
                                'yield_requested': bool(row['yield_requested'])})
        return results

    def _ended_with_tool_calls(self, execution_id):
        """True only when the saved terminal output affirmatively ended in tool calls."""
        row = self.db.execute('SELECT result FROM executions WHERE id=?', (execution_id,)).fetchone()
        documents = []
        try:
            result = json.loads(row['result']) if row and row['result'] else None
        except (TypeError, ValueError):
            result = None
        if isinstance(result, dict):
            documents.append(result)
            if isinstance(result.get('body'), dict):
                # A non-streamed call is saved as {"kind": "json", "body": <the
                # chat completion>}; the completion is the body, not the wrapper.
                documents.append(result['body'])
        for (data,) in self.db.execute("SELECT data FROM execution_events WHERE execution_id=? "
                                       "AND kind='terminal' ORDER BY seq", (execution_id,)):
            for line in str(data).splitlines():
                line = line.strip()
                if not line.startswith('data:'):
                    continue
                try:
                    documents.append(json.loads(line[5:].strip()))
                except ValueError:
                    continue
        for document in documents:
            if not isinstance(document, dict):
                continue
            message = document.get('message')
            if isinstance(message, dict) and message.get('tool_calls'):
                return True
            for choice in document.get('choices') or ():
                if not isinstance(choice, dict):
                    continue
                if choice.get('finish_reason') == 'tool_calls':
                    return True
                message = choice.get('message')
                if isinstance(message, dict) and message.get('tool_calls'):
                    return True
        return False

    def request_yield(self, grant_id, owner):
        """A long external tool may yield preference without canceling its job.

        An active/uncertain worker drains or remains quarantined. Repeating the
        signal is harmless; the same grant can resume with its next ready call.
        """
        with self.transaction():
            row = self._owned(grant_id, owner)
            return self._request_yield(row)

    def _request_yield(self, row, *, turn_end=True):
        """turn_end: the owner says this turn is over, so its worker is released too.

        A granted grant releases it in _handoff. A grant already handed off
        between calls (fair_share, head_wait, capacity_changed, or a second
        lane's parallel_call_ended) releases it here. A turn parked on its own
        tool round or on its dependency keeps its place and its worker.
        """
        if row['lifetime'] != 'work_session':
            raise Conflict('only work-session grants can yield')
        returning = self._has_return_credit(row['id'])
        self._close_parent_continuations(row['id'])
        if returning and row['state'] == 'queued' and not row['release_requested']:
            self.db.execute("UPDATE grants SET queue_order=?,stint_started=NULL,"
                "idle_since=NULL,handoff_reason='explicit_yield',updated=? WHERE id=?",
                (self._next_order(), time.time(), row['id']))
            if turn_end:
                self._release_worker(row['id'])
            return dict(self._owned(row['id'], row['owner']))
        if row['state'] in ('released', 'cancelled', 'queued') or row['release_requested']:
            if (turn_end and row['state'] == 'queued' and not row['release_requested']
                    and row['worker_assigned'] and row['handoff_reason'] not in (
                        'external_wait', 'external_return', 'dependency_wait', 'dependency_return')):
                self._release_worker(row['id'])
                return dict(self._owned(row['id'], row['owner']))
            return dict(row)
        if row['active_execution'] or row['state'] == 'uncertain':
            self.db.execute('UPDATE grants SET yield_requested=1 WHERE id=?', (row['id'],))
        else:
            self._handoff(row, 'explicit_yield', time.time())
        return dict(self._owned(row['id'], row['owner']))

    def finish(self, execution_id, result, *, failed=False):
        """Supervisor only: call after backend execution actually terminates."""
        with self.transaction():
            self._finish_locked(execution_id, result, failed=failed)

    def _finish_locked(self, execution_id, result, *, failed):
        """Record completion inside the caller's journal transaction."""
        body = encoded(result)
        state = 'failed' if failed else 'complete'
        row = self.db.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
        if row is None:
            raise NotFound()
        if row['state'] in ('queued', 'cancelled'):
            raise Conflict("execution was not dispatched")
        if row['state'] in ('complete', 'failed'):
            if row['state'] != state or row['result'] != body:
                raise Conflict("terminal execution cannot be overwritten")
            return
        grant = self.db.execute("SELECT * FROM grants WHERE id=?", (row['grant_id'],)).fetchone()
        if grant['active_execution'] != execution_id:
            raise Conflict("execution no longer owns the grant")
        now = time.time()
        self.db.execute("UPDATE executions SET state=?,result=?,updated=? WHERE id=?",
                        (state, body, now, execution_id))
        released = bool(grant['release_requested'] or grant['lifetime'] == 'execution')
        self.db.execute("""UPDATE grants SET state=?,active_execution=NULL,updated=?,
            idle_since=? WHERE id=?""",
                        ('released' if released else 'granted', now,
                         None if released else now, grant['id']))
        if (grant['parallel_slot'] and not released and not
                (self.stint_policy and self.stint_policy.capacity_parallel and not failed
                 and self._ended_with_tool_calls(execution_id))):
            # A one-call borrower has no pending tool continuation.
            self._handoff(self._owned(grant['id'], grant['owner']), 'parallel_call_ended', now)
        self._return_dependency(execution_id, now)

    def defer_capacity(self, execution_id, reason):
        """Put the SAME logical request back in queue, atomically blocking retry.

        Only before provider start, asserted by the trusted adapter. Saved output
        is an additional hard rejection: no partial answer may be replayed as a
        new generation. An uncertain execution can never use this escape hatch.
        """
        CapacityDeferred(reason)  # validate without persisting caller prose
        with self.transaction():
            row = self.db.execute('SELECT * FROM executions WHERE id=?',(execution_id,)).fetchone()
            if row is None:
                raise NotFound()
            grant = self.db.execute('SELECT * FROM grants WHERE id=?',(row['grant_id'],)).fetchone()
            if (row['state'] != 'running' or grant['active_execution'] != execution_id or
                    self.db.execute('SELECT 1 FROM execution_events WHERE execution_id=?',
                                    (execution_id,)).fetchone()):
                raise Conflict('only pre-provider, output-free owned work can wait for capacity')
            now = time.time()
            self._close_parent_continuations(grant['id'])
            self.db.execute('INSERT INTO resource_waits VALUES(?,?,?) ON CONFLICT(resource) '
                'DO UPDATE SET reason=excluded.reason,since=excluded.since',
                (grant['resource'],reason,now))
            self.db.execute("UPDATE executions SET state='queued',wait_reason=?,updated=? WHERE id=?",
                            (reason,now,execution_id))
            link = self.db.execute("SELECT parent_queue_order FROM dependency_continuations "
                                   "WHERE execution_id=? AND phase='active'", (execution_id,)).fetchone()
            self.db.execute("UPDATE grants SET state='queued',active_execution=NULL,updated=?,"
                'queue_order=?,stint_started=NULL,idle_since=NULL WHERE id=?',
                (now,link['parent_queue_order'] if link else self._next_order(),grant['id']))

    MEMORY_WAIT = 'waiting for memory'
    MAX_NAMED = 3

    def memory_wait(self, resource, model, required_mb, holders=None, ahead=None):
        """Tell a model's queued callers why they wait; required_mb=None clears it.

        Trusted capacity source only. It holds no reservation and blocks
        nothing: it names the wait on calls already queued, the same field a
        caller reads on GET /v1/inference/executions/{id}. A deferral's own
        reason is never overwritten or cleared here. During an observation gap
        the note reports the last confirmed wait until a fresh observation
        for the model updates it or dispatch clears it.

        holders=None: the host has not freed the memory yet. A list: the registry is
        short, and the model's lease waits in the resource queue. holders are
        labels for the active leases (such as 'svc (32768 MB)'); ahead labels
        the queued requests in front of it (such as 'svc (exclusive)'). Each is
        named up to MAX_NAMED, then counted.
        """
        required(resource), required(model)
        if required_mb is not None and (type(required_mb) is not int or required_mb <= 0):
            raise ValueError('positive memory requirement required')
        for labels in (holders, ahead):
            if labels is not None and (not isinstance(labels, list)
                                       or not all(isinstance(h, str) and h for h in labels)):
                raise ValueError('holder labels required')
        if ahead is not None and holders is None:
            raise ValueError('queue position needs the holders')

        def named(labels):
            more = len(labels) - self.MAX_NAMED
            return ', '.join(labels[:self.MAX_NAMED]) + (f' and {more} more' if more > 0 else '')

        if required_mb is None:
            reason = None
        elif holders is None:
            reason = (f'{self.MEMORY_WAIT}: needs {required_mb} MB this host has not freed yet; '
                      'the model keeps its place in the resource queue while it waits')
        else:
            why = []
            if holders:
                why.append(f'held now by {named(holders)}')
            if ahead:
                why.append(f'behind {len(ahead)} queued request{"s" if len(ahead) != 1 else ""} '
                           f'({named(ahead)})')
            reason = (f'{self.MEMORY_WAIT}: needs {required_mb} MB of {resource}, '
                      f'{"; ".join(why) or "behind earlier requests"}; '
                      'the model is in the resource queue and holds no memory while it waits')
        with self.transaction():
            if self.stint_policy and self.stint_policy.worker_groups:
                self.db.executemany("UPDATE executions SET wait_reason=?,updated=? "
                    "WHERE state='queued' AND wait_reason IS NOT ? "
                    "AND (wait_reason IS NULL OR wait_reason LIKE ?) AND grant_id=?",
                    [(reason, time.time(), reason, self.MEMORY_WAIT + '%', row['id'])
                     for row, worker in self._pending_worker_assignments(resource) if worker == model])
                return
            self.db.execute("UPDATE executions SET wait_reason=?,updated=? WHERE state='queued' "
                "AND wait_reason IS NOT ? AND (wait_reason IS NULL OR wait_reason LIKE ?) "
                'AND grant_id IN (SELECT id FROM grants WHERE resource=? AND model=?)',
                (reason, time.time(), reason, self.MEMORY_WAIT + '%', resource, model))

    def capacity_available(self, resource):
        """Trusted fresh permission only; never exposed as an owner API write."""
        required(resource)
        with self.transaction():
            self.db.execute('DELETE FROM resource_waits WHERE resource=?',(resource,))
            # A resource wake releases a backend deferral. The capacity source
            # clears each model's memory note when that particular model fits.
            self.db.execute("UPDATE executions SET wait_reason=NULL WHERE state='queued' "
                "AND wait_reason IN ('capacity_unavailable','work_mode') "
                'AND grant_id IN (SELECT id FROM grants WHERE resource=?)',(resource,))

    def uncertain(self, execution_id):
        """Transport loss is not proof that backend compute ended."""
        with self.transaction():
            row = self.db.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
            if row is None:
                raise NotFound()
            if row['state'] not in ('running', 'uncertain'):
                raise Conflict("only dispatched work can become uncertain")
            now = time.time()
            self.db.execute("UPDATE executions SET state='uncertain',updated=? WHERE id=?", (now, execution_id))
            self.db.execute("UPDATE grants SET state='uncertain',updated=? WHERE active_execution=?",
                            (now, execution_id))

    def quarantine_running(self):
        """Supervisor reconciliation after owner loss, NOT an automatic reset.

        Marks uncertain work, preserves queued work and prevents duplicate dispatch.
        Caller must establish that its previous scheduler is gone before using it.
        This records uncertainty; it does not cancel or kill backend execution.
        """
        with self.transaction():
            now = time.time()
            self.db.execute("UPDATE executions SET state='uncertain',updated=? WHERE state='running'", (now,))
            self.db.execute("UPDATE grants SET state='uncertain',updated=? "
                            "WHERE active_execution IS NOT NULL AND state='granted'", (now,))
