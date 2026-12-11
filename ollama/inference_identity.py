"""Caller-owned durable keys; no prompt matching or inferred turn boundaries.

The host supplies explicit stable scope/work/call boundaries BEFORE submission.
This store does not discover Hermes rows, resume turns, or declare backend work
finished. Compaction/retry intent mapping belongs to the host integration.
Only identifiers and a request-integrity digest are stored, never request bodies.
One connection per owning thread; independent processes/connections serialize
allocation with SQLite. Nothing here is installed in the live clients.
"""
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import sqlite3
import stat
import logging
import tempfile
import uuid

from .inference_arbiter import Conflict, encoded, required


class LocalSourceRefused(ValueError):
    """Known local ownership refusal, before an inference intent can be submitted."""


class CallContentChanged(Conflict, LocalSourceRefused):
    """A durable call boundary already holds different request content.

    Raised before submission, and the same input refuses the same way on every
    retry, so it is a local refusal as well as a Conflict (ticket 1259: Hermes
    retried one for five minutes as a "Connection error").

    It carries identifiers only, never request content: the boundary, the key
    the boundary already holds, and both digests. Task 1931: obelisk refused a
    call this way on 11 Dec at 04:16:26 UTC, and the store could not say which
    earlier call held the boundary. The saved key is that call's
    Idempotency-Key, so it names the earlier execution in the queue journal.
    """

    def __init__(self, message, *, scope='', work_boundary='', work_key='', call_boundary='',
                 saved_key='', saved_digest='', digest=''):
        super().__init__(message)
        self.scope, self.work_boundary, self.work_key = scope, work_boundary, work_key
        self.call_boundary, self.saved_key = call_boundary, saved_key
        self.saved_digest, self.digest = saved_digest, digest

    def evidence(self):
        return (f'scope={self.scope} work_boundary={self.work_boundary} work_key={self.work_key} '
                f'call_boundary={self.call_boundary} saved_key={self.saved_key} '
                f'saved_digest={self.saved_digest} digest={self.digest}')


@dataclass(frozen=True)
class CallKeys:
    grant_key: str
    call_key: str
    yield_grant_keys: tuple[str, ...] = ()
    execution_only: bool = False
    work_session: bool = False
    on_accepted: object = field(default=None, compare=False, repr=False)
    resume_job: object = field(default=None, compare=False, repr=False)

    def headers(self):
        return {'X-Inference-Grant-Key': self.grant_key, 'Idempotency-Key': self.call_key}


class IdentityStore:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Closing any raw fd for a live SQLite inode can release another
        # connection's POSIX locks in this process. Publish a closed, private
        # file atomically on first use, then let SQLite own every open.
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as seed:
                seed_path = Path(seed.name)
            try:
                os.link(seed_path, path)
            except FileExistsError:
                pass  # Another opener published first.
            finally:
                seed_path.unlink()
            mode = path.lstat().st_mode
        if not stat.S_ISREG(mode) or mode & 0o077:
            raise PermissionError('call identity store must be a private regular file')
        self.db = sqlite3.connect(path, isolation_level=None, timeout=10)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS work_identity (
                scope TEXT NOT NULL, boundary TEXT NOT NULL, key TEXT NOT NULL UNIQUE,
                PRIMARY KEY(scope,boundary));
            CREATE TABLE IF NOT EXISTS native_foreground_turn (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL,
                PRIMARY KEY(scope,turn_id));
            CREATE TABLE IF NOT EXISTS tool_aux_intent (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL, api_request_id TEXT NOT NULL,
                tool_call_id TEXT NOT NULL, step INTEGER NOT NULL, operation TEXT NOT NULL UNIQUE,
                state TEXT NOT NULL CHECK(state IN ('pending','complete')),
                PRIMARY KEY(scope,turn_id,api_request_id,tool_call_id,step));
            CREATE UNIQUE INDEX IF NOT EXISTS one_pending_tool_aux ON tool_aux_intent
                (scope,turn_id,api_request_id,tool_call_id) WHERE state='pending';
            CREATE TABLE IF NOT EXISTS call_identity (
                work_key TEXT NOT NULL REFERENCES work_identity(key),
                boundary TEXT NOT NULL, key TEXT NOT NULL UNIQUE, digest TEXT NOT NULL,
                PRIMARY KEY(work_key,boundary));
            CREATE TABLE IF NOT EXISTS compaction_binding (
                scope TEXT NOT NULL, source_boundary TEXT NOT NULL,
                work_boundary TEXT NOT NULL, call_boundary TEXT NOT NULL,
                lifetime TEXT NOT NULL CHECK(lifetime IN ('execution','work_session')),
                PRIMARY KEY(scope,source_boundary));
            CREATE TABLE IF NOT EXISTS native_turn_end (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL,
                PRIMARY KEY(scope,turn_id));
            CREATE TABLE IF NOT EXISTS confirmed_terminal_turn (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL, PRIMARY KEY(scope,turn_id));
            CREATE TABLE IF NOT EXISTS terminal_outbox (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, turn_id TEXT NOT NULL,
                grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('pending','accepted','stale')),
                UNIQUE(scope,turn_id,grant_key,call_key));
            CREATE TABLE IF NOT EXISTS accepted_native_call (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL,
                grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                grant_id TEXT NOT NULL, execution_id TEXT NOT NULL,
                PRIMARY KEY(scope,turn_id,grant_key,call_key));
            CREATE TABLE IF NOT EXISTS accepted_call_device (
                scope TEXT NOT NULL, grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                device TEXT NOT NULL, PRIMARY KEY(scope,grant_key,call_key));
            CREATE TABLE IF NOT EXISTS turn_call (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL,
                grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                PRIMARY KEY(scope,turn_id,grant_key));
            CREATE TABLE IF NOT EXISTS turn_api_call (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL, api_request_id TEXT NOT NULL,
                grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                PRIMARY KEY(scope,turn_id,api_request_id,grant_key));
            CREATE TABLE IF NOT EXISTS native_tool_call (
                scope TEXT NOT NULL, turn_id TEXT NOT NULL, api_request_id TEXT NOT NULL,
                tool_call_id TEXT NOT NULL, grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                PRIMARY KEY(scope,turn_id,api_request_id,tool_call_id,grant_key));
            CREATE TABLE IF NOT EXISTS lifecycle_outbox (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, turn_id TEXT NOT NULL,
                grant_key TEXT NOT NULL, call_key TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('pending','accepted','stale')),
                UNIQUE(scope,turn_id,grant_key));
        ''')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            columns = {row[1] for row in self.db.execute('PRAGMA table_info(call_identity)')}
            if 'yield_grant_keys' not in columns:
                self.db.execute('ALTER TABLE call_identity ADD COLUMN yield_grant_keys TEXT')
            compaction_columns = {row[1] for row in self.db.execute('PRAGMA table_info(compaction_binding)')}
            for column in ('model','shape_digest'):
                if column not in compaction_columns:
                    self.db.execute('ALTER TABLE compaction_binding ADD COLUMN '+column+' TEXT')
            self.db.execute('COMMIT')
        except BaseException as error:
            self._rollback(error)
            raise

    def _bind_in_transaction(self, scope, work_boundary, call_boundary, request):
        digest = hashlib.sha256(encoded(request).encode()).hexdigest()
        row = self.db.execute('SELECT key FROM work_identity WHERE scope=? AND boundary=?',
                              (scope, work_boundary)).fetchone()
        grant = row[0] if row else uuid.uuid4().hex
        if row is None:
            self.db.execute('INSERT INTO work_identity VALUES(?,?,?)', (scope, work_boundary, grant))
        row = self.db.execute('SELECT key,digest FROM call_identity WHERE work_key=? AND boundary=?',
                              (grant, call_boundary)).fetchone()
        if row and row[1] != digest:
            error = CallContentChanged(
                'persisted call boundary has different request content; reconcile before submitting',
                scope=scope, work_boundary=work_boundary, work_key=grant, call_boundary=call_boundary,
                saved_key=row[0], saved_digest=row[1], digest=digest)
            logging.getLogger(__name__).warning('Call content changed at a bound boundary (%s)', error.evidence())
            raise error
        call = row[0] if row else uuid.uuid4().hex
        if row is None:
            self.db.execute('INSERT INTO call_identity(work_key,boundary,key,digest) VALUES(?,?,?,?)',
                            (grant, call_boundary, call, digest))
        return CallKeys(grant, call)

    def bind(self, scope, work_boundary, call_boundary, request):
        for value in (scope, work_boundary, call_boundary):
            required(value)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            keys = self._bind_in_transaction(scope, work_boundary, call_boundary, request)
            self.db.execute('COMMIT')
            return keys
        except BaseException as error:
            self._rollback(error)
            raise

    def _saved_compaction(self, scope, work, call, *, required_receipt=True):
        rows = self.db.execute('SELECT DISTINCT w.key,c.key,a.grant_id,a.execution_id '
            'FROM work_identity w JOIN call_identity c ON c.work_key=w.key '
            'JOIN accepted_native_call a ON a.scope=w.scope AND a.grant_key=w.key AND a.call_key=c.key '
            'WHERE w.scope=? AND w.boundary=? AND c.boundary=?', (scope,work,call)).fetchall()
        if not rows and not required_receipt:
            return None
        if len(rows) != 1:
            raise Conflict('saved summary has no exact acknowledged intake; restore its original model and '
                           'request to reattach the same keys, never delete the mapping or create a new grant')
        grant, key, grant_id, execution_id = rows[0]
        return CallKeys(grant,key,work_session=True,resume_job=(grant_id,execution_id))

    def bind_compaction(self, scope, source_boundary, request, *, stint_model=''):
        """Freeze source policy. A model-only switch can READ its acknowledged job.

        Prompt/options changes cannot borrow an old summary. Unknown intake is
        recovered with the original model/request and keys, never a new grant.
        """
        required(scope); required(source_boundary)
        shape = hashlib.sha256(encoded({k:v for k,v in request.items() if k!='model'}).encode()).hexdigest()
        legacy = 'execution:' + hashlib.sha256(
            encoded(['compression', source_boundary]).encode()).hexdigest()
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('SELECT work_boundary,call_boundary,lifetime,model,shape_digest '
                'FROM compaction_binding WHERE scope=? AND source_boundary=?',
                (scope, source_boundary)).fetchone()
            if row is None:
                old = self.db.execute('SELECT 1 FROM work_identity WHERE scope=? AND boundary=?',
                                      (scope, legacy)).fetchone()
                if old is None and stint_model and stint_model == required(request.get('model')):
                    work = 'conversation-stint:' + hashlib.sha256(encoded(['main', stint_model]).encode()).hexdigest()
                    row = (work, 'compression:' + source_boundary, 'work_session',request.get('model'),shape)
                else:
                    row = (legacy, source_boundary, 'execution',request.get('model'),shape)
                self.db.execute('INSERT INTO compaction_binding '
                    '(scope,source_boundary,work_boundary,call_boundary,lifetime,model,shape_digest) '
                    'VALUES(?,?,?,?,?,?,?)',(scope,source_boundary,*row))
            work, call, lifetime, original_model, original_shape = row
            if lifetime == 'work_session':
                if not stint_model:
                    raise Conflict('compaction continuation requires an exact live foreground owner')
                expected = 'conversation-stint:' + hashlib.sha256(encoded(['main', stint_model]).encode()).hexdigest()
                if work != expected or request.get('model') != stint_model:
                    if not original_model or original_shape != shape:
                        raise Conflict('saved summary prompt/options differ; restore the original model and '
                                       'request before resuming this exact source')
                    keys = self._saved_compaction(scope,work,call)
                    self.db.execute('COMMIT')
                    return keys
            keys = self._bind_in_transaction(scope, work, call, request)
            if original_model is None or original_shape is None:
                # Backfill only after the original request digest has matched.
                self.db.execute('UPDATE compaction_binding SET model=?,shape_digest=? '
                    'WHERE scope=? AND source_boundary=?',(request.get('model'),shape,scope,source_boundary))
            saved = self._saved_compaction(scope,work,call,required_receipt=False) if lifetime == 'work_session' else None
            self.db.execute('COMMIT')
            return saved or CallKeys(keys.grant_key, keys.call_key, work_session=lifetime == 'work_session')
        except BaseException as error:
            self._rollback(error)
            raise

    def close(self):
        self.db.close()

    def foreground_turn(self,scope,turn_id,*,record=False):
        required(scope);required(turn_id)
        if record:
            self.db.execute('INSERT OR IGNORE INTO native_foreground_turn VALUES(?,?)',(scope,turn_id))
        return self.db.execute('SELECT 1 FROM native_foreground_turn WHERE scope=? AND turn_id=?',
                               (scope,turn_id)).fetchone() is not None

    def record_turn_call(self, scope, turn_id, keys, *, api_request_id='', job=None):
        for value in (scope, turn_id):
            required(value)
        if api_request_id:
            required(api_request_id)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            owned = self.db.execute('SELECT 1 FROM work_identity w JOIN call_identity c '
                'ON c.work_key=w.key WHERE w.scope=? AND w.key=? AND c.key=?',
                (scope, keys.grant_key, keys.call_key)).fetchone()
            if owned is None:
                raise Conflict('native turn does not own the durable call')
            if job is not None:
                required(job.grant_id); required(job.execution_id)
                old = self.db.execute('SELECT grant_id,execution_id FROM accepted_native_call '
                    'WHERE scope=? AND grant_key=? AND call_key=?',
                    (scope,keys.grant_key,keys.call_key)).fetchone()
                if old and old != (job.grant_id,job.execution_id):
                    raise Conflict('intake receipt changed its exact service identity')
                self.db.execute('INSERT OR IGNORE INTO accepted_native_call VALUES(?,?,?,?,?,?)',
                    (scope,turn_id,keys.grant_key,keys.call_key,job.grant_id,job.execution_id))
                resource = getattr(job, 'resource', None)
                if isinstance(resource, str) and resource.count('/') == 1:
                    device, name = resource.split('/')
                    if device and name:
                        self.db.execute('INSERT OR IGNORE INTO accepted_call_device VALUES(?,?,?,?)',
                                        (scope, keys.grant_key, keys.call_key, device))
                        saved, = self.db.execute('SELECT device FROM accepted_call_device '
                            'WHERE scope=? AND grant_key=? AND call_key=?',
                            (scope, keys.grant_key, keys.call_key)).fetchone()
                        if saved != device:
                            raise Conflict('accepted native call changed compute device')
            if api_request_id:
                # An API counter can survive retry/recovery. This is only a
                # candidate; successful intake binds the actual response tool IDs.
                self.db.execute('INSERT INTO turn_api_call '
                    '(scope,turn_id,api_request_id,grant_key,call_key) VALUES(?,?,?,?,?) '
                    'ON CONFLICT(scope,turn_id,api_request_id,grant_key) DO UPDATE SET call_key=excluded.call_key',
                    (scope,turn_id,api_request_id,keys.grant_key,keys.call_key))
            self.db.execute('INSERT INTO turn_call VALUES(?,?,?,?) '
                'ON CONFLICT(scope,turn_id,grant_key) DO UPDATE SET call_key=excluded.call_key',
                (scope, turn_id, keys.grant_key, keys.call_key))
            if self.db.execute('SELECT 1 FROM confirmed_terminal_turn WHERE scope=? AND turn_id=?',
                               (scope, turn_id)).fetchone():
                self._queue_terminal(scope, turn_id, keys.grant_key, keys.call_key)
            elif self.db.execute('SELECT 1 FROM native_turn_end WHERE scope=? AND turn_id=?',
                               (scope,turn_id)).fetchone():
                # A late intake cannot rewrite an already relayed event. Give it
                # a new fenced event; a subsequent real call makes it stale safely.
                self._queue_yields(scope,'late-intake:'+turn_id+':'+keys.call_key,
                                   [(keys.grant_key,keys.call_key)])
            self.db.execute('COMMIT')
        except BaseException as error:
            self._rollback(error)
            raise

    def _queue_yields(self, scope, boundary, rows):
        # Caller owns the transaction. The legacy turn_id column carries the
        # event boundary: a native turn or a namespaced tool-dependency event.
        for grant_key, call_key in rows:
            old = self.db.execute('SELECT call_key FROM lifecycle_outbox '
                'WHERE scope=? AND turn_id=? AND grant_key=?', (scope,boundary,grant_key)).fetchone()
            if old and old[0] != call_key:
                raise Conflict('lifecycle event changed its call boundary')
            self.db.execute('INSERT OR IGNORE INTO lifecycle_outbox '
                '(id,scope,turn_id,grant_key,call_key,state) VALUES(?,?,?,?,?,?)',
                (uuid.uuid4().hex,scope,boundary,grant_key,call_key,'pending'))

    def complete_api(self, scope, turn_id, api_request_id, tool_call_ids):
        """Freeze actual returned tool IDs, not the reusable native API counter."""
        for value in (scope,turn_id,api_request_id):
            required(value)
        if not isinstance(tool_call_ids,tuple):
            raise ValueError('explicit returned tool identities required')
        for value in tool_call_ids:
            required(value)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            rows = self.db.execute('SELECT grant_key,call_key FROM turn_api_call '
                'WHERE scope=? AND turn_id=? AND api_request_id=?',
                (scope,turn_id,api_request_id)).fetchall()
            for tool in tool_call_ids:
                for grant,call in rows:
                    identity = (scope,turn_id,api_request_id,tool,grant)
                    old = self.db.execute('SELECT call_key FROM native_tool_call '
                        'WHERE scope=? AND turn_id=? AND api_request_id=? AND tool_call_id=? AND grant_key=?',
                        identity).fetchone()
                    if old is not None and old[0] != call:
                        raise Conflict('native tool identity changed its durable call boundary')
                    self.db.execute('INSERT OR IGNORE INTO native_tool_call VALUES(?,?,?,?,?,?)',
                                    (*identity,call))
            self.db.execute('COMMIT')
        except BaseException as error:
            self._rollback(error)
            raise

    def dependency_wait(self, scope, turn_id, api_request_id, tool_call_id, *, device=None):
        """Explicit external wait, fenced to its originating API/tool call.

        Never selects the current/latest call in the turn. Delayed/replayed
        events keep their OLD expected-call fence; they cannot yield newer work.
        No tool command, prompt or result is retained in this identifier outbox.
        """
        for value in (scope,turn_id,api_request_id,tool_call_id):
            required(value)
        boundary = 'dependency:' + hashlib.sha256(encoded(
            [turn_id,api_request_id,tool_call_id]).encode()).hexdigest()
        self.db.execute('BEGIN IMMEDIATE')
        try:
            rows = self.db.execute(
                'SELECT t.grant_key,t.call_key,d.device FROM native_tool_call t '
                'LEFT JOIN accepted_call_device d USING(scope,grant_key,call_key) '
                'WHERE t.scope=? AND t.turn_id=? AND t.api_request_id=? AND t.tool_call_id=?',
                (scope,turn_id,api_request_id,tool_call_id)).fetchall()
            # An image on another physical device can run while the parent keeps its worker.
            # Older receipts lack a device and retain their original yield behavior.
            self._queue_yields(scope,boundary,[(grant, call) for grant, call, parent_device in rows
                                               if not device or not parent_device or device == parent_device])
            self.db.execute('COMMIT')
            return len(rows)
        except BaseException as error:
            self._rollback(error)
            raise

    def _rollback(self, error):
        """Undo the open transaction, never hiding the error that ended it.

        SQLite can end a transaction itself on some errors (an I/O error, a
        busy lock while spilling), and a second ROLLBACK then raises "cannot
        rollback - no transaction is active" in place of the real error. Task
        1931: on Obelisk on 10 Dec at 08:06:13 that replaced the error in
        finish_turn, so a turn that ended cleanly queued no yield. Its grant
        stayed the owner until its next call, 2 h 24 min later.
        """
        if self.db.in_transaction:
            self.db.execute('ROLLBACK')
        else:
            logging.getLogger(__name__).warning(
                'Identity store transaction ended before rollback (%s: %s)', type(error).__name__, error)

    def finish_turn(self, scope, turn_id):
        """Persist identifiers only; the native callback performs no network I/O.

        Retried once on a database error: the yield it queues is the only
        signal that the turn ended, and a failed attempt leaves nothing saved.
        """
        try:
            return self._finish_turn(scope, turn_id)
        except sqlite3.OperationalError as error:
            logging.getLogger(__name__).warning('Turn end not saved, retrying once (%s)', error)
            return self._finish_turn(scope, turn_id)

    def _finish_turn(self, scope, turn_id):
        for value in (scope, turn_id):
            required(value)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('INSERT OR IGNORE INTO native_turn_end VALUES(?,?)',(scope,turn_id))
            rows = self.db.execute('SELECT grant_key,call_key FROM turn_call '
                                  'WHERE scope=? AND turn_id=?', (scope, turn_id)).fetchall()
            self._queue_yields(scope,turn_id,rows)
            self.db.execute('COMMIT')
            return len(rows)
        except BaseException as error:
            self._rollback(error)
            raise

    def _queue_terminal(self, scope, turn_id, grant, call):
        # Older holders share this database. Only a terminal-aware relay may acknowledge this receipt.
        self.db.execute("INSERT OR IGNORE INTO terminal_outbox "
                        "(id,scope,turn_id,grant_key,call_key,state) VALUES(?,?,?,?,?,'pending')",
                        (uuid.uuid4().hex, scope, turn_id, grant, call))

    def confirm_terminal_turn(self, scope, turn_id):
        """Persist the native terminal receipt even if call acceptance arrives later."""
        required(scope)
        required(turn_id)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('INSERT OR IGNORE INTO confirmed_terminal_turn VALUES(?,?)', (scope, turn_id))
            for grant, call in self.db.execute(
                    'SELECT grant_key,call_key FROM turn_call WHERE scope=? AND turn_id=?', (scope, turn_id)):
                self._queue_terminal(scope, turn_id, grant, call)
            self.db.execute('COMMIT')
        except BaseException as error:
            self._rollback(error)
            raise

    def pending_events(self, limit=32, *, after=0):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('bounded event page required')
        if type(after) is not int or after < 0:
            raise ValueError('valid event cursor required')
        # Merge both append-only streams into one stable cursor space (even/odd).
        rows = self.db.execute(
            "SELECT rowid*2 AS cursor,id,grant_key,call_key,0 FROM lifecycle_outbox "
            "WHERE state='pending' AND rowid>? "
            "UNION ALL SELECT rowid*2+1 AS cursor,id,grant_key,call_key,1 FROM terminal_outbox "
            "WHERE state='pending' AND rowid>? ORDER BY cursor LIMIT ?", (after//2, (after-1)//2, limit))
        return [dict(cursor=cursor, id=ident, grant_key=grant, expected_call_key=call,
                     terminal_turn=bool(terminal)) for cursor,ident,grant,call,terminal in rows]

    def acknowledge_event(self, event, verdict):
        if verdict not in ('accepted', 'stale'):
            raise ValueError('explicit lifecycle acknowledgement required')
        table = 'terminal_outbox' if event.get('terminal_turn') else 'lifecycle_outbox'
        self.db.execute(f"UPDATE {table} SET state=? WHERE id=? AND grant_key=? "
                        "AND call_key=? AND state='pending'", (verdict, event['id'],
                        event['grant_key'], event['expected_call_key']))

    def conversation_stints(self, scope):
        """Explicit owning conversation only, never a profile's latest work."""
        required(scope)
        return tuple(row[0] for row in self.db.execute(
            "SELECT key FROM work_identity WHERE scope=? AND boundary LIKE 'conversation-stint:%' ORDER BY key",
            (scope,)))

    def bind_handoff(self, keys, parents):
        """Freeze dependency intent with call identity BEFORE its first submit.

        A later-created parent cannot change a saved summary's retry metadata.
        An empty first parent set is meaningful and must be persisted too.
        """
        import json
        value = encoded(sorted(set(parents)))
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('SELECT yield_grant_keys FROM call_identity WHERE key=? AND work_key=?',
                                  (keys.call_key, keys.grant_key)).fetchone()
            if row is None:
                raise Conflict('handoff requires an existing owning call identity')
            saved = row[0]
            if saved is None:
                self.db.execute('UPDATE call_identity SET yield_grant_keys=? WHERE key=?',
                                (value, keys.call_key))
                saved = value
            self.db.execute('COMMIT')
            return CallKeys(keys.grant_key, keys.call_key, tuple(json.loads(saved)))
        except BaseException as error:
            self._rollback(error)
            raise

    def bind_execution(self, scope, work_boundary, call_boundary, request):
        """One durable grant per explicit host call, including within a tool loop.

        Hashes only the caller's declared boundary IDs to keep identifiers short;
        never hashes prompt equality to decide whether two intentions are one.
        A retry/restart of the same call recovers its released result too.
        """
        required(work_boundary)
        required(call_boundary)
        boundary = 'execution:' + hashlib.sha256(
            encoded([work_boundary, call_boundary]).encode()).hexdigest()
        return self.bind(scope, boundary, call_boundary, request)
