"""Explicit host boundaries persist; content equality never deduplicates intent."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .inference_identity import IdentityStore, Conflict


class IdentityContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'identity.sqlite'

    def tearDown(self):
        self.temp.cleanup()

    def bind(self, scope='profile/conversation', work='input:1', call='tail:1', body=None):
        store = IdentityStore(self.path)
        try:
            return store.bind(scope, work, call, body or {'model': 'qwen', 'messages': ['private content']})
        finally:
            store.close()

    def test_reopen_recovers_keys_and_identical_new_intent_is_distinct(self):
        first = self.bind()
        self.assertEqual(first, self.bind())
        self.assertNotEqual(first.call_key, self.bind(call='tail:2').call_key)
        self.assertNotEqual(first.grant_key, self.bind(work='input:2').grant_key)
        self.assertNotEqual(first.grant_key, self.bind(scope='other/conversation').grant_key)
        self.assertEqual(set(first.headers()), {'X-Inference-Grant-Key', 'Idempotency-Key'})

    def test_content_conflict_does_not_replace_or_leak_existing_call(self):
        first = self.bind()
        with self.assertRaises(Conflict) as error:
            self.bind(body={'messages': ['different private content']})
        self.assertNotIn('private content', str(error.exception))
        self.assertEqual(first, self.bind())
        self.assertNotIn(b'private content', self.path.read_bytes())

    def test_execution_boundaries_reopen_and_release_between_tool_rounds(self):
        def bind(call, work='input:1'):
            store = IdentityStore(self.path)
            try:
                return store.bind_execution('profile/conversation', work, call, {'prompt': 'same'})
            finally:
                store.close()
        first = bind('tail:1')
        self.assertEqual(first, bind('tail:1'))
        self.assertNotEqual(first.grant_key, bind('tail:2').grant_key)
        self.assertNotEqual(first.call_key, bind('tail:2').call_key)
        self.assertNotEqual(first.grant_key, bind('tail:1', work='input:2').grant_key)

    def test_concurrent_connections_allocate_one_identity(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            keys = list(pool.map(lambda _: self.bind(call='concurrent'), range(12)))
        self.assertEqual(len(set(keys)), 1)

    def test_reopen_keeps_other_connections_writer_lock(self):
        holder = IdentityStore(self.path)
        self.addCleanup(holder.close)
        holder.db.execute("BEGIN IMMEDIATE")
        probe = """
import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0)
try:
    db.execute("BEGIN IMMEDIATE")
except sqlite3.OperationalError as exc:
    if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
        sys.exit(0)
    raise
sys.exit("second process acquired the writer lock")
"""
        # Probe after the second constructor checks the path but before it
        # opens SQLite. This also avoids racing the two schema initializers.
        def probe_before_connect(*args, **kwargs):
            result = subprocess.run([sys.executable, "-c", probe, str(self.path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            raise InterruptedError("probe complete")

        with patch.object(sqlite3, "connect", side_effect=probe_before_connect):
            with self.assertRaisesRegex(InterruptedError, "probe complete"):
                IdentityStore(self.path)

    def test_public_or_symlink_store_is_rejected(self):
        self.path.touch(mode=0o644)
        self.path.chmod(0o644)
        with self.assertRaises(PermissionError):
            IdentityStore(self.path)
        link = self.path.with_name('link')
        link.symlink_to(self.path)
        with self.assertRaises(OSError):
            IdentityStore(link)


class TransactionEndedBySqlite(unittest.TestCase):
    """Task 1931: SQLite can end a transaction itself; the real error must surface.

    On Obelisk on 10 Dec at 08:06:13, finish_turn's ROLLBACK raised "cannot
    rollback - no transaction is active" in place of the error that ended the
    transaction. The turn had ended cleanly, but no yield was queued.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = IdentityStore(Path(self.temp.name) / 'identity.sqlite')
        self.addCleanup(self.store.close)
        self.scope = 'profile/conversation'
        self.keys = self.store.bind(self.scope, 'input:1', 'tail:1', {'model': 'qwen', 'messages': ['m']})
        self.store.record_turn_call(self.scope, 'turn', self.keys)

    def ended_by_sqlite(self, times=1):
        """The next `times` yield writes fail the way an I/O error does: transaction gone, then raise."""
        real, calls = self.store._queue_yields, []
        def failing(*args, **kwargs):
            calls.append(args)
            if len(calls) <= times:
                self.store.db.execute('ROLLBACK')
                raise sqlite3.OperationalError('disk I/O error')
            return real(*args, **kwargs)
        return patch.object(self.store, '_queue_yields', side_effect=failing)

    def test_finish_turn_retries_once_and_queues_the_yield(self):
        with self.ended_by_sqlite(times=1), self.assertLogs('ollama.inference_identity', 'WARNING') as logs:
            self.assertEqual(self.store.finish_turn(self.scope, 'turn'), 1)
        self.assertEqual([event['grant_key'] for event in self.store.pending_events()], [self.keys.grant_key])
        self.assertTrue(any('disk I/O error' in line for line in logs.output), logs.output)

    def test_a_second_failure_raises_the_real_error_not_cannot_rollback(self):
        with self.ended_by_sqlite(times=2), self.assertLogs('ollama.inference_identity', 'WARNING'):
            with self.assertRaises(sqlite3.OperationalError) as error:
                self.store.finish_turn(self.scope, 'turn')
        self.assertEqual(str(error.exception), 'disk I/O error')
        self.assertFalse(self.store.db.in_transaction)
        self.assertEqual(self.store.pending_events(), [])

    def test_every_writer_surfaces_the_error_that_ended_its_transaction(self):
        real = self.store.db
        class Ending:
            """Ends the transaction with an I/O error on the first write after BEGIN."""
            def __init__(self):
                self.armed = False
            def execute(self, sql, *args):
                if sql.startswith('BEGIN'):
                    self.armed = True
                elif self.armed and sql.lstrip().upper().startswith(('INSERT', 'UPDATE')):
                    self.armed = False
                    real.execute('ROLLBACK')
                    raise sqlite3.OperationalError('disk I/O error')
                return real.execute(sql, *args)
            def __getattr__(self, name):
                return getattr(real, name)
        self.store.db = Ending()
        self.addCleanup(setattr, self.store, 'db', real)
        with self.assertLogs('ollama.inference_identity', 'WARNING'):
            with self.assertRaises(sqlite3.OperationalError) as error:
                self.store.record_turn_call(self.scope, 'turn-2', self.keys)
        self.assertEqual(str(error.exception), 'disk I/O error')
        with self.assertLogs('ollama.inference_identity', 'WARNING'):
            with self.assertRaises(sqlite3.OperationalError) as error:
                self.store.confirm_terminal_turn(self.scope, 'turn')
        self.assertEqual(str(error.exception), 'disk I/O error')

    def test_an_ordinary_error_still_rolls_back_its_writes(self):
        with patch.object(self.store, '_queue_yields', side_effect=Conflict('refused')):
            with self.assertRaises(Conflict):
                self.store.finish_turn(self.scope, 'turn')
        self.assertFalse(self.store.db.in_transaction)
        self.assertIsNone(self.store.db.execute('SELECT 1 FROM native_turn_end WHERE turn_id=?', ('turn',)).fetchone())


if __name__ == '__main__':
    unittest.main()
