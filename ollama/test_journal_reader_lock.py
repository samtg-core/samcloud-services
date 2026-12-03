"""A reader of the queue journal can delay a write, never fail it (#1803).

On 3 Dec a read-only sqlite3 query held a SHARED lock on Obelisk's
rollback-journal queue for ~4 min. append_event's COMMIT raised
`database is locked`, the transaction rolled back, the supervisor task died and
the call stayed `running` with no worker until an operator recovery.
"""
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

from . import inference_arbiter
from .inference_arbiter import Arbiter


class JournalSurvivesReader(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'queue.sqlite'
        self.journal = Arbiter(self.path)
        self.addCleanup(self.journal.close)

    def running_call(self):
        grant = self.journal.submit('seat', 'g', 'gpu-0', 'model')
        call = self.journal.enqueue(grant['id'], 'seat', 'c', {'operation': 'chat'})
        started = self.journal.dispatch_next('gpu-0', permitted_model=lambda *_: True)
        self.assertEqual(call['id'], started['execution']['id'])
        return call['id']

    def reader(self, *, mode='ro'):
        uri = self.path.resolve().as_uri() + ('?mode=ro' if mode == 'ro' else '')
        db = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0, check_same_thread=False)
        self.addCleanup(db.close)
        db.execute('BEGIN')
        db.execute('SELECT COUNT(*) FROM executions').fetchone()  # takes the read lock
        return db

    def test_journal_is_in_wal_mode(self):
        self.assertEqual('wal', self.journal.journal_mode)
        with sqlite3.connect(self.path) as db:
            self.assertEqual('wal', db.execute('PRAGMA journal_mode').fetchone()[0])

    def test_a_held_read_lock_does_not_fail_an_event_or_a_finish(self):
        eid = self.running_call()
        reader = self.reader()
        # Under the old rollback journal this COMMIT raised `database is locked`.
        self.journal.db.execute('PRAGMA busy_timeout=100')  # keep a failure fast
        self.journal.append_event(eid, 'data: {"x":1}\n\n')
        self.journal.finish(eid, {'ok': True})
        reader.execute('COMMIT')
        state = self.journal.db.execute('SELECT state FROM executions WHERE id=?', (eid,)).fetchone()[0]
        events = self.journal.db.execute(
            'SELECT COUNT(*) FROM execution_events WHERE execution_id=?', (eid,)).fetchone()[0]
        self.assertEqual(('complete', 1), (state, events))

    def test_a_busy_commit_is_retried_not_rolled_back(self):
        # A journal that could not switch to WAL: a reader's SHARED lock blocks
        # COMMIT. The write must wait for the reader, then persist.
        self.journal.close()
        with sqlite3.connect(self.path) as db:
            db.execute('PRAGMA journal_mode=DELETE')
        # Re-open, but refuse the WAL switch so the rollback-journal path is exercised.
        real_connect = sqlite3.connect

        def connect(*args, **kwargs):
            db = real_connect(*args, **kwargs)
            return _NoWal(db)
        with mock.patch.object(inference_arbiter.sqlite3, 'connect', connect):
            journal = Arbiter(self.path)
        self.addCleanup(journal.close)
        self.assertEqual('delete', journal.journal_mode)
        self.journal = journal
        eid = self.running_call()
        journal.db.execute('PRAGMA busy_timeout=50')
        reader = self.reader(mode='rw')
        releaser = threading.Timer(0.5, lambda: reader.execute('COMMIT'))
        releaser.start()
        self.addCleanup(releaser.cancel)
        began = time.monotonic()
        journal.append_event(eid, 'data: {"x":1}\n\n')
        waited = time.monotonic() - began
        releaser.join()
        events = journal.db.execute(
            'SELECT COUNT(*) FROM execution_events WHERE execution_id=?', (eid,)).fetchone()[0]
        self.assertEqual(1, events)
        self.assertGreaterEqual(waited, 0.4)  # delayed by the reader, not failed

    def test_a_busy_commit_past_the_ceiling_still_rolls_back_and_raises(self):
        eid = self.running_call()
        calls = []
        real = self.journal.db

        class Locked:
            def __getattr__(self, name):
                return getattr(real, name)

            def execute(self, sql, *args):
                if sql == 'COMMIT':
                    calls.append(sql)
                    raise sqlite3.OperationalError('database is locked')
                return real.execute(sql, *args)
        self.journal.db = Locked()
        with mock.patch.object(inference_arbiter, 'COMMIT_BUSY_CEILING_S', 0.2):
            with self.assertRaises(sqlite3.OperationalError):
                self.journal.append_event(eid, 'data: {"x":1}\n\n')
        self.journal.db = real
        self.assertGreater(len(calls), 1)  # retried before giving up
        events = real.execute(
            'SELECT COUNT(*) FROM execution_events WHERE execution_id=?', (eid,)).fetchone()[0]
        self.assertEqual(0, events)
        self.assertFalse(real.in_transaction)

    def test_a_non_busy_error_rolls_back_and_raises_at_once(self):
        eid = self.running_call()
        calls = []
        real = self.journal.db

        class Broken:
            def __getattr__(self, name):
                return getattr(real, name)

            def execute(self, sql, *args):
                if sql == 'COMMIT':
                    calls.append(sql)
                    raise sqlite3.OperationalError('disk I/O error')
                return real.execute(sql, *args)
        self.journal.db = Broken()
        with self.assertRaises(sqlite3.OperationalError):
            self.journal.append_event(eid, 'data: {"x":1}\n\n')
        self.journal.db = real
        self.assertEqual(1, len(calls))
        self.assertFalse(real.in_transaction)


class _NoWal:
    """A connection that refuses the WAL switch, as a busy file would."""
    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    def __setattr__(self, name, value):
        if name == '_db':
            object.__setattr__(self, name, value)
        else:
            setattr(self._db, name, value)

    def execute(self, sql, *args):
        if sql.strip().upper() == 'PRAGMA JOURNAL_MODE=WAL':
            return self._db.execute('PRAGMA journal_mode')
        return self._db.execute(sql, *args)

    def executescript(self, *args):
        return self._db.executescript(*args)


if __name__ == '__main__':
    unittest.main()
