"""deploy/queue-watch.py names what the queue waits on; it never acts (#1206)."""
import importlib.util
import unittest
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / 'deploy' / 'queue-watch.py'
_spec = importlib.util.spec_from_file_location('queue_watch', _path)
qw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qw)


def grant(**kw):
    row = dict(id='g' * 32, owner='creative', resource='gpu', model='inkling', state='granted',
               lifetime='work_session', handoff_reason=None, idle_since=100.0, active_execution=None,
               release_requested=0, yield_requested=0, queue_order=1, updated=100.0, queued_calls=0)
    row.update(kw)
    return row


def lease(**kw):
    row = dict(id='lease_img', status='queued', service_id='host/image-service', memory_mb=8192,
               created_at='2026-12-02 11:00:00')
    row.update(kw)
    return row


class QueueWatch(unittest.TestCase):
    def kinds(self, grants, leases=()):
        _, found = qw.findings({'now': 200.0, 'grants': grants}, {'gpu': list(leases)}, 'host/model-service')
        return sorted(f['kind'] for f in found)

    def test_a_quiet_queue_reports_nothing(self):
        self.assertEqual(self.kinds([grant()]), [])

    def test_an_idle_turn_with_a_service_lease_queued_behind_it_is_named(self):
        self.assertEqual(self.kinds([grant()], [lease()]), ['BEHIND IDLE'])

    def test_a_call_queued_behind_an_idle_turn_is_named_waiting(self):
        # Slice, 2 Dec: a crashed client's idle grant held the device; a call
        # waited 6 min behind it until the grant was yielded by key.
        waiter = grant(id='w' * 32, owner='assistant', state='queued', queued_calls=1, queue_order=2)
        self.assertEqual(self.kinds([grant(), waiter]), ['WAITING'])

    def test_waiting_is_informational(self):
        waiter = grant(id='w' * 32, owner='assistant', state='queued', queued_calls=1, queue_order=2)
        _, found = qw.findings({'now': 200.0, 'grants': [grant(), waiter]}, {'gpu': []}, 'host/model-service')
        self.assertFalse(any(f['kind'] in ('UNCERTAIN', 'BEHIND IDLE') for f in found))

    def test_no_waiting_when_the_turn_is_running_or_parked(self):
        waiter = grant(id='w' * 32, owner='assistant', state='queued', queued_calls=1, queue_order=2)
        self.assertEqual(self.kinds([grant(active_execution='e1'), waiter]), [])
        self.assertEqual(self.kinds([grant(handoff_reason='external_wait'), waiter]), [])
        self.assertEqual(self.kinds([grant(), grant(id='w' * 32, state='queued', queued_calls=0)]), [])

    def test_the_gateways_own_lease_and_running_work_are_not_a_wait(self):
        self.assertEqual(self.kinds([grant()], [lease(service_id='host/model-service')]), [])
        self.assertEqual(self.kinds([grant(active_execution='e1')], [lease()]), [])
        self.assertEqual(self.kinds([grant()], [lease(status='active')]), [])

    def test_a_parked_turn_is_informational_and_does_not_block(self):
        parked = grant(state='queued', handoff_reason='external_wait')
        self.assertEqual(self.kinds([parked], [lease()]), ['PARKED'])

    def test_an_uncertain_grant_is_named(self):
        self.assertEqual(self.kinds([grant(state='uncertain')]), ['UNCERTAIN'])


if __name__ == '__main__':
    unittest.main()
