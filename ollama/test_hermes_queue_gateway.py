from types import SimpleNamespace
import unittest

from .hermes_queue_gateway import observe_turn


class TerminalReceipt(unittest.TestCase):
    def test_only_failed_exact_foreground_returns_publish(self):
        for result, fields in [
            ({'failed': False}, {}),
            ({'failed': True}, {'_current_turn_id': 'older-turn'}),
            ({'failed': True}, {'_persist_disabled': True}),
            ({'failed': True}, {'provider': 'samcloud-queue-aux'}),
            ({'failed': True}, {'_relay_pending_turn_id': None}),
        ]:
            with self.subTest(fields=fields, result=result):
                props = dict(session_id='session', _relay_pending_turn_id='turn',
                             _current_turn_id='turn', provider='samcloud-queue-stint')
                agent = SimpleNamespace(**(props | fields))
                events = []
                observed = observe_turn(lambda agent: result, lambda *args: events.append(args))
                self.assertIs(observed(agent), result)
                self.assertEqual(events, [])

    def test_partial_return_publishes_like_a_failure(self):
        # Hermes' truncated-tool-call refusal returns {'completed': False, 'partial': True}
        # around finalize_turn; on 7 Dec such a turn held an Obelisk worker for six hours.
        for result in ({'completed': False, 'partial': True}, {'completed': False, 'failed': True}):
            with self.subTest(result=result):
                agent = SimpleNamespace(session_id='session', _relay_pending_turn_id='turn',
                                        _current_turn_id='turn', provider='samcloud-queue-stint')
                events = []
                self.assertIs(observe_turn(lambda agent: result, lambda *a: events.append(a))(agent), result)
                self.assertEqual(events, [('session', 'turn')])

    def test_completed_return_leaves_the_hook_path_alone(self):
        result = {'completed': True, 'final_response': 'done'}
        agent = SimpleNamespace(session_id='session', _relay_pending_turn_id='turn',
                                _current_turn_id='turn', provider='samcloud-queue-stint')
        events = []
        observe_turn(lambda agent: result, lambda *a: events.append(a))(agent)
        self.assertEqual(events, [])

    def test_observer_preserves_native_failure_if_receipt_store_is_unavailable(self):
        result = {'failed': True}
        agent = SimpleNamespace(session_id='session', _relay_pending_turn_id='turn',
                                _current_turn_id='turn', provider='samcloud-queue-stint')
        def unavailable(session, turn):
            raise OSError('test')
        with self.assertLogs('ollama.hermes_queue_gateway', level='ERROR'):
            self.assertIs(observe_turn(lambda agent: result, unavailable)(agent), result)
