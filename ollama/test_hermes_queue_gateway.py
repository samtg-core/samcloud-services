from types import SimpleNamespace
import sqlite3
import unittest
from unittest.mock import Mock

from .hermes_queue_gateway import observe_turn


class TerminalReceipt(unittest.TestCase):
    def test_temporary_terminal_write_failure_retries_only_metadata(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                agent = SimpleNamespace(session_id='session', _relay_pending_turn_id='turn',
                                        _current_turn_id='turn', provider='samcloud-queue-stint')
                result = {'completed': False, 'partial': True}
                run = Mock(return_value=result)
                busy = sqlite3.OperationalError('private path')
                record = Mock(side_effect=[busy, busy if persistent else None])
                with self.assertLogs('ollama.hermes_queue_gateway', level='WARNING') as logs:
                    self.assertIs(observe_turn(run, record)(agent), result)
                run.assert_called_once_with(agent)
                self.assertEqual([c.args for c in record.call_args_list], [('session', 'turn')]*2)
                self.assertEqual([r.levelname for r in logs.records],
                                 ['WARNING', 'ERROR'] if persistent else ['WARNING'])
                self.assertNotIn('private path', str(logs.output))

    def test_non_database_failure_does_not_retry(self):
        agent = SimpleNamespace(session_id='session', _relay_pending_turn_id='turn',
                                _current_turn_id='turn', provider='samcloud-queue-stint')
        record = Mock(side_effect=ValueError('invalid identity'))
        result = {'failed': True}
        with self.assertLogs('ollama.hermes_queue_gateway', level='ERROR'):
            self.assertIs(observe_turn(lambda a: result, record)(agent), result)
        record.assert_called_once_with('session', 'turn')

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
