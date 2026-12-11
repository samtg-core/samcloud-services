"""A durable call asked to carry different content fails locally, once (ticket 1259).

On 5 Dec at 15:03 UTC hermes-obelisk's key provider raised the identity store's
Conflict('persisted call boundary has different request content') before any
submission. The OpenAI SDK wrapped it as APIConnectionError and Hermes retried it
for five minutes. It is now CallContentChanged: still a Conflict for every caller
that catches one, and a LocalSourceRefused that the queue provider classifies as
terminal. No network.

    python -m unittest -v ollama.test_hermes_call_content_changed
"""
from pathlib import Path
import tempfile
import unittest

from .hermes_queue_identity import HeldSource, HostBindings
from .hermes_queue_provider import _classify_local_source_error
from .inference_arbiter import Conflict
from .inference_identity import CallContentChanged, LocalSourceRefused

BODY = {'model': 'inkling-2-mini', 'messages': [{'role': 'user', 'content': 'synthetic'}]}


class Wrapped(Exception):
    """Stands in for openai.APIConnectionError(...) from err."""


class CallContentChangedTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.host = HostBindings(Path(self.temp.name) / 'identity.sqlite', 'profile')
        self.host.pre_api_request(session_id='session', turn_id='turn', api_request_id='turn:api:1',
            conversation_history=[{'role': 'user', 'content': 'synthetic', '_row_id': 1}])
        self.host.main_stint_keys(BODY)

    def changed(self):
        with self.assertRaises(CallContentChanged) as raised:
            self.host.main_stint_keys({**BODY, 'temperature': .5})
        return raised.exception

    def test_is_both_a_conflict_and_a_local_refusal(self):
        error = self.changed()
        self.assertIsInstance(error, Conflict)
        self.assertIsInstance(error, LocalSourceRefused)

    def test_the_provider_classifies_it_terminal_with_its_own_code(self):
        try:
            raise Wrapped('Connection error.') from self.changed()
        except Wrapped as wrapped:
            verdict = _classify_local_source_error(wrapped)
        self.assertFalse(verdict['retryable'])
        self.assertEqual(verdict['error_context']['code'], 'queue_call_content_changed')

    def test_an_unbound_source_keeps_its_code_and_a_plain_conflict_stays_unclassified(self):
        self.host.main.set(None)
        try:
            self.host.main_stint_keys(BODY)
        except LocalSourceRefused as error:
            verdict = _classify_local_source_error(error)
        self.assertEqual(verdict['error_context']['code'], 'queue_source_unbound')
        self.assertIsNone(_classify_local_source_error(Conflict('service-side conflict')))

    def test_the_refusal_names_the_boundary_its_saved_key_and_both_digests(self):
        # Task 1931, 11 Dec 04:16:26 UTC: obelisk's refusal named no earlier call.
        saved = self.host.main_stint_keys(BODY)
        with self.assertLogs('ollama.inference_identity', 'WARNING') as store, \
                self.assertLogs('ollama.hermes_queue_identity', 'WARNING') as source:
            error = self.changed()
        self.assertEqual(error.saved_key, saved.call_key)
        self.assertEqual(error.work_key, saved.grant_key)
        self.assertTrue(error.call_boundary.startswith('rows:'))
        self.assertNotEqual(error.saved_digest, error.digest)
        line, = store.output
        for value in (error.call_boundary, error.saved_key, error.saved_digest, error.digest):
            self.assertIn(value, line)
        line, = source.output
        self.assertIn('rows=1 [1]', line)
        self.assertIn(saved.call_key, line)

    def test_the_log_carries_identifiers_never_request_content(self):
        secret = {**BODY, 'temperature': .5, 'messages': [{'role': 'user', 'content': 'do-not-log-me'}]}
        with self.assertLogs(level='WARNING') as logs, self.assertRaises(CallContentChanged):
            self.host.main_stint_keys(secret)
        self.assertNotIn('do-not-log-me', '\n'.join(logs.output))

    def test_row_ranges_keep_transcript_order_and_collapse_runs(self):
        source = HeldSource('scope', 'main', (5, 6, 7, 9, 58222, 58223, 3))
        self.assertEqual(source.row_ranges(), '5-7,9,58222-58223,3')

    def test_a_matching_retry_logs_nothing(self):
        with self.assertNoLogs(level='WARNING'):
            self.host.main_stint_keys(BODY)


if __name__ == '__main__':
    unittest.main()
