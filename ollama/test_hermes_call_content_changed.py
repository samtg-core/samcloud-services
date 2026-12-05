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

from .hermes_queue_identity import HostBindings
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


if __name__ == '__main__':
    unittest.main()
