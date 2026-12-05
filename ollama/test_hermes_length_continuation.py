"""A length continuation is bound and submitted, not refused (ticket 1259).

Replays hermes-obelisk's turn of 5 Dec 14:03 UTC through the plugin's own hooks,
its execution middleware and the stint key provider. The reply to API call 6 hit
the output cap; Hermes appended the cut-off text and a "continue" nudge, neither
persisted, and asked again. Every request after that was refused locally with
'no owning foreground source is bound for a stint' and reached the service as
"Connection error". No network: the key provider is the last local step.

    python -m unittest -v ollama.test_hermes_length_continuation
"""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from .hermes_queue_identity import HeldSource, UnpersistedSource
from .hermes_queue_provider import host_for_home, register_hooks
from .inference_identity import LocalSourceRefused

PROVIDER = 'samcloud-queue-stint'
BODY = {'model': 'inkling-2-mini', 'messages': [{'role': 'user', 'content': 'synthetic'}]}


class Hooks:
    def __init__(self):
        self.hooks, self.middleware = {}, {}

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def register_middleware(self, name, callback):
        self.middleware[name] = callback


class LengthContinuation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        home = self.temp.name
        constants = types.ModuleType('hermes_constants')
        constants.get_hermes_home = lambda: home
        modules = patch.dict(sys.modules, hermes_constants=constants)
        modules.start(); self.addCleanup(modules.stop)
        self.ctx = Hooks()
        register_hooks(self.ctx)
        self.host = host_for_home(home)
        self.persisted = [
            {'role': 'user', 'content': 'the bare shell', '_row_id': 41},
            {'role': 'assistant', 'content': None, '_row_id': 42,
             'tool_calls': [{'id': 'call-1', 'type': 'function'}]},
            {'role': 'tool', 'tool_call_id': 'call-1', 'content': 'ok', '_row_id': 43},
        ]
        self.ctx.hooks['pre_llm_call'](session_id='session', turn_id='turn')

    def call(self, api_request_id, history, body=BODY):
        """One native API attempt: pre_api_request, then the provider under the middleware."""
        try:
            self.ctx.hooks['pre_api_request'](provider=PROVIDER, session_id='session', turn_id='turn',
                api_request_id=api_request_id, conversation_history=list(history))
        except Exception:
            pass  # Hermes observer hooks are fail-open (hermes_cli/plugins_dispatch.py)
        return self.ctx.middleware['llm_execution'](request=body, provider=PROVIDER,
            session_id='session', api_request_id=api_request_id,
            next_call=lambda request: self.host.main_stint_keys(request))

    def continuation(self, text='import bpy\n# cut off here'):
        return [*self.persisted,
                {'role': 'assistant', 'content': text, '_length_continuation_fragment': True},
                {'role': 'user', 'content': '[System: continue]', '_length_continuation_nudge': True}]

    def test_continuation_is_its_own_call_in_the_same_stint(self):
        first = self.call('turn:api:6', self.persisted)
        body = {**BODY, 'messages': [*BODY['messages'], {'role': 'user', 'content': 'continue'}]}
        continued = self.call('turn:api:7', self.continuation(), body)
        self.assertEqual(continued.grant_key, first.grant_key)
        self.assertNotEqual(continued.call_key, first.call_key)
        # Hermes retries the same API request after a transport fault: it reattaches.
        self.assertEqual(self.call('turn:api:7', self.continuation(), body), continued)

    def test_second_continuation_and_a_changed_fragment_are_new_calls(self):
        once = self.continuation()
        twice = [*once, {'role': 'assistant', 'content': 'more', '_length_continuation_fragment': True},
                 {'role': 'user', 'content': '[System: continue]', '_length_continuation_nudge': True}]
        keys = {self.call('turn:api:7', once).call_key,
                self.call('turn:api:8', twice).call_key,
                self.call('turn:api:9', self.continuation('other text')).call_key}
        self.assertEqual(len(keys), 3)

    def test_a_network_stub_nudge_without_a_fragment_is_bound(self):
        stub = [*self.persisted, {'role': 'user', 'content': '[System: continue]',
                                  '_length_continuation_nudge': True}]
        self.assertTrue(self.call('turn:api:7', stub).call_key)

    def test_reasoning_only_cutoff_folds_the_nudge_into_the_prompt_row(self):
        # 15:03 UTC: the cut-off had no text, so Hermes appended only the nudge, then
        # _merge_consecutive_users folded it into the persisted prompt (same _row_id).
        prompt = {'role': 'user', 'content': 'build the bare shell', '_row_id': 44, '_db_persisted': True}
        first = self.call('turn:api:6', [*self.persisted, prompt])
        folded = {'role': 'user', '_row_id': 44, '_merged_turn_prefix': prompt['content'],
                  'content': prompt['content'] + '\n\n[System: continue]'}
        body = {**BODY, 'messages': [*BODY['messages'], {'role': 'user', 'content': 'continue'}]}
        continued = self.call('turn:api:7', [*self.persisted, folded], body)
        self.assertEqual(continued.grant_key, first.grant_key)
        self.assertNotEqual(continued.call_key, first.call_key)
        self.assertEqual(self.call('turn:api:7', [*self.persisted, folded], body), continued)

    def test_fully_persisted_calls_keep_their_existing_boundary(self):
        source = HeldSource.capture('profile', 'session', 'main', self.persisted,
                                    turn_id='turn', api_request_id='turn:api:6')
        self.assertEqual(source.parts, ())
        self.assertTrue(source.call_boundary().startswith('rows:'))

    def test_anything_else_unpersisted_still_refuses_before_submission(self):
        unmarked = [*self.persisted, {'role': 'user', 'content': 'not stored'}]
        wrong_role = [*self.persisted, {'role': 'tool', 'content': 'x', '_length_continuation_nudge': True}]
        for history in (unmarked, wrong_role):
            with self.assertRaises(LocalSourceRefused):
                self.call('turn:api:7', history)
        # Without an exact foreground API boundary, or for compaction, a marker is not enough.
        for purpose, ids in (('main', {}), ('compression', {'turn_id': 'turn', 'api_request_id': 'a'})):
            with self.assertRaises(UnpersistedSource):
                HeldSource.capture('profile', 'session', purpose, self.continuation(), **ids)


if __name__ == '__main__':
    unittest.main()
