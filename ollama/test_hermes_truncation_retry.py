"""A truncated tool call's retry is its own durable call (task 1931, MF7).

On 11 Dec at 04:16:18 UTC hermes-obelisk's call 5df44bec (71 messages, no
max_tokens) returned a complete `terminal` call whose arguments did not parse.
Hermes could not repair them, treated the call as truncated, and re-ran the same
rows with a boosted output budget (agent/turn_truncation.py
_retry_truncated_tool_call). The identity store saw the same `rows:` boundary
with a different digest and refused the retry as CallContentChanged, which is
terminal, so the 94-call turn ended with nothing posted. No network.

    python -m unittest -v ollama.test_hermes_truncation_retry
"""
from pathlib import Path
import tempfile
import unittest

from .hermes_queue_identity import HostBindings
from .inference_identity import CallContentChanged

BODY = {'model': 'inkling-2-mini', 'stream': True, 'stream_options': {'include_usage': True},
        'messages': [{'role': 'user', 'content': 'synthetic'}]}
ROWS_94 = tuple(range(58150, 58222))   # call #94 ended at row 58221
ROWS_95 = ROWS_94 + (58222, 58223)     # + #94's terminal call and its result


class TruncationRetry(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.host = HostBindings(Path(self.temp.name) / 'identity.sqlite', 'profile')
        self.call(95, ROWS_95)

    def call(self, n, rows):
        # Hermes numbers every attempt, retries included: turn:api:<n>.
        self.host.pre_api_request(session_id='session', turn_id='turn', api_request_id=f'turn:api:{n}',
            conversation_history=[{'role': 'system', 'content': 'seat'}] + [
                {'role': 'user' if row == rows[0] else 'assistant', 'content': f'row {row}', '_row_id': row}
                for row in rows])

    def test_replay_11_dec_04_16_the_boosted_retry_binds_as_its_own_call(self):
        # a750c9c6, call #94: the rows up to 58221, no output budget.
        self.call(94, ROWS_94)
        call_94 = self.host.main_stint_keys(BODY)
        # 5df44bec: the rows up to 58223, no budget. Its `terminal` arguments came back
        # malformed and Hermes could not repair them, so nothing was appended.
        self.call(95, ROWS_95)
        malformed = self.host.main_stint_keys(BODY)
        # The retry: the same rows with a boosted budget. Refused on main 7f5a5bd.
        self.call(96, ROWS_95)
        retry = self.host.main_stint_keys({**BODY, 'max_tokens': 8192})
        self.assertEqual({call_94.grant_key, malformed.grant_key, retry.grant_key}, {call_94.grant_key},
                         'one conversation stint')
        self.assertEqual(len({call_94.call_key, malformed.call_key, retry.call_key}), 3)

    def test_each_further_boost_is_a_new_call_and_the_same_budget_reattaches(self):
        keys = [self.host.main_stint_keys(BODY)]
        for n, budget in enumerate((8192, 16384, 32768, 32768), start=96):
            self.call(n, ROWS_95)
            keys.append(self.host.main_stint_keys({**BODY, 'max_tokens': budget}))
        self.assertEqual(len({k.call_key for k in keys[:4]}), 4, 'the first attempt and three budgets')
        self.assertEqual(keys[4].call_key, keys[3].call_key, 'the same budget reattaches')

    def test_a_restarted_attempt_reattaches_its_key(self):
        self.call(96, ROWS_95)
        boosted = self.host.main_stint_keys({**BODY, 'max_completion_tokens': 8192})
        self.call(97, ROWS_95)  # a restarted Hermes renumbers its calls
        self.assertEqual(self.host.main_stint_keys({**BODY, 'max_completion_tokens': 8192}).call_key,
                         boosted.call_key)
        self.assertEqual(self.host.main_stint_keys(BODY).call_key,
                         self.host.main_stint_keys(BODY).call_key)

    def test_any_other_change_at_the_same_rows_still_refuses(self):
        self.host.main_stint_keys({**BODY, 'max_tokens': 8192})
        with self.assertRaises(CallContentChanged):
            self.host.main_stint_keys({**BODY, 'max_tokens': 8192, 'temperature': .5})
        self.host.main_stint_keys(BODY)
        with self.assertRaises(CallContentChanged):
            self.host.main_stint_keys({**BODY, 'tools': []})

    def test_no_budget_keeps_the_rows_boundary_of_every_earlier_call(self):
        # Seats already hold `rows:` bindings; a call without a budget must still find them.
        from .hermes_queue_identity import output_budget_suffix
        self.assertEqual(output_budget_suffix(BODY), '')
        self.assertEqual(output_budget_suffix({**BODY, 'max_tokens': None}), '')


if __name__ == '__main__':
    unittest.main()
