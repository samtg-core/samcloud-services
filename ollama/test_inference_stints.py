"""Offline conversation-affinity policy: elapsed time never cancels inference."""
import asyncio
import concurrent.futures
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from .inference_arbiter import Arbiter, Conflict, NotFound, StintPolicy
from .inference_supervisor import Supervisor


class StintJournal(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'jobs.sqlite'
        self.now = 1000.0
        self.clock = patch('ollama.inference_arbiter.time.time', side_effect=lambda: self.now)
        self.clock.start()
        # Explicit experiment configuration, not a new live default.
        self.policy = StintPolicy(idle_grace_seconds=300, fairness_seconds=1800)
        self.a = Arbiter(self.path, stint_policy=self.policy)

    def tearDown(self):
        self.a.close()
        self.clock.stop()
        self.temp.cleanup()

    def queued(self, owner='creative', scope='1777/main', key='one', lifetime='work_session'):
        grant = self.a.submit(owner, scope, 'gpu', 'qwen', lifetime=lifetime)
        call = self.a.enqueue(grant['id'], owner, key, {'key': key})
        return grant, call

    def finish(self):
        item = self.a.dispatch_next('gpu')
        self.assertIsNotNone(item)
        self.a.finish(item['execution']['id'], {'answer': 'done'})
        return item

    def test_short_tools_keep_conversation_affinity(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish()
        self.now += 30
        self.a.enqueue(first['id'], 'creative', 'two', {})
        self.assertEqual(self.finish()['grant']['id'], first['id'])
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')

    def test_unknown_capacity_keeps_affinity_but_blocks_incumbent_call(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish()
        call=self.a.enqueue(first['id'],'creative','two',{})
        self.assertIsNone(self.a.dispatch_next('gpu',permitted_model=lambda *a:None))
        self.assertEqual(self.a.get(first['id'],'creative')['state'],'granted')
        self.assertIsNone(self.a.get(first['id'],'creative')['handoff_reason'])
        self.assertEqual(self.a.execution(call['id'],'creative')['state'],'queued')
        self.assertEqual(self.a.get(other['id'],'assistant')['state'],'queued')

    def test_affirmative_model_unavailability_can_handoff_to_fitting_model(self):
        first,_=self.queued()
        self.finish()
        other=self.a.submit('vision','vision','gpu','small-vision')
        self.a.enqueue(other['id'],'vision','call',{})
        self.a.enqueue(first['id'],'creative','two',{})
        permission=lambda resource,model:model=='small-vision'
        item=self.a.dispatch_next('gpu',permitted_model=permission)
        self.assertEqual(item['grant']['id'],other['id'])
        self.assertEqual(self.a.get(first['id'],'creative')['handoff_reason'],'capacity_changed')

    def test_event_only_stints_have_no_age_deadline_and_yield_on_explicit_event(self):
        self.a.stint_policy = StintPolicy()
        first, call = self.queued()
        other, _ = self.queued('assistant')
        self.finish()
        self.now += 86400 * 3
        self.assertIsNone(self.a.next_handoff_at('gpu'))
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')
        self.assertEqual(self.a.execution(call['id'], 'creative')['state'], 'complete')
        self.a.request_yield(first['id'], 'creative')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_owner_gone_sends_an_idle_turn_to_the_back(self):
        # Event-only policy: nothing but the owner's exit can move this turn.
        self.a.stint_policy = StintPolicy()
        first, call = self.queued()
        other, _ = self.queued('assistant')
        self.finish()
        self.assertIsNone(self.a.dispatch_next('gpu'))
        result, = self.a.yield_by_keys('creative', [first['client_key']])
        self.assertEqual((result['outcome'], result['state'], result['yield_requested']),
                         ('yielded', 'queued', False))
        self.assertEqual(self.a.get(first['id'], 'creative')['handoff_reason'], 'explicit_yield')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])
        self.assertEqual(self.a.execution(call['id'], 'creative')['state'], 'complete')

    def test_owner_gone_drains_running_work_without_cancelling_it(self):
        first, call = self.queued()
        other, _ = self.queued('assistant')
        self.a.dispatch_next('gpu')
        result, = self.a.yield_by_keys('creative', [first['client_key']])
        self.assertEqual((result['outcome'], result['state'], result['yield_requested']),
                         ('yield_requested', 'granted', True))
        self.assertEqual(self.a.execution(call['id'], 'creative')['state'], 'running')
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.a.finish(call['id'], {'answer': 'done'})
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_owner_gone_needs_no_call_key_and_gives_up_a_parked_place(self):
        first, _ = self.queued()
        self.finish()
        other, _ = self.queued('assistant')
        parked = self.a.get(first['id'], 'creative')
        self.a.db.execute("UPDATE grants SET state='queued',handoff_reason='external_wait',"
                          "idle_since=? WHERE id=?", (self.now, first['id']))
        self.assertLess(parked['queue_order'], self.a.get(other['id'], 'assistant')['queue_order'])
        result, = self.a.yield_by_keys('creative', [first['client_key']])
        self.assertEqual(result['outcome'], 'yielded')
        row = self.a.get(first['id'], 'creative')
        self.assertEqual(row['handoff_reason'], 'explicit_yield')
        self.assertGreater(row['queue_order'], self.a.get(other['id'], 'assistant')['queue_order'])
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_owner_gone_cannot_touch_another_owners_grant(self):
        first, call = self.queued()
        self.finish()
        result, = self.a.yield_by_keys('assistant', [first['client_key']])
        self.assertEqual(result, {'grant_key': first['client_key'], 'outcome': 'unknown'})
        row = self.a.get(first['id'], 'creative')
        self.assertEqual((row['state'], row['yield_requested'], row['handoff_reason']),
                         ('granted', 0, None))

    def test_owner_gone_is_idempotent(self):
        first, _ = self.queued()
        execution = self.a.submit('creative', 'turn-execution', 'gpu', 'qwen', lifetime='execution')
        other, _ = self.queued('assistant')
        self.finish()
        keys = [first['client_key'], first['client_key'], 'never-submitted', execution['client_key']]
        once = self.a.yield_by_keys('creative', keys)
        self.assertEqual([r['outcome'] for r in once], ['yielded', 'unknown', 'not_a_stint'])
        order = self.a.get(first['id'], 'creative')['queue_order']
        twice = self.a.yield_by_keys('creative', keys)
        self.assertEqual([r['outcome'] for r in twice], ['already_yielded', 'unknown', 'not_a_stint'])
        self.assertEqual(self.a.get(first['id'], 'creative')['queue_order'], order)
        self.a.request_release(first['id'], 'creative')
        self.assertEqual(self.a.yield_by_keys('creative', [first['client_key']])[0]['outcome'], 'ended')
        with self.assertRaises(ValueError):
            self.a.yield_by_keys('creative', [''])

    def test_lifecycle_event_is_fenced_to_its_call_not_a_later_call(self):
        first, _ = self.queued()
        self.finish()
        self.a.enqueue(first['id'], 'creative', 'second', {})
        self.a.dispatch_next('gpu')
        with self.assertRaises(Conflict):
            self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual(self.a.get(first['id'], 'creative')['yield_requested'], 0)
        with self.assertRaises(NotFound):
            self.a.yield_by_key('assistant', first['client_key'], 'second')
        self.a.yield_by_key('creative', first['client_key'], 'second')
        self.assertEqual(self.a.get(first['id'], 'creative')['yield_requested'], 1)
        self.assertIsNone(self.a.dispatch_next('gpu'))

    def finish_with(self, *, stream_finish=None, result=None):
        item = self.a.dispatch_next('gpu')
        self.assertIsNotNone(item)
        execution = item['execution']['id']
        if stream_finish is not None:
            chunk = {'choices': [{'index': 0, 'delta': {}, 'finish_reason': stream_finish}]}
            self.a.append_event(execution, 'data: %s\n\n' % json.dumps(chunk), terminal=True)
            self.a.append_event(execution, 'data: [DONE]\n\n', terminal=True)
        self.a.finish(execution, result if result is not None else {'kind': 'stream'})
        return item

    def test_mid_turn_lifecycle_yield_is_a_tool_round_not_a_handoff(self):
        # Obelisk 2026-12-01 21:56: image_service_generate returned in a second,
        # but its lifecycle yield sent Creative behind a full turn for 1226 s.
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.now += 1
        held = self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual(held['state'], 'granted')
        self.assertEqual(self.a.get(first['id'], 'creative')['yield_requested'], 0)
        self.assertIsNone(self.a.dispatch_next('gpu'))  # nothing ready: no handoff
        self.a.enqueue(first['id'], 'creative', 'two', {})
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], first['id'])
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')

    def test_confirmed_terminal_event_after_tool_response_dispatches_waiter(self):
        first, _ = self.queued()
        peer, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.a.yield_by_key('creative', first['client_key'], 'one', terminal_turn=True)
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], peer['id'])

    def test_old_terminal_event_cannot_yield_next_call(self):
        from .inference_arbiter import LifecycleStale
        first, _ = self.queued()
        self.finish_with(stream_finish='tool_calls')
        self.a.enqueue(first['id'], 'creative', 'two', {})
        self.finish_with(stream_finish='tool_calls')
        with self.assertRaises(LifecycleStale):
            self.a.yield_by_key('creative', first['client_key'], 'one', terminal_turn=True)
        self.assertEqual(self.a.get(first['id'], 'creative')['state'], 'granted')

    def test_mid_turn_wait_parks_the_turn_for_services_not_for_other_turns(self):
        first, _ = self.queued()
        self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.assertTrue(self.a.turn_held('gpu', for_service=True))  # a plain tool round
        parked = self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual((parked['state'], parked['handoff_reason']), ('granted', 'external_wait'))
        self.assertTrue(self.a.turn_held('gpu'))
        self.assertFalse(self.a.turn_held('gpu', for_service=True))
        self.a.enqueue(first['id'], 'creative', 'two', {})
        self.finish_with(stream_finish='stop')  # resumes in place; no longer parked
        self.assertEqual(self.a.get(first['id'], 'creative')['handoff_reason'], 'external_return')
        self.assertTrue(self.a.turn_held('gpu', for_service=True))

    def test_parked_turn_keeps_its_place_when_its_job_takes_the_device(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        order = self.a.get(first['id'], 'creative')['queue_order']
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.now += 20
        # The image lease took the device: the model reads unavailable.
        self.assertIsNone(self.a.dispatch_next('gpu', permitted_model=lambda *_: False))
        row = self.a.get(first['id'], 'creative')
        self.assertEqual((row['state'], row['queue_order'], row['handoff_reason']),
                         ('queued', order, 'external_wait'))
        self.now += 100  # the job ends; the device is back before the turn's next call
        self.assertIsNone(self.a.dispatch_next('gpu'))  # the other turn waits behind the place
        self.assertEqual(self.a.next_handoff_at('gpu'), row['idle_since'] + 300)
        self.a.enqueue(first['id'], 'creative', 'two', {})
        item = self.a.dispatch_next('gpu')
        self.assertEqual(item['grant']['id'], first['id'])
        self.assertEqual(item['grant']['handoff_reason'], 'external_return')
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')

    def test_parked_place_lapses_with_the_idle_grace(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.a.dispatch_next('gpu', permitted_model=lambda *_: False)
        self.now += 301
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])
        row = self.a.get(first['id'], 'creative')
        self.assertEqual(row['handoff_reason'], 'idle_grace')
        self.assertGreater(row['queue_order'], self.a.get(other['id'], 'assistant')['queue_order'])

    def test_parked_turn_back_in_time_keeps_its_place_however_long_the_device_takes(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.a.dispatch_next('gpu', permitted_model=lambda *_: False)
        self.now += 60
        self.a.enqueue(first['id'], 'creative', 'two', {})  # back inside the grace
        self.now += 900  # the job still holds the device
        self.assertIsNone(self.a.dispatch_next('gpu', permitted_model=lambda *_: False))
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], first['id'])
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')

    # Sam, ticket 1206 (2026-12-02 10:09): no clock on work in use. With no
    # idle grace configured, a parked turn keeps its place for as long as its
    # tool or its own job takes, and a turn that ends still hands off.

    def test_without_a_grace_a_mid_turn_wait_still_parks(self):
        self.a.stint_policy = StintPolicy()
        first, _ = self.queued()
        self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        row = self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual((row['state'], row['handoff_reason']), ('granted', 'external_wait'))
        self.assertFalse(self.a.turn_held('gpu', for_service=True))
        self.assertTrue(self.a.turn_held('gpu'))

    def test_without_a_grace_a_parked_place_has_no_clock(self):
        self.a.stint_policy = StintPolicy()
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        order = self.a.get(first['id'], 'creative')['queue_order']
        self.a.yield_by_key('creative', first['client_key'], 'one')
        # Its own job takes the device (the model reads unavailable) ...
        self.assertIsNone(self.a.dispatch_next('gpu', permitted_model=lambda *_: False))
        self.now += 86400 * 3  # ... and runs for three days.
        self.assertIsNone(self.a.next_handoff_at('gpu'))
        self.assertIsNone(self.a.dispatch_next('gpu'))  # the other turn still waits
        row = self.a.get(first['id'], 'creative')
        self.assertEqual((row['state'], row['queue_order'], row['handoff_reason']),
                         ('queued', order, 'external_wait'))
        self.a.enqueue(first['id'], 'creative', 'two', {})
        item = self.a.dispatch_next('gpu')
        self.assertEqual(item['grant']['id'], first['id'])
        self.assertEqual(item['grant']['handoff_reason'], 'external_return')
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')

    def test_without_a_grace_a_finished_turn_still_hands_off(self):
        self.a.stint_policy = StintPolicy()
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='stop')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_without_a_grace_a_released_parked_turn_frees_its_place(self):
        self.a.stint_policy = StintPolicy()
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertIsNone(self.a.dispatch_next('gpu', permitted_model=lambda *_: False))
        self.a.request_release(first['id'], 'creative')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_released_parked_turn_frees_its_place(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.a.dispatch_next('gpu', permitted_model=lambda *_: False)
        self.a.request_release(first['id'], 'creative')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_non_streamed_tool_call_result_is_also_mid_turn(self):
        first, _ = self.queued()
        self.queued('assistant')
        self.finish_with(result={'choices': [{'message': {'role': 'assistant', 'tool_calls': [{'id': 'c1'}]},
                                              'finish_reason': 'tool_calls'}]})
        self.assertEqual(self.a.yield_by_key('creative', first['client_key'], 'one')['state'], 'granted')

    def test_non_streamed_result_as_saved_is_also_mid_turn(self):
        # The service saves a non-streamed call as {"kind": "json", "body": ...}
        # (Slice receipt, 2 Dec: a tool-call ending yielded instead of parking).
        first, _ = self.queued()
        self.queued('assistant')
        self.finish_with(result={'kind': 'json', 'body': {'choices': [
            {'message': {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1'}]},
             'finish_reason': 'tool_calls'}]}})
        parked = self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual((parked['state'], parked['handoff_reason']), ('granted', 'external_wait'))

    def test_non_streamed_text_ending_still_yields(self):
        first, _ = self.queued()
        self.queued('assistant')
        self.finish_with(result={'kind': 'json', 'body': {'choices': [
            {'message': {'role': 'assistant', 'content': 'done'}, 'finish_reason': 'stop'}]}})
        self.assertNotEqual(self.a.yield_by_key('creative', first['client_key'], 'one').get('handoff_reason'),
                            'external_wait')

    def test_mid_turn_external_wait_still_hands_off_after_the_grace(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.now += 301
        item = self.a.dispatch_next('gpu')
        self.assertEqual(item['grant']['id'], other['id'])
        self.assertEqual(self.a.get(first['id'], 'creative')['handoff_reason'], 'idle_grace')

    def test_turn_end_lifecycle_yield_still_hands_off_at_once(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='stop')
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])
        self.assertEqual(self.a.get(first['id'], 'creative')['handoff_reason'], 'explicit_yield')

    def test_unknown_output_keeps_the_existing_yield(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish()  # {'answer': 'done'}: no finish reason saved
        self.a.yield_by_key('creative', first['client_key'], 'one')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_explicit_grant_yield_is_unchanged_mid_turn(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish_with(stream_finish='tool_calls')
        self.a.request_yield(first['id'], 'creative')  # a consumer's deliberate yield
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])

    def test_dependency_handoff_commits_with_auxiliary_and_replay_does_not_yield_again(self):
        parent, _ = self.queued()
        self.finish()
        auxiliary = self.a.submit('creative', 'summary', 'gpu', 'qwen', 'execution')
        call = self.a.enqueue(auxiliary['id'], 'creative', 'summary-call', {},
                              yield_grant_keys=(parent['client_key'],))
        self.assertEqual(self.a.dispatch_next('gpu')['execution']['id'], call['id'])
        self.a.finish(call['id'], {})
        main = self.a.enqueue(parent['id'], 'creative', 'next', {})
        self.assertEqual(self.a.dispatch_next('gpu')['execution']['id'], main['id'])
        self.a.finish(main['id'], {})
        self.a.enqueue(auxiliary['id'], 'creative', 'summary-call', {},
                       yield_grant_keys=(parent['client_key'],))
        self.assertEqual(self.a.get(parent['id'], 'creative')['yield_requested'], 0)
        with self.assertRaises(Conflict):
            self.a.enqueue(auxiliary['id'], 'creative', 'summary-call', {})

    def test_dependency_never_preempts_running_or_unknown_parent(self):
        parent, main = self.queued()
        self.a.dispatch_next('gpu')
        aux = self.a.submit('creative', 'summary', 'gpu', 'qwen', 'execution')
        self.a.enqueue(aux['id'], 'creative', 'call', {}, yield_grant_keys=(parent['client_key'],))
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.a.uncertain(main['id'])
        self.now += 10000
        self.assertIsNone(self.a.dispatch_next('gpu'))

    def test_dependency_cannot_yield_other_owner_or_other_resource(self):
        parent, _ = self.queued()
        self.finish()
        aux = self.a.submit('assistant', 'summary', 'gpu', 'qwen', 'execution')
        self.a.enqueue(aux['id'], 'assistant', 'call', {}, yield_grant_keys=(parent['client_key'],))
        self.assertIsNone(self.a.dispatch_next('gpu'))
        remote = self.a.submit('creative', 'remote-summary', 'other-gpu', 'vision', 'execution')
        self.a.enqueue(remote['id'], 'creative', 'call', {}, yield_grant_keys=(parent['client_key'],))
        self.assertEqual(self.a.get(parent['id'], 'creative')['yield_requested'], 0)
        self.assertEqual(self.a.dispatch_next('other-gpu')['grant']['id'], remote['id'])

    def test_invalid_dependency_rolls_back_without_yield_or_enqueue(self):
        parent, _ = self.queued()
        self.finish()
        aux = self.a.submit('creative', 'summary', 'gpu', 'qwen', 'execution')
        with self.assertRaises(Conflict):
            self.a.enqueue(aux['id'], 'creative', 'call', {},
                           yield_grant_keys=(parent['client_key'], aux['client_key']))
        self.assertEqual(self.a.get(parent['id'], 'creative')['yield_requested'], 0)
        self.assertIsNone(self.a.db.execute('SELECT 1 FROM executions WHERE grant_id=?', (aux['id'],)).fetchone())

    def test_idle_handoff_keeps_grant_and_saved_results(self):
        first, call = self.queued()
        second, _ = self.queued('assistant')
        self.finish()
        self.assertEqual(self.a.next_handoff_at('gpu'), 1300)
        self.now = 1299
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.now = 1300
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], second['id'])
        old = self.a.get(first['id'], 'creative')
        self.assertEqual((old['state'], old['handoff_reason']), ('queued', 'idle_grace'))
        self.assertEqual(self.a.execution(call['id'], 'creative')['state'], 'complete')
        self.assertEqual(self.a.enqueue(first['id'], 'creative', 'one', {'key': 'one'})['id'], call['id'])
        self.a.enqueue(first['id'], 'creative', 'two', {})

    def test_late_return_cannot_beat_an_already_waiting_conversation(self):
        first, _ = self.queued()
        other, _ = self.queued('assistant')
        self.finish()
        self.now += 301
        pending = self.a.enqueue(first['id'], 'creative', 'late', {})
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])
        self.assertEqual(self.a.execution(pending['id'], 'creative')['state'], 'queued')

    def test_follow_up_blocked_behind_a_borrower_keeps_its_grace(self):
        self.a.close()
        self.a = Arbiter(self.path, stint_policy=StintPolicy(idle_grace_seconds=300, capacity_parallel=True))
        pair = dict(permitted_model=lambda *_: True, permitted_pair=lambda *_: True)
        owner = self.a.submit('creative', 'turn', 'gpu', 'qwen')
        first = self.a.enqueue(owner['id'], 'creative', 'one', {'operation': 'chat'})
        self.assertEqual(self.a.dispatch_next('gpu', **pair)['execution']['id'], first['id'])
        borrower = self.a.submit('vision', 'image', 'gpu', 'gemma')
        long_call = self.a.enqueue(borrower['id'], 'vision', 'long', {'operation': 'chat'})
        self.assertEqual(self.a.dispatch_next('gpu', **pair)['execution']['id'], long_call['id'])
        self.a.finish(first['id'], {'answer': 'tool call'})
        self.now += 8  # tool round, well inside the grace
        follow_up = self.a.enqueue(owner['id'], 'creative', 'two', {'operation': 'chat'})
        other = self.a.submit('assistant', 'other', 'gpu', 'qwen')
        self.a.enqueue(other['id'], 'assistant', 'x', {'operation': 'chat'})
        # The owner's own lane is free, so its follow-up resumes beside the
        # borrower, ahead of a later grant on its model (task 1931: an idle
        # owner resumes after an answer as after a tool).
        item = self.a.dispatch_next('gpu', **pair)
        self.assertEqual(item['execution']['id'], follow_up['id'])
        self.now += 400  # the borrower's call outlasts the grace
        self.a.finish(long_call['id'], {'answer': 'image'})
        self.assertIsNone(self.a.dispatch_next('gpu', **pair))  # the owner is running: no handoff
        self.assertEqual(self.a.get(other['id'], 'assistant')['state'], 'queued')

    def test_turn_hold_spans_tool_rounds_and_dependency_until_yield_or_grace(self):
        parent, _ = self.queued()
        self.assertFalse(self.a.turn_held('gpu'))  # demand is not yet a turn
        self.finish()
        self.now += 8
        self.assertTrue(self.a.turn_held('gpu'))
        child = self.a.submit('creative', 'compact', 'gpu', 'qwen', lifetime='execution')
        compaction = self.a.enqueue(child['id'], 'creative', 'compact', {}, yield_grant_keys=('1777/main',))
        self.now += 400  # a long wait for the dependency does not end the turn
        self.assertTrue(self.a.turn_held('gpu'))
        item = self.a.dispatch_next('gpu')
        self.assertEqual(item['execution']['id'], compaction['id'])
        self.assertEqual(self.a.get(parent['id'], 'creative')['handoff_reason'], 'dependency_wait')
        self.assertTrue(self.a.turn_held('gpu'))
        self.a.finish(compaction['id'], {'answer': 'summary'})
        self.assertEqual(self.a.get(parent['id'], 'creative')['handoff_reason'], 'dependency_return')
        self.assertTrue(self.a.turn_held('gpu'))
        self.now += 299
        self.assertTrue(self.a.turn_held('gpu'))
        self.now += 2
        self.assertFalse(self.a.turn_held('gpu'))  # idle past the stint grace
        self.a.enqueue(parent['id'], 'creative', 'late', {})
        self.finish()
        self.assertTrue(self.a.turn_held('gpu'))
        self.a.request_yield(parent['id'], 'creative')
        self.assertFalse(self.a.turn_held('gpu'))  # explicit turn end

    def test_running_and_uncertain_work_never_expires(self):
        first, call = self.queued()
        self.queued('assistant')
        self.a.dispatch_next('gpu')
        self.now += 10**8
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.assertIsNone(self.a.next_handoff_at('gpu'))
        self.a.request_yield(first['id'], 'creative')
        self.a.uncertain(call['id'])
        self.now += 10**8
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.assertIsNone(self.a.next_handoff_at('gpu'))
        self.assertEqual(self.a.get(first['id'], 'creative')['state'], 'uncertain')

    def test_long_tool_explicit_yield_and_return(self):
        first, _ = self.queued()
        second, _ = self.queued('assistant')
        self.finish()
        self.a.request_yield(first['id'], 'creative')
        self.a.request_yield(first['id'], 'creative')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], second['id'])
        pending = self.a.enqueue(first['id'], 'creative', 'after-build', {})
        active = self.a.get(second['id'], 'assistant')['active_execution']
        self.a.finish(active, {})
        self.a.request_yield(second['id'], 'assistant')
        self.assertEqual(self.a.dispatch_next('gpu')['execution']['id'], pending['id'])

    def test_yield_during_execution_drains_before_handoff(self):
        first, call = self.queued()
        second, _ = self.queued('assistant')
        self.a.dispatch_next('gpu')
        self.a.request_yield(first['id'], 'creative')
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.a.finish(call['id'], {})
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], second['id'])
        self.assertEqual(self.a.get(first['id'], 'creative')['handoff_reason'], 'explicit_yield')

    def test_yield_does_not_cancel_a_ready_execution(self):
        first, _ = self.queued()
        second, _ = self.queued('assistant')
        self.finish()
        pending = self.a.enqueue(first['id'], 'creative', 'two', {})
        self.a.request_yield(first['id'], 'creative')
        self.assertEqual(self.a.execution(pending['id'], 'creative')['state'], 'queued')
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], second['id'])

    def test_fairness_hands_off_only_after_backend_end(self):
        first, call = self.queued()
        # A sibling conversation of the SAME identity is a separate requester.
        sibling, _ = self.queued(scope='1788/main')
        self.a.dispatch_next('gpu')
        self.now += 1801
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.a.finish(call['id'], {})
        self.a.enqueue(first['id'], 'creative', 'two', {})
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], sibling['id'])
        self.assertEqual(self.a.get(first['id'], 'creative')['handoff_reason'], 'fair_share')

    def test_no_ready_competitor_means_no_forced_handoff(self):
        first, _ = self.queued()
        empty = self.a.submit('assistant', 'not-ready', 'gpu', 'qwen')
        self.finish()
        self.now += 10**8
        self.a.enqueue(first['id'], 'creative', 'two', {})
        self.assertEqual(self.finish()['grant']['id'], first['id'])
        self.assertEqual(self.a.get(empty['id'], 'assistant')['state'], 'queued')

    def test_empty_grant_does_not_bank_queue_priority(self):
        empty = self.a.submit('creative', 'future', 'gpu', 'qwen')
        ready, _ = self.queued('assistant')
        self.a.enqueue(empty['id'], 'creative', 'later', {})
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], ready['id'])

    def test_reads_and_saved_retries_do_not_extend_idle_grace(self):
        first, call = self.queued()
        self.queued('assistant')
        self.finish()
        self.now += 299
        self.a.get(first['id'], 'creative')
        self.a.execution(call['id'], 'creative')
        self.a.enqueue(first['id'], 'creative', 'one', {'key': 'one'})
        self.assertEqual(self.a.next_handoff_at('gpu'), 1300)

    def test_restart_preserves_idle_deadline_and_quarantines_running(self):
        first, _ = self.queued()
        other, call = self.queued('assistant')
        self.finish()
        self.a.close()
        self.now += 301
        self.a = Arbiter(self.path, stint_policy=self.policy)
        self.assertEqual(self.a.dispatch_next('gpu')['grant']['id'], other['id'])
        self.a.close()
        self.a = Arbiter(self.path, stint_policy=self.policy)
        self.a.quarantine_running()
        self.now += 10**8
        self.assertIsNone(self.a.dispatch_next('gpu'))
        self.assertEqual(self.a.execution(call['id'], 'assistant')['state'], 'uncertain')

    def test_handoff_is_atomic_across_connections(self):
        self.queued()
        other, _ = self.queued('assistant')
        self.finish()
        self.now += 301
        def dispatch(_):
            a = Arbiter(self.path, stint_policy=self.policy)
            try:
                return a.dispatch_next('gpu')
            finally:
                a.close()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            items = [r for r in pool.map(dispatch, range(4)) if r is not None]
        self.assertEqual([r['grant']['id'] for r in items], [other['id']])

    def test_yield_is_owner_scoped_and_not_an_execution_grant_release(self):
        grant, _ = self.queued()
        with self.assertRaises(NotFound):
            self.a.request_yield(grant['id'], 'assistant')
        execution, _ = self.queued('assistant', lifetime='execution')
        with self.assertRaises(Conflict):
            self.a.request_yield(execution['id'], 'assistant')
        with self.assertRaises(Conflict):
            self.a.admit_next('gpu')
        with self.assertRaises(Conflict):
            self.a.start(grant['id'], 'creative', 'bypass', {})

    def test_policy_requires_explicit_finite_service_bounds(self):
        for value in (0, -1, True, float('nan'), float('inf'), '300'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                StintPolicy(value, 1800)
            with self.subTest(value=value), self.assertRaises(ValueError):
                StintPolicy(300, value)


class AutomaticStintWakeup(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.allowed = True
        self.entered = []
        self.gate = asyncio.Event()
        self.gate.set()
        async def execute(grant, body):
            self.entered.append(grant['owner'])
            await self.gate.wait()
            return body
        self.s = Supervisor(Path(self.temp.name) / 'jobs.sqlite', execute,
            lambda _: self.allowed, stint_policy=StintPolicy(.04, 1))

    async def asyncTearDown(self):
        self.allowed = False
        self.gate.set()
        await asyncio.gather(*list(self.s.workers.values()))
        self.s.close()
        self.temp.cleanup()

    def queued(self, owner):
        grant = self.s.journal.submit(owner, 'conversation/main', 'gpu', 'qwen')
        call = self.s.journal.enqueue(grant['id'], owner, 'one', {})
        return grant, call

    async def test_idle_timer_hands_off_without_a_new_http_request(self):
        first, a = self.queued('creative')
        second, b = self.queued('assistant')
        self.s.pump('gpu')
        await asyncio.wait_for(self.s.observe(b['id'], 'assistant'), 2)
        self.assertEqual(self.entered, ['creative', 'assistant'])
        self.assertEqual(self.s.journal.get(first['id'], 'creative')['state'], 'queued')
        self.assertEqual(self.s.journal.execution(a['id'], 'creative')['state'], 'complete')

    async def test_timer_rechecks_capacity_permission_before_dispatch(self):
        self.queued('creative')
        _, b = self.queued('assistant')
        self.s.pump('gpu')
        async with asyncio.timeout(2):
            while not self.s.wakeups:
                await asyncio.sleep(.001)
        self.allowed = False
        await asyncio.sleep(.08)
        self.assertEqual(self.entered, ['creative'])
        self.assertEqual(self.s.journal.execution(b['id'], 'assistant')['state'], 'queued')
        self.allowed = True
        self.s.pump('gpu')  # owner signals capacity is available again
        await asyncio.wait_for(self.s.observe(b['id'], 'assistant'), 2)

    async def test_observer_cancellation_and_yield_do_not_stop_worker(self):
        self.gate.clear()
        first, a = self.queued('creative')
        _, b = self.queued('assistant')
        self.s.pump('gpu')
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.s.observe(a['id'], 'creative'), .02)
        self.s.yield_grant(first['id'], 'creative')
        await asyncio.sleep(.08)
        self.assertEqual(self.entered, ['creative'])
        self.assertEqual(self.s.journal.execution(a['id'], 'creative')['state'], 'running')
        self.gate.set()
        await asyncio.wait_for(self.s.observe(b['id'], 'assistant'), 2)
        self.assertEqual(self.entered, ['creative', 'assistant'])


if __name__ == '__main__':
    unittest.main()
