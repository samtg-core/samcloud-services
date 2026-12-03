#!/usr/bin/env python3
"""crew-alerts decides from what it read, and posts each incident once (task 1812).

No network, no mesh: the deciding functions take what was read, and the probe
runs against a fixture profile in a temporary folder.

Run: python3 deploy/crew-alerts/test_crew_alerts.py
"""
import calendar
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('crew_alerts', os.path.join(HERE, 'crew_alerts.py'))
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)

def write(path, text):
    with open(path, 'w') as stream:
        stream.write(text)


T0 = calendar.timegm((2026, 12, 3, 8, 30, 0))   # 08:30 UTC, inside the samcloud loop


def session(**kw):
    s = {'session': 's1', 'compactions': [T0 - 1500, T0 - 900, T0 - 300], 'open': True,
         'todo_before': 'aaa', 'todo_changed': False, 'todo_writes_in_window': 0,
         'last_todo_at': T0 - 9000, 'last_message_at': T0}
    s.update(kw)
    return s


class Loop(unittest.TestCase):
    def test_three_compactions_and_a_still_task_list_is_a_loop(self):
        found = ca.loop_incidents('hermes-samcloud', {'sessions': [session()]}, T0)
        self.assertEqual([i['key'] for i in found], ['loop:hermes-samcloud:s1'])
        self.assertEqual(found[0]['task'], ca.ADMIN_TASK)

    def test_a_moving_task_list_is_work(self):
        self.assertEqual(ca.loop_incidents('x', {'sessions': [session(todo_changed=True)]}, T0), [])

    def test_two_compactions_or_an_ended_session_is_not(self):
        self.assertEqual(ca.loop_incidents('x', {'sessions': [session(compactions=[T0 - 60, T0])]}, T0), [])
        self.assertEqual(ca.loop_incidents('x', {'sessions': [session(open=False)]}, T0), [])


def grant(gid, state, **kw):
    g = {'id': gid, 'owner': 'hermes-' + gid, 'resource': 'obelisk-services/gpu-0', 'model': 'm',
         'state': state, 'lifetime': 'work_session', 'active_execution': None, 'idle_since': None,
         'queued_calls': 0, 'oldest_queued': None}
    g.update(kw)
    return g


class Lane(unittest.TestCase):
    def test_a_call_waiting_30_minutes_with_nothing_running(self):
        data = {'grants': [grant('holder', 'granted', idle_since=T0 - 2400),
                           grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 1900)]}
        found = ca.lane_incidents('obelisk', data, {}, T0)
        self.assertEqual([i['key'] for i in found], ['lane:obelisk-services/gpu-0:holder'])

    def test_a_working_turn_between_calls_holds_the_lane_and_is_not_stuck(self):
        # Idle 2 minutes in a tool round, a waiter at 40: the contract, not the fault.
        data = {'grants': [grant('holder', 'granted', idle_since=T0 - 120),
                           grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 2400)]}
        self.assertEqual(ca.lane_incidents('obelisk', data, {}, T0), [])

    def test_a_holder_idle_15_minutes_with_a_waiter_at_40_is_stuck(self):
        data = {'grants': [grant('holder', 'granted', idle_since=T0 - 900),
                           grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 2400)]}
        self.assertEqual([i['key'] for i in ca.lane_incidents('obelisk', data, {}, T0)],
                         ['lane:obelisk-services/gpu-0:holder'])

    def test_an_uncertain_holder_or_no_holder_is_stuck(self):
        uncertain = {'grants': [grant('holder', 'uncertain'),
                                grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 2400)]}
        nobody = {'grants': [grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 2400)]}
        self.assertEqual(len(ca.lane_incidents('wafer', uncertain, {}, T0)), 1)
        self.assertEqual(len(ca.lane_incidents('wafer', nobody, {}, T0)), 1)

    def test_a_lease_behind_a_turn_that_is_working_is_not_stuck(self):
        data = {'grants': [grant('holder', 'granted', idle_since=T0 - 120)]}
        lease = {'id': 'lease_img', 'status': 'queued', 'service_id': 'obelisk-services/image-service',
                 'memory_mb': 18432, 'created_at': '2026-12-03T07:50:00+00:00'}
        self.assertEqual(ca.lane_incidents('o', data, {'obelisk-services/gpu-0': [lease]}, T0), [])

    def test_a_running_call_or_a_short_wait_is_not_stuck(self):
        running = {'grants': [grant('holder', 'granted', active_execution='e1'),
                              grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 9000)]}
        short = {'grants': [grant('holder', 'granted'),
                            grant('waiter', 'queued', queued_calls=1, oldest_queued=T0 - 600)]}
        self.assertEqual(ca.lane_incidents('o', running, {}, T0), [])
        self.assertEqual(ca.lane_incidents('o', short, {}, T0), [])

    def test_a_lease_behind_an_idle_turn(self):
        data = {'grants': [grant('holder', 'granted', idle_since=T0 - 2000)]}
        lease = {'id': 'lease_img', 'status': 'queued', 'service_id': 'obelisk-services/image-service',
                 'memory_mb': 18432, 'created_at': '2026-12-03T07:50:00+00:00'}
        found = ca.lane_incidents('o', data, {'obelisk-services/gpu-0': [lease]}, T0)
        self.assertEqual([i['key'] for i in found], ['lane:lease:lease_img'])

    def test_a_reservation_for_a_model_nobody_calls(self):
        stale = {'model': 'qwen3.8:27b-mlx', 'resource': 'obelisk-services/gpu-0', 'memory_mb': 61440,
                 'ttl_seconds': 3600, 'state': 'reserved', 'lease_id': 'lease_f427',
                 'expires_at': '2026-12-03T09:06:11+00:00', 'live_calls': 0}
        found = ca.lane_incidents('o', {'grants': [], 'reservations': [stale]}, {}, T0)
        self.assertEqual([i['key'] for i in found], ['lane:reservation:lease_f427'])
        busy = dict(stale, live_calls=1)
        self.assertEqual(ca.lane_incidents('o', {'grants': [], 'reservations': [busy]}, {}, T0), [])
        fresh = dict(stale, expires_at='2026-12-03T09:25:00+00:00')   # staged 08:25, five minutes ago
        self.assertEqual(ca.lane_incidents('o', {'grants': [], 'reservations': [fresh]}, {}, T0), [])


class Silent(unittest.TestCase):
    binding = {'identity': 'hermes-producer', 'thread_id': 2615, 'last_delivery_at': '2026-12-03T06:16:00Z',
               'kind': 'task', 'object_id': 1796, 'holder': 'stream', 'pid': 1, 'host': 'h'}

    def test_two_hours_without_a_post_after_a_delivery(self):
        found = ca.silent_incidents([self.binding], lambda who, since: [], T0)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['task'], ca.CREW_TASK)

    def test_a_post_since_the_delivery_or_a_closed_thread_is_not_silent(self):
        posted = lambda who, since: [{'created_at': '2026-12-03 07:00:00'}]
        self.assertEqual(ca.silent_incidents([self.binding], posted, T0), [])
        closed = dict(self.binding, thread_open=False)
        self.assertEqual(ca.silent_incidents([closed], lambda who, since: [], T0), [])

    def test_under_two_hours_or_older_than_the_lookback_is_left_alone(self):
        recent = dict(self.binding, last_delivery_at='2026-12-03T07:30:00Z')
        old = dict(self.binding, last_delivery_at='2026-12-02T20:00:00Z')
        self.assertEqual(ca.silent_incidents([recent, old], lambda who, since: [], T0), [])


class Drift(unittest.TestCase):
    def test_over_cap_and_task_state(self):
        facts = {'memory': {'files': [{'name': 'MEMORY.md', 'path': 'p', 'chars': 2601, 'cap': 2200, 'sha': 'x'}],
                            'task_state': [{'file': 'MEMORY.md', 'line': 2, 'text': 'ticket #1213 next'}]}}
        kinds = sorted(i['key'].split(':')[2] for i in ca.drift_incidents('hermes-producer', facts, T0))
        self.assertEqual(kinds, ['cap', 'task'])

    def test_clean_memory(self):
        facts = {'memory': {'files': [{'name': 'MEMORY.md', 'path': 'p', 'chars': 245, 'cap': 2200, 'sha': 'x'}],
                            'task_state': []}}
        self.assertEqual(ca.drift_incidents('s', facts, T0), [])


class OncePerIncident(unittest.TestCase):
    def test_posts_once_then_again_only_after_it_clears(self):
        one = {'key': 'loop:a', 'kind': 'loop'}
        fresh, state = ca.new_incidents([one], {}, T0, {'loop'})
        self.assertEqual(fresh, [one])
        fresh, state = ca.new_incidents([one], state, T0 + 300, {'loop'})
        self.assertEqual(fresh, [])
        fresh, state = ca.new_incidents([], state, T0 + 600, {'loop'})          # gone 5 min: kept
        self.assertIn('loop:a', state)
        fresh, state = ca.new_incidents([], state, T0 + 300 + ca.CLEAR_AFTER, {'loop'})
        self.assertNotIn('loop:a', state)
        fresh, state = ca.new_incidents([one], state, T0 + 9000, {'loop'})
        self.assertEqual(fresh, [one])

    def test_a_kind_that_was_not_read_is_not_cleared(self):
        state = {'lane:x': {'first_seen': T0, 'last_seen': T0}}
        fresh, state = ca.new_incidents([], state, T0 + 99999, {'loop'})
        self.assertIn('lane:x', state)


class Probe(unittest.TestCase):
    """probe.py against a fixture profile: the samcloud loop shape of 3 Dec."""

    def test_probe_reads_compactions_todo_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'logs'))
            os.makedirs(os.path.join(tmp, 'memories'))
            log = ['2026-12-03 %s,000 INFO [s1] agent.context_compressor: Context compression triggered '
                   '(98851 tokens >= 98304 threshold)' % t for t in ('08:05:00', '08:15:00', '08:25:00')]
            write(os.path.join(tmp, 'logs', 'agent.log.1'),'\n'.join(log[:1]) + '\n')
            write(os.path.join(tmp, 'logs', 'agent.log'),'\n'.join(log[1:]) + '\n')
            db = sqlite3.connect(os.path.join(tmp, 'state.db'))
            db.execute('CREATE TABLE sessions (id TEXT, ended_at REAL, title TEXT)')
            db.execute('CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, '
                       'tool_name TEXT, content TEXT, timestamp REAL)')
            db.execute("INSERT INTO sessions VALUES ('s1', NULL, NULL)")
            todos = json.dumps({'todos': [{'id': '1', 'content': 'write sc-publish', 'status': 'in_progress'}]})
            db.execute("INSERT INTO messages (session_id, role, tool_name, content, timestamp) "
                       "VALUES ('s1', 'tool', 'todo_list', ?, ?)", (todos, T0 - 12000))
            db.commit()
            db.close()
            write(os.path.join(tmp, 'memories', 'MEMORY.md'),
                'Index.\n- Working on ticket #1213: next step is the reel; token sk-abcdefghijklmnop\n' + 'x' * 2300)
            out = subprocess.run([sys.executable, os.path.join(HERE, 'probe.py'), json.dumps({'at': T0})],
                                 capture_output=True, text=True, env=dict(os.environ, CREW_ALERTS_PROFILE=tmp))
            facts = json.loads(out.stdout)
        s = facts['sessions'][0]
        self.assertEqual((s['session'], len(s['compactions']), s['open'], s['todo_changed']), ('s1', 3, True, False))
        self.assertEqual([i['key'] for i in ca.loop_incidents('hermes-samcloud', facts, T0)],
                         ['loop:hermes-samcloud:s1'])
        memory = facts['memory']
        self.assertGreater(memory['files'][0]['chars'], memory['files'][0]['cap'])
        self.assertEqual(len(memory['task_state']), 1)
        self.assertNotIn('sk-abcdefghijklmnop', memory['task_state'][0]['text'])


if __name__ == '__main__':
    unittest.main(verbosity=1)
