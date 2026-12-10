"""Engine slots: up to N calls per engine; a turn holds a slot, not the engine.

Doc 1205 I-3, task 1932. Obelisk's offering has two Splash engines, A and B,
each accepting up to 4 concurrent requests in its one 60 GiB reservation.
The gateway ran one turn per engine, and that turn kept the engine while it
was parked between calls (its own tool round, its dependency child, or its
return). On 9 Dec 11:24 UTC 7 calls were queued and 0 running; at 11:44 UTC
the journal held 11 queued calls with both engines owned by idle turns, and
285 of the previous 1,440 minutes had calls queued and none running.

Three layers: the journal (admission counts holders against slots), the
native lifecycle (one process and one lease carry several executions), and
the real capacity source with rule 3b (a worker is lent only by its sole
holder). The journal tests use the real Arbiter; the lifecycle tests a fake
process; the last class reuses test_per_worker_lend's in-memory registry.
"""
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from . import test_per_worker_lend as lend
from .inference_arbiter import Arbiter, CapacityDeferred, StintPolicy
from .omlx_client import ReservedWorkerLifecycle, WorkerBinding
from .test_omlx_client import FakeNativeWorker

A, B = 'eng', 'eng-b'
TOOLS = {'choices': [{'finish_reason': 'tool_calls'}]}
ANSWER = {'choices': [{'finish_reason': 'stop'}]}


def slots_policy(slots=4):
    return StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]}, slots_per_worker=slots)


class Journal(unittest.TestCase):
    """The real journal; permissions are granted unless a test withholds them."""

    slots = 4

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'queue.sqlite'
        self.open()

    def open(self, policy=None):
        self.journal = Arbiter(self.path, stint_policy=policy or slots_policy(self.slots))
        self.addCleanup(self.journal.close)

    def reopen(self, policy=None):
        """A gateway restart: a new journal connection, then the supervisor's quarantine."""
        self.journal.close()
        self.open(policy)
        self.journal.quarantine_running()

    def turn(self, owner, key='turn', call='first'):
        grant = self.journal.submit(owner, key, 'gpu-0', A)
        return grant['id'], self.call(owner, grant['id'], call)

    def call(self, owner, grant_id, key, **kwargs):
        return self.journal.enqueue(grant_id, owner, key, {'operation': 'chat'}, **kwargs)['id']

    def dispatch(self, permitted=lambda *_: True, pair=lambda *_: True):
        return self.journal.dispatch_next('gpu-0', permitted_model=permitted, permitted_pair=pair)

    def state(self, owner, execution_id):
        return self.journal.execution(execution_id, owner)['state']

    def grant(self, owner, grant_id):
        return self.journal.get(grant_id, owner)

    def started(self, owner, call_id, model, **kwargs):
        item = self.dispatch(**kwargs)
        self.assertIsNotNone(item, f'{owner} was not admitted')
        self.assertEqual((item['execution']['id'], item['grant']['model']), (call_id, model))
        return item

    def holders(self, worker):
        return len(self.journal._slot_holders('gpu-0').get(worker, ()))

    def tool_round(self, owner, call_id, key='turn', call='first'):
        """The call asks for a tool and the seat reports the tool round (parked, still the owner)."""
        self.journal.finish(call_id, TOOLS)
        self.journal.yield_by_key(owner, key, call)

    def both_engines_parked(self):
        """The measured shape: each engine owned by a turn waiting on its own tool."""
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        two, two_call = self.turn('two')
        self.started('two', two_call, B)
        self.tool_round('one', one_call)
        self.tool_round('two', two_call)
        for owner, grant_id in (('one', one), ('two', two)):
            saved = self.grant(owner, grant_id)
            self.assertEqual((saved['state'], saved['handoff_reason'], saved['active_execution']),
                             ('granted', 'external_wait', None))
        return one, two

    def waiters(self, count, start=1):
        return [(f'w{n}', *self.turn(f'w{n}')) for n in range(start, start + count)]

    def drain(self, **kwargs):
        """Dispatch until nothing more starts; (owner, worker) in dispatch order."""
        started = []
        while (item := self.dispatch(**kwargs)) is not None:
            started.append((item['grant']['owner'], item['grant']['model']))
        return started


class SlotPolicy(unittest.TestCase):
    def test_default_is_one_slot_and_bounds_are_checked(self):
        self.assertEqual(StintPolicy().slots_per_worker, 1)
        policy = slots_policy(4)
        self.assertEqual((policy.slots(A), policy.slots(B), policy.slots('vision')), (4, 4, 1))
        self.assertEqual(slots_policy(1).slots(A), 1)
        for bad in (0, 9, True, 2.0, '4'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                slots_policy(bad)
        with self.assertRaises(ValueError):  # slots are a worker-group property
            StintPolicy(capacity_parallel=True, slots_per_worker=4)


class HostConfigs(unittest.TestCase):
    """Obelisk's Splash engines get 4 slots; every other model and host keeps 1.

    The 10 Dec A/B (task 1931): 4 slots ran 6,362 output tok/min with seat wait p95 15-31 s;
    one slot ran 2,285 with p95 4-14 min at half the demand, turns holding an engine between calls.
    """

    def test_obelisk_splash_engines_have_four_slots_and_slice_one(self):
        from .inference_bootstrap import QueueSettings
        hosts = Path(__file__).resolve().parent.parent / 'deploy' / 'hosts'
        splash = ('inkling-2-mini:26b-splash-dflash2-128k', 'inkling-2-mini:26b-splash-dflash2-128k-b')
        for name in ('queue.json', 'ordinary-queue.json'):
            with self.subTest(host='obelisk', config=name):
                policy = QueueSettings.from_file(hosts / 'obelisk' / name).stint_policy
                self.assertEqual(policy.slots_per_worker, 4)
                self.assertEqual({model: policy.slots(model) for model in splash}, dict.fromkeys(splash, 4))
                self.assertEqual(policy.slots('qwen4:35b-a3b-bf16'), 1)
            with self.subTest(host='slice', config=name):
                self.assertEqual(QueueSettings.from_file(hosts / 'slice' / name).stint_policy.slots_per_worker, 1)


class OneSlotIsToday(Journal):
    """slots_per_worker=1 keeps one holder per worker (the existing suites run it unchanged)."""

    slots = 1

    def test_parked_turns_still_keep_their_engines(self):
        self.both_engines_parked()
        (_, _, first), = self.waiters(1)
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.state('w1', first), 'queued')
        index = self.journal.db.execute("SELECT 1 FROM sqlite_master WHERE name='one_owner_per_model'")
        self.assertIsNotNone(index.fetchone())


class EngineSlots(Journal):
    # -- a parked turn keeps its slot; another turn runs beside it ----------------
    def test_a_parked_tool_turn_shares_its_engine_while_the_other_is_busy(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        two, two_call = self.turn('two')
        self.started('two', two_call, B)
        self.tool_round('one', one_call)       # A's turn waits on its tool
        (_, waiter, call), = self.waiters(1)   # B still runs its call
        self.started('w1', call, A)
        self.assertEqual(self.state('two', two_call), 'running')
        saved = self.grant('one', one)
        self.assertEqual((saved['state'], saved['handoff_reason'], saved['model']),
                         ('granted', 'external_wait', A))
        self.assertEqual((self.holders(A), self.holders(B)), (2, 1))
        self.assertIsNone(self.journal.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='one_owner_per_model'").fetchone())

    def test_nine_dec_shape_waiters_fill_the_free_slots_of_both_engines(self):
        self.both_engines_parked()
        queued = self.waiters(7)
        started = self.drain()
        # Oldest first, spread over both engines, three more per engine.
        self.assertEqual(started, [('w1', A), ('w2', B), ('w3', A), ('w4', B), ('w5', A), ('w6', B)])
        self.assertEqual((self.holders(A), self.holders(B)), (4, 4))
        self.assertEqual(self.state('w7', queued[6][2]), 'queued')

    def test_the_next_free_slot_goes_to_the_oldest_waiter_on_either_engine(self):
        self.both_engines_parked()
        queued = {owner: call for owner, _, call in self.waiters(8)}
        self.drain()
        self.assertEqual([self.state(o, queued[o]) for o in ('w7', 'w8')], ['queued', 'queued'])
        self.journal.finish(queued['w2'], ANSWER)  # a call on B ends; its turn is over
        self.started('w7', queued['w7'], B)
        self.assertIsNone(self.dispatch())         # B is full again; w8 waits
        self.journal.finish(queued['w1'], ANSWER)  # now one on A
        self.started('w8', queued['w8'], A)

    def test_a_new_turn_takes_the_empty_engine_before_a_shared_slot(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        (_, _, call), = self.waiters(1)
        self.started('w1', call, B)                # not a second slot of busy A

    # -- I-4's soft affinity with slots (#251 review) ------------------------------
    def ended_on_a(self):
        """Turn 'one' answers on A and yields: unpinned, its cache on A."""
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        self.journal.finish(one_call, ANSWER)
        self.journal.yield_by_key('one', 'turn', 'first')
        self.assertEqual(self.grant('one', one)['worker_assigned'], 0)
        return one

    def test_an_ended_turn_leaves_its_running_last_engine_for_an_empty_one(self):
        # Sharing a running engine slows both turns' remaining calls; the
        # cold prompt on empty B is paid once.
        one = self.ended_on_a()
        (_, _, busy), = self.waiters(1)
        self.started('w1', busy, A)                # both empty: group order
        follow = self.call('one', one, 'next-turn')
        self.started('one', follow, B)
        self.assertEqual(self.state('w1', busy), 'running')

    def test_an_ended_turn_keeps_its_last_engine_when_only_parked_turns_hold_it(self):
        one = self.ended_on_a()
        (_, _, parked), = self.waiters(1)
        self.started('w1', parked, A)
        self.tool_round('w1', parked)              # A: a parked holder, nothing running
        follow = self.call('one', one, 'next-turn')
        self.started('one', follow, A)             # cache wins over empty B

    def test_an_ended_turn_keeps_its_running_last_engine_when_no_engine_is_empty(self):
        one = self.ended_on_a()
        (_, _, busy), = self.waiters(1)
        self.started('w1', busy, A)
        (_, _, parked), = self.waiters(1, start=2)
        self.started('w2', parked, B)              # new turn: the less-held engine
        self.tool_round('w2', parked)              # B: a holder and free slots
        follow = self.call('one', one, 'next-turn')
        self.started('one', follow, A)             # no empty engine: cache wins
        self.assertEqual(self.state('w1', busy), 'running')

    # -- doc 1205 §3 rule 1: a turn's follow-up returns to its own slot ----------
    def test_a_turns_follow_up_takes_its_own_slot_ahead_of_waiters(self):
        one, _ = self.both_engines_parked()
        queued = {owner: call for owner, _, call in self.waiters(7)}
        self.drain()
        follow = self.call('one', one, 'after-tool')
        self.started('one', follow, A)            # A has 4 holders; one of them is this turn
        self.assertEqual(self.state('w7', queued['w7']), 'queued')
        self.assertEqual(self.holders(A), 4)

    def test_a_turn_parked_off_the_engine_comes_back_to_its_kept_slot(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        self.tool_round('one', one_call)
        # A goes unavailable for a moment: the turn is parked, out of ownership, still on A.
        self.assertIsNone(self.dispatch(permitted=lambda _, model: model != A))
        saved = self.grant('one', one)
        self.assertEqual((saved['state'], saved['handoff_reason'], saved['model']),
                         ('queued', 'external_wait', A))
        self.assertEqual(self.holders(A), 1)
        queued = {owner: call for owner, _, call in self.waiters(8)}
        self.assertEqual(self.drain(), [('w1', B), ('w2', A), ('w3', B), ('w4', A),
                                        ('w5', B), ('w6', A), ('w7', B)])
        follow = self.call('one', one, 'after-tool')
        self.assertEqual(self.grant('one', one)['handoff_reason'], 'external_return')
        self.started('one', follow, A)
        self.assertEqual(self.state('w8', queued['w8']), 'queued')

    # -- dependency child: inherits its parent's engine and takes a slot there ----
    def test_a_dependency_child_takes_its_parents_slot_on_a_full_engine(self):
        no_b = {'pair': lambda _, first, second: second != B}
        parent, parent_call = self.turn('one')
        self.started('one', parent_call, A)
        self.journal.finish(parent_call, TOOLS)
        queued = {owner: call for owner, _, call in self.waiters(4)}
        self.assertEqual(self.drain(**no_b), [('w1', A), ('w2', A), ('w3', A)])
        self.assertEqual(self.holders(A), 4)
        child = self.journal.submit('one', 'compact', 'gpu-0', A, lifetime='execution')
        self.assertEqual((child['model'], child['worker_assigned']), (A, 0))
        child_call = self.call('one', child['id'], 'compact', yield_grant_keys=('turn',))
        self.assertEqual(self.journal.get(child['id'], 'one')['model'], A)  # inherited
        self.started('one', child_call, A, **no_b)
        self.assertEqual(self.grant('one', parent)['handoff_reason'], 'dependency_wait')
        self.assertEqual(self.holders(A), 4)       # the child holds the parent's slot
        self.assertIsNone(self.dispatch(**no_b))   # w4 still waits
        self.journal.finish(child_call, {'summary': 'short'})
        saved = self.grant('one', parent)
        self.assertEqual((saved['state'], saved['handoff_reason'], saved['model']),
                         ('queued', 'dependency_return', A))
        self.assertEqual(self.holders(A), 4)       # back to the parent
        self.assertIsNone(self.dispatch(**no_b))
        follow = self.call('one', parent, 'after-compact')
        self.started('one', follow, A, **no_b)
        self.assertEqual(self.state('w4', queued['w4']), 'queued')

    # -- rule 3b: only a worker's sole holder may lend it --------------------------
    def test_a_worker_with_a_second_holder_is_not_lendable(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        self.tool_round('one', one_call)
        self.assertEqual(self.journal.tool_lenders('gpu-0'), [(A, one)])
        self.assertFalse(self.journal.shares_worker('gpu-0', A))
        (_, other, call), = self.waiters(1)
        self.started('w1', call, B)
        self.journal.finish(call, ANSWER)
        self.journal.yield_by_key('w1', 'turn', 'first')
        follow = self.call('w1', other, 'second')  # its next turn, placed on A by permission
        self.started('w1', follow, A, pair=lambda _, first, second: second != B)
        self.assertTrue(self.journal.shares_worker('gpu-0', A))
        self.journal.finish(follow, TOOLS)          # its turn holds the slot too
        self.assertTrue(self.journal.shares_worker('gpu-0', A))
        self.journal.yield_by_key('w1', 'turn', 'second', terminal_turn=True)
        self.assertFalse(self.journal.shares_worker('gpu-0', A))

    # -- restart -------------------------------------------------------------------
    def test_restart_keeps_parked_holders_and_counts_them(self):
        self.both_engines_parked()
        queued = {owner: call for owner, _, call in self.waiters(6)}
        self.assertEqual(len(self.drain()), 6)
        for owner in ('w1', 'w2', 'w3', 'w4', 'w5', 'w6'):
            self.tool_round(owner, queued[owner])
        self.reopen()
        self.assertEqual((self.holders(A), self.holders(B)), (4, 4))
        (_, _, late), = self.waiters(1, start=7)
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.state('w7', late), 'queued')

    def test_restart_quarantines_every_running_call_on_a_shared_engine(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        (_, _, call), = self.waiters(1)
        self.started('w1', call, B)
        (_, _, shared), = self.waiters(1, start=2)
        self.started('w2', shared, A)
        self.reopen()
        self.assertEqual([self.state(o, c) for o, c in (('one', one_call), ('w1', call), ('w2', shared))],
                         ['uncertain'] * 3)
        self.assertEqual((self.holders(A), self.holders(B)), (2, 1))
        (_, _, late), = self.waiters(1, start=3)
        self.assertIsNone(self.dispatch())         # uncertain work still blocks admission
        self.assertEqual(self.state('w3', late), 'queued')

    def test_back_to_one_slot_with_a_shared_engine_opens_and_admits_no_third(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        self.tool_round('one', one_call)
        (_, _, call), = self.waiters(1)
        self.started('w1', call, B)
        (_, _, shared), = self.waiters(1, start=2)
        self.started('w2', shared, A)
        with self.assertLogs('ollama.inference_arbiter', 'WARNING'):
            self.reopen(slots_policy(1))
        self.assertIsNone(self.journal.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='one_owner_per_model'").fetchone())
        (_, _, late), = self.waiters(1, start=3)
        self.assertIsNone(self.dispatch())


class SharedLifecycle(unittest.IsolatedAsyncioTestCase):
    """One native process and its one lease carry several executions."""

    def lifecycle(self, slots=4, renewal=None, ttl=3600):
        self.now = 1_000_000.0
        self.binding = WorkerBinding(port=15123, api_key='fixture', model='inventory', protocol='splash')
        self.worker = FakeNativeWorker(self.binding)
        self.leases = iter(f'lease-{n}' for n in range(1, 10))
        self.current = None

        def reserve(*args, **kwargs):
            self.current = next(self.leases)
            self.expires = self.now + ttl
            return self.current

        def snapshot(model):
            return {'lease_id': self.current, 'state': 'handed_off',
                    'expires_at': datetime.fromtimestamp(self.expires, timezone.utc).isoformat()}

        def reconcile(model, *, confirm_absent):
            assert confirm_absent(model) is True
            return {'lease_id': self.current, 'state': 'retired'}

        self.reservations = SimpleNamespace(reserve=Mock(side_effect=reserve),
                                            snapshot=Mock(side_effect=snapshot),
                                            reconcile_absent=Mock(side_effect=reconcile))
        lifecycle = ReservedWorkerLifecycle(
            self.reservations, self.worker, model='splash-offering', resource='gpu',
            service_id='model-service', memory_mb=61440, ttl_seconds=ttl,
            keep_alive_seconds=300, renewal=renewal, clock=lambda: self.now, slots=slots)
        self.addAsyncCleanup(self.stop_maintenance, lifecycle)
        return lifecycle

    async def stop_maintenance(self, lifecycle):
        if lifecycle.maintenance is not None and not lifecycle.maintenance.done():
            lifecycle.maintenance.cancel()

    async def acquire(self, lifecycle, execution):
        grant = {'active_execution': execution}
        return grant, await lifecycle.acquire(grant)

    async def test_calls_share_one_process_and_one_lease(self):
        lifecycle = self.lifecycle()
        first = await self.acquire(lifecycle, 'one')
        self.assertTrue(lifecycle.joinable())
        second = await self.acquire(lifecycle, 'two')
        self.assertIs(second[1], first[1])
        self.assertEqual(self.reservations.reserve.call_count, 1)
        self.assertEqual(self.worker.starts(), [('start', 'one', 'lease-1')])
        self.assertEqual(lifecycle.active, {'one': ('lease-1', self.binding), 'two': ('lease-1', self.binding)})
        # The process owner finishes first: ownership moves to the call still running.
        await lifecycle.finish(*first, keep=True)
        self.assertEqual((self.worker.execution, list(lifecycle.active)), ('two', ['two']))
        self.assertIsNone(lifecycle.resident)
        await lifecycle.finish(*second, keep=True)
        self.assertEqual((lifecycle.resident.execution, lifecycle.resident.lease), ('two', 'lease-1'))
        self.assertEqual(self.worker.stops(), [])

    async def test_a_rejected_call_does_not_stop_the_others_and_the_last_stops(self):
        lifecycle = self.lifecycle()
        first = await self.acquire(lifecycle, 'one')
        second = await self.acquire(lifecycle, 'two')
        await lifecycle.finish(*first)             # rejection: wants a stop
        self.assertEqual(self.worker.stops(), [])
        self.assertTrue(self.worker.running('two'))
        await lifecycle.finish(*second, keep=True)
        self.assertEqual(self.worker.stops(), [('stop', 'two')])
        self.assertIsNone(lifecycle.resident)
        self.assertEqual(lifecycle.active, {})

    async def test_a_full_or_unconfirmed_worker_defers_before_the_provider(self):
        lifecycle = self.lifecycle(slots=2)
        await self.acquire(lifecycle, 'one')
        await self.acquire(lifecycle, 'two')
        self.assertFalse(lifecycle.joinable())
        with self.assertRaises(CapacityDeferred):
            await self.acquire(lifecycle, 'three')
        self.assertEqual(len(self.worker.starts()), 1)
        self.assertNotIn('three', lifecycle.active)

    async def test_one_slot_never_joins(self):
        lifecycle = self.lifecycle(slots=1)
        await self.acquire(lifecycle, 'one')
        self.assertFalse(lifecycle.joinable())

    async def test_renewal_moves_every_sharing_call_to_the_successor_lease(self):
        renewal = AsyncMock()
        renewal.register.side_effect = lambda lease: self.now + 600
        renewal.renew.side_effect = lambda lease: ('lease-1b', self.now + 600)
        lifecycle = self.lifecycle(renewal=renewal, ttl=600)
        await self.acquire(lifecycle, 'one')
        await self.acquire(lifecycle, 'two')
        self.now += 480
        await lifecycle.tick()
        renewal.renew.assert_awaited_once_with('lease-1')
        self.assertEqual({lease for lease, _ in lifecycle.active.values()}, {'lease-1b'})


def _with_slots(**kwargs):
    return StintPolicy(slots_per_worker=4, **kwargs)


def _lifecycle_with_slots(*args, **kwargs):
    return ReservedWorkerLifecycle(*args, slots=4, **kwargs)


class SlotsWithRuleThreeB(lend.PerWorkerLend):
    """Obelisk's capacity source, reservations and handoff, with 4 slots per engine."""

    async def asyncSetUp(self):
        with patch.object(lend, 'StintPolicy', _with_slots), \
                patch.object(lend, 'ReservedWorkerLifecycle', _lifecycle_with_slots):
            await super().asyncSetUp()
        self.assertEqual(self.lifecycles[lend.A].slots, 4)

    def dispatch_to(self, worker):
        """Real permissions, with the other engine withheld so the call lands on `worker`."""
        other = lend.B if worker == lend.A else lend.A
        return self.journal.dispatch_next(
            'gpu', permitted_model=lambda r, m: m != other and self.source.permitted_model(r, m),
            permitted_pair=lambda r, first, second: second != other and self.source.permitted_pair(r, first, second))

    async def join(self, grant, key, worker):
        call = self.journal.enqueue(grant['id'], grant['owner'], key, {'operation': 'chat'})
        item = self.dispatch_to(worker)
        self.assertIsNotNone(item, f'{key} was not admitted')
        self.assertEqual((item['execution']['id'], item['grant']['model']), (call['id'], worker))
        lifecycle = self.lifecycles[worker]
        return SimpleNamespace(item=item, binding=await lifecycle.acquire(item['grant']), lifecycle=lifecycle)

    async def test_slots_a_call_joins_the_running_engine_with_no_new_process_or_lease(self):
        await self.engines_busy()
        self.assertIs(self.source.permitted_model('gpu', lend.A), True)  # A runs one call
        guest = await self.join(self.turn('guest', 'g-turn'), 'g1', lend.A)
        self.assertEqual(len(self.workers[lend.A].starts()), 1)
        self.assertEqual(len(self.requests), 2)  # one lease per engine, none for the slot
        self.assertEqual({lease for lease, _ in self.lifecycles[lend.A].active.values()}, {self.peer_lease})
        await self.finish(guest)
        self.assert_peer_untouched()
        await self.finish(self.peer_call)
        self.assertIsNotNone(self.lifecycles[lend.A].resident)
        self.assertEqual(self.workers[lend.A].stops(), [])

    async def test_slots_the_engine_keeps_its_pair_permission_when_its_first_call_ends(self):
        await self.engines_busy()
        self.journal.yield_by_key('creative', 'b-turn', 'b1', terminal_turn=True)  # B: resident, nobody's
        guest = await self.join(self.turn('guest', 'g-turn'), 'g1', lend.A)
        await self.finish(self.peer_call)  # the process owner leaves; the guest's call keeps A
        self.journal.yield_by_key('obelisk', 'a-turn', 'a1', terminal_turn=True)
        self.assertEqual(self.workers[lend.A].execution, guest.item['execution']['id'])
        newcomer = self.turn('new', 'n-turn')
        call = self.journal.enqueue(newcomer['id'], 'new', 'n1', {'operation': 'chat'})
        item = self.dispatch()  # no new observation in between
        self.assertEqual((item['execution']['id'], item['grant']['model']), (call['id'], lend.B))

    async def test_slots_a_lender_with_a_second_holder_lends_nothing_until_it_is_alone(self):
        await self.engines_busy()
        guest_grant = self.turn('guest', 'g-turn')
        guest = await self.join(guest_grant, 'g1', lend.B)  # beside creative's tool-round turn on B
        await self.finish(guest, TOOLS)                      # guest is in a tool round on B too
        self.journal.yield_by_key('guest', 'g-turn', 'g1')
        self.journal.yield_by_key('creative', 'b-turn', 'b1')  # the image tool waits on its job
        self.assertTrue(self.journal.shares_worker('gpu', lend.B))
        image = self.service('image', lend.IMAGE_MB)
        await self.refresh()
        self.assertIsNone(self.handoff.task)                 # no lend is even attempted
        await self.settled()
        self.assertEqual(image['status'], 'queued')          # not lent: guest's cache is on B
        self.assertEqual(self.workers[lend.B].stops(), [])
        self.assertEqual(getattr(self.handoff, 'lent', {}), {})
        self.journal.yield_by_key('guest', 'g-turn', 'g1', terminal_turn=True)  # guest's turn ends
        await self.refresh()
        await self.settled()
        self.assert_lent_b()
        self.assertEqual(image['status'], 'active')
        self.assert_peer_untouched()


def load_tests(loader, tests, pattern):
    """Run SlotsWithRuleThreeB's own tests only; its base's run in test_per_worker_lend."""
    suite = unittest.TestSuite()
    for case in (SlotPolicy, HostConfigs, OneSlotIsToday, EngineSlots, SharedLifecycle):
        suite.addTests(loader.loadTestsFromTestCase(case))
    suite.addTests(SlotsWithRuleThreeB(name) for name in loader.getTestCaseNames(SlotsWithRuleThreeB)
                   if name.startswith('test_slots_'))
    return suite


if __name__ == '__main__':
    unittest.main()
