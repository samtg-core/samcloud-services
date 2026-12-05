"""Service-owned dispatch lifetime, independent of HTTP observers.

Not installed in the gateway yet. The transport adapter must return only after
backend termination, or raise BackendEnded for a confirmed terminal failure.
Generic transport exceptions/cancellation are UNKNOWN, never free capacity.
"""
import asyncio
import fcntl
import json
import logging
import os
from pathlib import Path
import time
import traceback

from .inference_arbiter import Arbiter, encoded, CapacityDeferred


def exception_shape(exc, *, chain=4, frames=16):
    """Content-free shape of an exception chain: type names and code locations only.

    No message, args, repr, locals or source text: frames come from code objects
    (file tail, line number, function name). Exception text may carry prompts or
    credentials (see BackendEnded), so it is never read here.
    """
    shape, seen = [], set()
    while exc is not None and id(exc) not in seen and len(shape) < chain:
        seen.add(id(exc))
        where = [['/'.join(Path(frame.f_code.co_filename).parts[-2:]), lineno, frame.f_code.co_name]
                 for frame, lineno in traceback.walk_tb(exc.__traceback__)]
        shape.append({'type': type(exc).__module__ + '.' + type(exc).__qualname__,
                      'frames': where[-frames:], 'frames_total': len(where)})
        exc = exc.__cause__ if exc.__cause__ is not None else (
            None if exc.__suppress_context__ else exc.__context__)
    return shape


class BackendEnded(Exception):
    """Adapter has affirmative evidence of terminal backend failure.

    A socket timeout/disconnect is NOT such evidence. Store only a sanitized
    client-facing result; exception text may contain credentials or prompts.
    """
    def __init__(self, result):
        self.result = result
        super().__init__('backend ended')


class Supervisor:
    def __init__(self, path, execute, permitted, on_finished=None, *, stint_policy=None):
        """One scheduler per journal; execute/permitted are trusted service code.

        execute(grant, request) is async and must include the model's in_flight
        claim for the actual worker lifetime. permitted(resource) is a current
        cached capacity/work-mode check (no blocking I/O); UNKNOWN returns False. Resource mapping
        comes from service configuration, not the caller's request body.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = os.open(str(path) + '.supervisor', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(self._lock).st_mode & 0o077:
                raise PermissionError('supervisor lock must be private')
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.journal = Arbiter(path, stint_policy=stint_policy)
            # Owning the local scheduler lock establishes the former scheduler
            # is gone, NOT that its remote/backend compute is gone.
            self.journal.quarantine_running()
        except BaseException:
            os.close(self._lock)
            raise
        self.execute = execute
        self.permitted = permitted
        self.permitted_model = None
        self.permitted_pair = None
        self.on_finished = on_finished
        self.workers = {}
        self.preparations = set()
        self.wakeups = {}
        self.prepare_demand = None
        self._demand_failures = set()

    def prepare(self, operation):
        """Own a captured-input handoff even when its HTTP waiter disconnects.

        No backend dispatch is allowed before the durable execution commit.
        Shutdown must drain these tasks as well as generation workers.
        """
        task = asyncio.create_task(operation)
        self.preparations.add(task)
        def finished(done):
            self.preparations.discard(done)
            if not done.cancelled():
                done.exception()  # consume unobserved errors; do not log input detail
        task.add_done_callback(finished)
        return task

    def pump(self, resource):
        """Run after enqueue/release, and when capacity becomes available.

        No await between the committed dispatch intent and task registration.
        An HTTP handler only observes this task; it never owns/cancels it.
        """
        previous = self.wakeups.pop(resource, None)
        if previous is not None:
            previous.cancel()
        if self.prepare_demand is not None:
            try:
                self.prepare_demand(resource)
            except Exception:
                # Trusted local metadata preparation failed before dispatch.
                # Keep the saved call queued; never fall back to direct compute.
                if resource not in self._demand_failures:
                    self.journal.capacity_event(resource, None, 'unknown', 'demand_preparation_failed')
                    self._demand_failures.add(resource)
                    logging.getLogger(__name__).warning('Queued demand preparation requires reconciliation')
                return None
            if resource in self._demand_failures:
                self.journal.capacity_event(resource, None, 'unknown', 'demand_preparation_reconciled')
                self._demand_failures.remove(resource)
        if not self.permitted(resource):
            return None
        item = self.journal.dispatch_next(resource, permitted_model=self.permitted_model,
                                          permitted_pair=self.permitted_pair)
        if item is None:
            deadline = self.journal.next_handoff_at(resource)
            if deadline is not None and deadline > time.time():
                self.wakeups[resource] = asyncio.get_running_loop().call_later(
                    max(0, deadline - time.time()), self._wake, resource)
            return None
        execution_id = item['execution']['id']
        task = asyncio.create_task(self._drive(item))
        self.workers[execution_id] = task
        def finished(done):
            # A fresh capacity event can dispatch the same saved execution
            # before this older task's callback runs. Never untrack its heir.
            if self.workers.get(execution_id) is done:
                self.workers.pop(execution_id, None)
        task.add_done_callback(finished)
        if self.permitted_pair and self.journal.stint_policy and self.journal.stint_policy.parallel_enabled:
            asyncio.get_running_loop().call_soon(self.pump, resource)
        return execution_id

    def _wake(self, resource):
        self.wakeups.pop(resource, None)
        self.pump(resource)

    def capacity_available(self, resource):
        """After fresh trusted capacity evidence, wake saved work without a caller."""
        if not self.permitted(resource):
            return None
        self.journal.capacity_available(resource)
        return self.pump(resource)

    async def _drive(self, item):
        execution_id = item['execution']['id']
        try:
            failed = False
            try:
                result = await self.execute(item['grant'], json.loads(item['execution']['request']))
            except BackendEnded as exc:
                result, failed = exc.result, True
            # Invalid adapter output must not leave observers waiting forever
            # on a 'running' record after the supervisor task has ended.
            encoded(result)
        except CapacityDeferred as wait:
            try:
                self.journal.defer_capacity(execution_id,wait.reason)
            except Exception:
                self.journal.uncertain(execution_id)
            return
        except (Exception, asyncio.CancelledError) as exc:
            # Includes uncertain delivery, broken transport, and shutdown.
            # Do not cache raw exceptions, retry inference, or release a grant.
            self.journal.uncertain(execution_id)
            logging.getLogger(__name__).warning(
                'Backend execution uncertain execution_id=%s error_type=%s',
                execution_id, type(exc).__name__)
            try:
                # Diagnostic only (task 963): where the generic failure was raised.
                # It cannot change the saved state above or the return below.
                logging.getLogger(__name__).warning(
                    'Backend execution uncertain shape execution_id=%s shape=%s',
                    execution_id, json.dumps(exception_shape(exc), separators=(',', ':')))
            except Exception:
                pass
            return
        else:
            self.journal.finish(execution_id, result, failed=failed)
        self.pump(item['grant']['resource'])
        if self.on_finished is not None:
            try:
                await self.on_finished(item['grant'],execution_id)
            except (Exception,asyncio.CancelledError):
                # The saved backend result is already authoritative. Failed
                # housekeeping must not relabel it uncertain or strand the queue.
                logging.getLogger(__name__).warning('Saved execution cleanup incomplete')

    def release(self, grant_id, owner):
        grant = self.journal.request_release(grant_id, owner)
        self.pump(grant['resource'])
        return grant

    def yield_grant(self, grant_id, owner):
        grant = self.journal.request_yield(grant_id, owner)
        self.pump(grant['resource'])
        return self.journal.get(grant_id, owner)

    def yield_by_key(self, owner, grant_key, expected_call_key, *, terminal_turn=False):
        grant = self.journal.yield_by_key(owner, grant_key, expected_call_key, terminal_turn=terminal_turn)
        self.pump(grant['resource'])
        return self.journal.get(grant['id'], owner)

    def yield_by_keys(self, owner, grant_keys):
        """Owner process ended: hand off its stints, then let the next run."""
        results = self.journal.yield_by_keys(owner, grant_keys)
        for resource in dict.fromkeys(r['resource'] for r in results if 'resource' in r):
            self.pump(resource)
        return results

    async def observe(self, execution_id, owner, interval=0.05):
        """Wait for a saved state. Cancelling an observer does not cancel work.

        HTTP may use short polls instead; no inference-age timeout is implied.
        Uncertain is returned explicitly for reconciliation, not called failure.
        """
        while True:
            row = self.journal.execution(execution_id, owner)
            if row['state'] not in ('queued', 'running'):
                return row
            await asyncio.sleep(interval)

    def close(self):
        if any(not task.done() for task in (*self.workers.values(),*self.preparations)):
            raise RuntimeError('cannot close supervisor with live backend work')
        for handle in self.wakeups.values():
            handle.cancel()
        self.wakeups.clear()
        self.journal.close()
        os.close(self._lock)
