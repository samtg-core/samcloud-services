"""Offline lifecycle tests only: no provider, plane, credentials or real input."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from .inference_arbiter import Arbiter, Conflict
from .inference_recovery import DeadLocalBackend, OfflineRecovery, ProviderNeverStarted
from .inference_supervisor import Supervisor


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'queue.sqlite'
        a=Arbiter(self.path)
        self.grant=a.submit('creative','one','slice','qwen')
        self.call=a.enqueue(self.grant['id'],'creative','one',{'prompt':'synthetic fixture'})
        a.dispatch_next('slice')
        if self._testMethodName in ('test_partial_output_is_never_retried',
                                    'test_never_started_refuses_work_with_output'):
            a.append_event(self.call['id'],'synthetic delta')
        a.uncertain(self.call['id']);a.close()
        self.r=OfflineRecovery(self.path)
        self.proof=DeadLocalBackend(self.call['id'],'slice','slice','d34b663c-db45-44a7-8950-8300c67b31bb',
                                   '3c17741b-ea8f-4430-b3b3-39b4964574d1','a'*64)

    def tearDown(self):
        self.r.close();self.tmp.cleanup()

    def retry(self, expected=None, proof=None):
        return self.r.retry_dead_attempt(expected or self.r.inspect(self.call['id']),
            proof=proof or self.proof,operator='codex:test-fixture')

    def test_same_logical_input_and_single_audited_recovery(self):
        before=self.r.inspect(self.call['id']);rid=self.retry(before)
        row=self.r.journal.execution(self.call['id'],'creative')
        self.assertEqual(row['state'],'queued');self.assertEqual(row['request'],self.call['request'])
        self.assertIsNone(row['result'])
        self.assertEqual(self.r.journal.enqueue(self.grant['id'],'creative','one',
                         {'prompt':'synthetic fixture'})['id'],self.call['id'])
        audit=self.r.journal.db.execute('SELECT * FROM backend_attempt_recoveries').fetchall()
        self.assertEqual(len(audit),1);self.assertEqual(audit[0]['id'],rid)
        self.assertEqual(json.loads(audit[0]['evidence'])['new_boot'],self.proof.new_boot)
        with self.assertRaises(Conflict):self.retry(before)
        self.assertEqual(self.r.journal.db.execute('SELECT COUNT(*) FROM backend_attempt_recoveries').fetchone()[0],1)

    def never_started(self, **kw):
        proof = ProviderNeverStarted(**{'execution_id': self.call['id'], 'resource': 'slice',
            'host': 'slice', 'raised_before': 'InitialReservations._reserve:320', 'evidence_sha256': 'b'*64, **kw})
        return self.r.fail_never_started(self.r.inspect(self.call['id']), proof=proof,
            operator='samclaude-admin:test', code='embedding_sizing_mismatch', detail='never started')

    def test_never_started_fails_releases_and_audits_once(self):
        rid = self.never_started()
        row = self.r.journal.execution(self.call['id'], 'creative')
        self.assertEqual(row['state'], 'failed')
        self.assertEqual(json.loads(row['result'])['code'], 'embedding_sizing_mismatch')
        grant = self.r.journal.get(self.grant['id'], 'creative')
        self.assertIsNone(grant['active_execution'])
        self.assertEqual(grant['state'], 'granted', 'a work session keeps its turn after a call ends')
        audit = self.r.journal.db.execute('SELECT * FROM backend_attempt_recoveries').fetchall()
        self.assertEqual([a['id'] for a in audit], [rid])
        self.assertEqual(json.loads(audit[0]['evidence'])['action'], 'failed_never_started')
        with self.assertRaises(Conflict):
            self.never_started()

    def test_never_started_needs_its_own_attestation(self):
        with self.assertRaises(TypeError):
            self.r.fail_never_started(self.r.inspect(self.call['id']), proof=self.proof,
                operator='x', code='c', detail='d')
        with self.assertRaises(Conflict):
            self.never_started(execution_id='someone-else')
        with self.assertRaises(ValueError):
            self.never_started(evidence_sha256='short')
        self.assertEqual(self.r.journal.execution(self.call['id'], 'creative')['state'], 'uncertain')

    def test_never_started_refuses_work_with_output(self):
        with self.assertRaises(Conflict):
            self.never_started()
        self.assertEqual(self.r.journal.execution(self.call['id'], 'creative')['state'], 'uncertain')

    def test_never_started_lets_the_next_call_dispatch(self):
        other = self.r.journal.submit('assistant', 'two', 'slice', 'qwen')
        self.r.journal.enqueue(other['id'], 'assistant', 'two', {'prompt': 'next'})
        self.assertIsNone(self.r.journal.dispatch_next('slice'))
        # As a queued gateway call does: release_after marks the grant at start.
        self.r.journal.request_release(self.grant['id'], 'creative')
        self.never_started()
        self.assertEqual(self.r.journal.get(self.grant['id'], 'creative')['state'], 'released')
        self.assertEqual(self.r.journal.dispatch_next('slice')['grant']['id'], other['id'])

    def test_same_boot_is_not_death(self):
        with self.assertRaises(Conflict):
            self.retry(proof=replace(self.proof,new_boot=self.proof.old_boot))
        self.assertEqual(self.r.inspect(self.call['id'])['state'],'uncertain')

    def test_missing_proof_is_not_an_escape_hatch(self):
        with self.assertRaises(TypeError):
            self.r.retry_dead_attempt(self.r.inspect(self.call['id']),proof=None,operator='codex')

    def test_proof_is_bound_to_execution_and_resource(self):
        for proof in (replace(self.proof,execution_id='different'),replace(self.proof,resource='other')):
            with self.assertRaises(Conflict):self.retry(proof=proof)

    def test_recovery_and_audit_survive_reopen_without_dispatch(self):
        self.retry();self.r.close();self.r=OfflineRecovery(self.path)
        self.assertEqual(self.r.inspect(self.call['id'])['state'],'queued')
        self.assertEqual(self.r.journal.db.execute('SELECT COUNT(*) FROM backend_attempt_recoveries').fetchone()[0],1)
        self.assertEqual(self.r.journal.db.execute("SELECT COUNT(*) FROM executions WHERE state='running'").fetchone()[0],0)

    def test_audit_and_retry_rollback_together(self):
        self.r.journal.db.execute("CREATE TRIGGER reject_fixture_retry BEFORE UPDATE ON grants "
            "BEGIN SELECT RAISE(ABORT,'fixture rejection'); END")
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError):self.retry()
        self.assertEqual(self.r.inspect(self.call['id'])['state'],'uncertain')
        self.assertEqual(self.r.journal.db.execute('SELECT COUNT(*) FROM backend_attempt_recoveries').fetchone()[0],0)

    def test_partial_output_is_never_retried(self):
        with self.assertRaises(Conflict):self.retry()

    def test_saved_result_is_never_retried(self):
        self.r.journal.finish(self.call['id'],{'answer':'saved'})
        with self.assertRaises(Conflict):self.retry()

    def test_user_release_is_not_resurrected(self):
        self.r.journal.request_release(self.grant['id'],'creative')
        with self.assertRaises(Conflict):self.retry()

    def test_stale_snapshot_refused_even_without_state_change(self):
        before=self.r.inspect(self.call['id'])
        self.r.journal.uncertain(self.call['id'])
        with self.assertRaises(Conflict):self.retry(before)

    def test_other_queued_work_survives_and_precedes_retry(self):
        grant=self.r.journal.submit('assistant','two','slice','qwen')
        call=self.r.journal.enqueue(grant['id'],'assistant','two',{'prompt':'second fixture'})
        self.retry()
        item=self.r.journal.dispatch_next('slice')
        self.assertEqual(item['execution']['id'],call['id'])

    def test_does_not_create_a_missing_journal(self):
        with self.assertRaises(FileNotFoundError):OfflineRecovery(Path(self.tmp.name)/'missing')

    def test_excludes_another_recovery_or_scheduler(self):
        with self.assertRaises(BlockingIOError):OfflineRecovery(self.path)
        with self.assertRaises(BlockingIOError):Supervisor(self.path,None,lambda _:False)

    def test_scheduler_excludes_recovery(self):
        self.r.close();self.r=None
        s=Supervisor(self.path,None,lambda _:False)
        try:
            with self.assertRaises(BlockingIOError):OfflineRecovery(self.path)
        finally:
            s.close();self.r=OfflineRecovery(self.path)


class WaitingConsumerRecovery(unittest.IsolatedAsyncioTestCase):
    async def test_waiting_consumer_survives_offline_recovery_without_resubmission(self):
        import asyncio
        import httpx
        from fastapi import FastAPI, Request
        from .inference_api import build_router
        from .inference_consumer import DurableConsumer, Job

        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'queue.sqlite';gate=asyncio.Event();calls=[];states=[]
            async def dead_attempt(grant,body):
                calls.append('old-attempt')
                raise ConnectionError('synthetic unknown outcome')
            async def new_attempt(grant,body):
                calls.append('new-attempt');await gate.wait()
                return {'answer':'same saved fixture'}
            s=Supervisor(path,dead_attempt,lambda _:True)
            g=s.journal.submit('creative','same-grant','slice','qwen')
            e=s.journal.enqueue(g['id'],'creative','same-call',{'prompt':'fixture'})
            s.pump('slice');await s.observe(e['id'],'creative')
            def make_app(supervisor):
                app=FastAPI()
                @app.middleware('http')
                async def identity(request:Request,next_handler):
                    request.state.caller={'username':'creative'}
                    return await next_handler(request)
                app.include_router(build_router(supervisor,lambda m:('slice',m),lambda m,b:b))
                return app
            active=httpx.ASGITransport(app=make_app(s));methods=[]
            class SwitchableService(httpx.AsyncBaseTransport):
                async def handle_async_request(self,request):
                    methods.append(request.method)
                    if active is None:return httpx.Response(503,request=request)
                    return await active.handle_async_request(request)
            async with httpx.AsyncClient(transport=SwitchableService(),base_url='http://fixture') as http:
                consumer=DurableConsumer(http,poll_interval=.002,progress=states.append)
                reader=asyncio.create_task(consumer.result(Job(g['id'],e['id'])))
                async def until(predicate):
                    async with asyncio.timeout(2):
                        while not predicate():await asyncio.sleep(.001)
                try:
                    await until(lambda:'uncertain' in states)
                    self.assertFalse(reader.done())
                    active=None;s.close();s=None
                    await until(lambda:'service_unavailable' in states)
                    r=OfflineRecovery(path)
                    try:
                        proof=DeadLocalBackend(e['id'],'slice','slice',
                            'd34b663c-db45-44a7-8950-8300c67b31bb',
                            '3c17741b-ea8f-4430-b3b3-39b4964574d1','a'*64)
                        r.retry_dead_attempt(r.inspect(e['id']),proof=proof,operator='test-fixture')
                    finally:r.close()
                    s=Supervisor(path,new_attempt,lambda _:True)
                    active=httpx.ASGITransport(app=make_app(s))
                    await until(lambda:'queued' in states)
                    s.pump('slice');await until(lambda:'running' in states)
                    gate.set()
                    self.assertEqual(await asyncio.wait_for(reader,2),{'answer':'same saved fixture'})
                    self.assertEqual(calls,['old-attempt','new-attempt'])
                    self.assertEqual(set(methods),{'GET'})
                    self.assertEqual(s.journal.db.execute('SELECT COUNT(*) FROM executions').fetchone()[0],1)
                finally:
                    gate.set()
                    if not reader.done():reader.cancel()
                    await asyncio.gather(reader,return_exceptions=True)
                    if s is not None:
                        await asyncio.gather(*list(s.workers.values()));s.close()


if __name__=='__main__':unittest.main()

class StoppedLocalVision(unittest.TestCase):
    model = 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / 'queue.sqlite'
        journal = Arbiter(path)
        grant = journal.submit('seat', 'one', 'wafer', self.model)
        self.call = journal.enqueue(grant['id'], 'seat', 'one', {
            'operation': 'chat', 'body': {'model': self.model, 'stream': False}})
        journal.dispatch_next('wafer')
        journal.request_release(grant['id'], 'seat')
        journal.uncertain(self.call['id'])
        other = journal.submit('other-seat', 'two', 'wafer', 'another-model')
        self.next_call = journal.enqueue(other['id'], 'other-seat', 'two', {})
        journal.close()
        self.recovery = OfflineRecovery(path)
        self.addCleanup(self.recovery.close)
        self.expected = self.recovery.inspect(self.call['id'])

    def settle(self, absent):
        from unittest.mock import patch
        with patch('ollama.inference_shared_resource.cold_vision_absent', return_value=absent):
            return self.recovery.fail_stopped_local_vision(self.expected, model=self.model,
                operator='test-operator', evidence_sha256='a'*64)

    def test_absence_and_receipt_and_fifo(self):
        with self.assertRaises(Conflict):
            self.settle(False)
        rid = self.settle(True)
        self.assertEqual(self.recovery.inspect(self.call['id'])['state'], 'failed')
        journal = self.recovery.journal
        self.assertEqual(journal.db.execute(
            'SELECT id FROM backend_attempt_recoveries').fetchone()[0], rid)
        self.assertEqual(journal.dispatch_next('wafer')['execution']['id'], self.next_call['id'])
        with self.assertRaises(Conflict):
            self.settle(True)

    def test_receipt_and_terminal_write_roll_back_together(self):
        import sqlite3
        db = self.recovery.journal.db
        db.execute("CREATE TRIGGER fail_finish BEFORE UPDATE ON executions "
                   "BEGIN SELECT RAISE(ABORT,'test'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.settle(True)
        self.assertEqual(self.recovery.inspect(self.call['id']), self.expected)
        self.assertEqual(db.execute('SELECT count(*) FROM backend_attempt_recoveries').fetchone()[0], 0)
