"""deploy/sealed/restart-held.sh against a fake gateway and an orphaned native worker.

macOS (lsof, stat -f). No launchd: the test plays KeepAlive's part by not
restarting anything, and checks what the script itself must do.

    python3 -m unittest -v tests.test_restart_held
"""
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'deploy' / 'sealed' / 'restart-held.sh'

WORKER = '''
import http.server, sys
port = int(sys.argv[1])
http.server.HTTPServer(("127.0.0.1", port), http.server.SimpleHTTPRequestHandler).serve_forever()
'''

GATEWAY = '''
import json, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).parent
spec = json.loads((here / "splash.json").read_text())
# Splash workers run in their own session, so they outlive the gateway.
subprocess.Popen(spec["command"], start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while True:
    time.sleep(1)
'''


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def listening(port):
    with socket.socket() as s:
        return s.connect_ex(('127.0.0.1', port)) == 0


@unittest.skipUnless(platform.system() == 'Darwin', 'macOS host tooling')
class RestartHeld(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='restart-held-'))
        self.live, self.new = self.tmp / 'live', self.tmp / 'new'
        self.live.mkdir(); self.new.mkdir()
        self.port = free_port()
        (self.tmp / 'worker.py').write_text(WORKER)
        cache = self.tmp / 'cache-lane-b'
        (self.live / 'splash.json').write_text(json.dumps({
            'command': [sys.executable, str(self.tmp / 'worker.py'), str(self.port),
                        '--cache-dir', str(cache)],
            'port': self.port, 'protocol': 'splash'}))
        (self.live / 'gateway.py').write_text(GATEWAY)
        (self.new / 'gateway.py').write_text('# new composition\n')
        self.run_script = self.tmp / 'run.sh'
        self.run_script.write_text(f'#!/bin/bash\nexec {sys.executable} -I -B {self.live}/gateway.py --serve\n')
        self.run_script.chmod(0o755)
        self.backup = self.tmp / 'run.sh.bak'
        self.gateway = subprocess.Popen([sys.executable, '-I', '-B', str(self.live / 'gateway.py'), '--serve'])
        deadline = time.time() + 20
        while not listening(self.port):
            self.assertLess(time.time(), deadline, 'fake worker did not start')
            time.sleep(.1)

    def tearDown(self):
        if self.gateway.poll() is None:
            self.gateway.kill()
        out = subprocess.run(['lsof', '-nP', '-t', f'-iTCP:{self.port}', '-sTCP:LISTEN'],
                             capture_output=True, text=True).stdout.split()
        for pid in out:
            os.kill(int(pid), signal.SIGKILL)

    def test_stops_gateway_and_orphaned_worker_before_switching(self):
        done = subprocess.run(['bash', str(SCRIPT), str(self.run_script), str(self.backup),
                               str(self.live), str(self.new)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.gateway.wait(5)
        self.assertFalse(listening(self.port), 'the orphaned worker must be stopped')
        self.assertIn('1 orphaned worker(s) stopped', done.stdout)
        self.assertIn(f'{self.new}/gateway.py --serve', self.run_script.read_text())
        self.assertIn(f'{self.live}/gateway.py --serve', self.backup.read_text())
        self.assertEqual(self.run_script.stat().st_mode & 0o777, 0o755)

    def test_refuses_a_run_script_that_does_not_run_the_live_composition(self):
        self.run_script.write_text('#!/bin/bash\nexec /bin/true\n')
        done = subprocess.run(['bash', str(SCRIPT), str(self.run_script), str(self.backup),
                               str(self.live), str(self.new)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 2)
        self.assertTrue(listening(self.port), 'nothing is stopped when the check fails')
        self.assertIsNone(self.gateway.poll())


if __name__ == '__main__':
    unittest.main()
