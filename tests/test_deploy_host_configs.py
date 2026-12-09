"""deploy/sealed/deploy-host.sh stages the host configs of the commit it is given.

A 1997f6c stage run from a 155d00e checkout came out with 155d00e's configs,
because the host directory was read from the working tree (task 1926). The
script now reads deploy/hosts/<host>/ from <commit>, and ships restart-held.sh
while staging so a staged composition can be switched by hand.

The test runs the real script in a scratch repository against a fake `ssh`:
file operations (mkdir, the base64 chunks, shasum, test -d) run locally, and
the host's answers (the live exec line, the launcher policy, --inspect,
preflight) are stubbed. Stage-only, so nothing is restarted.

    python3 -m unittest -v tests.test_deploy_host_configs
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SEALED = ROOT / 'deploy' / 'sealed'

FAKE_SSH = r'''#!/usr/bin/env python3
import json, os, subprocess, sys
spec = sys.argv[-1]
prefix = os.environ['FAKE_DEVICE'] + " -- bash -lc '"
assert spec.startswith(prefix) and spec.endswith("'"), spec
cmd = spec[len(prefix):-1]
target = os.environ['FAKE_TARGET']
if 'gateway.py --serve' in cmd and cmd.startswith('grep'):
    print('exec /usr/bin/python3 ' + os.environ['FAKE_LIVE'] + '/gateway.py --serve')
elif '--policy' in cmd:
    print(json.dumps({'source': os.environ['FAKE_LIVE'] + '-source', 'commit': os.environ['FAKE_LIVE_COMMIT']}))
elif '--inspect' in cmd:
    print(json.dumps({'commit': target, 'source_files_verified': 1}))
elif 'preflight-startup.py' in cmd and ' -I -B ' in cmd:
    print('preflight-startup ok (fake)')
elif 'reseal.py --from' in cmd:
    pass                      # sealing is reseal.py's own business; not under test here
else:
    sys.exit(subprocess.run(['bash', '-c', cmd]).returncode)
'''


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


class StagesTheCommitsConfigs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='deploy-host-test-'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / 'repo'
        sealed = self.repo / 'deploy' / 'sealed'
        sealed.mkdir(parents=True)
        for name in ('deploy-host.sh', 'reseal.py', 'stage-source.sh',
                     'preflight-startup.py', 'restart-held.sh'):
            shutil.copy2(SEALED / name, sealed / name)
        self.xdir = self.tmp / 'x'
        host = self.repo / 'deploy' / 'hosts' / 'fake'
        host.mkdir(parents=True)
        (host / 'host.env').write_text(
            f'DEVICE=fakedev\nRUN_SCRIPT={self.tmp}/run\nXDIR={self.xdir}\n'
            'URL=http://127.0.0.1:9\nCONFIGS="a.json"\n')
        git(self.tmp, 'init', '-q', str(self.repo))
        git(self.repo, 'config', 'user.email', 'test@example.invalid')
        git(self.repo, 'config', 'user.name', 'test')
        (host / 'a.json').write_text('{"v": 1}')
        git(self.repo, 'add', '-A')
        git(self.repo, 'commit', '-q', '-m', 'v1')
        self.c1 = git(self.repo, 'rev-parse', 'HEAD')
        (host / 'a.json').write_text('{"v": 2}')
        git(self.repo, 'commit', '-q', '-am', 'v2')
        # The working tree is on v2 with an uncommitted v3 on top.
        (host / 'a.json').write_text('{"v": 3}')
        # The source checkout for c1 is already staged, so no bundle is built.
        src = self.xdir / f'sealed-source-{self.c1[:7]}' / '.git'
        src.mkdir(parents=True)
        (src / 'HEAD').write_text(self.c1 + '\n')
        bindir = self.tmp / 'bin'
        bindir.mkdir()
        (bindir / 'ssh').write_text(FAKE_SSH)
        (bindir / 'ssh').chmod(0o755)
        self.env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}', FAKE_DEVICE='fakedev',
                        FAKE_TARGET=self.c1, FAKE_LIVE=str(self.tmp / 'live'),
                        FAKE_LIVE_COMMIT='0' * 40)

    def test_stage_ships_the_commits_config_not_the_working_tree(self):
        run = subprocess.run(['bash', str(self.repo / 'deploy' / 'sealed' / 'deploy-host.sh'),
                              'fake', self.c1], env=self.env, capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('staged only', run.stdout)
        cfgsum = hashlib.sha256(b'{"v": 1}').hexdigest()[:8]
        work = self.xdir / f'sealed-deploy-{self.c1[:7]}-{cfgsum}'
        self.assertTrue(work.is_dir(), sorted(p.name for p in self.xdir.iterdir()))
        self.assertEqual(json.loads((work / 'a.json').read_text()), {'v': 1})
        self.assertIn(f'sealed-gateway-{self.c1[:7]}-{cfgsum}', run.stdout)

    def test_stage_ships_restart_held_for_a_switch_by_hand(self):
        run = subprocess.run(['bash', str(self.repo / 'deploy' / 'sealed' / 'deploy-host.sh'),
                              'fake', self.c1], env=self.env, capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        cfgsum = hashlib.sha256(b'{"v": 1}').hexdigest()[:8]
        shipped = self.xdir / f'sealed-deploy-{self.c1[:7]}-{cfgsum}' / 'restart-held.sh'
        self.assertEqual(shipped.read_bytes(), (SEALED / 'restart-held.sh').read_bytes())

    def test_a_commit_without_the_host_directory_stops_before_anything_ships(self):
        # A commit whose tree holds only a README, made without touching the working tree.
        blob = subprocess.run(['git', '-C', str(self.repo), 'hash-object', '-w', '--stdin'],
                              input='no hosts here\n', check=True, capture_output=True,
                              text=True).stdout.strip()
        tree = subprocess.run(['git', '-C', str(self.repo), 'mktree'],
                              input=f'100644 blob {blob}\tREADME\n', check=True,
                              capture_output=True, text=True).stdout.strip()
        empty = git(self.repo, 'commit-tree', tree, '-m', 'no hosts')
        run = subprocess.run(['bash', str(self.repo / 'deploy' / 'sealed' / 'deploy-host.sh'),
                              'fake', empty], env=dict(self.env, FAKE_TARGET=empty),
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
        self.assertIn('has no deploy/hosts/fake', run.stderr)
        self.assertFalse(any(self.xdir.glob('sealed-deploy-*')))


if __name__ == '__main__':
    unittest.main()
