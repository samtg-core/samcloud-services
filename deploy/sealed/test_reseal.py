"""reseal.py keeps a composition's POLICY and pins while swapping config files or the launcher.

Run: python3 -m unittest deploy/sealed/test_reseal.py
"""
import ast
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reseal  # noqa: E402

LIVE_GATEWAY = '''"""live EXO launcher"""
POLICY = {'uid': 502, 'rank': 'slice', 'source': '/old/source', 'commit': '%s', 'token_file': '/t'}
PINS = {'queue.json': {'bytes': 1, 'sha256': 'x'}, 'fixed_gateway.py': {'bytes': 1, 'sha256': 'x'}}
EXO = True
'''
FIXED = '''from pathlib import Path
SOURCE = Path('/old/source')
PINS = {'queue.json': {'bytes': 1, 'sha256': 'x'}}
'''
TEMPLATE = '''"""plain launcher template"""
POLICY = {}
PINS = {'ordinary-queue.json': {}, 'source-files.json': {}}
PLAIN = True
'''


def value(text, name):
    return ast.literal_eval(re.search(r'^%s = (\{.*\})$' % name, text, re.M).group(1))


def digest(path):
    raw = Path(path).read_bytes()
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


class ResealTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.source = self.tmp / 'source'
        self.source.mkdir()
        run = lambda *a: subprocess.run(['git', '-C', str(self.source), *a], check=True, capture_output=True)
        run('init', '-q')
        (self.source / 'a.py').write_text('print(1)\n')
        run('add', 'a.py')
        run('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qm', 'a')
        self.commit = run('rev-parse', 'HEAD').stdout.decode().strip()
        run('checkout', '-q', '--detach', self.commit)
        os.chmod(self.source / 'a.py', 0o444)
        self.live = self.tmp / 'live'
        self.live.mkdir()
        (self.live / 'gateway.py').write_text(LIVE_GATEWAY % ('0' * 40))
        (self.live / 'fixed_gateway.py').write_text(FIXED)
        for name in ('source-files.json', 'provider-files.json'):
            (self.live / name).write_text('[]')
        (self.live / 'queue.json').write_text('{"models": {"big": "r"}}')
        (self.live / 'ordinary-queue.json').write_text('{"models": {}}')
        self.ordinary = self.tmp / 'ordinary-queue.json'
        self.ordinary.write_text('{"models": {"small": "r"}}')
        os.chmod(self.live, 0o500)  # live compositions are sealed read-only, as on the hosts
        self.addCleanup(os.chmod, self.live, 0o700)

    def reseal(self, *extra):
        dst = self.tmp / 'new'
        with redirect_stdout(StringIO()):
            reseal.main(['--from', str(self.live), '--to', str(dst), '--source', str(self.source),
                         '--commit', self.commit, *extra])
        return dst

    def test_launcher_template_takes_live_policy_and_pins_its_own_files(self):
        template = self.tmp / 'gateway.py'
        template.write_text(TEMPLATE)
        dst = self.reseal('--config', 'ordinary-queue.json=%s' % self.ordinary, '--launcher', str(template))
        text = (dst / 'gateway.py').read_text()
        self.assertIn('PLAIN = True', text)
        self.assertNotIn('EXO = True', text)
        policy, pins = value(text, 'POLICY'), value(text, 'PINS')
        self.assertEqual(policy['source'], str(self.source))
        self.assertEqual(policy['commit'], self.commit)
        self.assertEqual((policy['uid'], policy['rank'], policy['token_file']), (502, 'slice', '/t'))
        self.assertEqual(set(pins), {'ordinary-queue.json', 'source-files.json'})
        for name, pin in pins.items():
            self.assertEqual(pin, digest(dst / name))
        self.assertEqual(json.loads((dst / 'ordinary-queue.json').read_text()), {'models': {'small': 'r'}})
        self.assertEqual(json.loads((dst / 'source-files.json').read_text())[0]['path'], 'a.py')
        self.assertFalse(any(os.stat(p).st_mode & 0o222 for p in dst.iterdir()))
        self.assertEqual((self.live / 'gateway.py').read_text(), LIVE_GATEWAY % ('0' * 40))

    def test_launcher_pinning_a_missing_file_is_refused(self):
        template = self.tmp / 'gateway.py'
        template.write_text(TEMPLATE.replace("'source-files.json'", "'absent.json'"))
        with self.assertRaises(SystemExit) as raised:
            self.reseal('--launcher', str(template))
        self.assertIn('absent.json', str(raised.exception))

    def test_a_new_config_is_added_only_when_the_launcher_pins_it(self):
        worker = self.tmp / 'worker-b.json'
        worker.write_text('{"model": "b", "port": 2}')
        template = self.tmp / 'gateway.py'
        template.write_text(TEMPLATE.replace("'source-files.json': {}", "'source-files.json': {}, 'worker-b.json': {}"))
        dst = self.reseal('--config', 'worker-b.json=%s' % worker, '--launcher', str(template))
        self.assertEqual(json.loads((dst / 'worker-b.json').read_text()), {'model': 'b', 'port': 2})
        self.assertEqual(value((dst / 'gateway.py').read_text(), 'PINS')['worker-b.json'], digest(dst / 'worker-b.json'))
        self.assertFalse(os.stat(dst / 'worker-b.json').st_mode & 0o222)
        self.assertFalse((self.live / 'worker-b.json').exists())
        self.assertEqual(stat.S_IMODE(dst.stat().st_mode), 0o500)

    def test_a_new_config_nothing_pins_is_refused(self):
        worker = self.tmp / 'worker-b.json'
        worker.write_text('{}')
        for extra in ((), ('--launcher',)):
            with self.subTest(launcher=bool(extra)):
                args = ['--config', 'worker-b.json=%s' % worker]
                if extra:
                    template = self.tmp / 'gateway.py'
                    template.write_text(TEMPLATE)
                    args += ['--launcher', str(template)]
                with self.assertRaises(SystemExit) as raised:
                    self.reseal(*args)
                self.assertIn('not a file of the live composition', str(raised.exception))
                self.assertFalse((self.tmp / 'new').exists())

    def test_without_launcher_the_live_launcher_is_kept(self):
        dst = self.reseal()
        text = (dst / 'gateway.py').read_text()
        self.assertIn('EXO = True', text)
        self.assertEqual(value(text, 'POLICY')['commit'], self.commit)
        self.assertEqual(value(text, 'PINS')['queue.json'], digest(dst / 'queue.json'))


if __name__ == '__main__':
    unittest.main()
