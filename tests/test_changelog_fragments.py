#!/usr/bin/env python3
"""The changelog is one file per change, folded into CHANGELOG.md (scripts/changelog.py).

Every pull request used to add its entry at the top of CHANGELOG.md, so of any two
open at once, the second to merge conflicted. samcloud moved to this on 3 Dec
(samcloud PR #66, task 1796); this repository follows it (samcloud ticket 1216). An entry is now its own file under
`changes/`, which two pull requests never share.

Run: python3 tests/test_changelog_fragments.py
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / 'scripts/changelog.py'
LOG = '# Changelog\n\nWhat each release changed.\n\n## 2026-12-01 — Older\n\n- old.\n'


def run(root, *args):
    return subprocess.run([sys.executable, str(SCRIPT), '--root', str(root), *args],
                          capture_output=True, text=True)


def git(root, *args, when=None):
    env = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@example.org',
               GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@example.org')
    if when:
        env.update(GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True, env=env)


def main() -> int:
    failed = 0

    def check(label, ok, detail=''):
        nonlocal failed
        print(f"  {'✓' if ok else '✗'} {label}")
        if not ok:
            failed += 1
            print(f'      {detail}')

    print('\n  changelog entries, one file per change')
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        git(root, 'init', '-q')
        (root / 'CHANGELOG.md').write_text(LOG)
        changes = root / 'changes'
        changes.mkdir()
        (changes / 'README.md').write_text('# changes\n')
        git(root, 'add', '.')
        git(root, 'commit', '-qm', 'base', when='2026-12-01T00:00:00+00:00')

        # Two pull requests on the same day, merged in the opposite order to their names.
        (changes / '2026-12-03-alpha.md').write_text('## 2026-12-03 — Alpha\n\n- merged second.\n')
        git(root, 'add', '.')
        git(root, 'commit', '-qm', 'alpha', when='2026-12-03T10:00:00+00:00')
        (changes / '2026-12-03-zulu.md').write_text('## 2026-12-03 — Zulu\n\n- merged first.\n')
        git(root, 'add', '.')
        git(root, 'commit', '-qm', 'zulu', when='2026-12-03T09:00:00+00:00')
        (changes / '2026-12-02-mid.md').write_text('## 2026-12-02 — Mid\n\n- a day earlier.\n')
        git(root, 'add', '.')
        git(root, 'commit', '-qm', 'mid', when='2026-12-03T11:00:00+00:00')

        r = run(root, 'check')
        check('well-formed entries pass check, and README.md is not an entry',
              r.returncode == 0 and '3 changelog entries' in r.stdout, r.stdout + r.stderr)

        shown = run(root, 'show').stdout
        heads = [line for line in shown.splitlines() if line.startswith('## ')]
        check('show puts entries newest first: by date, then by the commit that added them',
              heads == ['## 2026-12-03 — Alpha', '## 2026-12-03 — Zulu', '## 2026-12-02 — Mid',
                        '## 2026-12-01 — Older'], heads)
        check('show changes nothing on disk',
              (root / 'CHANGELOG.md').read_text() == LOG and len(list(changes.glob('2026-*.md'))) == 3)
        check('entries go under the intro, separated by one blank line',
              shown.startswith('# Changelog\n\nWhat each release changed.\n\n## 2026-12-03 — Alpha\n\n- merged second.\n\n## ')
              and '\n\n\n' not in shown, shown[:200])

        r = run(root, 'fold')
        check('fold writes CHANGELOG.md and removes the folded entries',
              r.returncode == 0 and (root / 'CHANGELOG.md').read_text() == shown
              and sorted(p.name for p in changes.iterdir()) == ['README.md'], r.stdout + r.stderr)
        r = run(root, 'fold')
        check('a fold with nothing waiting leaves CHANGELOG.md as it is',
              r.returncode == 0 and (root / 'CHANGELOG.md').read_text() == shown)

        bad = {
            '2026-12-03-Caps.md': '## 2026-12-03 — Caps\n\n- x.\n',
            '2026-12-04-wrong-date.md': '## 2026-12-03 — Wrong\n\n- x.\n',
            '2026-12-03-no-heading.md': '- x.\n',
            '2026-12-03-two.md': '## 2026-12-03 — One\n\n- x.\n\n## 2026-12-03 — Two\n\n- y.\n',
            '2026-12-03-empty.md': '## 2026-12-03 — Empty\n',
        }
        for name, text in bad.items():
            (changes / name).write_text(text)
        r = run(root, 'check')
        check('check names each malformed entry and fails',
              r.returncode == 1 and all(name in r.stderr for name in bad), r.stderr)
        r = run(root, 'fold')
        check('fold refuses while an entry is malformed, and writes nothing',
              r.returncode == 1 and (root / 'CHANGELOG.md').read_text() == shown
              and all((changes / name).exists() for name in bad))

    r = subprocess.run([sys.executable, str(SCRIPT), 'check'], capture_output=True, text=True)
    check("this repository's own changes/ entries are well formed", r.returncode == 0, r.stderr)

    print(f"\n  {'ALL PASSED: changelog fragments' if not failed else f'FAILED ({failed})'}")
    return 1 if failed else 0


class ChangelogFragments(unittest.TestCase):
    def test_changelog_fragments(self):
        self.assertEqual(main(), 0)


if __name__ == '__main__':
    sys.exit(main())
