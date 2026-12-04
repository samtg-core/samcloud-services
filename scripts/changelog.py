#!/usr/bin/env python3
"""The changelog, one file per change.

A pull request records what it changed in its own file, `changes/<date>-<slug>.md`,
instead of at the top of CHANGELOG.md. Two open pull requests then never edit the
same lines, so whichever merges second still merges clean. CHANGELOG.md keeps the
history; `fold` moves the waiting entries into it.

    python3 scripts/changelog.py [--root DIR] check|show|fold

    check   every entry is well formed (exit 1 if not)
    show    CHANGELOG.md as it reads with the entries folded in
    fold    write that to CHANGELOG.md and delete the entries

An entry's file name is `YYYY-MM-DD-<slug>.md` and its first line is
`## YYYY-MM-DD — <what changed>`, the same date. Its body is the bullets that
follow, as in CHANGELOG.md. Entries go in newest first: by date, then by when the
file reached the branch (the commit that added it), then by name.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r'^(\d{4}-\d{2}-\d{2})-[a-z0-9][a-z0-9-]*\.md$')
HEADING = re.compile(r'^## (\d{4}-\d{2}-\d{2}) — \S')


def entries(root: Path) -> list[Path]:
    folder = root / 'changes'
    return sorted(p for p in folder.glob('*.md') if p.name != 'README.md') if folder.is_dir() else []


def problems(root: Path) -> list[str]:
    found = []
    for path in entries(root):
        name = NAME.match(path.name)
        lines = path.read_text(encoding='utf-8').splitlines()
        heading = HEADING.match(lines[0]) if lines else None
        if not name:
            found.append(f'{path.name}: name it YYYY-MM-DD-<slug>.md (lower case, digits, hyphens)')
        if not heading:
            found.append(f'{path.name}: the first line must be "## YYYY-MM-DD — <what changed>"')
        if name and heading and name.group(1) != heading.group(1):
            found.append(f'{path.name}: the heading says {heading.group(1)}, the name says {name.group(1)}')
        if len([line for line in lines[1:] if line.strip()]) == 0:
            found.append(f'{path.name}: no body under the heading')
        if any(line.startswith('## ') for line in lines[1:]):
            found.append(f'{path.name}: one entry per file; a second "## " heading was found')
    return found


def added_at(root: Path, path: Path) -> int:
    """Seconds since the epoch of the commit that added the file; uncommitted counts as newest."""
    try:
        out = subprocess.run(['git', '-C', str(root), 'log', '--diff-filter=A', '--format=%ct', '--',
                              str(path.relative_to(root))], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return sys.maxsize
    stamps = [int(s) for s in out.split()]
    return min(stamps) if stamps else sys.maxsize


def folded(root: Path) -> str:
    log = (root / 'CHANGELOG.md').read_text(encoding='utf-8')
    waiting = entries(root)
    if not waiting:
        return log
    order = sorted(waiting, key=lambda p: (p.name[:10], added_at(root, p), p.name), reverse=True)
    text = '\n\n'.join(p.read_text(encoding='utf-8').strip() for p in order) + '\n\n'
    at = log.find('\n## ')
    if at < 0:
        return log.rstrip('\n') + '\n\n' + text.rstrip('\n') + '\n'
    return log[:at + 1] + text + log[at + 1:]


def main(argv: list[str]) -> int:
    args, root = argv[1:], ROOT
    if args[:1] == ['--root'] and len(args) >= 2:
        root, args = Path(args[1]), args[2:]
    command = args[0] if len(args) == 1 else ''
    if command not in ('check', 'show', 'fold'):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    found = problems(root)
    for line in found:
        print(line, file=sys.stderr)
    if found:
        return 1
    if command == 'check':
        print(f'{len(entries(root))} changelog entries waiting, all well formed')
        return 0
    if command == 'show':
        sys.stdout.write(folded(root))
        return 0
    waiting = entries(root)
    (root / 'CHANGELOG.md').write_text(folded(root), encoding='utf-8')
    for path in waiting:
        path.unlink()
    print(f'folded {len(waiting)} entries into CHANGELOG.md')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
