#!/usr/bin/env python3
"""Build a new sealed gateway composition from a live one, a new source commit
and replacement host configuration files.

The live Slice and Obelisk gateways run a *sealed composition*: a directory
holding `gateway.py` (the launcher), `fixed_gateway.py` (the startup profile)
and pinned JSON configuration. `gateway.py` refuses to start unless every
pinned file, every source file and the runtime match their recorded size and
SHA-256, the source checkout is on the exact detached commit, and every file
is read-only, singly linked and owned by the service account.

This tool keeps that contract and makes it repeatable from core source:

    reseal.py --from  <live composition dir>
              --to    <new composition dir>          (must not exist)
              --source <new source checkout>          (detached at --commit, read-only)
              --commit <full sha>
              [--config NAME=PATH ...]                (replace a pinned config file)
              [--launcher PATH]                       (replace gateway.py with a template)

It copies the composition, replaces the named config files, regenerates
`source-files.json` and `provider-files.json` from `git ls-files` at the new
source, points `POLICY['source']`/`POLICY['commit']` (gateway.py) and `SOURCE`
(fixed_gateway.py) at the new checkout, re-pins every hash, and seals the
files 0400.

`--launcher` swaps the launcher itself, for example Slice's plain queued
gateway in place of its EXO coordinator launcher. A `--config` the live
composition lacks is added only when that template pins it. The template's `POLICY = {}`
takes the live launcher's POLICY (source and commit repointed) and its PINS keys
name the files it pins; every one must be in the new composition. It never touches the live composition, never starts anything and
never reads a credential. Verify the result with the launcher's own
`--inspect` before switching the run script to it.

Standard library only; runs on the hosts' /usr/bin/python3 (3.9).
"""
import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path


def sha_and_size(path):
    raw = Path(path).read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def literal(source, name):
    match = re.search(r'^%s = (\{.*\})$' % name, source, re.M)
    if not match:
        raise SystemExit('reseal: %s not found as a one-line literal' % name)
    return match, ast.literal_eval(match.group(1))


def writable(path):
    os.chmod(path, 0o600)


def seal(path, executable=False):
    os.chmod(path, 0o500 if executable else 0o400)


def source_rows(source):
    listed = subprocess.run(['git', '-C', str(source), 'ls-files', '-z'], check=True,
                            capture_output=True).stdout.decode().split('\0')
    rows = []
    for rel in sorted(p for p in listed if p):
        path = source / rel
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise SystemExit('reseal: tracked path is not a regular file: %s' % rel)
        if info.st_mode & 0o222:
            raise SystemExit('reseal: source file is writable (seal the checkout first): %s' % rel)
        if info.st_nlink != 1:
            raise SystemExit('reseal: source file has %d links: %s' % (info.st_nlink, rel))
        size, digest = sha_and_size(path)
        rows.append({'bytes': size, 'path': rel, 'sha256': digest})
    return rows


def repin(path, pins_from):
    text = path.read_text()
    match, pins = literal(text, 'PINS')
    for name in pins:
        size, digest = sha_and_size(pins_from / name)
        pins[name] = {'bytes': size, 'sha256': digest}
    return text[:match.start(1)] + repr(pins) + text[match.end(1):]


def print_policy(gateway):
    _, policy = literal(Path(gateway).read_text(), 'POLICY')
    print(json.dumps({'source': policy['source'], 'commit': policy['commit']}))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--policy'] and len(argv) == 2:
        return print_policy(argv[1])
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--from', dest='src', required=True, type=Path)
    parser.add_argument('--to', dest='dst', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--config', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--launcher', type=Path)
    args = parser.parse_args(argv)

    if not re.fullmatch(r'[0-9a-f]{40}', args.commit):
        raise SystemExit('reseal: --commit must be a full 40-character sha')
    if args.dst.exists():
        raise SystemExit('reseal: %s already exists; compositions are never edited in place' % args.dst)
    head = (args.source / '.git' / 'HEAD').read_text()
    if head != args.commit + '\n':
        raise SystemExit('reseal: %s is not detached at %s' % (args.source, args.commit))
    for required in ('gateway.py', 'fixed_gateway.py', 'source-files.json', 'provider-files.json'):
        if not (args.src / required).is_file():
            raise SystemExit('reseal: %s has no %s' % (args.src, required))

    template, wanted = None, {}
    if args.launcher is not None:
        template = args.launcher.read_text()
        literal(template, 'POLICY')
        _, wanted = literal(template, 'PINS')
        if not wanted:
            raise SystemExit('reseal: launcher template pins nothing')

    replacements = {}
    for item in args.config:
        name, _, path = item.partition('=')
        if not name or '/' in name or not path:
            raise SystemExit('reseal: --config takes NAME=PATH with a bare file name')
        # A config the live composition lacks is added only when the new
        # launcher pins it (a new worker, say); anything else is a typo.
        if not (args.src / name).is_file() and name not in wanted:
            raise SystemExit('reseal: %s is not a file of the live composition' % name)
        json.loads(Path(path).read_text())  # every replaceable config is JSON
        replacements[name] = Path(path)

    rows = source_rows(args.source)

    shutil.copytree(args.src, args.dst, copy_function=shutil.copy2)
    # The live directory is sealed read-only (0500) and copytree copies that
    # mode; open it for the build so an added config can be created, and give
    # it back the live mode once every file is sealed.
    sealed_mode = stat.S_IMODE(args.dst.stat().st_mode)
    os.chmod(args.dst, sealed_mode | 0o700)
    for entry in args.dst.iterdir():
        writable(entry)
    for name, path in replacements.items():
        shutil.copyfile(path, args.dst / name)
    listing = json.dumps(rows, separators=(',', ':'), sort_keys=True)
    for name in ('source-files.json', 'provider-files.json'):
        (args.dst / name).write_text(listing)

    fixed = args.dst / 'fixed_gateway.py'
    text = fixed.read_text()
    text, count = re.subn(r"^SOURCE = Path\('[^']*'\)$", "SOURCE = Path(%r)" % str(args.source), text,
                          flags=re.M)
    if count != 1:
        raise SystemExit('reseal: fixed_gateway.py SOURCE line not found exactly once')
    fixed.write_text(text)
    fixed.write_text(repin(fixed, args.dst))

    gateway = args.dst / 'gateway.py'
    text = gateway.read_text()
    match, policy = literal(text, 'POLICY')
    if template is not None:
        _, wanted = literal(template, 'PINS')
        missing = sorted(name for name in wanted if not (args.dst / name).is_file())
        if missing:
            raise SystemExit('reseal: launcher pins files the composition lacks: %s' % ', '.join(missing))
        text = template
        match, _ = literal(text, 'POLICY')
    policy['source'] = str(args.source)
    policy['commit'] = args.commit
    text = text[:match.start(1)] + repr(policy) + text[match.end(1):]
    gateway.write_text(text)
    gateway.write_text(repin(gateway, args.dst))

    for entry in args.dst.iterdir():
        seal(entry)
    os.chmod(args.dst, sealed_mode)
    print(json.dumps({'composition': str(args.dst), 'source': str(args.source), 'commit': args.commit,
                      'source_files': len(rows), 'replaced': sorted(replacements),
                      'launcher': str(args.launcher) if args.launcher else None,
                      'gateway_sha256': sha_and_size(gateway)[1]}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
