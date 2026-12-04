#!/usr/bin/env python3
"""Did each agent turn keep its model across tool calls and compaction? (#1192)

The queue's contract (docs 429, 768): a conversation grant holds a model for
the whole turn. The turn runs inference, a tool, inference, compaction if it
needs it, and only then ends. Between those calls the model stays resident
and the physical lease stays charged. A call from another conversation, for
another model, waits until the turn ends.

This report checks that contract against what happened. Each gap is one
follow-up call B after a call A on the same work_session grant, where B
carries A's tool results. Three questions are asked of each gap:

  grant held     did the grant stay granted from A's end to B's start? The
                 alternative is being requeued (capacity_changed, yield, ...).
  no intruder    did any call from another grant start running on the same
                 resource inside the gap? A call that names this grant as
                 its dependency parent (compaction, vision) does not count.
  same lease     was a physical lease of the gateway, sized for this model,
                 charged without interruption from A's start to B's start?

A gap that passes all three is HELD. Anything else is LOST, with the reason.
B's queue wait is reported for both kinds.

Usage, from a working checkout (it reads deploy/hosts/<host>/host.env):

    deploy/turn-hold-report.py obelisk --since 2026-12-01T00:00
    deploy/turn-hold-report.py slice --since 2026-11-20 --until 2026-11-27 --gaps

The journal is read on the host, read-only, by this same file in --extract
mode (stdlib, Python 3.9). Plane leases are read with your own token header
file. Nothing is written anywhere.
"""
import argparse
import base64
import bisect
import collections
import datetime as dt
import json
import os
import re
import sqlite3
import subprocess
import sys
import urllib.request

PLANE = 'https://cloud.samtg.xyz/api/v1'


# ---- host side -------------------------------------------------------------

def extract(journal, since, until):
    db = sqlite3.connect('file:%s?mode=ro' % journal, uri=True, timeout=60)
    out = {'grants': {}, 'executions': [], 'grant_events': [], 'parents': {}}
    for row in db.execute(
            'select id, owner, resource, model, lifetime, created from grants where updated >= ? and created <= ?',
            (since, until)):
        out['grants'][row[0]] = dict(zip(('id', 'owner', 'resource', 'model', 'lifetime', 'created'), row))
    lifecycle = collections.defaultdict(dict)
    for eid, state, at in db.execute(
            'select execution_id, state, at from execution_lifecycle where at >= ? and at <= ? order by seq',
            (since - 3600, until + 3600)):
        lifecycle[eid].setdefault(state, at)
    for eid, gid, request, created, yields in db.execute(
            'select id, grant_id, request, created, yield_grant_keys from executions where created >= ? and created <= ?',
            (since, until)):
        roles = ''
        try:
            messages = (json.loads(request).get('body') or {}).get('messages') or []
            roles = ''.join(str(m.get('role', '?'))[:1] for m in messages if isinstance(m, dict))[-4:]
        except (ValueError, AttributeError):
            pass
        life = lifecycle.get(eid, {})
        ends = [life[s] for s in ('complete', 'failed', 'cancelled') if s in life]
        out['executions'].append({'id': eid, 'grant': gid, 'created': created, 'run': life.get('running'),
                                  'end': min(ends) if ends else None, 'roles': roles,
                                  'yields': json.loads(yields or '[]')})
    for gid, at, state, reason in db.execute(
            "select grant_id, at, state, reason from metadata_events where kind = 'grant' and at >= ? and at <= ?",
            (since, until + 3600)):
        out['grant_events'].append((gid, at, state, reason))
    for eid, parent in db.execute('select execution_id, parent_grant_id from dependency_continuations'):
        out['parents'][eid] = parent
    json.dump(out, sys.stdout, separators=(',', ':'))


# ---- operator side ---------------------------------------------------------

def host_env(host):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hosts', host, 'host.env')
    env = {}
    for line in open(path):
        match = re.match(r'^([A-Z_]+)=("?)(.*)\2$', line.strip())
        if match:
            env[match.group(1)] = match.group(3)
    return env


def remote(device, command):
    done = subprocess.run(['ssh', 'samcloud', '%s -- bash -lc \'%s\'' % (device, command)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True)
    lines = [l for l in done.stdout.replace('\r', '').splitlines()
             if not l.startswith('Connecting') and not l.endswith('closed.')]
    return '\n'.join(lines)


def journal_path(env):
    """The queue journal named by the live composition's queue.json."""
    run = remote(env['DEVICE'], 'grep -E "^exec .*/gateway.py --serve" %s' % env['RUN_SCRIPT'])
    match = re.search(r'(/\S+)/gateway\.py', run)
    if not match:
        raise SystemExit('turn-hold: no sealed gateway exec line in %s' % env['RUN_SCRIPT'])
    queue = json.loads(remote(env['DEVICE'], 'cat %s/queue.json' % match.group(1)))
    return queue['journal'], queue


def fetch_journal(env, since, until):
    journal, queue = journal_path(env)
    me = open(os.path.abspath(__file__), 'rb').read()
    payload = base64.b64encode(me).decode()
    target = '/tmp/turn-hold-report.py'
    remote(env['DEVICE'], 'rm -f %s.b64' % target)
    for start in range(0, len(payload), 100000):  # argument-sized chunks; no stdin over the mesh
        remote(env['DEVICE'], 'printf %%s %s >> %s.b64' % (payload[start:start + 100000], target))
    raw = remote(env['DEVICE'], 'base64 -d < {0}.b64 > {0} && /usr/bin/python3 -I {0} --extract {1} {2} {3}'.format(
        target, journal, since, until))
    try:
        return json.loads(raw), queue
    except ValueError:
        raise SystemExit('turn-hold: extract failed on %s: %s' % (env['DEVICE'], raw[-500:]))


def plane_leases(resource):
    header = open(os.path.expanduser('~/.samcloud/token.hdr')).read().strip()
    name, _, value = header.partition(':')
    request = urllib.request.Request(PLANE + '/leases?resource_id=' + resource, headers={name.strip(): value.strip()})
    rows = json.load(urllib.request.urlopen(request, timeout=120))
    return [r for r in rows if r['resource_id'] == resource]


def ts(value):
    return dt.datetime.fromisoformat(value).timestamp() if value else None


def stamp(value):
    return dt.datetime.fromtimestamp(value, dt.timezone.utc).strftime('%m-%d %H:%M:%S') if value else '-'


def covering_lease(leases, service, memory_mb, start, until):
    """A gateway lease sized for the model, granted by `start` and not released before `until`."""
    for lease in leases:
        if lease['service_id'] != service or lease['memory_mb'] not in memory_mb:
            continue
        granted, released = ts(lease['granted_at']), ts(lease['released_at'])
        if granted is not None and granted <= start and (released is None or released >= until):
            return lease['id']
    return None


def classify(data, leases, service, sizes):
    grants = data['grants']
    events = collections.defaultdict(list)
    for gid, at, state, reason in data['grant_events']:
        events[gid].append((at, state, reason))
    by_grant = collections.defaultdict(list)
    runs = []
    for e in data['executions']:
        by_grant[e['grant']].append(e)
        if e['run']:
            runs.append((e['run'], e))
    runs.sort(key=lambda r: r[0])
    run_times = [r[0] for r in runs]
    gaps = []
    for gid, executions in by_grant.items():
        grant = grants.get(gid)
        if not grant or grant['lifetime'] != 'work_session':
            continue
        executions.sort(key=lambda e: e['created'])
        for a, b in zip(executions, executions[1:]):
            if not (a['end'] and a['run'] and b['run']) or not b['roles'].endswith('t'):
                continue  # B starts a new turn (its last message is the user's) or never ran
            requeued = [(at, reason) for at, state, reason in events[gid]
                        if a['end'] <= at <= b['run'] and state == 'queued'
                        and reason not in ('dependency_wait', 'dependency_return')]  # its own child's turn
            intruders = []
            for at, other in runs[bisect.bisect_left(run_times, a['end']):bisect.bisect_right(run_times, b['run'])]:
                og = grants.get(other['grant'])
                if other['grant'] == gid or not og or og['resource'] != grant['resource']:
                    continue
                if data['parents'].get(other['id']) == gid or gid in other['yields']:
                    continue  # this turn's own compaction or vision child
                intruders.append('%s/%s' % (og['owner'], og['model']))
            sized = {m for m in (sizes['reservation'].get(grant['model']), sizes['cold'].get(grant['model'])) if m}
            if grant['model'] in sizes['exclusive']:
                sized.add(None)  # an exclusive lease charges the whole resource and carries no size
            lease = covering_lease(leases, service, sized, a['run'], b['run']) if sized else None
            reasons = []
            if requeued:
                reasons.append('requeued:%s' % (requeued[0][1] or '-'))
            if intruders:
                reasons.append('intruder:%s' % intruders[0])
            if sized and not lease:
                reasons.append('lease-changed')
            gaps.append({'owner': grant['owner'], 'model': grant['model'], 'grant': gid,
                         'a_end': a['end'], 'b_run': b['run'], 'gap_s': b['created'] - a['end'],
                         'wait_s': b['run'] - b['created'], 'lease': lease, 'checked_lease': bool(sized),
                         'held': not reasons, 'reasons': reasons})
    return gaps


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else 0.0


def report(host, gaps, show_gaps):
    print('turn-hold %s: %d follow-up calls inside turns' % (host, len(gaps)))
    rows = collections.defaultdict(list)
    for g in gaps:
        rows[(g['owner'], g['model'])].append(g)
    print('%-28s %-40s %6s %6s %8s %8s  %s' % ('owner', 'model', 'gaps', 'held', 'wait p50', 'wait max', 'lost because'))
    for (owner, model), group in sorted(rows.items()):
        held = sum(g['held'] for g in group)
        waits = [g['wait_s'] for g in group]
        why = collections.Counter(r.split(':')[0] for g in group for r in g['reasons'])
        print('%-28s %-40s %6d %5d%% %7.1fs %7.0fs  %s' % (
            owner[:28], model[:40], len(group), 100 * held // len(group), median(waits), max(waits),
            ', '.join('%s %d' % kv for kv in why.most_common()) or '-'))
    unchecked = sum(not g['checked_lease'] for g in gaps)
    if unchecked:
        print('(%d gaps had no reservation size for their model, so the physical lease was not checked)' % unchecked)
    if show_gaps:
        for g in sorted(gaps, key=lambda g: g['a_end']):
            if not g['held']:
                print('  LOST %s -> %s %-24s %-28s wait %6.1fs  %s' % (
                    stamp(g['a_end']), stamp(g['b_run']), g['owner'][:24], g['model'][:28], g['wait_s'],
                    ' '.join(g['reasons'])))


def when(text):
    value = dt.datetime.fromisoformat(text)
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.timestamp()


def main():
    if sys.argv[1:2] == ['--extract']:
        return extract(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('host')
    parser.add_argument('--since', required=True, help='UTC, e.g. 2026-12-01T00:00')
    parser.add_argument('--until', default=None)
    parser.add_argument('--gaps', action='store_true', help='list every lost gap')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    env = host_env(args.host)
    since = when(args.since)
    until = when(args.until) if args.until else dt.datetime.now(dt.timezone.utc).timestamp()
    data, queue = fetch_journal(env, since, until)
    resources = {g['resource'] for g in data['grants'].values()}
    leases = [lease for resource in sorted(resources) for lease in plane_leases(resource)]
    service = env['DEVICE'] + '/model-service'
    gaps = classify(data, leases, service, {'reservation': queue.get('reservation_mb', {}),
                                            'cold': queue.get('cold_load_mb', {}),
                                            'exclusive': set(queue.get('exclusive_models', []))})
    if args.json:
        json.dump(gaps, sys.stdout, indent=1)
        return
    report(args.host, gaps, args.gaps)


if __name__ == '__main__':
    main()
