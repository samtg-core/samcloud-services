#!/usr/bin/env python3
"""What is the queue waiting on right now? A report, never an action (#1206).

With no clock on work in use (Sam, ticket 1206, 2 Dec 2026), a turn keeps its
place until it calls again, yields or is released. A genuine wait is fine. A
deadlock is not, and with no timer to break it, it must be seen as soon as it
forms rather than after it has cost anyone time. This report reads the current
state and names three things:

  UNCERTAIN   a grant whose last execution's outcome is unknown. The gateway
              fails closed, so nothing else runs on that resource until it is
              recovered (the Wafer case on 1 Dec, execution 355f0ec7).
  BEHIND IDLE a plane lease from another service is queued on a resource while
              a conversation turn holds it with nothing running. Either that
              turn is in an ordinary tool round (the lease waits for the turn,
              which is the contract) or its tool is waiting on that very lease
              (a wait cycle: neither can move). The report names both sides so
              a reader can tell which.
  PARKED      a turn parked on its own job (external_wait). Informational: it
              gave the device to services and kept its place.
  WAITING     another conversation's call queued while a turn holds the
              resource idle. Informational: a tool round is the contract. A
              long idle age with no client left (a crashed holder) is the case
              release-on-exit hands back; this names it so it can be checked.

Nothing is released, yielded or written. Exit status is 1 when UNCERTAIN or
BEHIND IDLE is present, so a loop can stop and post.

Usage, from a working checkout (it reads deploy/hosts/<host>/host.env):

    deploy/queue-watch.py obelisk
    deploy/queue-watch.py slice --json

The journal is read on the host, read-only, by this file in --extract mode
(stdlib, Python 3.9). Plane leases are read with your own token header file.
"""
import argparse
import base64
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request

PLANE = 'https://cloud.samtg.xyz/api/v1'


def extract(journal):
    db = sqlite3.connect('file:%s?mode=ro' % journal, uri=True, timeout=60)
    db.row_factory = sqlite3.Row
    grants = [dict(r) for r in db.execute(
        """SELECT id, owner, resource, model, state, lifetime, handoff_reason, idle_since,
                  active_execution, release_requested, yield_requested, queue_order, updated
           FROM grants WHERE state IN ('granted', 'queued', 'uncertain')""")]
    queued = {r[0]: (r[1], r[2]) for r in db.execute(
        "SELECT grant_id, COUNT(*), MIN(created) FROM executions WHERE state='queued' GROUP BY grant_id")}
    for g in grants:
        g['queued_calls'], g['oldest_queued'] = queued.get(g['id'], (0, None))
    # The gateway's staged reservations, kept beside the journal: a reservation
    # still held for a model nobody is calling holds its memory (3 Dec, qwen3.8).
    reservations = []
    staged = os.path.join(os.path.dirname(journal), 'initial-reservations.sqlite')
    if os.path.exists(staged):
        sdb = sqlite3.connect('file:%s?mode=ro' % staged, uri=True, timeout=60)
        sdb.row_factory = sqlite3.Row
        reservations = [dict(r) for r in sdb.execute(
            "SELECT model, resource, memory_mb, ttl_seconds, state, lease_id, expires_at "
            "FROM initial_reservations WHERE state IN ('queued', 'reserved')")]
    demand = {r[0]: r[1] for r in db.execute(
        "SELECT g.model, COUNT(*) FROM executions e JOIN grants g ON g.id = e.grant_id "
        "WHERE e.state IN ('queued', 'running') GROUP BY g.model")}
    for r in reservations:
        r['live_calls'] = demand.get(r['model'], 0)
    return {'now': time.time(), 'grants': grants, 'reservations': reservations}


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
    return '\n'.join(l for l in done.stdout.replace('\r', '').splitlines()
                     if not l.startswith('Connecting') and not l.endswith('closed.'))


def fetch(env):
    run = remote(env['DEVICE'], 'grep -E "^exec .*/gateway.py --serve" %s' % env['RUN_SCRIPT'])
    match = re.search(r'(/\S+)/gateway\.py', run)
    if not match:
        raise SystemExit('queue-watch: no sealed gateway exec line in %s' % env['RUN_SCRIPT'])
    queue = json.loads(remote(env['DEVICE'], 'cat %s/queue.json' % match.group(1)))
    payload = base64.b64encode(open(os.path.abspath(__file__), 'rb').read()).decode()
    target = '/tmp/queue-watch.py'
    remote(env['DEVICE'], 'rm -f %s.b64' % target)
    for start in range(0, len(payload), 100000):  # argument-sized chunks; no stdin over the mesh
        remote(env['DEVICE'], 'printf %%s %s >> %s.b64' % (payload[start:start + 100000], target))
    raw = remote(env['DEVICE'], 'base64 -d < {0}.b64 > {0} && /usr/bin/python3 -I {0} --extract {1}'.format(
        target, queue['journal']))
    try:
        return json.loads(raw), queue
    except ValueError:
        raise SystemExit('queue-watch: extract failed on %s: %s' % (env['DEVICE'], raw[-500:]))


def plane_leases(resource):
    header = open(os.path.expanduser('~/.samcloud/token.hdr')).read().strip()
    name, _, value = header.partition(':')
    request = urllib.request.Request(PLANE + '/leases?resource_id=' + resource,
                                     headers={name.strip(): value.strip()})
    return [r for r in json.load(urllib.request.urlopen(request, timeout=120))
            if r.get('resource_id') == resource]


def findings(data, leases_by_resource, gateway_service):
    now, out = data['now'], []
    for g in data['grants']:
        if g['state'] == 'uncertain':
            out.append({'kind': 'UNCERTAIN', 'resource': g['resource'], 'grant': g['id'],
                        'owner': g['owner'], 'model': g['model'], 'since': g['updated']})
        if g['state'] == 'queued' and g['handoff_reason'] == 'external_wait' and not g['release_requested']:
            out.append({'kind': 'PARKED', 'resource': g['resource'], 'grant': g['id'],
                        'owner': g['owner'], 'model': g['model'], 'since': g['idle_since']})
    for g in data['grants']:
        if g['state'] != 'queued' or not g['queued_calls']:
            continue
        for h in data['grants']:
            if (h['resource'] == g['resource'] and h['state'] == 'granted'
                    and h['lifetime'] == 'work_session' and not h['active_execution']
                    and not h['release_requested'] and h['handoff_reason'] != 'external_wait'):
                out.append({'kind': 'WAITING', 'resource': g['resource'], 'grant': h['id'],
                            'owner': h['owner'], 'model': h['model'], 'since': h['idle_since'],
                            'waiter': g['id'], 'waiter_owner': g['owner'], 'waiter_model': g['model']})
    for resource, leases in leases_by_resource.items():
        waiting = [l for l in leases if l.get('status') == 'queued'
                   and l.get('service_id') != gateway_service]
        holders = [g for g in data['grants'] if g['resource'] == resource and g['state'] == 'granted'
                   and g['lifetime'] == 'work_session' and not g['active_execution']
                   and not g['release_requested'] and not g['yield_requested']
                   and g['handoff_reason'] != 'external_wait']
        for lease in waiting:
            for g in holders:
                out.append({'kind': 'BEHIND IDLE', 'resource': resource, 'grant': g['id'],
                            'owner': g['owner'], 'model': g['model'], 'since': g['idle_since'],
                            'lease': lease.get('id'), 'lease_service': lease.get('service_id'),
                            'lease_memory_mb': lease.get('memory_mb'),
                            'lease_queued_at': lease.get('created_at')})
    return now, out


def stamp(value):
    if value is None:
        return '-'
    return time.strftime('%d %b %H:%M:%S UTC', time.gmtime(value))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--extract':
        print(json.dumps(extract(sys.argv[2])))
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('host')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    env = host_env(args.host)
    data, queue = fetch(env)
    resources = sorted(set(queue['models'].values()))
    gateway_service = env.get('SERVICE_ID') or '%s/model-service' % env['DEVICE']
    now, found = findings(data, {r: plane_leases(r) for r in resources}, gateway_service)
    if args.json:
        print(json.dumps({'host': args.host, 'at': now, 'findings': found}, indent=1))
    else:
        print('queue-watch %s at %s: %d open grants' % (args.host, stamp(now), len(data['grants'])))
        for f in sorted(found, key=lambda f: (f['kind'], f['resource'])):
            line = '%-11s %s  %s  grant %s (%s)  since %s' % (
                f['kind'], f['resource'], f['owner'], f['grant'][:8], f['model'], stamp(f['since']))
            if f['kind'] == 'BEHIND IDLE':
                line += '  <- lease %s from %s, %s MB, queued %s' % (
                    f['lease'], f['lease_service'], f['lease_memory_mb'], f['lease_queued_at'])
            if f['kind'] == 'WAITING':
                line += '  <- %s (%s) waits, grant %s' % (f['waiter_owner'], f['waiter_model'], f['waiter'][:8])
            print(line)
    return 1 if any(f['kind'] in ('UNCERTAIN', 'BEHIND IDLE') for f in found) else 0


if __name__ == '__main__':
    sys.exit(main())
