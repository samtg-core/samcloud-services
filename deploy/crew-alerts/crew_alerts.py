#!/usr/bin/env python3
"""crew-alerts: when the crew is in trouble, post it on the plane (task 1812).

On 3 Dec everything that hurt the crew was in the logs hours before anyone saw
it: a compaction loop (4h46m), a lane held by a turn waiting on its own image
job, a reservation held for nobody, six-hour-old calls queued ahead of a new
round. Every watcher lived in a session timer. This one runs from launchd and
posts a comment, and the comment wakes the seat responsible for that record.

Four alerts, each posted once per incident:

  loop    an open session compacts LOOP_COUNT+ times in LOOP_WINDOW and its task
          list (the todo tool's result) does not change          -> ADMIN_TASK
  lane    a call has waited LANE_WAIT+ on a resource with nothing running there;
          a plane lease has waited LANE_WAIT+ behind an idle turn; or a staged
          reservation has had no live call for its model for RESERVATION_AGE
                                                                  -> ADMIN_TASK
  silent  a Hermes seat's open binding had a delivery SILENT_AFTER+ ago and the
          seat has commented nowhere since                        -> CREW_TASK
  drift   a seat's MEMORY.md or USER.md is over its cap, or a memory file holds
          task state                                              -> ADMIN_TASK

Alerts, not clocks: nothing here ends, releases or restarts anything. The post
names what was seen and its evidence; the woken seat looks and decides.

    crew_alerts.py                    one pass: detect, post new incidents, save state
    crew_alerts.py --dry-run          the same, printing instead of posting
    crew_alerts.py --at 2026-12-03T08:30:00Z --only loop --seat hermes-samcloud
                                      replay one moment (the post says it is a replay)
    crew_alerts.py --only drift --seat hermes-producer --memory-file PATH
    crew_alerts.py --only silent --binding hermes-producer:2615:2026-12-03T08:16:00Z --at …

Reads: each seat's agent.log and state.db over the mesh (probe.py, read-only),
the queue journals through queue-watch's reader, and the plane (bindings and
comments) with READ_HDR. Posts with POST_HDR, the crew-alerts identity's own
header file; never a seat's.
"""
import argparse
import base64
import calendar
import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PLANE = os.environ.get('CREW_ALERTS_PLANE', 'https://cloud.samtg.xyz/api/v1')
READ_HDR = os.path.expanduser(os.environ.get('CREW_ALERTS_READ_HDR', '~/.samcloud/token.hdr'))
POST_HDR = os.path.expanduser(os.environ.get('CREW_ALERTS_POST_HDR', '~/.config/crew-alerts/token.hdr'))
STATE = os.path.expanduser(os.environ.get('CREW_ALERTS_STATE', '~/.local/state/crew-alerts/state.json'))
ADMIN_TASK = int(os.environ.get('CREW_ALERTS_ADMIN_TASK', '1803'))
CREW_TASK = int(os.environ.get('CREW_ALERTS_CREW_TASK', '1804'))

LOOP_COUNT, LOOP_WINDOW = 3, 1800
LANE_WAIT = 1800
# A working turn spends most of its time in tools between calls, holding the lane
# with nothing running: that is the contract, never the fault. A turn waiting on
# its own job, or a dead client, stays idle; a working one calls again within
# minutes. Both lane rules need the holder idle this long (claude-producer, c7301).
HOLDER_IDLE = 600
RESERVATION_AGE = 600
SILENT_AFTER, SILENT_LOOKBACK = 7200, 6 * 3600
CLEAR_AFTER = 1800          # an incident absent this long may post again if it recurs
HOSTS = ('obelisk', 'slice', 'wafer')

# How each seat is reached: the mesh device, or a container behind slice-containers.
SEATS = {
    'hermes-samcloud': {'device': 'cont-hermes-samcloud'},
    'hermes-producer': {'device': 'cont-hermes-producer'},
    'hermes-obelisk': {'device': 'cont-hermes-obelisk'},
    'hermes-creative': {'device': 'slice-containers', 'container': 'cont-hermes-creative',
                        'docker_host': 'unix:///Users/claude-containers/.colima/cc/docker.sock'},
}


def stamp(t):
    return time.strftime('%d %b %H:%M UTC', time.gmtime(t))


def parse_time(text):
    text = text.strip().replace('Z', '+00:00')
    if 'T' not in text and ' ' in text:
        text = text.replace(' ', 'T')
    value = datetime.datetime.fromisoformat(text)
    if value.tzinfo is None:
        value = value.replace(tzinfo=datetime.timezone.utc)
    return value.timestamp()


# ---- reading -----------------------------------------------------------------

def mesh(device, command):
    done = subprocess.run(['ssh', 'samcloud', '%s -- bash -lc \'%s\'' % (device, command)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    return '\n'.join(l for l in done.stdout.replace('\r', '').splitlines()
                     if not l.startswith('Connecting') and not l.endswith('closed.'))


def probe(seat, at, window, memory_file=None):
    spec = SEATS[seat]
    script = base64.b64encode(open(os.path.join(HERE, 'probe.py'), 'rb').read()).decode()
    args = base64.b64encode(json.dumps({'at': at, 'window': window, 'memory_file': memory_file}).encode()).decode()
    run = 'python3 - "$(echo %s | base64 -d)"' % args
    if 'container' in spec:
        run = ('DOCKER_HOST=%s /opt/homebrew/bin/docker exec -i -u agent -w /home/agent %s python3 - '
               '"$(echo %s | base64 -d)"' % (spec['docker_host'], spec['container'], args))
    out = mesh(spec['device'], 'echo %s | base64 -d | %s' % (script, run))
    lines = [l for l in out.splitlines() if l.startswith('{')]
    if not lines:
        raise RuntimeError('%s: probe gave no answer: %s' % (seat, out[-300:]))
    return json.loads(lines[-1])


def plane_get(path, hdr=READ_HDR):
    name, _, value = open(hdr).read().strip().partition(':')
    request = urllib.request.Request(PLANE + path, headers={name.strip(): value.strip()})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return json.load(reply)


def queue_watch():
    spec = importlib.util.spec_from_file_location('queue_watch', os.path.join(HERE, '..', 'queue-watch.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- deciding (pure: each takes what was read and returns incidents) -----------

def incident(kind, key, task, title, lines, at):
    return {'kind': kind, 'key': '%s:%s' % (kind, key), 'task': task, 'title': title,
            'lines': lines, 'at': at}


def loop_incidents(seat, facts, at):
    out = []
    for s in facts.get('sessions', []):
        if not s['open'] or len(s['compactions']) < LOOP_COUNT or s['todo_changed']:
            continue
        times = ', '.join(time.strftime('%H:%M', time.gmtime(t)) for t in s['compactions'])
        todo = ('its last task-list write was %s and it has not changed since' % stamp(s['last_todo_at'])
                if s['last_todo_at'] else 'it has written no task list')
        out.append(incident('loop', '%s:%s' % (seat, s['session']), ADMIN_TASK,
                            '%s may be in a compaction loop' % seat, [
                                'Session `%s` compacted %d times in the %d minutes to %s: %s UTC.' % (
                                    s['session'], len(s['compactions']), LOOP_WINDOW // 60, stamp(at), times),
                                'Task list: %s.' % todo,
                                'Read the session before acting: a long legitimate job can compact often too.'],
                            at))
    return out


def long_idle(grant, at):
    return bool(grant.get('idle_since')) and at - grant['idle_since'] >= HOLDER_IDLE


def lane_incidents(host, data, leases, at):
    out, grants = [], data.get('grants', [])
    resources = sorted({g['resource'] for g in grants})
    for resource in resources:
        here = [g for g in grants if g['resource'] == resource]
        running = [g for g in here if g['state'] == 'granted' and g.get('active_execution')]
        waiting = [g for g in here if g['state'] == 'queued' and g.get('oldest_queued')
                   and at - g['oldest_queued'] >= LANE_WAIT]
        if running or not waiting:
            continue
        holders = [g for g in here if g['state'] in ('granted', 'uncertain')]
        # Stuck: no holder, an uncertain holder, or every holder idle HOLDER_IDLE+.
        if holders and not any(h['state'] == 'uncertain' for h in holders) and not all(
                long_idle(h, at) for h in holders):
            continue
        oldest = min(waiting, key=lambda g: g['oldest_queued'])
        held = ['%s holds it with grant `%s` (%s), %s' % (
            h['owner'], h['id'][:8], h['state'],
            'idle since %s' % stamp(h['idle_since']) if h.get('idle_since') else 'no call running')
            for h in holders] or ['No grant holds it, and nothing runs.']
        out.append(incident('lane', '%s:%s' % (resource, ','.join(sorted(h['id'] for h in holders)) or 'none'),
                            ADMIN_TASK, 'A call has waited %d+ minutes on %s with nothing running' % (
                                LANE_WAIT // 60, resource), held + [
                                '%d grant(s) have calls waiting; the oldest is %s\'s (`%s`), queued %s.' % (
                                    len(waiting), oldest['owner'], oldest['id'][:8], stamp(oldest['oldest_queued'])),
                                'Check the holder\'s client and what it is waiting for before acting '
                                '(`deploy/queue-watch.py %s`).' % host], at))
    for resource, rows in leases.items():
        idle = [g for g in grants if g['resource'] == resource and g['state'] == 'granted'
                and g.get('lifetime') == 'work_session' and not g.get('active_execution')
                and long_idle(g, at)]
        for lease in rows:
            queued_at = lease.get('created_at')
            if lease.get('status') != 'queued' or not idle or not queued_at:
                continue
            if at - parse_time(queued_at) < LANE_WAIT:
                continue
            out.append(incident('lane', 'lease:%s' % lease['id'], ADMIN_TASK,
                                'A %s lease has waited %d+ minutes behind an idle turn on %s' % (
                                    lease.get('service_id'), LANE_WAIT // 60, resource), [
                                    'Lease `%s` (%s MB) queued %s.' % (lease['id'], lease.get('memory_mb'),
                                                                       stamp(parse_time(queued_at))),
                                    'Idle holder: ' + '; '.join('%s `%s` idle since %s' % (
                                        g['owner'], g['id'][:8], stamp(g['idle_since'])) for g in idle) + '.',
                                    'If the turn is waiting on this very lease, neither can move.'], at))
    for r in data.get('reservations', []):
        staged_at = parse_time(r['expires_at']) - r['ttl_seconds'] if r.get('expires_at') else None
        if r.get('live_calls') or staged_at is None or at - staged_at < RESERVATION_AGE:
            continue
        out.append(incident('lane', 'reservation:%s' % r['lease_id'], ADMIN_TASK,
                            'A staged reservation on %s holds %s MB for a model nobody is calling' % (
                                r['resource'], r['memory_mb']), [
                                'Model `%s`, lease `%s`, state `%s`, staged %s; no queued or running call '
                                'for that model.' % (r['model'], r['lease_id'], r['state'], stamp(staged_at)),
                                'Check whether the lease is still active (`sc-lease status %s`) before '
                                'releasing it.' % r['lease_id']], at))
    return out


def silent_incidents(bindings, comments_since, at):
    out = []
    for b in bindings:
        delivered = parse_time(b['last_delivery_at'])
        if not SILENT_AFTER <= at - delivered <= SILENT_LOOKBACK:
            continue
        if b.get('thread_open') is False:
            continue
        posts = [c for c in comments_since(b['identity'], delivered) if parse_time(c['created_at']) <= at]
        if posts:
            continue
        out.append(incident('silent', '%s:%s:%s' % (b['identity'], b['thread_id'], b['last_delivery_at']),
                            CREW_TASK, '%s has been silent for %d+ hours after a delivery' % (
                                b['identity'], SILENT_AFTER // 3600), [
                                'Its binding on thread %s (%s #%s) last got a delivery at %s; it has '
                                'commented nowhere since.' % (b['thread_id'], b.get('kind'), b.get('object_id'),
                                                             stamp(delivered)),
                                'Its holder: %s pid %s on %s.' % (b.get('holder'), b.get('pid'), b.get('host')),
                                'A queued call, a long job or a message that asked nothing can each explain '
                                'it; the queue and the session say which.'], at))
    return out


def drift_incidents(seat, facts, at):
    out, mem = [], facts.get('memory', {})
    for f in mem.get('files', []):
        if f.get('cap') and f['chars'] > f['cap']:
            out.append(incident('drift', '%s:cap:%s:%s' % (seat, f['name'], f['sha']), ADMIN_TASK,
                                '%s\'s %s is over its cap' % (seat, f['name']), [
                                    '`%s`: %d characters against a cap of %d.' % (f['path'], f['chars'], f['cap'])],
                                at))
    hits = mem.get('task_state', [])
    if hits:
        digest = hashlib.sha256(json.dumps(hits).encode()).hexdigest()[:12]
        out.append(incident('drift', '%s:task:%s' % (seat, digest), ADMIN_TASK,
                            '%s\'s memory holds task state' % seat,
                            ['%d line(s) name a record next to a state word:' % len(hits)] +
                            ['- %s:%d: %s' % (h['file'], h['line'], h['text']) for h in hits[:8]] +
                            ['Task state belongs on the task, not in memory.'], at))
    return out


# ---- posting once per incident ------------------------------------------------

def load_state():
    try:
        return json.load(open(STATE))
    except (OSError, ValueError):
        return {}


def save_state(state):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + '.tmp'
    with open(tmp, 'w') as stream:
        json.dump(state, stream, indent=1)
    os.replace(tmp, STATE)


def new_incidents(found, state, now, scope):
    """The incidents to post now, and the next state. Only kinds in `scope` age out."""
    fresh, keys = [], {i['key'] for i in found}
    for i in found:
        seen = state.get(i['key'])
        if seen is None:
            fresh.append(i)
            state[i['key']] = {'first_seen': now, 'last_seen': now}
        else:
            seen['last_seen'] = now
    for key in list(state):
        if key.split(':', 1)[0] in scope and key not in keys and now - state[key]['last_seen'] >= CLEAR_AFTER:
            del state[key]
    return fresh, state


def body(i, replay):
    head = '**crew-alerts: %s.**' % i['title']
    if replay:
        head += ' *(Replay %s: a test of this alert on a recorded case, not a current incident.)*' % replay
    return '\n\n'.join([head, '\n'.join(i['lines']),
                        'An alert, not an action: nothing was ended, released or restarted. '
                        'Posted once per incident by crew-alerts (task 1812).'])


def post(i, replay):
    name, _, value = open(POST_HDR).read().strip().partition(':')
    data = json.dumps({'body': body(i, replay)}).encode()
    request = urllib.request.Request('%s/tasks/%d/comments' % (PLANE, i['task']), data=data,
                                     headers={name.strip(): value.strip(), 'Content-Type': 'application/json'},
                                     method='POST')
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply).get('id')


# ---- one pass -----------------------------------------------------------------

def gather(args, at):
    found, errors = [], []
    seats = [args.seat] if args.seat else list(SEATS)
    if {'loop', 'drift'} & args.only:
        for seat in seats:
            try:
                facts = probe(seat, at, LOOP_WINDOW, args.memory_file)
            except Exception as error:
                errors.append('%s: %s' % (seat, error))
                continue
            if 'loop' in args.only:
                found += loop_incidents(seat, facts, at)
            if 'drift' in args.only:
                found += drift_incidents(seat, facts, at)
    if 'lane' in args.only:
        qw = queue_watch()
        for host in HOSTS:
            try:
                env = qw.host_env(host)
                data, queue = qw.fetch(env)
                resources = sorted(set(queue['models'].values()))
                found += lane_incidents(host, data, {r: qw.plane_leases(r) for r in resources}, at)
            except (Exception, SystemExit) as error:
                errors.append('%s: %s' % (host, error))
    if 'silent' in args.only:
        if args.binding:
            identity, thread, delivered = args.binding.split(':', 2)
            bindings = [{'identity': identity, 'thread_id': int(thread), 'last_delivery_at': delivered,
                         'kind': 'replay', 'object_id': '-', 'holder': '-', 'pid': '-', 'host': '-'}]
        else:
            rows = plane_get('/wake/threads?all=true')
            rows = rows.get('threads', []) if isinstance(rows, dict) else rows
            bindings = [b for b in rows if b.get('identity') in seats and b.get('state') == 'open'
                        and b.get('last_delivery_at')]
            for b in bindings:
                if SILENT_AFTER <= at - parse_time(b['last_delivery_at']) <= SILENT_LOOKBACK:
                    b['thread_open'] = plane_get('/threads/%d' % b['thread_id']).get('state') == 'open'

        def comments_since(identity, since):
            q = urllib.parse.urlencode({'author': identity, 'since': time.strftime(
                '%Y-%m-%d %H:%M:%S', time.gmtime(since))})
            return plane_get('/comments?' + q).get('comments', [])
        found += silent_incidents(bindings, comments_since, at)
    return found, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--at', help='replay this moment (ISO, UTC); the post says it is a replay')
    parser.add_argument('--only', default='loop,lane,silent,drift')
    parser.add_argument('--seat', choices=sorted(SEATS))
    parser.add_argument('--memory-file', help='replay drift against this file on the seat')
    parser.add_argument('--binding', help='replay silent: identity:thread:delivered-at')
    args = parser.parse_args(argv)
    args.only = set(args.only.split(','))
    now = time.time()
    replay = ('as of %s' % stamp(parse_time(args.at)) if args.at else
              'against %s' % args.memory_file if args.memory_file else
              'of the binding %s' % args.binding if args.binding else '')
    at = parse_time(args.at) if args.at else now
    found, errors = gather(args, at)
    for line in errors:
        print('crew-alerts: could not read %s' % line, file=sys.stderr)
    state = load_state()
    if replay:
        fresh = [i for i in found if ('replay:' + i['key']) not in state]
    else:
        # A kind whose read failed keeps its incidents: unread is not cleared.
        scope = args.only - {e.split(':', 1)[0] for e in errors}
        fresh, state = new_incidents(found, state, now, scope)
    for i in fresh:
        if args.dry_run:
            print('--- would post on task %d (%s)\n%s\n' % (i['task'], i['key'], body(i, replay)))
            continue
        try:
            comment = post(i, replay)
        except (OSError, urllib.error.URLError) as error:
            print('crew-alerts: post failed for %s: %s' % (i['key'], error), file=sys.stderr)
            state.pop(i['key'], None)        # try again next pass
            continue
        print('posted %s on task %d: comment %s' % (i['key'], i['task'], comment))
        if replay:
            state['replay:' + i['key']] = {'first_seen': now, 'last_seen': now}
    if not args.dry_run:
        save_state(state)
    print('crew-alerts %s: %d incident(s) seen, %d new%s' % (
        stamp(now), len(found), len(fresh), '; read errors: %d' % len(errors) if errors else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
