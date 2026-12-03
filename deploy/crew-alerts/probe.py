"""crew-alerts seat probe: what a Hermes seat's own files say, as of one moment.

Runs on the seat (stdlib only), sent over the mesh by crew_alerts.py and fed one
JSON argument: {"at": epoch, "window": seconds, "memory_file": optional path}.
Prints one JSON object. Reads only; prints no message text, tool output or memory
content beyond the lines that look like task state, cut to 160 characters.

- compactions: every "Context compression triggered" line in logs/agent.log*
  inside (at - window, at], per session, with whether the session was open at `at`
  and whether its task list (the todo tool's result) changed inside the window.
- memory: MEMORY.md and USER.md size against the profile's caps, and the lines in
  any memory file that look like task state.
"""
import calendar
import glob
import hashlib
import json
import os
import re
import sqlite3
import sys
import time

PROFILE = os.path.expanduser(os.environ.get('CREW_ALERTS_PROFILE', '~/.hermes/profiles/rail'))
COMPACTION = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ \S+ \[([^\]]+)\] .*Context compression triggered')
TODO_TOOLS = ('todo_list', 'todo')
# Task state: a numbered record next to a state word. The v4 index line
# ("Task state stays on the task.") names no record, so it is not a hit.
RECORD = re.compile(r'(?i)\b(task|ticket|pr|doc|issue)\s*#?\d+|#\d{3,}')
STATE = re.compile(r'(?i)\b(waiting|blocked|pending|in progress|next step|todo|held|awaiting|resume|due|'
                    r'not yet|still open|left to do)\b')


def utc(stamp):
    return calendar.timegm(time.strptime(stamp, '%Y-%m-%d %H:%M:%S'))


def compactions(at, window):
    found = {}
    for path in sorted(glob.glob(os.path.join(PROFILE, 'logs', 'agent.log*'))):
        with open(path, errors='replace') as stream:
            for line in stream:
                if 'Context compression triggered' not in line:
                    continue
                match = COMPACTION.match(line)
                if match and at - window < utc(match.group(1)) <= at:
                    found.setdefault(match.group(2), []).append(utc(match.group(1)))
    return {session: sorted(set(times)) for session, times in found.items()}


def todo_state(content):
    try:
        todos = json.loads(content).get('todos')
    except (ValueError, AttributeError):
        return None
    if not isinstance(todos, list):
        return None
    items = [(str(t.get('content', '')), str(t.get('status', ''))) for t in todos if isinstance(t, dict)]
    return hashlib.sha1(json.dumps(items).encode()).hexdigest()[:12]


def session_facts(db, session, times, at, window):
    row = db.execute('SELECT ended_at, title FROM sessions WHERE id = ?', (session,)).fetchone()
    ended = row[0] if row else None
    marks = ','.join('?' * len(TODO_TOOLS))
    writes = [(ts, todo_state(content)) for ts, content in db.execute(
        'SELECT timestamp, content FROM messages WHERE session_id = ? AND role = ? AND tool_name IN (%s) '
        'AND timestamp <= ? ORDER BY timestamp, id' % marks, (session, 'tool') + TODO_TOOLS + (at,))]
    writes = [(ts, h) for ts, h in writes if h]
    before = [h for ts, h in writes if ts <= at - window]
    during = [h for ts, h in writes if ts > at - window]
    last_message = db.execute('SELECT MAX(timestamp) FROM messages WHERE session_id = ? AND timestamp <= ?',
                              (session, at)).fetchone()[0]
    return {'session': session, 'compactions': times, 'open': ended is None or ended > at,
            'todo_before': before[-1] if before else None,
            'todo_changed': any(h != (before[-1] if before else None) for h in during),
            'todo_writes_in_window': len(during),
            'last_todo_at': writes[-1][0] if writes else None, 'last_message_at': last_message}


SECRET = re.compile(r'(?i)(bearer\s+\S+|\b(sk|sc|gh[pousr]|xox[bp])[-_][A-Za-z0-9_-]{8,}|[A-Za-z0-9+/_-]{32,})')


def redact(text):
    """Quoted memory lines go to the plane: mask anything token-shaped."""
    return SECRET.sub('[redacted]', text)


def caps():
    limits = {'memory': 2200, 'user': 1375}
    try:
        text = open(os.path.join(PROFILE, 'config.yaml')).read()
    except OSError:
        return limits
    for key, name in (('memory', 'memory_char_limit'), ('user', 'user_char_limit')):
        match = re.search(r'"?%s"?\s*:\s*(\d+)' % name, text)
        if match:
            limits[key] = int(match.group(1))
    return limits


def memory(memory_file=None):
    folder = os.path.join(PROFILE, 'memories')
    files = [memory_file] if memory_file else sorted(glob.glob(os.path.join(folder, '*.md')))
    limits = caps()
    out = {'caps': limits, 'files': [], 'task_state': []}
    for path in files:
        try:
            text = open(path, encoding='utf-8', errors='replace').read()
        except OSError:
            continue
        name = os.path.basename(path)
        cap = limits['user'] if name == 'USER.md' else limits['memory'] if name == 'MEMORY.md' else None
        out['files'].append({'name': name, 'path': path, 'chars': len(text), 'cap': cap,
                             'sha': hashlib.sha256(text.encode()).hexdigest()[:12]})
        for number, line in enumerate(text.splitlines(), 1):
            if RECORD.search(line) and STATE.search(line):
                out['task_state'].append({'file': name, 'line': number, 'text': redact(line.strip())[:160]})
    return out


def main():
    args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    at = float(args.get('at') or time.time())
    window = int(args.get('window') or 1800)
    sessions = []
    found = compactions(at, window)
    db_path = os.path.join(PROFILE, 'state.db')
    if found and os.path.exists(db_path):
        db = sqlite3.connect('file:%s?mode=ro' % db_path, uri=True, timeout=30)
        sessions = [session_facts(db, s, t, at, window) for s, t in sorted(found.items())]
    print(json.dumps({'seat_time': time.time(), 'at': at, 'window': window, 'sessions': sessions,
                      'memory': memory(args.get('memory_file'))}))


if __name__ == '__main__':
    main()
