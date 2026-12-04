"""Slice's plain queued gateway: ordinary queues only, no EXO coordinator.

Template. `reseal.py --launcher` fills POLICY from the live composition's
launcher (source and commit repointed) and PINS from the sealed files, so a
deployed copy of this file is host-exact; this one in the repo is not runnable.

Invoke only with this host's pinned runtime, -I -B, and --inspect or --serve.
--inspect verifies files and constructs the composition, without reading a token,
opening a journal, binding a listener or importing compute.
--serve retains the existing host's environment and explicit own token file.

Why plain: the EXO launcher needs an attended coordinator activation after every
restart. Without it every Slice model reads `exo_group_ownership_unconfirmed`
and queued reservation grants are never renewed (ticket 1192). The 235B EXO
coordinator runs in a dedicated window instead; deploy/sealed/README.md has it.
"""
from pathlib import Path
import hashlib
import json
import os
import platform
import stat
import sys

ROOT = Path(__file__).parent
SLICE_QUEUE = '/Users/claude-services/var/samcloud-queue-rollouts/c861cb6f2690b9c039b4d9b6d672510247ab930f15e025ac0b705e49ec9fbab5'
POLICY = {}
PINS = {'ordinary-queue.json': {}, 'runtime-files.json': {}, 'source-files.json': {}, 'provider-files.json': {}}


def read_sealed(path, pin, *, uid):
    for parent in reversed((path.parent, *path.parent.parents)):
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o022:
            raise ValueError('unredirected protected gateway directory required')
    before = path.lstat()
    if (not stat.S_ISREG(before.st_mode) or before.st_uid != uid
            or before.st_nlink != 1 or before.st_mode & 0o222
            or before.st_size != pin['bytes']):
        raise ValueError('sealed exact gateway file required')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns',
                  'st_mode', 'st_uid', 'st_nlink')
        if any(getattr(before, key) != getattr(opened, key) for key in fields):
            raise ValueError('gateway file changed while opening')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw = stream.read()
        after = path.lstat()
        if (any(getattr(opened, key) != getattr(after, key) for key in fields)
                or hashlib.sha256(raw).hexdigest() != pin['sha256']):
            raise ValueError('gateway file changed')
        return raw
    finally:
        os.close(fd)


def verify_files():
    if (os.getuid() != POLICY['uid'] or sys.prefix != POLICY['runtime']
            or sys.version != POLICY['python']['version']
            or str(Path(sys.executable).resolve()) != POLICY['python']['executable']
            or hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
                != POLICY['python']['sha256']
            or not sys.flags.isolated or not sys.flags.no_user_site
            or not sys.flags.dont_write_bytecode
            or platform.system() != 'Darwin' or platform.machine() != 'arm64'):
        raise ValueError('exact tested host runtime and isolated flags required')
    payload = {name: read_sealed(ROOT / name, pin, uid=POLICY['uid'])
               for name, pin in PINS.items()}
    source = Path(POLICY['source'])
    rows = json.loads(payload['source-files.json'])
    for row in rows:
        read_sealed(source / row['path'], row, uid=POLICY['uid'])
    head = (source / '.git/HEAD').read_text()
    if head != POLICY['commit'] + '\n':
        raise ValueError('exact detached source commit required')
    runtime = Path(POLICY['runtime'])
    entries = json.loads(payload['runtime-files.json'])
    names = set()
    for directory, dirs, files in os.walk(runtime, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            if not path.is_dir() or path.is_symlink():
                names.add(str(path.relative_to(runtime)))
    if names != {row['path'] for row in entries}:
        raise ValueError('gateway runtime inventory differs')
    for row in entries:
        path = runtime / row['path']
        if row.get('link') is not None:
            info = path.lstat()
            if (not stat.S_ISLNK(info.st_mode) or info.st_uid != POLICY['uid']
                    or os.readlink(path) != row['link']):
                raise ValueError('gateway runtime alias changed')
        else:
            read_sealed(path, row, uid=POLICY['uid'])
            if bool(path.stat().st_mode & 0o111) != row['executable']:
                raise ValueError('gateway runtime executable permission changed')
    sys.path.insert(0, POLICY['source'])
    from ollama.inference_bootstrap import QueueSettings, QueueStartup
    settings = QueueSettings.from_file(ROOT / 'ordinary-queue.json')
    if settings.journal.parent != Path(SLICE_QUEUE):
        raise ValueError('Slice journal and its durable reservation store required')
    return QueueStartup(settings, work_permitted=True), {'models': dict(settings.models), 'mode': 'ordinary_queues_only'}


def bind_application(startup):
    import asyncio
    from ollama import server
    from ollama.inference_bootstrap import QueueStartup
    if (not isinstance(startup, QueueStartup) or server.LOADED_COMMIT != POLICY['commit']
            or server.inference_startup is not None or server.inference_runtime is not None
            or server.inference_dispatcher is not None or server.mgr is not None):
        raise RuntimeError('fresh exact queued gateway process required')
    if (server.config.SC_DEVICE != POLICY['device']
            or server.config.SC_RESOURCE_ID != POLICY['resource']
            or server.config.SC_SERVICE_ID != POLICY['device'] + '/model-service'
            or server.config.SC_BASE != 'https://cloud.samtg.xyz/api/v1'
            or not server.config.AUTH_ENABLED or server.config.EXO_ENABLED
            or server.SERVICE_PORT != 8800):
        raise RuntimeError('existing own gateway identity/resource and queued-only EXO required')

    class OwnServiceStartup(QueueStartup):
        async def start(self, service):
            identity = await asyncio.to_thread(service.mgr.sc.verify_token)
            if (not isinstance(identity, dict) or identity.get('valid') is not True
                    or identity.get('owner_id') != POLICY['owner']):
                raise RuntimeError('this host gateway must use its exact own service identity')
            return await super().start(service)

    bound = OwnServiceStartup(startup.settings, work_permitted=startup.work_permitted)
    server.inference_startup = bound
    return server, bound


def main():
    if sys.argv[1:] not in (['--inspect'], ['--serve']):
        raise SystemExit('Use only --inspect or --serve; no profile/identity/port override exists')
    inspect_only = sys.argv[1] == '--inspect'
    if inspect_only:
        # Construction must not inherit or reach for a credential, even if the
        # inspection command was mistakenly launched from a service environment.
        for key in list(os.environ):
            if any(part in key.upper() for part in ('TOKEN', 'BEARER', 'AUTH_HDR')):
                os.environ.pop(key, None)
    else:
        if os.environ.get('SC_TOKEN') or os.environ.get('SC_TOKEN_FILE') != POLICY['token_file']:
            raise ValueError('existing explicit own token file required; no ambient bearer accepted')
        token = Path(POLICY['token_file'])
        info = token.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != POLICY['uid']
                or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
            raise ValueError('owned private service credential file required')
    # Slice's Inkling runs as its own backend on 11435 with a 64K context.
    routes = json.loads(os.environ.get('OLLAMA_MODEL_BACKENDS') or '{}')
    routes['inkling-2-mini:26b-a5b'] = 'http://127.0.0.1:11435'
    routes['qwen4:35b-a3b-q4_K_M'] = 'http://127.0.0.1:11438'  # Qwen 4 side-by-side Ollama 0.40.21 (ticket 1242)
    os.environ['OLLAMA_MODEL_BACKENDS'] = json.dumps(routes)
    os.environ['OLLAMA_NUM_CTX_MODELS'] = ','.join(filter(None, (os.environ.get('OLLAMA_NUM_CTX_MODELS'), 'inkling-2-mini:26b-a5b=65536,qwen4:35b-a3b-q4_K_M=131072')))
    startup, description = verify_files()
    if inspect_only:
        print(json.dumps({'description': description, 'commit': POLICY['commit'],
            'source_files_verified': len(json.loads((ROOT/'source-files.json').read_text())),
            'runtime_files_verified': len(json.loads((ROOT/'runtime-files.json').read_text())),
            'python': sys.version, 'selected': False, 'service_started': False,
            'credential_loaded': False, 'model_or_lease_action': False}, sort_keys=True), flush=True)
        return
    os.environ['SC_INFERENCE_BINDINGS_DIRECTORY'] = '/Users/claude-services/var/exo-qualification/paired-inference-bindings'
    server, _ = bind_application(startup)
    import uvicorn
    uvicorn.run(server.app, host='0.0.0.0', port=8800, workers=1)


if __name__ == '__main__':
    main()
