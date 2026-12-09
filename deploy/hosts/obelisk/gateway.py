"""Fixed, single-process queued EXO gateway. Preparing this file does not select it.

Template. `reseal.py --launcher` fills POLICY from the live composition's
launcher (source and commit repointed) and PINS from the sealed files, so a
deployed copy of this file is host-exact; this one in the repo is not runnable.
It adds the second Splash worker (`splash-dflash2-b.json`, task 1796): a second
inkling lane, admitted beside the first by the queue's `capacity_parallel`.

Invoke only with this host's pinned runtime, -I -B, and --inspect or --serve.
--inspect verifies files and constructs the composition, without reading a token,
opening a journal, binding a listener, acquiring a group, or importing compute.
--serve retains the existing host's environment and explicit own token file.
"""
from pathlib import Path
import hashlib
import json
import os
import platform
import stat
import sys

ROOT = Path(__file__).parent
POLICY = {}
PINS = {'runtime-files.json': {}, 'rank-bundle.json': {}, 'parent-manifest.json': {}, 'fleet.json': {}, 'ordinary-queue.json': {}, 'hosts.json': {}, 'transport.json': {}, 'queue.json': {}, 'source-files.json': {}, 'provider-files.json': {}, 'fixed_gateway.py': {}, 'omlx-worker.json': {}, 'omlx-loopcd-standard.json': {}, 'omlx-loopcd-higher.json': {}, 'splash-dflash2.json': {}, 'splash-dflash2-b.json': {}}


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
    fixed = ROOT/'fixed_gateway.py'
    profile = read_sealed(fixed, PINS['fixed_gateway.py'], uid=POLICY['uid'])
    namespace = {'__file__': str(fixed), '__name__': 'fixed_gateway_profile'}
    exec(compile(profile, str(fixed), 'exec'), namespace)
    return namespace['startup']()


def bind_application(startup):
    import asyncio
    from ollama import server
    from ollama.exo_groups.service import EXOQueueStartup
    if (not isinstance(startup, EXOQueueStartup) or server.LOADED_COMMIT != POLICY['commit']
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

    class OwnServiceStartup(EXOQueueStartup):
        async def start(self, service):
            identity = await asyncio.to_thread(service.mgr.sc.verify_token)
            if (not isinstance(identity, dict) or identity.get('valid') is not True
                    or identity.get('owner_id') != POLICY['owner']):
                raise RuntimeError('this host gateway must use its exact own service identity')
            return await super().start(service)

    from ollama.inference_launch import configured_omlx_worker
    workers = tuple(configured_omlx_worker(ROOT / name) for name in ('omlx-worker.json', 'omlx-loopcd-standard.json', 'omlx-loopcd-higher.json', 'splash-dflash2.json', 'splash-dflash2-b.json'))
    bound = OwnServiceStartup(startup.settings, work_permitted=startup.work_permitted,
                              omlx_workers=workers, configure=startup.configure)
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
    os.environ['OLLAMA_MODEL_BACKENDS'] = '{"inkling-2-mini:26b-a5b": "http://127.0.0.1:11435", "qwen3.8:27b-mlx": "http://127.0.0.1:11436", "qwen4:35b-a3b-bf16": "http://127.0.0.1:11438", "qwen4:35b-a3b-q8_0": "http://127.0.0.1:11438", "local/qwen4-35b-a3b:q4": "http://127.0.0.1:11438", "local/inkling-2-mini:q6": "http://127.0.0.1:11438"}'
    os.environ['OLLAMA_NUM_CTX_MODELS'] = ','.join(filter(None, (os.environ.get('OLLAMA_NUM_CTX_MODELS'), 'inkling-2-mini:26b-a5b=65536,qwen3.8:27b-mlx=262144,qwen4:35b-a3b-bf16=1048576,qwen4:35b-a3b-q8_0=1048576,local/qwen4-35b-a3b:q4=65536,local/inkling-2-mini:q6=65536')))
    startup, description = verify_files()
    if inspect_only:
        print(json.dumps({'description': description, 'commit': POLICY['commit'],
            'source_files_verified': len(json.loads((ROOT/'source-files.json').read_text())),
            'runtime_files_verified': len(json.loads((ROOT/'runtime-files.json').read_text())),
            'python': sys.version, 'selected': False, 'service_started': False,
            'credential_loaded': False, 'model_or_lease_action': False}, sort_keys=True), flush=True)
        return
    os.environ['SC_INFERENCE_BINDINGS_DIRECTORY'] = '/Users/obelisk-services/var/obelisk-services/exo-qualification/paired-inference-bindings'
    server, _ = bind_application(startup)
    import uvicorn
    uvicorn.run(server.app, host='0.0.0.0', port=8800, workers=1)


if __name__ == '__main__':
    main()
