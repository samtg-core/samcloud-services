"""Explicit single-process durable gateway launcher; never a hot conversion.

No deployed launch agent selects this module yet. The config, work permission,
own registry identity and cold provider inventory must all pass independently.
"""
import argparse
import json
import os
from pathlib import Path

from .inference_bootstrap import QueueSettings, QueueStartup


def configured_omlx_worker(path):
    """Load a service-owned command and independent credential before serving."""
    from .omlx_client import LocalWorkerProcess, WorkerBinding

    path = Path(path)
    try:
        if not path.is_absolute() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o022:
            raise ValueError
        config = json.loads(path.read_text())
        needed = {'model', 'inventory_model', 'port', 'command', 'key_file'}
        if set(config) - {'protocol', 'keep_alive_seconds'} != needed:
            raise ValueError
        # Optional: seconds an idle worker stays resident; 0 stops it after each call.
        keep_alive = config.get('keep_alive_seconds')
        if keep_alive is not None and (type(keep_alive) is not int or keep_alive < 0):
            raise ValueError
        command = config['command']
        if (not isinstance(command, list) or not command
                or not all(isinstance(arg, str) and arg for arg in command)
                or not Path(command[0]).is_absolute()):
            raise ValueError
        key_file = Path(config['key_file'])
        if not key_file.is_absolute() or key_file.stat().st_uid != os.getuid() or key_file.stat().st_mode & 0o077:
            raise ValueError
        binding = WorkerBinding(config['port'], key_file.read_text().strip(),
                                config['inventory_model'], config.get('protocol', 'omlx'))
    except (OSError, TypeError, ValueError):
        raise ValueError('Invalid service-owned oMLX worker configuration') from None
    # The engine has its own authentication. Inference worker subprocesses
    # must not inherit the gateway's Samcloud identity.
    env = {key: os.environ[key] for key in ('HOME', 'PATH', 'TMPDIR', 'LANG') if key in os.environ}
    if binding.protocol == 'mlx-serve':
        env.update(MLX_SERVE_WORKER_KEY=binding.api_key, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    elif binding.protocol == 'splash':
        env.update(SPLASH_API_KEY=binding.api_key, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    return config['model'], LocalWorkerProcess(binding, command, env=env, output=None,
                                               keep_alive_seconds=keep_alive)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-config',required=True,
                        help='absolute path to exact model/resource/reservation configuration')
    parser.add_argument('--work-permission',required=True,choices=('allow','deny'),
                        help='explicit operator permission; backend availability is not permission')
    parser.add_argument('--omlx-worker-config', action='append', default=[],
                        help='absolute service-owned oMLX worker configuration path')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int)
    args = parser.parse_args(argv)
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    settings = QueueSettings.from_file(args.queue_config)
    workers = tuple(configured_omlx_worker(path) for path in args.omlx_worker_config)
    # Validate the file before importing the service or opening a listener.
    from . import server
    import uvicorn
    if (server.inference_startup is not None or server.inference_runtime is not None or
            server.inference_dispatcher is not None):
        raise RuntimeError('Durable launcher requires a fresh service process')
    server.inference_startup = QueueStartup(
        settings, work_permitted=args.work_permission == 'allow', omlx_workers=workers)
    # No reload/multi-worker fork: one journal/manager owns this local runner.
    uvicorn.run(server.app,host=args.host,
                port=args.port if args.port is not None else server.SERVICE_PORT,workers=1)


if __name__ == '__main__':
    main()
