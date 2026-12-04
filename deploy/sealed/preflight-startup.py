"""Run a sealed composition's queue startup checks without serving (ticket 1242).

`gateway.py --inspect` verifies files and constructs the composition, but the
queue's own startup validation runs only inside `QueueStartup.start()` on a
real serve. On 4 Dec 2026 a queue config that `--inspect` accepted crash-looped
Obelisk for six minutes ('Locked memory admission requires a configured native
oMLX worker'). This runs that same `start()` with the composition's queue file
and native workers, and a stand-in service whose identity check stops it at
the first step after the configuration checks. No token is read, no journal
opened, no port bound, no model or lease touched.

    <runtime python> -I -B preflight-startup.py <sealed-source> <composition>

Prints `preflight-startup ok` and exits 0 when every configuration check
passes; otherwise prints the refusal and exits 1.
"""
import asyncio
from pathlib import Path
import re
import sys


class _Stop(Exception):
    pass


class _Plane:
    def verify_token(self):
        raise _Stop()


class _Manager:
    sc = _Plane()


class _Service:
    mgr = _Manager()


def main(source, composition):
    sys.path.insert(0, str(source))
    from ollama.inference_bootstrap import QueueSettings, QueueStartup
    from ollama.inference_launch import configured_omlx_worker
    launcher = (composition / 'gateway.py').read_text()
    match = re.search(r"configured_omlx_worker\(ROOT / name\) for name in \(([^)]*)\)", launcher)
    names = re.findall(r"'([^']+\.json)'", match.group(1)) if match else []
    # The queue file the launcher itself loads (Slice: ordinary-queue.json; Obelisk: queue.json).
    loaded = re.search(r"QueueSettings\.from_file\(ROOT / '([^']+)'\)", launcher)
    queue_file = loaded.group(1) if loaded else 'queue.json'
    settings = QueueSettings.from_file(composition / queue_file)
    workers = tuple(configured_omlx_worker(composition / name) for name in names)
    startup = QueueStartup(settings, work_permitted=True, omlx_workers=workers)
    try:
        asyncio.run(startup.start(_Service()))
    except _Stop:
        print(f'preflight-startup ok ({queue_file}: {len(settings.models)} models, {len(workers)} native workers, '
              f'{len(settings.locked_memory_models)} locked)')
        return 0
    except (ValueError, RuntimeError) as error:
        # The stand-in identity check raising is the expected stop; start() re-raises it
        # as 'unverified identity' or 'Durable startup registry identity is unverified'.
        if 'unverified' in str(error) and 'identity' in str(error):
            print(f'preflight-startup ok ({queue_file}: {len(settings.models)} models, {len(workers)} native workers)')
            return 0
        print(f'preflight-startup refused: {error}')
        return 1
    print('preflight-startup: start() returned without reaching the identity check')
    return 1


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
