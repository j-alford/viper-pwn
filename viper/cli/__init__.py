"""The ``viper`` command."""
import argparse
import ast
import os
import signal
import subprocess
import sys
import time

COMMANDS = ('continue', 'monitor', 'stop')

USAGE = """\
usage: viper SOURCE.py [options]     run a source file
       viper continue RUN [options]  add MCMC steps, or resume nested sampling
       viper monitor [RUN]           status and residuals of a run
       viper stop RUN                stop a running fit
       viper --version               print the installed version

What 'viper SOURCE.py' does is set by METHOD in the source file:
  'single'  one model at the starting values (default); writes nothing
  'mcmc'    MCMC run in results/<name>_runNN (settings: FIT)
  'nested'  nested-sampling run in results/<name>_runNN (settings: NESTED)

options:
  --ncores N         worker processes (default: 8 for mcmc, 1 for nested)
  --outdir DIR       run folder for a new run
  --overwrite        discard the existing chain of that run folder
  --background       keep running after the terminal closes; output
                     goes to mcmc.log or ns.log in the run folder
  --steps N          continue: MCMC steps to add (default: FIT['nsteps'])
  --numba-threads N  nested: threads per process (default: cores / ncores)
  --plain            no colours
"""


def _missing(extra):
    print(f"This needs extra packages: pip install 'viper-pwn[{extra}]'")
    return 2


def _literal_method(path):
    """METHOD of a source file, read without running it."""
    try:
        tree = ast.parse(open(path).read())
    except (OSError, SyntaxError):
        return None
    found = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == 'METHOD'
                and isinstance(node.value, ast.Constant)):
            found = node.value.value
    return found


def _run_kind(run):
    """Which sampler made a run folder."""
    if (os.path.isdir(os.path.join(run, 'ultranest'))
            or os.path.isfile(os.path.join(run, 'evidence.json'))):
        return 'nested'
    if os.path.isfile(os.path.join(run, 'chain.h5')):
        return 'mcmc'
    return None


def _nested_threads(a):
    if a.numba_threads is not None:
        return int(a.numba_threads)
    return max(1, (os.cpu_count() or 16) // max(a.ncores or 1, 1))


def _restart_with_threads(n, argv):
    """Restart so the thread count is set before numba loads."""
    os.environ['NUMBA_NUM_THREADS'] = str(int(n))
    cmd = [sys.executable, '-m', 'viper', *argv]
    if os.name == 'nt':
        sys.exit(subprocess.call(cmd))
    sys.stdout.flush()
    os.execv(sys.executable, cmd)


def _set_threads(kind, a, argv, from_shell):
    # one thread per walker
    if kind not in ('mcmc', 'nested') or 'NUMBA_NUM_THREADS' in os.environ:
        return
    n = _nested_threads(a) if kind == 'nested' else 1
    if from_shell:
        _restart_with_threads(n, argv)
    os.environ['NUMBA_NUM_THREADS'] = str(n)


def _options(prog, target, steps=False):
    p = argparse.ArgumentParser(prog=prog, usage=argparse.SUPPRESS,
                                add_help=False)
    p.add_argument('target', metavar=target)
    p.add_argument('--ncores', type=int, default=None)
    p.add_argument('--numba-threads', type=int, default=None)
    p.add_argument('--plain', action='store_true')
    p.add_argument('--background', action='store_true')
    if steps:
        p.add_argument('--steps', type=int, default=None)
    else:
        p.add_argument('--outdir', default=None)
        p.add_argument('--overwrite', action='store_true')
    return p


def _sampler_args(a, kind):
    out = []
    if a.ncores is not None:
        out += ['--ncores', str(a.ncores)]
    if kind == 'nested' and a.numba_threads is not None:
        out += ['--numba-threads', str(a.numba_threads)]
    return out


def _tail(path, start, n=15):
    with open(path, errors='replace') as f:
        f.seek(start)
        return f.read().splitlines()[-n:]


def _background(argv, kind, run, a, wait=120.0):
    """Start the same command detached, logging to the run folder."""
    os.makedirs(run, exist_ok=True)
    log = os.path.join(run, 'mcmc.log' if kind == 'mcmc' else 'ns.log')
    pid_file = os.path.join(run, 'mcmc.pid' if kind == 'mcmc' else 'ns.pid')
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    env.setdefault('NUMBA_NUM_THREADS',
                   str(_nested_threads(a) if kind == 'nested' else 1))
    cmd = [sys.executable, '-m', 'viper',
           *[x for x in argv if x != '--background']]
    start = os.path.getsize(log) if os.path.isfile(log) else 0
    detach = ({'creationflags': subprocess.DETACHED_PROCESS
               | subprocess.CREATE_NEW_PROCESS_GROUP}
              if os.name == 'nt' else {'start_new_session': True})
    with open(log, 'a') as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, env=env, **detach)

    def started():
        try:
            return int(open(pid_file).read().strip()) == proc.pid
        except (OSError, ValueError):
            return False

    end = time.time() + wait
    while time.time() < end and proc.poll() is None and not started():
        time.sleep(0.2)
    code = proc.poll()
    if code is not None and not started():
        if code == 0:
            print(f"Finished already.  Log: {log}")
            return 0
        print("The run did not start:")
        for line in _tail(log, start):
            print(f"  {line}")
        return code or 1
    print(f"Running in the background (PID {proc.pid})")
    print(f"  Run folder: {run}")
    print(f"  Log:        {log}")
    print(f"  Watch:      viper monitor {run}")
    print(f"  Stop:       viper stop {run}")
    return 0


def _mcmc(args):
    try:
        from viper.cli import fit
    except ImportError:
        return _missing('fit')
    return fit.main(args, prog='viper') or 0


def _nested(args):
    try:
        import ultranest  # noqa: F401
        from viper.cli import nested
    except ImportError:
        return _missing('nested')
    return nested.main(args, prog='viper') or 0


def _source(argv, from_shell):
    a = _options('viper', 'SOURCE.py').parse_args(argv)
    if not os.path.isfile(a.target):
        print(f"source file not found: {a.target}")
        return 2
    from viper.source import SourceError, load_source, source_settings
    kind = _literal_method(a.target)
    src = None
    if kind is None:
        try:
            src = load_source(a.target)
            kind = source_settings(src)['METHOD']
        except SourceError as e:
            print(e)
            return 2
    if a.background:
        if kind not in ('mcmc', 'nested'):
            print("--background is for METHOD = 'mcmc' or 'nested'")
            return 2
        from viper.source import new_run_dir
        run = a.outdir or new_run_dir(a.target)
        extra = [] if a.outdir else ['--outdir', run]
        return _background([*argv, *extra], kind, run, a)
    _set_threads(kind, a, argv, from_shell)

    if kind in ('mcmc', 'nested'):
        args = [a.target, *_sampler_args(a, kind)]
        if a.outdir:
            args += ['--outdir', a.outdir]
        if a.overwrite:
            args.append('--overwrite')
        return _mcmc(args) if kind == 'mcmc' else _nested(args)

    try:
        src = src or load_source(a.target)
        source_settings(src)
        from viper.cli import monitor
        return monitor.single(src, plain=a.plain)
    except SourceError as e:
        print(e)
        return 2


def _continue(argv, from_shell):
    a = _options('viper continue', 'RUN', steps=True).parse_args(argv[1:])
    kind = _run_kind(a.target)
    if kind is None:
        print(f"Nothing to continue in {a.target}: no chain.h5 and no "
              f"nested-sampling files.")
        return 2
    if a.background:
        return _background(argv, kind, a.target, a)
    _set_threads(kind, a, argv, from_shell)
    if kind == 'nested':
        return _nested([a.target, *_sampler_args(a, kind)])
    steps = a.steps
    if steps is None:
        from viper.source import SourceError, load_run, source_settings
        try:
            steps = int(source_settings(load_run(a.target))['FIT']['nsteps'])
        except SourceError as e:
            print(e)
            return 2
    return _mcmc([a.target, '--extend', str(steps), *_sampler_args(a, kind)])


def _monitor(argv):
    try:
        import emcee  # noqa: F401
        from viper.cli import monitor
    except ImportError:
        return _missing('fit')
    return monitor.main(argv[1:], prog='viper monitor') or 0


def _stop(argv):
    parser = argparse.ArgumentParser(
        prog='viper stop', description='Stop a running fit')
    parser.add_argument('run', help='Run folder')
    a = parser.parse_args(argv[1:])
    found = False
    for name in ('mcmc.pid', 'ns.pid'):
        path = os.path.join(a.run, name)
        if not os.path.isfile(path):
            continue
        found = True
        pid = int(open(path).read().strip())
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"Stopped PID {pid}")
        except ProcessLookupError:
            print(f"PID {pid} is not running")
        os.remove(path)
    if not found:
        print(f"No mcmc.pid or ns.pid in {a.run}; is it running?")
        return 1
    return 0


def main(argv=None):
    from_shell = argv is None
    argv = list(sys.argv[1:] if from_shell else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(USAGE, end='')
        return 0 if argv else 2
    if argv[0] == '--version':
        from viper import __version__
        print(f"viper {__version__}")
        return 0
    if any(x in ('-h', '--help') for x in argv) and argv[0] != 'monitor':
        print(USAGE, end='')
        return 0

    first = argv[0]
    if first == 'continue':
        return _continue(argv, from_shell)
    if first == 'monitor':
        return _monitor(argv)
    if first == 'stop':
        return _stop(argv)
    if os.path.isdir(first):
        print(f"{first} is a run folder. To add steps or resume: "
              f"viper continue {first}")
        return 2
    if first.endswith('.py') or os.path.isfile(first):
        return _source(argv, from_shell)
    print(f"viper: '{first}' is not a source file or a command\n")
    print(USAGE, end='')
    return 2
