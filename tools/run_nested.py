#!/usr/bin/env python3
"""Same as ``viper nested``."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def _early_set_numba_threads():
    """Set NUMBA_NUM_THREADS from the command line BEFORE viper imports."""
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument('--ncores', type=int, default=1)
    early.add_argument('--numba-threads', type=int, default=None)
    known, _ = early.parse_known_args()
    n_threads = known.numba_threads
    if n_threads is None:
        n_threads = max(1, (os.cpu_count() or 16) // max(known.ncores, 1))
    os.environ.setdefault('NUMBA_NUM_THREADS', str(int(n_threads)))


_early_set_numba_threads()

from viper.cli.nested import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main() or 0)
