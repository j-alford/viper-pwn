#!/usr/bin/env python3
"""Same as ``viper fit`` (and ``viper extend`` with ``--extend N``)."""
import os
import sys

# must precede viper import
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from viper.cli.fit import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main() or 0)
