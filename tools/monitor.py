#!/usr/bin/env python3
"""Same as ``viper monitor``."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from viper.cli.monitor import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main() or 0)
