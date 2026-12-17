"""The ``viper`` command, through its command line."""
import os
import subprocess
import sys

import numpy as np
import pytest

from test_source import _build, _write
from viper.source import SNAPSHOT_NAME, SourceError, source_settings, load_source

THREADS = """
import numba
print('numba threads', numba.config.NUMBA_NUM_THREADS)
"""


def _viper(*args, cwd, threads=None):
    env = dict(os.environ)
    env.pop('NUMBA_NUM_THREADS', None)
    if threads is not None:
        env['NUMBA_NUM_THREADS'] = str(threads)
    return subprocess.run(
        [sys.executable, '-m', 'viper', *args],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=900)


def test_usage(tmp_path):
    out = _viper(cwd=tmp_path)
    assert out.returncode == 2
    assert 'viper SOURCE.py' in out.stdout
    out = _viper('--help', cwd=tmp_path)
    assert out.returncode == 0
    for word in ('continue', 'monitor', 'stop', '--version', 'METHOD'):
        assert word in out.stdout
    out = _viper('--version', cwd=tmp_path)
    assert out.returncode == 0 and out.stdout.startswith('viper ')


def test_not_a_source_file_or_command(tmp_path):
    out = _viper('fit', cwd=tmp_path)
    assert out.returncode == 2
    assert "'fit' is not a source file or a command" in out.stdout
    out = _viper('missing.py', cwd=tmp_path)
    assert out.returncode == 2
    assert 'source file not found' in out.stdout


def test_method_setting(tmp_path):
    assert source_settings(load_source(_write(tmp_path)))['METHOD'] == 'single'
    src = load_source(_write(tmp_path, "METHOD = 'nested'"))
    assert source_settings(src)['METHOD'] == 'nested'
    with pytest.raises(SourceError, match='METHOD'):
        _build(tmp_path, "METHOD = 'fit'")


def test_single_model_is_the_default(tmp_path):
    path = _write(tmp_path, THREADS)
    out = _viper(path, '--plain', cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert 'Single model at the starting values' in out.stdout
    assert 'F(1.4 GHz) [mJy]' in out.stdout
    assert 'Reduced chi2' in out.stdout
    assert 'numba threads 1\n' not in out.stdout
    assert not (tmp_path / 'results').exists()


def test_refuses_a_bad_source_file(tmp_path):
    for extra in ("METHOD = 'mcmc'\nFIT = {'nwalker': 4}",
                  "FIT = {'nwalker': 4}", "METHOD = 'fit'"):
        out = _viper(_write(tmp_path, extra), cwd=tmp_path)
        assert out.returncode == 2, out.stdout + out.stderr
        assert not (tmp_path / 'results').exists()
    assert 'METHOD' in out.stdout


def test_a_run_folder_points_to_continue(tmp_path):
    out = _viper(str(tmp_path), cwd=tmp_path)
    assert out.returncode == 2
    assert 'viper continue' in out.stdout
    out = _viper('continue', str(tmp_path), cwd=tmp_path)
    assert out.returncode == 2
    assert 'Nothing to continue' in out.stdout


def test_stop_and_monitor_without_a_run(tmp_path):
    out = _viper('stop', str(tmp_path), cwd=tmp_path)
    assert out.returncode == 1
    assert 'mcmc.pid' in out.stdout
    out = _viper('monitor', cwd=tmp_path)
    assert out.returncode == 1
    assert 'No chain.h5' in out.stdout


def test_stop_removes_a_stale_pid_file(tmp_path):
    proc = subprocess.Popen([sys.executable, '-c', 'pass'])
    proc.wait()
    (tmp_path / 'mcmc.pid').write_text(str(proc.pid))
    out = _viper('stop', str(tmp_path), cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert not (tmp_path / 'mcmc.pid').exists()


@pytest.mark.slow
def test_mcmc_continue_monitor(tmp_path):
    import emcee
    path = _write(tmp_path, "METHOD = 'mcmc'\n"
                  "FIT = {'nwalkers': 4, 'nsteps': 2}" + THREADS)

    out = _viper(path, '--ncores', '1', cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert 'numba threads 1' in out.stdout
    run = tmp_path / 'results' / 'mysrc_run01'
    assert sorted(p.name for p in run.iterdir()) == [
        'best_theta.npy', 'chain.h5', SNAPSHOT_NAME, 'viper_version.txt']
    assert np.load(run / 'best_theta.npy').shape == (2,)

    def steps():
        return emcee.backends.HDFBackend(str(run / 'chain.h5'),
                                         read_only=True).iteration

    out = _viper('continue', str(run), '--steps', '1', '--ncores', '1',
                 cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert steps() == 3
    out = _viper('continue', str(run), '--ncores', '1', cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert steps() == 5

    for target in ([str(run)], []):
        out = _viper('monitor', *target, '--plain', cwd=tmp_path)
        assert out.returncode == 0, out.stdout + out.stderr
        assert 'Steps: 5' in out.stdout
        assert 'F(1.4 GHz) [mJy]' in out.stdout


def _wait_gone(path, seconds=300):
    import time
    end = time.time() + seconds
    while path.exists() and time.time() < end:
        time.sleep(0.5)
    assert not path.exists()


@pytest.mark.slow
def test_background_run(tmp_path):
    import emcee
    path = _write(tmp_path, "METHOD = 'mcmc'\n"
                  "FIT = {'nwalkers': 4, 'nsteps': 2}" + THREADS)
    out = _viper(path, '--ncores', '1', '--background', cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    run = tmp_path / 'results' / 'mysrc_run01'
    assert 'results/mysrc_run01' in out.stdout.replace(os.sep, '/')
    assert 'viper stop' in out.stdout
    _wait_gone(run / 'mcmc.pid')
    assert 'numba threads 1' in (run / 'mcmc.log').read_text()
    assert np.load(run / 'best_theta.npy').shape == (2,)

    out = _viper('continue', str(run), '--steps', '1', '--ncores', '1',
                 '--background', cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    _wait_gone(run / 'mcmc.pid')
    assert emcee.backends.HDFBackend(str(run / 'chain.h5'),
                                     read_only=True).iteration == 3


def test_background_reports_a_failed_start(tmp_path):
    path = _write(tmp_path, "METHOD = 'mcmc'\nFIT = {'nwalker': 4}")
    out = _viper(path, '--background', cwd=tmp_path)
    assert out.returncode != 0
    assert 'did not start' in out.stdout
    assert 'nwalker' in out.stdout


def test_background_needs_a_fit(tmp_path):
    path = _write(tmp_path, '')
    out = _viper(path, '--background', cwd=tmp_path)
    assert out.returncode == 2 and 'METHOD' in out.stdout
    assert not (tmp_path / 'results').exists()


def test_a_set_thread_count_is_kept(tmp_path):
    path = _write(tmp_path, "METHOD = 'mcmc'\nFIT = {'nwalker': 4}" + THREADS)
    out = _viper(path, cwd=tmp_path, threads=2)
    assert 'numba threads 2' in out.stdout
