"""Rewritten per-step electron routines (FAST_STEP) and tables on disk."""
import numpy as np
import pytest

import viper.evolution as E
from viper import ic_cache, _fast_step as fs
from viper.radiation import HAS_NUMBA

pytestmark = pytest.mark.skipif(not HAS_NUMBA, reason='needs numba')

YOUNG = dict(
    esn_51=0.95, mej=21.0, n_ism=0.008, braking_index=1.9, tau_sd=3574.0,
    age=2850.0, e0_37=7.65, vel_psr=0.0, eta_g=0.0, eta_b=0.0024,
    e_min=10.0, e_max=4e5, e_break=3232.0, p1=2.29, p2=2.42,
    f_max=0.0, kT_max=0.0, n_ic=0, ic_temps=[], ic_norms=[], dyn_step=-1,
)
# reverse shock has reached the centre
COMPRESSED = dict(YOUNG, esn_51=1.0, mej=6.0, n_ism=0.06, braking_index=2.5,
                  tau_sd=3200.0, age=15335.0, e0_37=2.25, eta_b=0.01,
                  e_max=5e5, e_break=100.0, p1=1.6, p2=1.6)
FIELD = dict(n_ic=1, ic_temps=[2753.0], ic_norms=[23.6])
SSC = dict(ssc_model='uniform', timestep_cooling='total_loss10',
           resolve_final_cooling=True)


def run(fast, monkeypatch, **kw):
    monkeypatch.setattr(E, 'FAST_STEP', fast)
    return E.evolve_pwn(**kw)


def worst(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = b > 0
    return float(np.max(np.abs(a[m] / b[m] - 1.0)))


@pytest.mark.parametrize('kw', [
    YOUNG, dict(YOUNG, **FIELD), dict(YOUNG, **SSC), COMPRESSED,
    dict(YOUNG, e_break=0.0, p2=0.0),
    dict(YOUNG, use_cmb_lookup=True),
    dict(YOUNG, use_cmb_lookup=True, use_field_lookup=True, **FIELD, **SSC),
], ids=['young', 'field', 'ssc', 'compressed', 'single_powerlaw',
        'cmb_table', 'all_tables'])
def test_same_output(kw, monkeypatch):
    a = run(False, monkeypatch, **kw)
    b = run(True, monkeypatch, **kw)
    assert worst(b.photon_spectrum, a.photon_spectrum) < 1e-7
    assert worst(b.electron_spectrum, a.electron_spectrum) < 1e-7
    da, db = a.dyninfo[-1], b.dyninfo[-1]
    assert db.rad_pwn == pytest.approx(da.rad_pwn, rel=1e-8)
    assert db.bpwn == pytest.approx(da.bpwn, rel=1e-8)


def test_maxwellian_uses_old_injection(monkeypatch):
    kw = dict(YOUNG, f_max=0.3, kT_max=50.0)
    a = run(False, monkeypatch, **kw)
    b = run(True, monkeypatch, **kw)
    assert worst(b.photon_spectrum, a.photon_spectrum) < 1e-7


@pytest.mark.parametrize('kw', [
    dict(remap='uniform'), dict(threshold_bin='edges'), dict(cpp_compat=True),
])
def test_other_schemes_unchanged(kw, monkeypatch):
    kw = dict(YOUNG, age=500.0, **kw)
    a = run(False, monkeypatch, **kw)
    b = run(True, monkeypatch, **kw)
    assert np.array_equal(a.photon_spectrum, b.photon_spectrum)
    assert np.array_equal(a.electron_spectrum, b.electron_spectrum)


def test_placement_keeps_number():
    rng = np.random.default_rng(1)
    edges = np.logspace(-3, 6, 201)
    gmin, gmax = edges[:-1].copy(), edges[1:].copy()
    gmin[0] = 0.0
    lo = 10.0 ** rng.uniform(-4, 5.5, 400)
    hi = lo * 10.0 ** rng.uniform(0, 1.5, 400)
    lo[:20] = 0.0
    vals = rng.uniform(0, 1, 400)
    vals[::7] = 0.0
    out = np.zeros(200)
    fs._place(lo, hi, vals, rng.uniform(-6, 10, 400), gmin, gmax, out)
    assert np.all(out >= 0)
    assert out.sum() == pytest.approx(vals.sum(), rel=1e-12)


def test_placement_matches_power_law():
    edges = np.logspace(0, 2, 21)
    gmin, gmax = edges[:-1].copy(), edges[1:].copy()
    out = np.zeros(20)
    s, a, b = 2.3, 1.7, 55.0
    fs._place(np.array([a]), np.array([b]), np.array([1.0]), np.array([s]),
              gmin, gmax, out)
    f = lambda x: x ** (1 - s)
    want = np.array([max(f(max(l, a)) - f(min(h, b)), 0.0) if h > a and l < b
                     else 0.0 for l, h in zip(gmin, gmax)]) / (f(a) - f(b))
    assert np.allclose(out, want, rtol=1e-12, atol=1e-15)


def test_tables_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv('VIPER_CACHE', str(tmp_path))
    monkeypatch.setattr(ic_cache, 'DISK_CACHE', True)
    built = []
    first = ic_cache._on_disk('t', (1, 2), lambda: built.append(1) or np.arange(6.0))
    again = ic_cache._on_disk('t', (1, 2), lambda: built.append(1) or np.zeros(6))
    other = ic_cache._on_disk('t', (1, 3), lambda: built.append(1) or np.ones(6))
    assert len(built) == 2
    assert np.array_equal(first, again) and np.array_equal(other, np.ones(6))
    assert len(list(tmp_path.glob('t_*.npy'))) == 2
    assert not list(tmp_path.glob('*.tmp'))


def test_tables_off_disk(tmp_path, monkeypatch):
    monkeypatch.setenv('VIPER_CACHE', str(tmp_path))
    monkeypatch.setattr(ic_cache, 'DISK_CACHE', False)
    ic_cache._on_disk('t', (1,), lambda: np.ones(3))
    assert not list(tmp_path.iterdir())


def test_run_same_from_disk(tmp_path, monkeypatch):
    monkeypatch.setenv('VIPER_CACHE', str(tmp_path))
    monkeypatch.setattr(ic_cache, 'DISK_CACHE', True)
    kw = dict(YOUNG, age=300.0, use_cmb_lookup=True, use_field_lookup=True,
              **FIELD)
    ic_cache.clear()
    a = E.evolve_pwn(**kw)
    assert list(tmp_path.glob('node_*.npy'))
    ic_cache.clear()
    b = E.evolve_pwn(**kw)
    ic_cache.clear()
    assert np.array_equal(a.photon_spectrum, b.photon_spectrum)
