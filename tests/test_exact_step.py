"""Exact electron step: injection over the step and cumulative remap."""
import numpy as np
import pytest

import viper.constants as C
from viper.evolution import evolve_pwn
from viper.fitting import _FitSpec
from viper.model import PWNModel
from viper.particles import inject_broken_powerlaw
from viper.radiation import csynch_calc_vec
from viper.source import OPTION_DEFAULTS

KW = dict(esn_51=1.0, mej=8.0, n_ism=0.1, braking_index=3.0, tau_sd=700.0,
          age=600.0, e0_37=3000.0, vel_psr=0.0, eta_g=0.0, eta_b=0.02,
          e_min=1.0, e_max=2.0e6, e_break=3.0e3, p1=1.5, p2=2.4)
OLD = dict(injection_credit='midstep', remap='powerlaw')
NEW = dict(injection_credit='exact', remap='cumulative')


def _spec(**kw):
    r = evolve_pwn(**{**KW, **kw})
    return np.asarray(r.electron_spectrum), r


def _top(r, e_max=KW['e_max']):
    return int(np.searchsorted(r.elec_grid.bin_max, e_max, side='left'))


def _above(e, kw):
    """Injected number above e, unnormalised."""
    def pint(a, b, p):
        return (b ** (1 - p) - a ** (1 - p)) / (1 - p)
    eb = kw['e_break']
    x = np.clip(e, kw['e_min'], kw['e_max']) / eb
    hi = pint(np.maximum(x, 1.0), kw['e_max'] / eb, kw['p2'])
    return hi + np.where(x < 1.0, pint(np.minimum(x, 1.0), 1.0, kw['p1']), 0.0)


def _steady(r, kw, nb=6):
    """Injection balanced by cooling, top nb bins."""
    d = r.dyninfo[-1]
    g = r.elec_grid.copy()
    it = _top(r, kw['e_max'])
    g.reset_number(0.0)
    inject_broken_powerlaw(g, 1.0, kw['e_min'], kw['e_max'], kw['e_break'],
                           kw['p1'], kw['p2'])
    rate = g.number.sum() * (1 - kw['eta_b']) * d.edot_40
    rad = d.rad_pwn * C.pc
    c = csynch_calc_vec(np.array([np.log10(kw['e_max'])]), d.bpwn * 1e-6, 1.0,
                        np.log10(rad))[0]
    a = d.vpwn * 1e5 / rad
    gx, gw = np.polynomial.legendre.leggauss(40)
    ptot = _above(np.array([kw['e_min']]), kw)[0]
    out = []
    for j in range(it, it - nb, -1):
        lo, hi = g.bin_min[j], min(g.bin_max[j], kw['e_max'])
        e = 0.5 * (hi + lo) + 0.5 * (hi - lo) * gx
        x = e / C.GeV_per_erg
        out.append(rate * 0.5 * (hi - lo) / C.GeV_per_erg
                   * np.sum(gw * _above(e, kw) / ptot / (c * x * x + a * x)))
    return np.array(out), it


def test_defaults():
    m = PWNModel()
    for k, v in NEW.items():
        assert OPTION_DEFAULTS[k] == v
        assert getattr(m, k) == v
        assert _FitSpec.__dataclass_fields__[k].default == v


def test_default_is_exact():
    a, _ = _spec()
    b, _ = _spec(**NEW)
    assert np.array_equal(a, b)


def test_top_bins_steady_state():
    n, r = _spec(**NEW)
    ana, it = _steady(r, KW)
    got = n[it - 5:it + 1][::-1]
    assert np.all(np.abs(got / ana - 1) < 0.02), got / ana


def _jitter(opt, nb=4, n=13):
    rows = []
    for q in range(n):
        s, r = _spec(age=KW['age'] * (1 + 5e-4 * (q - n // 2)), **opt)
        it = _top(r)
        rows.append(np.log(np.maximum(s[it - nb + 1:it + 1], 1e-300)))
    t = np.array(rows)
    u = np.linspace(-1, 1, n)
    fit = np.polynomial.polynomial.polyval(
        u, np.polynomial.polynomial.polyfit(u, t, 3)).T
    return np.sqrt(((t - fit) ** 2).mean(0))[::-1]


def test_top_bins_smooth_in_age():
    new = _jitter(NEW)
    assert new.max() < 3e-3, new


def _same_steps(**kw):
    """Old and new on the old run's steps."""
    r = evolve_pwn(**{**KW, **kw}, dyn_step=1, **OLD)
    t = np.array([d.time for d in r.dyninfo])
    seq = list(np.concatenate(([t[0]], np.diff(t))))
    return [evolve_pwn(**{**KW, **kw}, replay_dt_sequence=seq, **o)
            for o in (OLD, NEW)]


def test_number_conserved():
    ra, rb = _same_steps()
    a, b = (np.asarray(r.electron_spectrum) for r in (ra, rb))
    assert abs(b.sum() / a.sum() - 1) < 1e-9


def test_bulk_unchanged():
    a, r = _spec(**OLD)
    b, _ = _spec(**NEW)
    e = np.asarray(r.electron_energies)
    m = (e > 3 * KW['e_min']) & (e < KW['e_break'])
    assert np.abs(b[m] / a[m] - 1).max() < 0.01


def test_general_shape_matches_analytic_path():
    kw = dict(e_break=0.0, p1=2.3, p2=0.0)
    a, r = _spec(**kw, **NEW)
    b, _ = _spec(**dict(kw, injection_model='log_parabola', e_break=1.0), **NEW)
    e = np.asarray(r.electron_energies)
    m = (e > KW['e_min']) & (a > 0)
    assert np.abs(b[m] / a[m] - 1).max() < 1e-6


@pytest.mark.parametrize('kw', [
    dict(injection_model='log_parabola', e_break=100.0, p1=2.0, p2=0.15),
    dict(injection_model='powerlaw_cutoff', e_break=4.0e5, p1=2.1, p2=0.0),
    dict(f_max=0.2, kT_max=50.0),
    dict(f_max=1.0, kT_max=50.0),
])
def test_other_shapes(kw):
    ra, rb = _same_steps(**kw)
    a, b = (np.asarray(r.electron_spectrum) for r in (ra, rb))
    assert np.all(np.isfinite(b)) and np.all(b >= 0)
    assert abs(b.sum() / a.sum() - 1) < 1e-9
    assert abs(rb.dyninfo[-1].epwn_50 / ra.dyninfo[-1].epwn_50 - 1) < 1e-3


def test_cpp_compat_forces_original():
    a, _ = _spec(cpp_compat=True)
    b, _ = _spec(cpp_compat=True, injection_credit='end', remap='uniform')
    assert np.array_equal(a, b)


def test_step_length_independent():
    r = evolve_pwn(**KW, dyn_step=1, **NEW)
    t = np.array([d.time for d in r.dyninfo])
    dts = np.diff(t)
    half = np.concatenate(([t[0]], dts[:-200], np.repeat(dts[-200:] / 2, 2)))
    a = np.asarray(r.electron_spectrum)
    b = np.asarray(evolve_pwn(**KW, replay_dt_sequence=list(half),
                              **NEW).electron_spectrum)
    it = _top(r)
    assert np.abs(b[it - 5:it + 1] / a[it - 5:it + 1] - 1).max() < 0.01


from viper import _exact_step as xs
from viper import _fast_step as fs
from viper.grids import make_log_grid
from viper.particles import inject_powerlaw

LO, HI, EBR, Q1, Q2 = 1.0, 1e4, 100.0, 1.5, 2.4
T_TOT = 1e10
A_COMP = -np.log(2.0) / T_TOT


def _grid():
    g = make_log_grid(1e-6, 1e8, 500)
    g.reset_number(0.0)
    return g


def _frac_above(e):
    def pint(a, b, p):
        return (b ** (1 - p) - a ** (1 - p)) / (1 - p)
    x = np.clip(e, LO, HI) / EBR
    hi = pint(np.maximum(x, 1.0), HI / EBR, Q2)
    return hi + np.where(x < 1.0, pint(np.minimum(x, 1.0), 1.0, Q1), 0.0)


def _steps(nstep, c0, inject, start=None):
    """Equal steps while the radius halves; loss coefficient c0."""
    g, new, dep = _grid(), _grid(), _grid()
    if start is not None:
        g.number[:] = start
    inject_broken_powerlaw(dep, 1.0, LO, HI, EBR, Q1, Q2)
    unit = dep.number / dep.number.sum()
    seg = xs.segments(dep, unit, LO, HI, EBR, Q1, Q2)
    pic = c0 * (g.bin_avg / fs.GEV) ** 2
    tmp = np.zeros(g.n_bins)
    top = np.array([HI, HI])
    dt = T_TOT / nstep
    r0 = 1e18
    for _ in range(nstep):
        r1 = r0 * np.exp(A_COMP * dt)
        _, _, code = xs.move_exact(
            g.bin_min, g.bin_max, g.bin_avg, g.log_avg, g.number,
            new.number, new.log_number, pic, 0.0, r0, r1, -1.0, dt, 1.0, 0,
            fs.GEV, fs.K, top)
        assert code != 0
        if code == 1:
            g.number[:] = new.number
        if inject:
            out = xs.inject_exact(
                g.number, g.log_number, g.bin_avg, g.bin_max, g.log_avg, pic,
                0.0, r0, r1, dt, 1.0, 0, fs.GEV, fs.K, *seg, 1.0 / nstep,
                tmp, True, True)
            assert out >= 0
        r0 = r1
    return g, top[0]


def _exact_counts(g, c0):
    """Steady injection (total 1) for T_TOT, constant c0."""
    x, w = np.polynomial.legendre.leggauss(400)
    tau, w = (x + 1) * 0.5 * T_TOT, w * 0.5
    edges = np.append(g.bin_min, g.bin_max[-1]) / fs.GEV
    ex = np.expm1(-A_COMP * tau)[None, :]
    inv = c0 * ex / A_COMP + (ex + 1.0) / edges[:, None]
    src = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-300), np.inf) * fs.GEV
    above = (_frac_above(src) / _frac_above(np.array([LO]))[0] * w).sum(1)
    above = np.where(src.min(1) >= HI, 0.0, above)
    return above[:-1] - above[1:]


def test_compression_shifts_power_law():
    st, ref = _grid(), _grid()
    inject_powerlaw(st, 1.0, LO, HI, 2.3)
    inject_powerlaw(ref, 1.0, 2 * LO, 2 * HI, 2.3)
    want = ref.number * st.number.sum() / ref.number.sum()
    g, top = _steps(70, 0.0, False, start=st.number)
    assert abs(g.number.sum() / want.sum() - 1) < 1e-12
    assert abs(top / (2 * HI) - 1) < 1e-9
    m = (g.bin_avg > 4 * LO) & (g.bin_avg < HI)
    assert np.abs(g.number[m] / want[m] - 1).max() < 5e-3
    jt = int(np.searchsorted(g.bin_max, 2 * HI))
    assert np.abs(g.number[jt - 3:jt + 1] / want[jt - 3:jt + 1] - 1).max() < 0.06
    assert g.number[jt + 1:].sum() == 0.0


@pytest.mark.parametrize('e_bal', [20.0, 300.0])
def test_compression_with_cooling(e_bal):
    c0 = -A_COMP / (e_bal / fs.GEV)
    g, _ = _steps(280, c0, True)
    want = _exact_counts(g, c0)
    assert abs(g.number.sum() - 1) < 1e-9
    m = (g.bin_avg > LO) & (want > want.max() * 1e-8)
    d = np.abs(g.number[m] / want[m] - 1)
    assert np.median(d) < 1e-3 and d.max() < 0.07
    j = int(np.searchsorted(g.bin_max, e_bal))
    assert np.abs(g.number[j - 3:j + 4] / want[j - 3:j + 4] - 1).max() < 5e-3


def test_compressed_source_runs_exact_step():
    kw = dict(esn_51=1.0, mej=6.0, n_ism=1.0, braking_index=3.0,
              tau_sd=3000.0, age=6000.0, e0_37=10.0, vel_psr=0.0, eta_g=0.0,
              eta_b=0.01, e_min=1.0, e_max=1e6, e_break=1e3, p1=1.5, p2=2.5)
    r = evolve_pwn(**kw, dyn_step=1)
    assert min(d.vpwn for d in r.dyninfo) < 0
    old = evolve_pwn(**kw, **OLD)
    a, b = (np.asarray(x.electron_spectrum) for x in (old, r))
    e = np.asarray(r.electron_energies)
    m = (e > 10.0) & (e < 1e3)
    assert np.abs(b[m] / a[m] - 1).max() < 0.02
