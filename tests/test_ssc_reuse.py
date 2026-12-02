"""Self-Compton cooling term kept across steps (ssc_reuse_frac)."""
import pickle

import numpy as np
import pytest

from viper.evolution import evolve_pwn
from test_ssc import CRAB_KW

KW = dict(CRAB_KW, ssc_model='uniform', timestep_cooling='total_loss10',
          dyn_step=-1, elec_step=-1, phot_step=-1)


def _dts(**kw):
    r = evolve_pwn(**{**KW, **kw, 'dyn_step': 1})
    return [float(d.delta_t) for d in r.dyninfo][:-1]


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a > 1e-6 * a.max()
    return np.max(np.abs(b[m] / a[m] - 1))


def test_off_by_default():
    a = evolve_pwn(**KW)
    b = evolve_pwn(**KW, ssc_reuse_frac=None)
    assert np.array_equal(a.photon_spectrum, b.photon_spectrum)


def test_close_on_same_steps():
    dts = _dts()
    kw = dict(KW, timestep_cooling='compat', replay_dt_sequence=dts)
    a = evolve_pwn(**kw)
    b = evolve_pwn(**kw, ssc_reuse_frac=0.02)
    c = evolve_pwn(**kw, ssc_reuse_frac=0.2)
    e2 = _rel(a.photon_spectrum, b.photon_spectrum)
    e20 = _rel(a.photon_spectrum, c.photon_spectrum)
    assert 0 < e2 < 2e-3
    assert e2 < e20 < 5e-2
    assert abs(b.dyninfo[-1].rad_pwn / a.dyninfo[-1].rad_pwn - 1) < 1e-4


def test_no_effect_without_ssc():
    kw = dict(KW, ssc_model='off', timestep_cooling='compat')
    a = evolve_pwn(**kw)
    b = evolve_pwn(**kw, ssc_reuse_frac=0.02)
    assert np.array_equal(a.photon_spectrum, b.photon_spectrum)


@pytest.mark.parametrize('bad', [0.0, 1.0, -0.1, 2.0])
def test_range(bad):
    with pytest.raises(ValueError, match='ssc_reuse_frac'):
        evolve_pwn(**KW, ssc_reuse_frac=bad)


def test_wiring():
    import astropy.units as u
    from viper import PWNModel
    from viper.fitting import _build_fit_spec, _theta_to_evolve_args
    from viper.source import OPTION_DEFAULTS
    assert OPTION_DEFAULTS['ssc_reuse_frac'] is None
    m = PWNModel()
    m.period._set_internal(0.1)
    m.p_dot._set_internal(1e-13)
    assert m.ssc_reuse_frac is None
    m.apply_run_config({'ssc_reuse_frac': 0.02})
    assert m.ssc_reuse_frac == 0.02
    with pytest.raises(ValueError, match='ssc_reuse_frac'):
        m.apply_run_config({'ssc_reuse_frac': 3})
    m.apply_run_config({})
    assert m.ssc_reuse_frac is None
    m.ssc_reuse_frac = 0.05
    m.esn.frozen = False
    m.esn.bounds = (1e50 * u.erg, 1e52 * u.erg)
    spec = pickle.loads(pickle.dumps(_build_fit_spec(m, observables=[])))
    theta = np.array([np.mean(spec.free_params[0].bounds)])
    assert _theta_to_evolve_args(theta, spec)['ssc_reuse_frac'] == 0.05
