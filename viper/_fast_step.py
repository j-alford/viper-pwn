"""Per-step electron routines without log/power round trips (FAST_STEP)."""
import numpy as np

from . import constants as C
from .grids import LOG_EMPTY
from .radiation import (
    njit, _LOG_TAU_CONST, _LOG_8PI, _LOG_1P1, _LOG_SYNCH_FREQ_OFFSET,
    _LOG_CSYNCH_VAL,
)

# constants passed to the kernels
K = np.array([C.log_3, _LOG_8PI, _LOG_CSYNCH_VAL, _LOG_SYNCH_FREQ_OFFSET,
              C.log_erg, _LOG_TAU_CONST, _LOG_1P1, C.log_two])
GEV = C.GeV_per_erg

@njit(cache=True, error_model='numpy')
def _g(u):
    return np.expm1(u) / u if abs(u) > 1e-8 else 1.0 + 0.5 * u


@njit(cache=True, error_model='numpy')
def _place(new_mins, new_maxs, values, slopes, gmin, gmax, number):
    """Spread each interval with density E^-s, from the cumulative fraction at bin edges."""
    nb = gmin.shape[0]
    abs_max = gmax[nb - 1]
    hint = 0
    for k in range(new_mins.shape[0]):
        v = values[k]
        if not v > 0.0:
            continue
        nm = new_mins[k]
        nx = min(new_maxs[k], abs_max - 1.0)
        if nx < nm:
            nm, nx = nx, nm
        lo = min(hint, nb - 1)
        while lo > 0 and gmax[lo - 1] >= nm:
            lo -= 1
        while lo < nb - 1 and gmax[lo] < nm:
            lo += 1
        hint = lo
        hi = lo
        while hi < nb - 1 and gmin[hi + 1] <= nx:
            hi += 1
        if hi == lo or nx <= nm:
            number[lo] += v
            continue
        t = 1.0 - slopes[k]
        powerlaw = nm > 0.0
        den = 0.0
        if powerlaw:
            l = np.log(nx / nm)
            den = l * _g(t * l)
            if not (den > 0.0) or not np.isfinite(den):
                powerlaw = False
        w = nx - nm
        prev = 0.0
        for i in range(lo, hi + 1):
            b = nx if nx < gmax[i] else gmax[i]
            if b <= nm:
                continue
            if i == hi or b >= nx:
                cum = 1.0
            elif powerlaw:
                l = np.log(b / nm)
                cum = min(l * _g(t * l) / den, 1.0)
            else:
                cum = (b - nm) / w
            if cum > prev:
                number[i] += (cum - prev) * v
            prev = cum


@njit(cache=True, error_model='numpy')
def _slopes(number, log_number, bin_width, bin_avg, log_width, log_avg, s):
    n = number.shape[0]
    # bin 0: stored logs differ from the logs of its linear values
    lw0 = np.log10(bin_width[0])
    la0 = np.log10(bin_avg[0])
    for i in range(n):
        d = log_number[i] - (log_width[i] if i > 0 else lw0) if number[i] > 0.0 else np.nan
        lo = (log_number[i - 1] - (log_width[i - 1] if i > 1 else lw0)
              if i > 0 and number[i - 1] > 0.0 else np.nan)
        hi = log_number[i + 1] - log_width[i + 1] if i + 1 < n and number[i + 1] > 0.0 else np.nan
        e = log_avg[i] if i > 0 else la0
        e_lo = (log_avg[i - 1] if i > 1 else la0) if i > 0 else np.nan
        e_hi = log_avg[i + 1] if i + 1 < n else np.nan
        v = 0.0
        if np.isfinite(lo) and np.isfinite(hi):
            v = -(hi - lo) / (e_hi - e_lo)
        elif np.isfinite(hi) and np.isfinite(d):
            v = -(hi - d) / (e_hi - e)
        elif np.isfinite(lo) and np.isfinite(d):
            v = -(d - lo) / (e - e_lo)
        if not np.isfinite(v):
            v = 0.0
        s[i] = min(max(v, -6.0), 10.0)


@njit(cache=True, error_model='numpy')
def _synch(bpwn, nelec, log_old_rad, k):
    # k = (log_3, log_8pi, log_csynch)
    if bpwn > 0.0:
        lb = np.log10(bpwn)
        return True, lb, k[0] + np.log10(max(nelec, 1e-300)) + 40.0 - k[1] - 2.0 * log_old_rad, 10.0 ** (k[2] + 2.0 * lb)
    return False, 0.0, 0.0, 0.0


@njit(cache=True, error_model='numpy')
def _thin(log_e, lb, los, k):
    # k = (.., .., .., synch_off, log_erg, log_tau_const, log_1p1, log_two)
    log_nu = k[3] + lb + 2.0 * (log_e - k[4])
    return k[5] + 1.5 * lb - 2.5 * log_nu + los + k[6] + 0.75 * (k[7] - k[0]) < 0.0


@njit(cache=True, error_model='numpy')
def evolve_fast(bin_min, bin_max, bin_avg, bin_width, log_width, log_avg, number, log_number,
                new_min, new_max, new_number, new_log_number, pow_ic,
                bpwn, old_r, new_r, vel, nelec, min_ic, gev, k, ne_lo, ne_hi, sl):
    n = number.shape[0]
    ln_rr = np.log(new_r / old_r)
    rad_rat = old_r / new_r
    rad_rat_e = np.exp(-ln_rr)
    local_ln = -ln_rr if vel < 0 else ln_rr
    early = local_ln <= 0
    av = abs(vel)
    bpos, lb, los, cthin = _synch(bpwn, nelec, np.log10(old_r), k)
    energy = 0.0
    loss = 0.0
    over = 0.0
    a = av * old_r
    b = new_r * av
    for i in range(n):
        c = 0.0
        if bpos and _thin(log_avg[i], lb, los, k):
            c = cthin
        if i >= min_ic and pow_ic[i] > 0.0:
            t = bin_avg[i] / gev
            c += pow_ic[i] / (t * t)
        if c > 0.0 and not early:
            kk = c * new_r * local_ln * old_r / gev
            lo = max(min(a * bin_min[i] / (kk * bin_min[i] + b), rad_rat_e * bin_min[i]), 0.0)
            hi = max(min(a * bin_max[i] / (kk * bin_max[i] + b), rad_rat_e * bin_max[i]), 0.0)
        elif c > 0.0:
            lo = max(rad_rat_e * bin_min[i], 0.0)
            hi = max(rad_rat_e * bin_max[i], 0.0)
        else:
            lo = rad_rat * bin_min[i]
            hi = rad_rat * bin_max[i]
        if np.isnan(lo):
            lo = 0.0
        if np.isnan(hi):
            hi = 0.0
        avg = np.sqrt(lo * hi) if lo > 0.0 and hi > 0.0 else 0.5 * (lo + hi)
        avg = min(avg, rad_rat * bin_avg[i])
        occ = number[i] > 0.0
        rl_lo = max(rad_rat * bin_min[i] - lo, 0.0)
        rl_hi = max(rad_rat * bin_max[i] - hi, 0.0)
        rl = np.sqrt(rl_lo * rl_hi) if rl_lo > 0.0 and rl_hi > 0.0 else 0.5 * (rl_lo + rl_hi)
        ne_lo[i] = lo
        ne_hi[i] = hi
        if occ:
            energy += number[i] * avg / gev
            loss += rl * number[i] / gev
            if not (lo > 0.0 or hi > 0.0):
                over += number[i]
                ne_lo[i] = -1.0
    _slopes(number, log_number, bin_width, bin_avg, log_width, log_avg, sl)
    # cooled to zero -> bin 0; skipped by _place through a zero value
    for i in range(n):
        if ne_lo[i] < 0.0:
            ne_hi[i] = -1.0
    _place_masked(ne_lo, ne_hi, number, sl, new_min, new_max, new_number)
    new_number[0] += over
    for i in range(n):
        new_log_number[i] = np.log10(new_number[i]) if new_number[i] > 0.0 else LOG_EMPTY
    return energy, loss


@njit(cache=True, error_model='numpy')
def _place_masked(ne_lo, ne_hi, number, sl, gmin, gmax, out):
    n = number.shape[0]
    vals = np.empty(n)
    for i in range(n):
        vals[i] = number[i] if ne_lo[i] >= 0.0 else 0.0
    _place(ne_lo, ne_hi, vals, sl, gmin, gmax, out)


@njit(cache=True, error_model='numpy')
def inject_fast(number, log_number, bin_min, bin_max, bin_avg, log_avg, dep,
                slopes, pow_ic, bpwn, old_r, new_r, vel, nelec, min_ic, gev, k, tmp):
    n = number.shape[0]
    first = n
    last = 0
    for i in range(n):
        if dep[i] > 0.0:
            if first == n:
                first = i
            last = i
    if first == n:
        return 0.0
    bpos, lb, los, cthin = _synch(bpwn, nelec, np.log10(old_r), k)
    cool = vel != 0.0 and (new_r - old_r) * vel > 0.0
    tau = abs(old_r * np.log(new_r / old_r) / vel) if cool else 0.0
    r0t = np.zeros((11, 10))
    kt = np.zeros((11, 10))
    for depth in range(1, 11):
        for lvl in range(depth):
            phi = 0.5 ** depth if lvl == depth - 1 else 0.75 * 0.5 ** lvl
            r0 = new_r - phi * (new_r - old_r)
            r0t[depth, lvl] = r0
            kt[depth, lvl] = abs(np.log(new_r / r0) / vel) / gev if cool else 0.0
    m = (last - first + 1) * 10
    new_lo = np.empty(m)
    new_hi = np.empty(m)
    vals = np.empty(m)
    sl = np.empty(m)
    q = 0
    for i in range(first, last + 1):
        c = 0.0
        if bpos and _thin(log_avg[i], lb, los, k):
            c = cthin
        if i >= min_ic and pow_ic[i] > 0.0:
            t = bin_avg[i] / gev
            c += pow_ic[i] / (t * t)
        num = dep[i]
        x = c * bin_max[i] / gev * tau
        depth = min(max(1 + int(np.ceil(np.log2(1.0 + 4.0 * x))), 1), 10)
        for lvl in range(depth):
            w = 0.5 ** lvl if lvl == depth - 1 else 0.5 ** (lvl + 1)
            r0 = r0t[depth, lvl]
            kk = kt[depth, lvl]
            f = r0 / new_r
            new_lo[q] = f * bin_min[i] / (1.0 + c * bin_min[i] * r0 * kk)
            new_hi[q] = f * bin_max[i] / (1.0 + c * bin_max[i] * r0 * kk)
            vals[q] = w * num
            sl[q] = slopes[i]
            q += 1
    tmp[:] = 0.0
    _place(new_lo[:q], new_hi[:q], vals[:q], sl[:q], bin_min, bin_max, tmp)
    e = 0.0
    for i in range(n):
        number[i] += tmp[i]
        e += tmp[i] * bin_avg[i]
        log_number[i] = np.log10(number[i]) if number[i] > 0.0 else LOG_EMPTY
    return e / gev
