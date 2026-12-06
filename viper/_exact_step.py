"""Exact per-step electron routines: injection over the step, cumulative remap."""
import numpy as np

from . import constants as C
from .grids import LOG_EMPTY
from .radiation import njit
from ._fast_step import _synch, _thin, _g

_x4, _w4 = np.polynomial.legendre.leggauss(4)
GX4, GW4 = 0.5 * (_x4 + 1.0), 0.5 * _w4
_x6, _w6 = np.polynomial.legendre.leggauss(6)
GX6, GW6 = 0.5 * (_x6 + 1.0), 0.5 * _w6


@njit(cache=True, error_model='numpy')
def _tcross(lo, hi, c, a):
    """Time to cool from hi to lo, dE/dt = -(c E^2 + a E)."""
    if a == 0.0:
        return (hi - lo) / (lo * c * hi) if c > 0.0 else np.inf
    return np.log1p(a * (hi - lo) / (lo * (c * hi + a))) / a


@njit(cache=True, error_model='numpy')
def _e_after(t, hi, c, a):
    """Energy a time t after hi."""
    if a == 0.0:
        return 1.0 / (1.0 / hi + c * t)
    ex = np.expm1(a * t)
    return 1.0 / (c * ex / a + (ex + 1.0) / hi)


@njit(cache=True, error_model='numpy')
def _coef(log_avg, bin_avg, pow_ic, bpwn, nelec, log_old_r, min_ic, gev, k, c):
    """Loss coefficient per bin [1/s/erg]."""
    bpos, lb, los, cthin = _synch(bpwn, nelec, log_old_r, k)
    for i in range(c.shape[0]):
        ci = 0.0
        if bpos and _thin(log_avg[i], lb, los, k):
            ci = cthin
        if i >= min_ic and pow_ic[i] > 0.0:
            t = bin_avg[i] / gev
            ci += pow_ic[i] / (t * t)
        c[i] = ci


@njit(cache=True, error_model='numpy')
def move_exact(bin_min, bin_max, bin_avg, log_avg, number, new_number,
               new_log_number, pow_ic, bpwn, old_r, new_r, vel, dt, nelec,
               min_ic, gev, k, e_top):
    """Cumulative number shifted along the cooling path; expansion only."""
    n = number.shape[0]
    ln_rr = np.log(new_r / old_r)
    rad_rat = old_r / new_r
    rad_rat_e = np.exp(-ln_rr)
    a0 = vel * old_r
    b0 = new_r * vel
    c = np.empty(n)
    _coef(log_avg, bin_avg, pow_ic, bpwn, nelec, np.log10(old_r), min_ic, gev, k, c)
    energy = 0.0
    loss = 0.0
    jtop = 0
    for i in range(n):
        if not number[i] > 0.0:
            continue
        jtop = i
        if c[i] > 0.0:
            kk = c[i] * new_r * ln_rr * old_r / gev
            lo = max(min(a0 * bin_min[i] / (kk * bin_min[i] + b0), rad_rat_e * bin_min[i]), 0.0)
            hi = max(min(a0 * bin_max[i] / (kk * bin_max[i] + b0), rad_rat_e * bin_max[i]), 0.0)
        else:
            lo = rad_rat * bin_min[i]
            hi = rad_rat * bin_max[i]
        if np.isnan(lo):
            lo = 0.0
        if np.isnan(hi):
            hi = 0.0
        avg = np.sqrt(lo * hi) if lo > 0.0 and hi > 0.0 else 0.5 * (lo + hi)
        avg = min(avg, rad_rat * bin_avg[i])
        rl_lo = max(rad_rat * bin_min[i] - lo, 0.0)
        rl_hi = max(rad_rat * bin_max[i] - hi, 0.0)
        rl = np.sqrt(rl_lo * rl_hi) if rl_lo > 0.0 and rl_hi > 0.0 else 0.5 * (rl_lo + rl_hi)
        energy += number[i] * avg / gev
        loss += rl * number[i] / gev
    if jtop < 6 or jtop >= n - 1:
        return energy, loss, False

    x0 = bin_max[jtop]
    if e_top > bin_min[jtop] and e_top < x0:
        x0 = e_top
    a = ln_rr / dt
    ns = jtop
    # node i = lower edge of bin jtop - i + 1; segment s = bin jtop - s
    z = np.empty(ns + 1)
    M = np.empty(ns + 1)
    hx = np.empty(ns + 1)
    D = np.empty(ns + 1)
    sk = np.empty(ns + 1)
    F = np.empty(ns + 1)
    tw = np.empty(ns + 1)
    inv0 = gev / x0
    z[0] = 0.0
    M[0] = 0.0
    for i in range(1, ns + 1):
        z[i] = gev / bin_min[jtop - i + 1] - inv0
        M[i] = M[i - 1] + number[jtop - i + 1]
    for s in range(1, ns):
        hx[s] = np.log(z[s + 1] / z[s])
        D[s] = np.log1p(number[jtop - s] / M[s]) / hx[s]
    for i in range(2, ns):
        d0 = D[i - 1]
        d1 = D[i]
        if d0 > 0.0 and d1 > 0.0:
            p = (d0 * hx[i] + d1 * hx[i - 1]) / (hx[i - 1] + hx[i])
            sk[i] = 2.0 * min(d0, d1, 0.5 * p)
        else:
            sk[i] = 0.0
    p = D[1] * (1.0 + hx[1] / (hx[1] + hx[2])) - D[2] * hx[1] / (hx[1] + hx[2])
    sk[1] = min(max(p, 0.05), 3.0 * max(D[1], 0.05))
    p = (D[ns - 1] * (1.0 + hx[ns - 1] / (hx[ns - 1] + hx[ns - 2]))
         - D[ns - 2] * hx[ns - 1] / (hx[ns - 1] + hx[ns - 2]))
    sk[ns] = min(max(p, 0.0), 3.0 * D[ns - 1])

    em = -np.expm1(-a * dt)
    tv = 0
    mp = 0
    tw[0] = 0.0
    F[0] = 0.0
    for i in range(1, ns + 1):
        jb = jtop - i + 1
        xi = bin_min[jb] / gev
        m = i - 1
        dz = em * (1.0 / xi + c[jb] / a) if a != 0.0 else c[jb] * dt
        if dz > z[i] - z[i - 1]:
            while tv < i:
                j2 = jtop - tv
                hi_e = x0 / gev if tv == 0 else bin_min[j2 + 1] / gev
                tw[tv + 1] = tw[tv] + _tcross(bin_min[j2] / gev, hi_e, c[j2], a)
                tv += 1
            tm = tw[i] - dt
            if tm <= 0.0:
                F[i] = M[i]
                continue
            while mp < i - 1 and tw[mp + 1] <= tm:
                mp += 1
            m = mp
            hi_e = x0 / gev if m == 0 else bin_min[jtop - m + 1] / gev
            es = _e_after(tm - tw[m], hi_e, c[jtop - m], a)
            dz = z[m + 1] - (1.0 / es - inv0)
            dz = min(max(dz, 0.0), z[m + 1] - z[m])
        zr = dz / z[m + 1]
        if m == 0:
            part = M[1] if zr >= 1.0 else -M[1] * np.expm1(sk[1] * np.log1p(-zr))
        else:
            u = min(max(-np.log1p(-zr) / hx[m], 0.0), 1.0)
            dl = (D[m] * hx[m] * u * u * (3.0 - 2.0 * u)
                  - hx[m] * sk[m] * (1.0 - u) * u * u
                  + hx[m] * sk[m + 1] * (1.0 - u) * (1.0 - u) * u)
            part = -M[m + 1] * np.expm1(-max(dl, 0.0))
        part = min(max(part, 0.0), number[jtop - m])
        F[i] = part + (M[i] - M[m + 1])

    for i in range(n):
        new_number[i] = 0.0
    for s in range(ns):
        v = number[jtop - s] - F[s + 1] + F[s]
        new_number[jtop - s] = v if v > 0.0 else 0.0
    new_number[0] = number[0] + F[ns]
    grid_e = 0.0
    for i in range(n):
        new_log_number[i] = np.log10(new_number[i]) if new_number[i] > 0.0 else LOG_EMPTY
        grid_e += new_number[i] * bin_avg[i]
    energy = grid_e / gev
    return energy, loss, True


@njit(cache=True, error_model='numpy')
def _piece(ta, tb, t_hi, e_hi, e_lo, c, a, p_above, num, amp, sl):
    """Integral over [ta, tb] of the number injected above E(T), one segment."""
    if num == 0.0:
        return p_above * (tb - ta)
    tot = 0.0
    for q in range(6):
        e = _e_after(ta + (tb - ta) * GX6[q] - t_hi, e_hi, c, a)
        lam = np.log(e / e_lo)
        if lam < 0.0:
            lam = 0.0
        tot += GW6[q] * (p_above + num - amp * lam * _g((1.0 - sl) * lam))
    return tot * (tb - ta)


@njit(cache=True, error_model='numpy')
def inject_exact(number, log_number, bin_avg, log_avg, pow_ic, bpwn, old_r,
                 new_r, dt, nelec, min_ic, gev, k, sx, sbin, snum, ssl, samp,
                 slw, sp, nlo, binnum, scale, tmp, first, last):
    """Steady injection over the step, cooled exactly; expansion only."""
    n = number.shape[0]
    S = snum.shape[0]
    c = np.empty(n)
    _coef(log_avg, bin_avg, pow_ic, bpwn, nelec, np.log10(old_r), min_ic, gev, k, c)
    a = np.log(new_r / old_r) / dt
    if first:
        for j in range(n):
            tmp[j] = 0.0
    for j in range(n):
        if binnum[j] > 0.0:
            tmp[j] += scale * binnum[j]
    tw = np.empty(S + 1)
    wc = np.empty(S + 1)
    tw[0] = 0.0
    wc[0] = 0.0
    tv = 0
    mp = 0
    for kk in range(1, S + 1):
        m = kk - 1
        xk = sx[kk] / gev
        cs = c[sbin[m]]
        rho = a + cs * xk
        d = rho * dt
        g = 0.0
        if d * (1.0 + d) < 0.01 and d * (1.0 + d) < slw[m]:
            if samp[m] > 0.0:
                g = samp[m] * (0.5 * d + rho * cs * xk * dt * dt / 6.0
                               + (1.0 - ssl[m]) * d * d / 6.0)
        else:
            f = 1.0 + cs * xk / a if a != 0.0 else 0.0
            xdz = -np.expm1(-a * dt) * f if a != 0.0 else cs * xk * dt
            lam_end = -np.log1p(-xdz) if xdz < 1.0 else np.inf
            if lam_end <= slw[m]:
                if samp[m] > 0.0:
                    for q in range(4):
                        ap = dt * GX4[q]
                        xd = -np.expm1(-a * ap) * f if a != 0.0 else cs * xk * ap
                        lam = -np.log1p(-xd)
                        g += GW4[q] * lam * _g((1.0 - ssl[m]) * lam)
                    g *= samp[m]
            else:
                while tv < kk:
                    hi_e = sx[tv] / gev
                    lo_e = sx[tv + 1] / gev
                    cc = c[sbin[tv]]
                    tw[tv + 1] = tw[tv] + _tcross(lo_e, hi_e, cc, a)
                    wc[tv + 1] = wc[tv] + _piece(tw[tv], tw[tv + 1], tw[tv], hi_e, lo_e, cc, a,
                                                 sp[tv], snum[tv], samp[tv], ssl[tv])
                    tv += 1
                tm = tw[kk] - dt
                if tm <= 0.0:
                    dk = wc[kk]
                else:
                    while mp < kk - 1 and tw[mp + 1] <= tm:
                        mp += 1
                    dk = (_piece(tm, tw[mp + 1], tw[mp], sx[mp] / gev, sx[mp + 1] / gev, c[sbin[mp]], a,
                                 sp[mp], snum[mp], samp[mp], ssl[mp])
                          + wc[kk] - wc[mp + 1])
                g = sp[kk] - dk / dt
                if g < 0.0:
                    g = 0.0
        if g != 0.0 and nlo[kk] >= 1:
            g *= scale
            tmp[nlo[kk]] -= g
            tmp[nlo[kk] - 1] += g
    if not last:
        return 0.0
    e = 0.0
    for i in range(n):
        if tmp[i] > 0.0:
            number[i] += tmp[i]
            e += tmp[i] * bin_avg[i]
        log_number[i] = np.log10(number[i]) if number[i] > 0.0 else LOG_EMPTY
    return e / gev


def _pint(lo, hi, p):
    if abs(p - 1.0) < 1e-12:
        return np.log(hi / lo)
    return (hi ** (1.0 - p) - lo ** (1.0 - p)) / (1.0 - p)


def segments(grid, unit, e_lo=None, e_hi=None, e_break=0.0, p1=0.0, p2=0.0,
             shape=None):
    """Static arrays for inject_exact, from the deposit of unit energy.

    shape None: broken power law (analytic); else a callable dN/dE(E).
    """
    n = grid.n_bins
    occ = np.flatnonzero(unit[1:n - 1] > 0) + 1
    if occ.size == 0:
        return None
    jt, jb = int(occ[-1]), int(occ[0])
    top = grid.bin_max[jt]
    if e_hi is not None and grid.bin_min[jt] < e_hi < top:
        top = e_hi
    bot = grid.bin_min[jb]
    if e_lo is not None and bot < e_lo < grid.bin_max[jb]:
        bot = e_lo
    broken = shape is None and e_break > 0 and p2 != 0
    nodes = [top] + [grid.bin_min[j] for j in range(jt, 0, -1)]
    extra = [bot] + ([e_break] if broken else [])
    for v in extra:
        if grid.bin_min[1] < v < top and not np.any(np.isclose(nodes, v, rtol=1e-12)):
            nodes.append(v)
    sx = np.array(sorted(nodes, reverse=True))
    hi, lo = sx[:-1], sx[1:]
    mid = np.sqrt(hi * lo)
    sbin = np.clip(np.searchsorted(grid.bin_max, mid, side='left'), 0, n - 1)
    inside = mid > bot
    if shape is None:
        if broken:
            ssl = np.where(mid < e_break, p1, p2)
            q = np.array([_pint(l / e_break, h / e_break, s)
                          for l, h, s in zip(lo, hi, ssl)])
        else:
            ssl = np.full(len(mid), float(p1))
            q = np.array([_pint(l / top, h / top, p1) for l, h in zip(lo, hi)])
        q = np.where(inside, q, 0.0)
        snum = q * (unit.sum() / q.sum())
    else:
        with np.errstate(all='ignore'):
            f1, f0 = shape(mid * 1.01), shape(mid / 1.01)
            ssl = -np.log(f1 / f0) / np.log(1.01 ** 2)
        ssl = np.where(np.isfinite(ssl), np.clip(ssl, -50.0, 50.0), 0.0)
        snum = np.where(inside, unit[sbin], 0.0)
    ssl = np.where(inside, ssl, 0.0)
    slw = np.log(hi / lo)
    u = (1.0 - ssl) * slw
    gg = np.where(np.abs(u) > 1e-8, np.expm1(u) / np.where(u == 0, 1.0, u), 1.0 + 0.5 * u)
    samp = snum / (slw * gg)
    sp = np.concatenate(([0.0], np.cumsum(snum)))
    binnum = np.zeros(n)
    np.add.at(binnum, sbin, snum)
    edge = {float(grid.bin_min[j]): j for j in range(1, jt + 1)}
    nlo = np.array([edge.get(float(v), -1) for v in sx], dtype=np.int64)
    return (np.ascontiguousarray(sx), sbin.astype(np.int64), snum, ssl, samp,
            slw, sp, nlo, binnum)


def maxwellian_shape(kT):
    mec2 = C.mec2_keV * 1.0e-6
    theta = kT / mec2

    def f(e):
        g = e / mec2 + 1.0
        return g * np.sqrt(g * g - 1.0) * np.exp(-g / theta)
    return f
