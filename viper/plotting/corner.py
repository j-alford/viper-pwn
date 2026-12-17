"""Corner plots and TeX labels for MCMC chains."""

from __future__ import annotations

import numpy as np




_PARAM_TEX = {
    'esn': r'$E_{\rm SN}$ [$10^{51}$ erg]',
    'mej': r'$M_{\rm ej}$ [$M_\odot$]',
    'n_ism': r'$n_{\rm ISM}$ [cm$^{-3}$]',
    'braking_index': r'$n$',
    'tau_sd': r'$\tau_{\rm sd}$ [yr]',
    'eta_b': r'$\eta_B$',
    'e_min': r'$E_{\rm min}$ [GeV]',
    'e_max': r'$E_{\rm max}$ [TeV]',
    'e_break': r'$E_{\rm break}$ [GeV]',
    'p1': r'$p_1$',
    'p2': r'$p_2$',
    'distance': r'$d$ [kpc]',
    'ic_temp_1': r'$T_{\rm IC,1}$ [K]',
    'ic_norm_1': r'$u_{\rm IC,1}$ [eV cm$^{-3}$]',
    'ic_temp_2': r'$T_{\rm IC,2}$ [K]',
    'ic_norm_2': r'$u_{\rm IC,2}$ [eV cm$^{-3}$]',
}

_PARAM_TEX_SHORT = {
    'esn': r'$E_{\rm SN}$',
    'mej': r'$M_{\rm ej}$',
    'n_ism': r'$n_{\rm ISM}$',
    'braking_index': r'$n$',
    'tau_sd': r'$\tau_{\rm sd}$',
    'eta_b': r'$\eta_B$',
    'e_min': r'$E_{\rm min}$',
    'e_max': r'$E_{\rm max}$',
    'e_break': r'$E_{\rm break}$',
    'p1': r'$p_1$',
    'p2': r'$p_2$',
    'distance': r'$d$',
    'ic_temp_1': r'$T_{\rm IC,1}$',
    'ic_norm_1': r'$u_{\rm IC,1}$',
    'ic_temp_2': r'$T_{\rm IC,2}$',
    'ic_norm_2': r'$u_{\rm IC,2}$',
}

_PARAM_UNIT_LABEL = {
    'esn': r'$10^{51}$ erg',
    'mej': r'$M_\odot$',
    'n_ism': r'cm$^{-3}$',
    'tau_sd': 'yr',
    'e_min': 'GeV',
    'e_max': 'TeV',
    'e_break': 'GeV',
    'distance': 'kpc',
    'ic_temp_1': 'K',
    'ic_temp_2': 'K',
    'ic_norm_1': r'eV cm$^{-3}$',
    'ic_norm_2': r'eV cm$^{-3}$',
}

_PARAM_SCALE = {
    'e_max': 1e-3,
    'distance': 1e-3,
}

_INNER, _OUTER = 'xkcd:red', 'xkcd:salmon'
_ORDER = ['esn', 'mej', 'n_ism', 'braking_index', 'tau_sd', 'age', 'i_ns',
          'distance', 'eta_b', 'e_min', 'e_break', 'e_max', 'p1', 'p2',
          'ic_temp_1', 'ic_norm_1', 'ic_temp_2', 'ic_norm_2']


def _ticks(axis, rng, log, labelled):
    from matplotlib.ticker import (MaxNLocator, FixedLocator, FixedFormatter,
                                   NullFormatter)
    if not log:
        v = MaxNLocator(3).tick_values(*rng)
        pad = 0.12 * (rng[1] - rng[0])
        v = v[(v > rng[0] + pad) & (v < rng[1] - pad)]
        axis.set_major_locator(FixedLocator(v))
        if not labelled:
            axis.set_major_formatter(NullFormatter())
        return
    pad = 0.04 * (rng[1] - rng[0])
    for mant in ((1,), (1, 3), (1, 2, 5)):
        v = np.array([m * 10.0 ** k for k in range(-12, 13) for m in mant])
        v = v[(np.log10(v) > rng[0] + pad) & (np.log10(v) < rng[1] - pad)]
        if len(v) >= 2:
            break
    if len(v) > 4:
        v = v[::int(np.ceil(len(v) / 4))]
    axis.set_major_locator(FixedLocator(np.log10(v)))
    axis.set_major_formatter(FixedFormatter([f'{x:g}' for x in v])
                             if labelled else NullFormatter())


def plot_corner(h5file, config, burn_frac=0.2, params=None,
                figsize=None, save=None, chi2_cut=None, **corner_kwargs):
    """Make a corner plot from an MCMC chain.

    Parameters
    ----------
    h5file : str
        Path to the emcee HDF5 backend file.
    config : _FitSpec
        The fit specification (from build_fit_spec).
    burn_frac : float
        Fraction of chain to discard as burn-in (default 0.2).
    params : list of str, optional
        Subset of parameter names to plot. None for all.
    figsize : tuple, optional
        Figure size in inches.
    save : str, optional
        Path to save the figure.
    chi2_cut : float, optional
        Drop samples with chi2 > chi2_cut (default best_chi2 + 15).
    **corner_kwargs
        Extra kwargs passed to corner.corner().

    Returns
    -------
    fig : Figure
    flat_phys : ndarray
        The physical-units samples used for plotting.
    """
    import emcee
    try:
        import corner
    except ImportError:
        raise ImportError("pip install corner")

    backend = emcee.backends.HDFBackend(h5file, read_only=True)
    chain = backend.get_chain()
    lps = backend.get_log_prob()
    nburn = int(chain.shape[0] * burn_frac)
    flat = chain[nburn:].reshape(-1, chain.shape[2])
    flat_lps = lps[nburn:].reshape(-1)

    best_lp = np.max(flat_lps)
    if chi2_cut is None:
        chi2_cut = -2 * best_lp + 15
    mask = -2 * flat_lps < chi2_cut
    flat = flat[mask]
    n_dropped = (~mask).sum()
    if n_dropped > 0:
        print(f"Dropped {n_dropped}/{len(mask)} samples "
              f"(chi2 > {chi2_cut:.0f})")

    flat_phys = flat.copy()
    for i, fp in enumerate(config.free_params):
        if fp.log:
            flat_phys[:, i] = 10**flat[:, i]
        scale = _PARAM_SCALE.get(fp.name, 1.0)
        if scale != 1.0:
            flat_phys[:, i] *= scale

    all_names = config.param_names
    all_labels = [_PARAM_TEX.get(n, n) for n in all_names]
    units = dict(_PARAM_UNIT_LABEL)
    for i, name in enumerate(all_names):
        if name not in ('e_min', 'e_max', 'e_break'):
            continue
        gev = flat_phys[:, i] / _PARAM_SCALE.get(name, 1.0)
        med = np.median(gev)
        unit, f = (('PeV', 1e-6) if med >= 1e6 else
                   ('TeV', 1e-3) if med >= 1e3 else ('GeV', 1.0))
        flat_phys[:, i] = gev * f
        units[name] = unit
        all_labels[i] = f"{_PARAM_TEX_SHORT[name]} [{unit}]"

    if params is None:
        params = sorted(all_names, key=lambda n: (
            _ORDER.index(n) if n in _ORDER else len(_ORDER)))
    idx = [all_names.index(n) for n in params]
    flat_phys = flat_phys[:, idx]
    labels = [all_labels[i] for i in idx]

    ndim = flat_phys.shape[1]
    lo, hi = np.percentile(flat_phys, [2.5, 97.5], axis=0)
    logax = (lo > 0) & (hi > 5 * lo)
    shown = np.where(logax, np.log10(np.where(flat_phys > 0, flat_phys, 1.0)),
                     flat_phys)
    ranges = []
    for i in range(ndim):
        a, b = np.percentile(shown[:, i], [1.0, 99.0])
        pad = 0.08 * (b - a)
        ranges.append((max(a - pad, shown[:, i].min()),
                       min(b + pad, shown[:, i].max())))

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style = {'font.family': 'serif', 'font.serif': ['CMU Serif', 'DejaVu Serif'],
             'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
             'text.usetex': False}
    defaults = dict(color='xkcd:red', bins=40, smooth=1.0,
                    plot_datapoints=False, plot_density=False,
                    levels=(0.393, 0.865), max_n_ticks=3, labelpad=0.1,
                    range=ranges, label_kwargs={'fontsize': 14},
                    contour_kwargs={'colors': [_OUTER, _INNER],
                                    'linewidths': [1.2, 1.8]})
    defaults.update(corner_kwargs)

    with plt.rc_context(style):
        side = 1.55 * ndim + 1.4
        w, h = size = figsize or (side, side)
        fig = corner.corner(shown, labels=labels,
                            fig=plt.figure(figsize=size), **defaults)
        fig.subplots_adjust(wspace=0, hspace=0, left=1.1 / w,
                            bottom=1.1 / h, right=1 - 0.2 / w,
                            top=1 - 0.3 / h)
        axes = np.array(fig.axes).reshape(ndim, ndim)
        for i, name in enumerate(params):
            q16, q50, q84 = np.percentile(flat_phys[:, i], [16, 50, 84])
            half = max(0.5 * (q84 - q16), 1e-300)
            d = 1 - int(np.round(np.log10(half) - 0.2))
            r = lambda v: f"{round(v, d):.{max(d, 0)}f}"
            title = (f"${r(q50)}^{{+{r(q84 - q50)}}}"
                     f"_{{-{r(q50 - q16)}}}$")
            unit = units.get(name, '')
            if unit:
                title += f" {unit}"
            axes[i, i].set_title(title, fontsize=11, pad=5)
            for j in range(ndim):
                ax = axes[i, j]
                if j > i:
                    ax.set_visible(False)
                    continue
                ax.tick_params(labelsize=10, direction='in',
                               top=j < i, right=j < i)
                _ticks(ax.xaxis, ranges[j], logax[j], i == ndim - 1)
                if j < i:
                    _ticks(ax.yaxis, ranges[i], logax[i], j == 0)
        fig.align_labels()
        if ndim > 2:
            lines = [Line2D([], [], color=_INNER, lw=1.8,
                            label='39 % of samples'),
                     Line2D([], [], color=_OUTER, lw=1.2,
                            label='86 % of samples')]
            fig.legend(handles=lines, loc='upper right',
                       bbox_to_anchor=(0.97, 0.95), frameon=False,
                       fontsize=min(16, 3 * ndim))
        if save:
            fig.savefig(save)

    return fig, flat_phys
