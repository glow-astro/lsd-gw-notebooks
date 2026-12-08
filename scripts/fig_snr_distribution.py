# -*- coding: utf-8 -*-
"""Fig. 4 of the Letter (End Matter A, N0_SNR_distrib_4) from the exact
multi-lens sweep (snr_sweep.py -> data/N0_SNR2_exact_disk.npz).

Approximate (isolated lenses): mean kappa_c (exact), median and bands
from data/N0_SNR2_statistics_mu.txt (1e5 realizations per bin).
Simulated: median from the sweep; the mean is estimated with the
isolated-lens sum of the same realization as a control variate,
    <rho2> = kappa_c + < rho2_sim - rho2_iso >,
which removes the sampling noise of the rare aligned lenses (they enter
both terms). Error bars: bootstrap of the difference.
NORM=prim divides the simulated power by the magnification of the
primary image (the observed event); COMP=1 uses the runs with the mean
density compensated. The default input keeps only the images inside the
disk of lenses (snr_sweep.py, last column). Run from the repo root."""
import os, sys, numpy as np, matplotlib; sys.path.insert(0, '.'); matplotlib.use('Agg')
import matplotlib.pyplot as plt
import lsd
from scipy.interpolate import interp1d

IN = os.environ.get('IN', 'data/N0_SNR2_exact_disk.npz')
NORM = os.environ.get('NORM', ''); COMP = os.environ.get('COMP', '') == '1'
OUT = os.environ.get('OUT', 'plots/paper/N0_SNR_distrib_4')
d = np.load(IN); kappas = d['kappas']
rng = np.random.default_rng(0)
rows = []
for ik, k in enumerate(kappas):
    if 'k%02d' % ik not in d.files: continue
    r = d['k%02d' % ik]; r = r[np.isfinite(r[:, 0]) & np.isfinite(r[:, 1])]
    # a = 1: images inside the disk of lenses only (last column), if stored
    sim = r[:, 1 if COMP else (10 if r.shape[1] > 10 else 0)].copy(); iso = r[:, 2]
    if NORM == 'prim': sim /= r[:, 9 if COMP else 8]
    diff = sim - iso
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(400)])
    q = np.quantile(sim, [0.05, 0.5, 0.95])
    bq = np.array([np.median(sim[rng.integers(0, len(sim), len(sim))]) for _ in range(400)])
    rows.append((k, k + diff.mean(), boot.std(), q[1], bq.std(), q[0], q[2], sim.mean(), len(sim),
                 (r[:, 7 if COMP else 5] != 0).mean()))
    print('kappa=%.3f n=%d  mean %.4g +- %.2g (raw %.4g)  median %.4g +- %.2g  incomplete %.1f%%'
          % (k, len(sim), k + diff.mean(), boot.std(), sim.mean(), q[1], bq.std(), 100*rows[-1][-1]))
R = np.array(rows)

plt.style.use('sty.mplstyle')
Nb, m_, mn_, q01, q05, q50, q95, q99 = np.loadtxt('data/N0_SNR2_statistics_mu.txt')
fig, ax = plt.subplots()
ax.loglog(Nb, Nb, c='k', zorder=5)
ax.loglog(Nb, q50, '-.', c='k', zorder=6)
ax.fill_between(Nb, q05, q95, color='gray', alpha=0.35)
ax.fill_between(Nb, q01, q99, color='gray', alpha=0.18)
ax.errorbar(R[:, 0], R[:, 1], yerr=R[:, 2], fmt='x-', c='r', label='Mean', zorder=7)
ax.errorbar(R[:, 0], R[:, 3], yerr=R[:, 4], fmt='x--', c='r', label='Median', zorder=7)
leg1 = ax.legend(title='Simulated', loc='upper left', ncol=2, frameon=False)
h1, = ax.plot([], c='k', label='Mean'); h2, = ax.plot([], '-.', c='k', label='Median')
ax.legend(handles=[h1, h2], title='Approximate', loc='lower right', ncol=2, frameon=False)
ax.add_artist(leg1)
ax.set_xlim(1e-2, 1); ax.set_ylim(1e-5, 1e2)
ax.set_xlabel(r'$\kappa_c$')
ax.set_ylabel(r'$\rho^2_{\rm LSD}/\rho^2_0$')
ax.grid(alpha=0.3)
zg = np.geomspace(0.05, 15, 200); tg = lsd.tau_pl_v(zg)
k2z = interp1d(tg, zg, fill_value='extrapolate'); z2k = interp1d(zg, tg, fill_value='extrapolate')
sec = ax.secondary_xaxis('top', functions=(lambda k: k2z(k), lambda z: z2k(z)))
ax.tick_params(axis='x', which='both', top=False)
sec.set_xlabel(r'$z_S(\bar\kappa_c, f_c=1)$', labelpad=14)
fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', bbox_inches='tight')
print('saved', OUT)
