# -*- coding: utf-8 -*-
"""Fig. 5 of the Letter (End Matter B, LSD_likelihood). (a) density of the matched-filter output of one
bin, p(z) = (1-lam) N(z) + lam N(z-a), for several image SNRs a. (b) Fisher
information per expected image, I/lam, against a for three occupancies,
with the faint limit, the crossover a_x, the floor a = 3 of the forecasts
and the range of thresholds a_* of the counterpart count (ET, windows of
100 s to 10 d). Run from the repo root.
Output: plots/supplemental/LSD_likelihood.{pdf,png}"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N = lambda z: np.exp(-z**2/2)/np.sqrt(2*np.pi)


def g(lam, a):
    """int (L1-L0)^2/p dz: Fisher information on lam of one bin"""
    zg = np.linspace(-10, a + 10, 6000)
    L0, L1 = N(zg), N(zg - a)
    p = (1 - lam)*L0 + lam*L1
    return np.trapz(np.where(p > 1e-300, (L1 - L0)**2/p, 0.), zg)


lam0 = 1e-2                    # illustrative (realistic values are lower)
a_list = (2., 4., 6., 8.)
A_FLOOR, A_STAR = 3., (6.7, 8.0)
z = np.linspace(-5, 12.5, 2000)

plt.style.use('sty.mplstyle')
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 18,
                     'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'lines.linewidth': 2.2, 'axes.linewidth': 1.2})
noise, ink, count = '#9e9e9e', '#474747', '#845B97'
blues = plt.cm.Blues(np.linspace(0.45, 1., len(a_list)))
fig, (a1, a3) = plt.subplots(2, 1, figsize=(7, 8.6),
                             gridspec_kw=dict(hspace=0.36))

# (a) the density
a1.semilogy(z, N(z), c=noise, lw=4.5, zorder=1)
for a, c in zip(a_list, blues):
    a1.semilogy(z, (1 - lam0)*N(z) + lam0*N(z - a), c=c, zorder=2)
    if a >= 4:
        a1.text(a, lam0*N(0)*1.6, r'$a=%.0f$' % a, color=c, ha='center',
                fontsize=14.5)
a1.text(2.9, 0.05, r'$a=2$', color=blues[0], fontsize=14.5)
a1.text(-4.5, 4e-7, 'gray: noise only', color=ink, fontsize=14)
a1.text(11.9, 0.12, r'$\lambda=10^{-2}$', ha='right', fontsize=15)
a1.set(xlim=(-5, 12.5), ylim=(1e-7, 1.5), xlabel=r'filter output $z_i$',
       ylabel=r'$p(z_i)$')

# (b) information per expected image
aa = np.linspace(0.3, 9, 150)
grays = ('#9e9e9e', '#6b6b6b', '#1a1a1a')
a3.axvspan(0, A_FLOOR, color='0.5', alpha=0.13, lw=0, zorder=0)
a3.axvspan(*A_STAR, color=count, alpha=0.16, lw=0, zorder=0)
for lam, c in zip((1e-2, 1e-4, 1e-6), grays):
    y = np.array([lam*g(lam, a) for a in aa])
    a3.semilogy(aa, y, c=c, label=r'$\lambda=10^{%d}$' % np.log10(lam))
    a3.semilogy(aa, lam*np.expm1(aa**2), c=c, ls=':', lw=1.5)
    ax_ = np.sqrt(np.log(1/lam))
    a3.plot(ax_, lam*g(lam, ax_), 'o', c=c, ms=8, mec='w', mew=1.2,
            zorder=5)
    print(f"lam = {lam:.0e}: a_x = {ax_:.2f}, I/lam at a = 3, 4, 5, 6, 7:",
          ", ".join(f"{lam*g(lam, a):.2f}" for a in (3, 4, 5, 6, 7)))
a3.axhline(1, c=count, ls='--', lw=1.6)
a3.text(0.15, 2.2, 'one image, one count', color=count, fontsize=14)
a3.text(A_FLOOR/2, 3e-7, 'not used\n' r'($a<3$)', color=ink, ha='center',
        va='bottom', fontsize=13.5)
a3.text(np.mean(A_STAR), 3e-7, 'count\n' r'threshold $a_*$', color=count,
        ha='center', va='bottom', fontsize=13.5)
a3.plot([], [], c=grays[1], ls=':', lw=1.5,
        label=r'$\lambda\,(e^{a^2}-1)$')
a3.plot([], [], 'o', c=grays[1], ms=8, mec='w', mew=1.2,
        label=r'$a_\times$')
a3.legend(frameon=False, loc='center right', fontsize=14,
          bbox_to_anchor=(0.74, 0.36), handlelength=1.5)
a3.set(xlim=(0, 9), ylim=(1e-7, 12), xlabel=r'image SNR $a_i$',
       ylabel=r'information per image, $I/\lambda$')
for ax_, lab in ((a1, '(a)'), (a3, '(b)')):
    ax_.set_title(lab, fontsize=15, loc='left')
for ext in ('pdf', 'png'):
    fig.savefig('plots/supplemental/LSD_likelihood.' + ext,
                bbox_inches='tight', dpi=150)
