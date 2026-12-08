# -*- coding: utf-8 -*-
"""Fig. 3 of the Letter: LSD (mixture statistic,
with noise) against the standard catalog pair analysis, both computed in the
same population pipeline, and the existing lensing limits.
Top: 90% limit on f_c after 1 yr versus lens mass. Thick solid: LSD (mixture
likelihood, forecast_mixture.py). Dashed: catalog pairs, brighter image
above 8, fainter above 7 and delay longer than the signal duration (Barsode
et al. 2024, forecast_pairs.py). Colored shading: abundances probed
by LSD and not by the pairs. The LSD line is thin where the counterpart count
gives no limit, i.e. the limit rests on sub-threshold images only (THIN_SUB=0
to disable). The mixture uses only images with SNR above A_MIN (default 3,
runs of forecast_mixture.py with A_MIN=3; A_MIN=0 reads the runs without
the floor, whose low-mass shoulder rests on images below the noise).
Bottom: gain f_c(pairs)/f_c(LSD), drawn where the pairs give a limit
(f_c < 1) and up to GMAX (default 100). PAIRS_1S=1 adds the gain against
pairs accepted down to a delay of 1 s instead of the signal duration (band,
or dotted lines for three networks). WASH=1 shades everything above the
pairs (OTHER_RATE=1 adds the other merger-rate evolution as thin lines).
Current limits: lensing only (DES supernovae, O3 diffraction, O1-O3 pairs,
compact radio sources); DYN=1 adds the digitized dynamical limits and
LIMITS=0 removes the radio and dynamical curves.
The model-dependent primordial black hole curves of the old Fig. 3 (CMB
accretion, ET merger rates) are not drawn: the files end below 2e4 Msun.
Environment: RATE_Z=MD (star-formation history, fiducial of the Letter) or ''
(constant comoving rate); NETS (default LVK_O5,LVK_Asharp,ET,CE);
PAIRS_1S (default 1). The defaults reproduce the figure of the Letter.
PUBLISHED=1 overlays the published single-lens (wave optics) forecasts.
Run from the repo root; reads the cached forecasts of data/forecast/
(scripts/run_forecasts.sh recomputes them)."""
import os
# configuration of the Letter
os.environ.setdefault('RATE_Z', 'MD'); os.environ.setdefault('PAIRS_1S', '1')
LETTER_NETS = 'LVK_O5,LVK_Asharp,ET,CE'
import os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.interpolate import PchipInterpolator

D = 'data/forecast/'
RATE_Z = os.environ.get('RATE_Z', ''); PUBLISHED = os.environ.get('PUBLISHED', '') == '1'
COL = {'LVK_O4': 'teal', 'LVK_O5': 'navy', 'LVK_Asharp': 'royalblue', 'ET': 'purple', 'CE': 'dodgerblue'}
nets = os.environ.get('NETS', LETTER_NETS).split(',')
OUT = os.environ.get('OUT', 'plots/paper/LSD_vs_standard' if (RATE_Z == 'MD' and not PUBLISHED and 'NETS' not in os.environ)
                     else 'plots/supplemental/LSD_vs_standard' + ('_' + RATE_Z if RATE_Z else '')
                     + ('_published' if PUBLISHED else '') + ('_' + '_'.join(nets) if 'NETS' in os.environ else ''))
S = dict(np.load(D + 'pairs.npz'))
if os.path.exists(D + 'pairs_LVK_Asharp.npz'):          # A# network, run separately
    S.update({k: v for k, v in np.load(D + 'pairs_LVK_Asharp.npz').items() if k != 'M0s'})
Mf = np.geomspace(1e2, 1e9, 400)

A_MIN = os.environ.get('A_MIN', '3')               # floor on the image SNR used by the mixture ('0': none)
FLOORED = {'': {'LVK_O5': 'LVK_O5', 'ET': 'ET_CE', 'CE': 'ET_CE'},
           'MD': {'LVK_Asharp': 'LVK_Asharp', 'LVK_O5': 'LVK_O5_ET_CE', 'ET': 'LVK_O5_ET_CE', 'CE': 'LVK_O5_ET_CE'}}
def mixfile(net, rate):
    if A_MIN != '0' and net in FLOORED.get(rate, {}):
        f = D + 'lsd_mixture_' + FLOORED[rate][net] + '_amin' + A_MIN + ('_' + rate if rate else '') + '.npz'
        if os.path.exists(f): return f
        print('  no floored run for', net, rate or 'const', ': using the run without floor')
    if rate == '' and net in ('LVK_O5', 'ET'): return D + 'lsd_mixture.npz'
    return D + 'lsd_mixture_' + net + ('_' + rate if rate else '') + '.npz'
def smooth(M, f):
    """log-log monotone interpolation on the fine grid, capped at 1e3"""
    return np.exp(PchipInterpolator(np.log(M), np.log(np.clip(f, 1e-30, 1e3)))(np.log(Mf)))
THR7 = os.environ.get('PAIRS_THR7', '') == '1'
def load(net, rate):
    d = np.load(mixfile(net, rate)); tag = net + ('_' + rate if rate else '')
    mix = np.array(d[net + '_mix'], float); big = mix >= 1.         # clipped at 1 in the run
    mix[big] = np.maximum(2.3/np.maximum(d[net + '_Neff_tab'][-1][big], 1e-30), 1.)
    return dict(lsd=smooth(d['M0s'], mix), count=smooth(d['M0s'], d[net + '_count_opt']),
                **{k: smooth(S['M0s'], S[tag + '_' + k]) for k in ('pairs_30s', 'indep_dur')},
                # pairs inside the LSD window, fainter image above the
                # false-alarm threshold of the counterpart count ('fap' keys
                # of forecast_pairs.py): delay > max(duration, T_min)
                # and delay > T_min. PAIRS_THR7=1: fixed threshold of 7
                pairs_dur=smooth(S['M0s'], S[tag + ('_pairs_dur1' if THR7 else '_pairs_fap')]),
                pairs_1s=smooth(S['M0s'], S[tag + ('_pairs_1s' if THR7 else '_pairs_1s_fap')]))
nets = [n for n in nets if os.path.exists(mixfile(n, RATE_Z))]
res = {(n, r): load(n, r) for n in nets for r in ('', 'MD') if os.path.exists(mixfile(n, r))}
def extend_data(dat, new_x_max=1e10):
    new_x = np.linspace(dat[-1, 0], new_x_max, 100)
    return np.vstack((dat, np.column_stack((new_x, np.full_like(new_x, dat[-1, 1])))))

plt.style.use('sty.mplstyle')
fig, (ax, bx) = plt.subplots(2, 1, figsize=(15, 15.2), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.04))

# ---- existing limits (solid, filled) ----------------------------------------
GWS = 'data/external/gw_space_lensing/'
SNE = extend_data(np.loadtxt(GWS + 'SNe_DES.txt'))  # Shah et al. (DES 5 yr) 2024, f < 0.12; flat above 1e4 Msun
dat = SNE
# colors: electromagnetic limits (supernovae, radio) in gray, the existing
# GW limits in a bright color (GW_COL), next to the GW forecasts
# (a cold color: no matter involved; not orange, the supernova color of the published figure)
GW_COL = os.environ.get('GW_COL', '#27b3a6'); GW_EDGE = os.environ.get('GW_EDGE', '#0b5c55')
ax.loglog(dat[:, 0], dat[:, 1], color='k', alpha=0.5, lw=2, zorder=11)
ax.fill_between(dat[:, 0], dat[:, 1], 1.1, color='0.62', alpha=.85, lw=0, zorder=10)
# diffraction searches in the full O3 (LVK, arXiv:2304.08393, Fig. 6, method
# of Basak et al. 2022), Jeffreys prior: strongest and weakest limit over the
# redshift distributions (CoG_figures/LVK_O3.txt is the strongest one)
dat = np.loadtxt('data/external/LVK_O3_lensing/fDM_O3_microlensing.txt')
ax.plot(dat[:, 0], dat[:, 1], color=GW_EDGE, lw=2, zorder=21)
ax.fill_between(dat[:, 0], dat[:, 2], 1.1, color=GW_COL, alpha=.95, lw=0, zorder=20)
ax.fill_between(dat[:, 0], dat[:, 1], dat[:, 2], color=GW_COL, alpha=.5, lw=0, zorder=20)
# Barsode et al. 2024, O1-O3 pairs: f < 0.4-0.6 over 1e6-1e9 Msun (quoted range;
# SCHEMATIC, replace by the digitized Fig. 5 of arXiv:2405.15878)
ax.fill_between([1e6, 1e9], 0.6, 1.1, color=GW_COL, alpha=.95, lw=0, zorder=20)
ax.fill_between([1e6, 1e9], 0.4, 0.6, color=GW_COL, alpha=.5, lw=0, zorder=20)
ax.plot([1e6, 1e6, 1e9], [1.1, 0.4, 0.4], color=GW_EDGE, lw=2, zorder=21)
ax.annotate('SNe Ia', (1.25e2, 0.26), color='k', alpha=0.8, zorder=100, fontsize=25, va='center')
ax.annotate('LVK O3', (1.25e2, 0.80), color='k', zorder=100, fontsize=17, va='center')
ax.annotate('LVK O1--O3 pairs', (2e7, 0.66), color='k', zorder=100, fontsize=21)
# digitized limits from the GW-Space 2050 lensing chapter (provenance in
# data/external/gw_space_lensing/README.txt). LIMITS=0 leaves them out.
# Lensing of compact radio sources is filled like the other lensing limits
# (lighter, it overlaps the forecasts). The figure compares lensing methods,
# so the dynamical limits (model dependent: heating of ultra-faint dwarfs,
# wide binaries, globular clusters, the Galactic disk) are drawn only with
# DYN=1, as thin dash-dotted lines without filling
LIMITS = os.environ.get('LIMITS', '1') == '1'
DYNAMICS = LIMITS and os.environ.get('DYN', '') == '1'
csv2 = lambda name: np.genfromtxt(GWS + name, delimiter=',', skip_header=1, usecols=(0, 1))
cur = {}                                           # current limits on the grid Mf (inf outside their range)
def on_grid(dat):
    o = np.argsort(dat[:, 0])
    return np.exp(np.interp(np.log(Mf), np.log(dat[o, 0]), np.log(dat[o, 1]), left=np.inf, right=np.inf))
if LIMITS:
    dat = csv2('radio_lensing.csv'); cur['radio'] = on_grid(dat)
    ax.fill_between(dat[:, 0], dat[:, 1], 1.1, color='gray', alpha=.4, lw=0, zorder=2)
    ax.plot(dat[:, 0], dat[:, 1], color='k', alpha=0.5, lw=2, zorder=21)
    ax.annotate('Radio', (1.6e6, 0.041), color='k', alpha=0.8, zorder=100, fontsize=21, ha='left', va='center')
    DYN = (('ufd_heating_2311.07654.csv', 'UFD heating', (2.5e5, 4.5e-3), 42),
           ('wide_binaries_ufd_2509.04555v2.csv', 'Wide binaries', (3e2, 1.15e-3), -16),
           ('gc_disruption.csv', 'GCs', (6e6, 2.15e-2 if RATE_Z else 1.05e-2), 0),
           ('disk_heating.csv', 'Disk', (4e8, 4.6e-3), -43))
    for name, lab, xy, rot in DYN if DYNAMICS else ():
        dat = csv2(name); cur[lab] = on_grid(dat)
        ax.plot(dat[:, 0], dat[:, 1], '-.', color='0.35', lw=1.8, zorder=22)
        ax.annotate(lab, xy, color='0.3', zorder=100, fontsize=18, rotation=rot, ha='center', va='center')

# ---- LSD and catalog pairs --------------------------------------------------
c1 = lambda f: np.clip(f, None, 1.2)
LAB = {'LVK_Asharp': (2e8, -1), 'LVK_O5': (2e8, -1), 'ET': (2e8, +1), 'CE': (2e8, -1)}       # label position: mass, below LSD / above pairs
for i, n in enumerate(nets):
    r = res[(n, RATE_Z)]; c = COL[n]
    if os.environ.get('WASH', '') == '1':          # faint shading of everything above the pairs
        ax.fill_between(Mf, c1(r['pairs_dur']), 1.2, color=c, alpha=0.07, lw=0, zorder=3)
    ax.loglog(Mf, c1(r['pairs_dur']), '--', color=c, lw=2.5, zorder=30)
    if os.environ.get('PAIRS_1S', '') == '1':      # pairs accepted at any delay beyond 1 s
        ax.loglog(Mf, c1(r['pairs_1s']), ':', color=c, lw=3, zorder=30)
    # thick where the counterpart count alone gives a limit (resolvable
    # images), thin where only the sub-threshold stacking of the mixture does
    res_im = r['count'] < 1. if os.environ.get('THIN_SUB', '1') == '1' else np.ones_like(Mf, bool)
    # band gained by LSD: only over the robust (thick) part of the line, the
    # same mass range as the shading of the gain panel
    ax.fill_between(Mf, c1(r['lsd']), c1(r['pairs_dur']), where=res_im, color=c, alpha=0.28, lw=0, zorder=4)
    ax.loglog(Mf, c1(r['lsd']), '-', color=c, lw=2, zorder=31)
    ax.loglog(Mf, np.where(res_im, c1(r['lsd']), np.nan), '-', color=c, lw=5, zorder=31)
    print(f"  {n}: resolvable images (count < 1) above M = {Mf[res_im][0]:.2g}")
    xl, side = LAB.get(n, (2e8, -1)); k = np.argmin(abs(Mf - xl))
    yl = r['lsd'][k]/1.25 if side < 0 else r['pairs_dur'][k]*1.2
    ax.annotate(n.replace('_', ' ').replace('LVK Asharp', r'LVKI A$^\sharp$'), (xl, yl), color=c, ha='center', va='top' if side < 0 else 'bottom', fontsize=32, zorder=100)
if PUBLISHED:                                      # published single-lens (wave optics) forecasts, own ranges
    for f, c, s in (('data/external/PBHbounds/GW-Lensing.txt', 'navy', 1.), ('data/ET_PBH_1yr_lnLam3.txt', 'purple', 1.1),
                    ('data/CE_LF_PBH_1yr_lnLam3.txt', 'dodgerblue', 1.1)):
        dat = np.loadtxt(f); ax.loglog(dat[:, 0], dat[:, 1]*s, ':', color=c, lw=2.5, zorder=29)
ax.set_xlim(1e2, 1e9); ax.set_ylim(3e-7 if PUBLISHED else 1.5e-6 if RATE_Z else (3e-6 if DYNAMICS else 1e-5), 1.); ax.grid(alpha=0.3)
ax.set_ylabel(r'Abundance $f_c\ \ [\Omega_{\rm DM}]$')
h = [Line2D([], [], color='k', lw=5, label='LSD'),
     Line2D([], [], color='k', lw=2.5, ls='--', label='Standard: image pairs'),
     Patch(color='k', alpha=0.28, lw=0, label='Gained by LSD'),          # replaced below by the network colors
     Patch(color='0.62', alpha=0.85, lw=0, label='Current limits' + (': lensing' if DYNAMICS else ''))]
current = (Patch(color=GW_COL, alpha=0.95, lw=0), Patch(color='0.62', alpha=0.85, lw=0))   # GW, electromagnetic
if os.environ.get('PAIRS_1S', '') == '1':
    h[0].set_label('LSD (after 1 s)'); h[1].set_label('Images (non-overlapping)')
    h.insert(2, Line2D([], [], color='k', lw=3, ls=':', label='Images (after 1 s)'))
if DYNAMICS: h.append(Line2D([], [], color='0.35', lw=1.8, ls='-.', label='Current limits: dynamics'))
if PUBLISHED: h.insert(2, Line2D([], [], color='k', lw=2.5, ls=':', label='Single lens (published)'))
gained = tuple(Patch(color=COL[n], alpha=0.35, lw=0) for n in nets)       # one patch per network: not a gray limit
h[[x.get_label() for x in h].index('Gained by LSD')] = gained
CUR_LAB = 'Current limits' + (': lensing' if DYNAMICS else '')
h[[x.get_label() if x is not gained else '' for x in h].index(CUR_LAB)] = current
if os.environ.get('PAIRS_1S', '') == '1':       # empty slot: the filled patches start one row down
    # thin part of the LSD lines (THIN_LAB='' leaves the slot empty)
    tl = os.environ.get('THIN_LAB', r'LSD ($a<a_*$)') if os.environ.get('THIN_SUB', '1') == '1' else ''
    h.insert(3, Line2D([], [], color='k', lw=1.8 if tl else 0, label=tl or ' '))
ax.legend(h, ['Gained by LSD' if x is gained else CUR_LAB if x is current else x.get_label() for x in h], loc='lower left', fontsize=27 if os.environ.get('PAIRS_1S', '') == '1' else 29,
          handlelength=1.8, ncol=2, columnspacing=1.5, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})

# ---- gain ---------------------------------------------------------------------
OTHER = 'MD' if RATE_Z == '' else ''; PAIRS_1S = os.environ.get('PAIRS_1S', '') == '1'
for n in nets:
    r = res[(n, RATE_Z)]; c = COL[n]; ok = r['lsd'] < 1.
    # the ratio is drawn only where the pairs give a limit (f_c < 1)
    g = np.where(ok & (r['pairs_dur'] < 1.), r['pairs_dur']/r['lsd'], np.nan)
    g1 = np.where(ok & (r['pairs_1s'] < 1.), r['pairs_1s']/r['lsd'], np.nan)
    if not PAIRS_1S: pass                          # pairs accepted down to a delay of 1 s: only on request
    elif len(nets) < 3: bx.fill_between(Mf, np.minimum(g, g1), np.maximum(g, g1), color=c, alpha=0.25, lw=0)
    else: bx.semilogx(Mf, g1, ':', color=c, lw=2.5)  # three bands overlap: thin dotted line instead
    if os.environ.get('FILL_GAIN', '1') == '1':    # same shading as the band of the top panel
        # left edge set by LSD (robust part, count < 1); the gain runs off
        # the top of the axis where the pairs give no limit
        rob = ok & (r['count'] < 1.) if os.environ.get('THIN_SUB', '1') == '1' else ok
        bx.fill_between(Mf, 1., np.clip(r['pairs_dur']/r['lsd'], 1., None), where=rob, color=c, alpha=0.28, lw=0, zorder=1)
    bx.semilogx(Mf, g, '-', color=c, lw=4)
    if os.environ.get('OTHER_RATE', '') == '1' and (n, OTHER) in res:
        r2 = res[(n, OTHER)]; bx.semilogx(Mf, np.where(r2['pairs_dur'] < 1., r2['pairs_dur']/r2['lsd'], np.nan), '-', color=c, lw=1.5)
bx.axhline(1., color='k', lw=1.5, ls=':')
GMAX = float(os.environ.get('GMAX', 100.))         # top of the gain axis
gt = [x for x in (1, 3, 10, 30, 100, 300, 1000) if x <= GMAX]
# logarithmic axis; GLIN > 0 makes it linear up to GLIN (symlog)
GLIN = float(os.environ.get('GLIN', 0.))
if GLIN > 0:
    bx.set_yscale('symlog', linthresh=GLIN, linscale=float(os.environ.get('GLINSCALE', 1.1)))
    gt = [x for x in (1, 2, 3, 10, 30, 100, 300, 1000) if x <= GMAX and (x <= GLIN or x >= 3*GLIN or x in (10, 100))]
    bx.set_ylim(0.8, GMAX*1.15); bx.set_yticks(gt); bx.set_yticklabels([str(x) for x in gt])
    bx.set_yticks([x for x in np.r_[np.arange(1., GLIN, 0.5), np.outer(10.**np.arange(4), [2, 4, 5, 6, 7, 8, 9]).ravel()]
                   if x < GMAX and x not in gt and x != GLIN], minor=True)
else:
    bx.set_yscale('log')
    bx.set_ylim(0.85, GMAX*1.3); bx.set_yticks(gt); bx.set_yticklabels([str(x) for x in gt])
    bx.set_yticks([x for x in np.outer(10.**np.arange(4), [2, 4, 5, 6, 7, 8, 9]).ravel() if x < GMAX], minor=True)
bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); bx.grid(alpha=0.3)
bx.set_xlabel(r'Object mass [$M_\odot$]'); bx.set_ylabel(r'Gain', labelpad=24)
bx.annotate(r'$f_c^{\rm pairs}/f_c^{\rm LSD}$', (0.97, 0.9), xycoords='axes fraction', ha='right', va='top', fontsize=32)
if PAIRS_1S:
    bx.annotate('solid: against non-overlapping images\ndotted: against images after 1 s', (0.97, 0.66),
                xycoords='axes fraction', ha='right', va='top', fontsize=21)
fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', bbox_inches='tight', dpi=80)
print('saved', OUT, 'networks', nets)
for n in nets:                                     # numbers for the caption
    for rz in ('', 'MD'):
        if (n, rz) not in res: continue
        r = res[(n, rz)]; g = r['pairs_dur']/r['lsd']
        at = lambda m: np.argmin(abs(Mf - m))
        print(f"  {n:7s} [{rz or 'const'}]: LSD f90 at 1e5, 1e6, 1e8 = " + ", ".join(f"{r['lsd'][at(m)]:.3g}" for m in (1e5, 1e6, 1e8))
              + "; gain at 1e5, 1e6, 1e7, 1e8, 1e9 = " + ", ".join(f"{g[at(m)]:.2f}" for m in (1e5, 1e6, 1e7, 1e8, 1e9))
              + f"; f_c < 1 above M = {Mf[r['lsd'] < 1.][0]:.2g} (LSD), {Mf[r['pairs_dur'] < 1.][0]:.2g} (pairs)"
              + f"; same f_c as the pair plateau reached at M = {Mf[r['lsd'] < r['pairs_dur'][-1]][0]:.2g} (LSD), {Mf[r['pairs_dur'] < 1.1*r['pairs_dur'][-1]][0]:.2g} (pairs, within 10%)")
if LIMITS:                                         # forecasts against the current limits
    cur['SNe'] = on_grid(SNE)
    lens = np.minimum(cur['radio'], cur['SNe'])
    dyn = np.min([cur[k] for k in cur if k not in ('radio', 'SNe')], axis=0) if DYNAMICS else np.full_like(Mf, np.inf)
    rng = lambda ok: ("none" if not ok.any() else ", ".join(f"{Mf[a]:.2g}-{Mf[b]:.2g}" for a, b in
                      zip(np.flatnonzero(np.diff(np.r_[0, ok.astype(int)]) == 1), np.flatnonzero(np.diff(np.r_[ok.astype(int), 0]) == -1))))
    print("  current limits at 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9: lensing " + ", ".join(f"{lens[at(m)]:.2g}" for m in 10.**np.arange(3, 10))
          + " | dynamics " + ", ".join(f"{dyn[at(m)]:.2g}" for m in 10.**np.arange(3, 10)))
    for n in nets:
        for rz in ('', 'MD'):
            if (n, rz) not in res: continue
            for k in ('lsd', 'pairs_dur'):
                r = res[(n, rz)][k]
                print(f"  {n:7s} [{rz or 'const'}] {k:9s}: below the lensing limits for M = {rng(r < lens)}; below all limits for M = {rng(r < np.minimum(lens, dyn))}")
