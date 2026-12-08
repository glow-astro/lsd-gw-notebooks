# -*- coding: utf-8 -*-
"""
Fig. 7 of the Letter (End Matter D, LSD_tmin_sensitivity): degradation of the f_c
sensitivity by the window (top, as in LSD_forecast.ipynb) and the largest
mismatch between the wave-optics and the geometric-optics secondary image
arriving at t = T_min (bottom). The mismatch is maximized over detectors
(A+, ET, CE) and equal-mass sources (40, 120, 240 Msun, detector frame).

Run from the repo root. STEP=calc computes the mismatch (needs pycbc and
mpmath) and caches it in data/forecast/tmin_mismatch.npz; the default plots.
"""
import os, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np
from scipy.integrate import simpson as simps
from scipy.optimize import brentq
from multiprocessing import Pool
from wo_mismatch_tmin import images, F_exact, T0, DETS

TMINS = [0.1, 0.3, 1., 3., 10.]
MM = np.geomspace(1e1, 1e9, 33)
MDET = (40., 120., 240.)
FGRID = np.geomspace(5., 400., 220)
CACHE = 'data/forecast/tmin_mismatch.npz'
W_MAX = np.inf


def F_row(args):
    tmin, Mlz = args
    t0 = T0*Mlz
    y = brentq(lambda y: images(y)[3]*t0 - tmin, 1e-10, 1e4)
    xp, mup, mum, dT = images(y)
    w = 2*np.pi*FGRID*t0
    if w[-1] > W_MAX:
        return np.full(len(FGRID), np.nan, complex)
    Fx = np.array([F_exact(wi, y) for wi in w])
    return (Fx - np.sqrt(mup))/(-1j*np.sqrt(mum)*np.exp(1j*w*dT))


def weights():
    from pycbc import psd as ppsd
    from pycbc.waveform import get_fd_waveform
    df = 0.125; N = int(2048/df) + 1; ff = np.arange(N)*df
    out = []
    for det, name, flow in DETS:
        Sn = np.interp(FGRID, ff, getattr(ppsd, det)(N, df, 4.).numpy())
        for m in MDET:
            hp, _ = get_fd_waveform(approximant='IMRPhenomD', mass1=m/2.,
                                    mass2=m/2., delta_f=df, f_lower=4.,
                                    distance=1000.)
            A2 = np.interp(FGRID, ff[:len(hp)], np.abs(hp.numpy())**2)
            fhi = min(400., 0.08/(m*4.925e-6))
            out.append(np.where((FGRID >= flow) & (FGRID <= fhi),
                                A2/Sn, 0.))
    return out


def mismatch(r, wgt):
    f = FGRID; norm = np.trapz(wgt, f)
    dts = np.linspace(-0.02, 0.02, 1601)
    o = np.abs(np.trapz(wgt*r*np.exp(2j*np.pi*f*dts[:, None]), f, axis=1))
    return 1 - o.max()/np.sqrt(norm*np.trapz(wgt*np.abs(r)**2, f))


if os.environ.get('STEP', '') == 'calc':
    jobs = [(t, M) for t in TMINS for M in MM]
    with Pool(2) as p:
        R = np.array(p.map(F_row, jobs, chunksize=1))
    W = weights()
    mm = np.array([np.nan if np.isnan(r[0]) else
                   max(mismatch(r, w) for w in W) for r in R])
    np.savez(CACHE, TMINS=TMINS, MM=MM, mm=mm.reshape(len(TMINS), len(MM)))
    print(np.array2string(mm.reshape(len(TMINS), len(MM)), precision=1))
    sys.exit()

import lsd
import matplotlib.pyplot as plt
plt.style.use('sty.mplstyle')


def fc_degrade(ms, tmin, zS=1., N_zLs=25, ymax=1000):
    out = []
    for M0 in ms:
        dat = lsd.lsd_monochromatic(zS, M0, 1, N_zLs=N_zLs, ymax=ymax,
                                    ymin=1e-3, Ny=500)
        out.append(simps(dat['drho2/dt']*(dat['t'] > tmin), x=dat['t'])
                   / simps(dat['drho2/dt'], x=dat['t']))
    return np.array(out)


d = np.load(CACHE)
ms = np.geomspace(1e1, 1e9, 25)
fig, (ax, bx) = plt.subplots(2, 1, figsize=(15, 13), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.6, 1],
                                              hspace=0.04))
for j, tmin_i in enumerate(TMINS):
    c = plt.cm.viridis(j/4); ls = '-' if tmin_i == 1 else '--'
    ax.loglog(ms, 1/fc_degrade(ms, tmin_i), label='%g' % tmin_i, c=c, ls=ls)
    bx.loglog(d['MM'], d['mm'][j], c=c, ls=ls)
ax.set_ylabel(r'$f_c$ degradation, $1/f_{\rm eff}$')
ax.legend(title=r'$T_{\rm min}$ [s]')
ax.grid(alpha=0.3); ax.set_ylim(0.9, 1e3)
bx.set_xlabel(r'$M_{lz}\ [M_\odot]$')
bx.set_ylabel('Mismatch', fontsize=30)
bx.set_ylim(3e-8, 0.3); bx.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
bx.grid(alpha=0.3); bx.set_xlim(ms[0], ms[-1])
OUT = os.environ.get('OUT', 'plots/supplemental/LSD_tmin_sensitivity')
plt.savefig(OUT + '.pdf', bbox_inches='tight')
plt.savefig(OUT + '.png', bbox_inches='tight')
print('saved', OUT)
