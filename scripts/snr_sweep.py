# -*- coding: utf-8 -*-
"""Sweep of the LSD power over kappa_c with exact multi-lens images
(multilens.py), for Fig. N0_SNR of the Letter.

For each realization the same lenses are solved without a smooth sheet
(a = 1, as in the published figure) and with the mean density of the
lenses compensated (a = 1 + kappa_c). Stored per kappa_c: rho2 (exact),
rho2 with compensation, the isolated-lens sum, number of lenses, number
of images and parity defect of both solutions, magnification of the
primary image of both, rho2 (exact, a = 1) from the images inside the disk
of lenses only (last column).
Run from the repo root:  python scripts/snr_sweep.py
Environment: NREAL (default 3000), NBAR (mean number of lenses, 100),
NPROC (4), OUT. Results in data/N0_SNR2_exact_disk.npz (resumable per
kappa_c; the cached file took about 2.5 h on 4 cores)."""
import os, sys, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import multilens as ml

NREAL = int(os.environ.get('NREAL', 3000)); NBAR = float(os.environ.get('NBAR', 100))
NPROC = int(os.environ.get('NPROC', 4))
OUT = os.environ.get('OUT', 'data/N0_SNR2_exact_disk')
kappas = np.geomspace(1e-2, 1, 15)
KMIN = int(os.environ.get('KMIN', 0))             # first index of kappa to run


def one(args):
    kappa, seed = args
    rng = np.random.default_rng(seed)
    R = np.sqrt(NBAR/kappa)
    zl = ml.draw_lenses(kappa, R, rng)
    # region where the additional images form: grows as 1/(1 - kappa)
    Rs0 = min(R, max(8., 6./max(abs(1. - kappa), 1e-3)))
    r0 = ml.lsd_power(zl, 1., R_seed=Rs0, R_max=R)
    r1 = ml.lsd_power(zl, 1. + kappa, R_seed=min(R, 8.))
    return (r0[0], r1[0], r0[1], len(zl), r0[2], r0[3], r1[2], r1[3], r0[4], r1[4],
            r0[5])       # last: a = 1, images inside the disk of lenses only


if __name__ == '__main__':
    np.seterr(all='ignore')
    done = dict(np.load(OUT + '.npz')) if os.path.exists(OUT + '.npz') else {}
    with Pool(NPROC) as pool:
        for ik, kappa in enumerate(kappas):
            key = 'k%02d' % ik
            if key in done or ik < KMIN: continue
            # fewer realizations where the uncompensated field is costly
            n = NREAL if kappa < 0.6 else max(NREAL//5, 200)
            t = time.time()
            res = np.array(pool.map(one, [(kappa, 1000003*ik + j) for j in range(n)], chunksize=8))
            done[key] = res; done['kappas'] = kappas
            np.savez(OUT + '.npz', **done)
            r = res
            print(f'kappa={kappa:.3f} n={n} t={time.time()-t:.0f}s  mean exact {np.nanmean(r[:,0]):.4g} comp {np.nanmean(r[:,1]):.4g} '
                  f'appx {r[:,2].mean():.4g} | median {np.nanmedian(r[:,0]):.4g} {np.nanmedian(r[:,1]):.4g} {np.median(r[:,2]):.4g} '
                  f'| defects {int((r[:,5]!=0).sum())} {int((r[:,7]!=0).sum())}', flush=True)
