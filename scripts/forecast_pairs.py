# -*- coding: utf-8 -*-
"""Standard catalog pair analysis as a function of the lens mass, in the same
population pipeline as the LSD mixture of forecast_mixture.py (gwfast
SNRs, sky/orientation distribution, power law + peak, R0 = 30, 1 yr, point
lenses, magnification bias), for the summary figure of the Letter.

A lensed pair in a catalog (Barsode, Kapadia & Ajith 2024, arXiv:2405.15878):
brighter image rho_0 sqrt(mu_+) > 8, fainter image rho_0 sqrt(mu_-) > 7 and a
delay longer than the signal duration, so that the two images are distinct
events. Background free, f90 = 2.3/N_pairs. Variants of the minimum delay:
  dur   Newtonian chirp time from F_LOW (20 Hz LVK as in B24, 5 Hz ET/CE),
        per source mass and redshift: the most favorable for the catalog
  1s    T_min = 1 s, the same as the LSD curves
  dur1  the longer of the two: non-overlapping and inside the LSD window
  30s   T_min = 30 s: reproduces the statement of B24 that the lensed fraction
        is nearly zero below 1e6 Msun and saturates near 1e7 Msun
  inf   no minimum delay (geometric-optics plateau, check vs pair_search_gain)
  fap   as dur1, with the threshold of the fainter image set by the false
        alarms as for the counterpart count of forecast_mixture.py:
        a* = sqrt(2 ln(10 N_ev (T - 1 s)/t_corr)), delay below T, best T,
        background 0.1. A strict subset of the information used by LSD.
        '1s_fap' drops the duration cut (check: equals the counterpart count)
and 'indep_dur' for two independent detections (8 and 8).
RATE_Z as in forecast_mixture.py; both '' (constant) and MD are run.
Run from the repo root (about 1 min per network)."""
import os, sys, time, numpy as np; sys.path.insert(0, '.'); sys.stdout.reconfigure(line_buffering=True)
import lsd, forecast as fc
from scipy.integrate import simpson as simps
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import poisson
import astropy.units as u, astropy.constants as const
from astropy.cosmology import Planck18 as cosmo

R0, SNR_th, SNR_2 = 30., 8., 7.
# t_corr and range of windows of forecast_mixture.py; TS_FINE=0 uses its
# four windows (then '1s_fap' reproduces its counterpart count exactly)
T_CORR = 0.01
Ts = np.geomspace(100., 10*86400., 17) if os.environ.get('TS_FINE', '1') == '1' else [100., 3600., 86400., 10*86400.]
S90 = brentq(lambda s: poisson.cdf(0, s + 0.1)/poisson.cdf(0, 0.1) - 0.1, 0., 60.)
M0s = np.geomspace(1e2, 1e9, 46)                   # contains the 16 masses of the mixture runs
m1_g = np.linspace(3.01, 40, 16); q_g = np.linspace(0.1, 1, 5)
nets = os.environ.get('NETS', 'LVK_O4,LVK_O5,ET,CE').split(',')
F_LOW = {'LVK_O4': 20., 'LVK_O5': 20., 'LVK_Asharp': 20., 'ET': 5.,
         'CE': 5.}
Z_FID = 0.1                                        # compute_snr_opt: Mc is detector frame at z_fid
T0 = time.time()

ys = np.geomspace(1e-3, 1e3, 220); y2 = ys**2
mu_p, mu_m = lsd.mu_pl(ys); mu_m = np.abs(mu_m)
y2_of_mup = interp1d(mu_p[::-1], y2[::-1], bounds_error=False, fill_value=(np.inf, 0.))
y2_of_mum = interp1d(mu_m[::-1], y2[::-1], bounds_error=False, fill_value=(np.inf, 0.))
zs = np.geomspace(0.01, 30)
dVz0 = (4*np.pi*u.sr/(1+zs)*cosmo.differential_comoving_volume(zs)/u.Gpc**3).decompose().value
def rate_shape(z, model):
    """merger rate relative to z = 0: '' constant, 'MD' Madau-Dickinson,
    'MDk<k>' the same form with low-redshift slope k, 'PL<k>' power law"""
    if model == '': return np.ones_like(z)
    if model == 'MD': return fc.sfr_norm(z)
    k = float(model.lstrip('MDkPL'))
    if model.startswith('PL'): return (1. + z)**k
    f = lambda x: (1. + x)**k/(1. + ((1. + x)/2.9)**(k + 2.9))
    return f(z)/f(0.)
tau = lsd.tau_pl_v(zs)
zl_ref = np.array([(lambda zl, d: zl[np.argmax(d)])(*lsd.tau_pl(z, give_integrand=True)) for z in zs])
t0s = (4*(M0s*u.solMass*const.G/const.c**3/u.s).decompose()).value
tz = t0s[:, None]*(1+zl_ref)[None, :]                   # (M0, z)
M1, Q = np.meshgrid(m1_g, q_g); prob = fc.p_pow_peak(M1, Q); w2d = prob/simps(simps(prob, x=m1_g), x=q_g)
MC, ETA = fc.to_chirp_eta(M1, Q)
pop_avg = lambda X: simps(simps(X*w2d[:, :, None], x=m1_g, axis=1), x=q_g, axis=0)
GMc3 = (const.G*u.solMass/const.c**3/u.s).decompose().value
def t_chirp(Mc_det, f_low):
    """Newtonian time to coalescence from f_low [s], detector-frame chirp mass [Msun]"""
    return 5./256.*(np.pi*f_low)**(-8./3.)*(GMc3*Mc_det)**(-5./3.)
def y2_lo(tmin_):
    """y^2 below which the delay is shorter than tmin_ (scalar or (z,)), shape (M0, z)"""
    return lsd.Phi2y(np.clip(tmin_/tz, lsd.dt_pl(1e-10), lsd.dt_pl(1e3)))**2

res = {'M0s': M0s}
for name in nets:
    net = np.load(f'data/network_data_{name}.npy', allow_pickle=True).item(); ws, dPdw = net['w'], net['dP/dw']
    shp = Q.shape + (len(M0s),); keys = ('pairs_dur', 'pairs_dur1', 'pairs_1s', 'pairs_30s', 'pairs_inf', 'indep_dur')
    G = {k: np.zeros(shp + (len(zs),)) for k in keys}; Gev = np.zeros(Q.shape + (len(zs),)); tdur = np.zeros(Q.shape + (len(zs),))
    lo1, lo30 = y2_lo(1.), y2_lo(30.); RHO, LOD = {}, {}
    for i in range(MC.shape[0]):
        for j in range(MC.shape[1]):
            rho0 = np.maximum(ws[:, None]*fc.compute_snr_opt(net, zs, {'Mc': MC[i, j], 'eta': ETA[i, j]})[None, :], 1e-30)
            up1 = y2_of_mup((SNR_th/rho0)**2)                               # brighter image above 8 (inf if rho0 > 8)
            up87 = np.minimum(y2_of_mum((SNR_2/rho0)**2), up1)              # (w, z)
            up88 = np.minimum(y2_of_mum((SNR_th/rho0)**2), up1)
            tdur[i, j] = t_chirp(MC[i, j]*(1+zs)/(1+Z_FID), F_LOW[name]); lod = y2_lo(tdur[i, j])
            RHO[i, j], LOD[i, j] = rho0, lod
            avg = lambda up, lo: simps(dPdw[None, :, None]*np.clip(up[None] - lo[:, None, :], 0, None), x=ws, axis=1)
            G['pairs_dur'][i, j] = avg(up87, lod); G['pairs_1s'][i, j] = avg(up87, lo1)
            G['pairs_dur1'][i, j] = avg(up87, np.maximum(lod, lo1))         # non-overlapping and inside the LSD window
            G['pairs_30s'][i, j] = avg(up87, lo30); G['pairs_inf'][i, j] = avg(up87, 0.*lo1)
            G['indep_dur'][i, j] = avg(up88, lod)
            Gev[i, j] = simps(dPdw[:, None]*(rho0 > SNR_th), x=ws, axis=0)
    for RATE_Z in ('', 'MD'):
        dVz = dVz0*rate_shape(zs, RATE_Z); tag = name + ('_' + RATE_Z if RATE_Z else '')
        N_ev = R0*pop_avg(simps(dVz*Gev, x=zs, axis=-1)[:, :, None])[0]
        res[tag + '_N_ev'] = N_ev
        # detected-event weighted signal duration (median over the detected population)
        wdet = (dVz*Gev*w2d[:, :, None]).ravel(); o = np.argsort(tdur.ravel()); c = np.cumsum(wdet[o])/wdet.sum()
        qs = np.interp([0.1, 0.5, 0.9], c, tdur.ravel()[o]); res[tag + '_tdur_q'] = qs
        print(f"{name} [{RATE_Z or 'const'}]: N_ev = {N_ev:.4g}/yr, signal duration from {F_LOW[name]:.0f} Hz "
              f"(10/50/90% of detected events) = {qs[0]:.2f} / {qs[1]:.2f} / {qs[2]:.2f} s ({time.time()-T0:.0f} s)")
        for k in keys:
            N = R0*pop_avg(simps(dVz*tau*G[k], x=zs, axis=-1)); res[tag + '_' + k] = 2.303/np.maximum(N, 1e-30)
        # threshold of the fainter image from the false alarms, best window
        fT = {'pairs_fap': [], 'pairs_1s_fap': []}
        for T in Ts:
            astar = np.sqrt(2*np.log(10*N_ev*(T - 1.)/T_CORR)); hiT = y2_lo(T)
            Gf = {k: np.zeros(shp + (len(zs),)) for k in fT}
            for (i, j), rho0 in RHO.items():
                up = np.minimum(y2_of_mum((astar/rho0)**2), y2_of_mup((SNR_th/rho0)**2))
                up = np.minimum(up[None], hiT[:, None, :])                     # (M0, w, z)
                for k, lo in (('pairs_fap', np.maximum(LOD[i, j], lo1)), ('pairs_1s_fap', lo1)):
                    Gf[k][i, j] = simps(dPdw[None, :, None]*np.clip(up - lo[:, None, :], 0, None), x=ws, axis=1)
            for k in fT: fT[k].append(S90/np.maximum(R0*pop_avg(simps(dVz*tau*Gf[k], x=zs, axis=-1)), 1e-30))
        for k in fT: res[tag + '_' + k] = np.min(fT[k], axis=0)
        for k in keys + tuple(fT):
            print(f"   {k:10s} f90 at 1e4, 1e5, 1e6, 1e7, 1e9: " + ", ".join(
                f"{res[tag + '_' + k][np.argmin(abs(M0s - m))]:.3g}" for m in (1e4, 1e5, 1e6, 1e7, 1e9)))
OUT = 'data/forecast/pairs' + ('_' + '_'.join(nets) if 'NETS' in os.environ else '')
np.savez(OUT + '.npz', **res); print(f"saved {OUT}.npz, total {time.time()-T0:.0f} s")
