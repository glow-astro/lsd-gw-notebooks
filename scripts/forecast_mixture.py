# -*- coding: utf-8 -*-
"""LSD forecasts with noise: mixture likelihood and counterpart count
(Fig. 3 and Table I of the Letter, End Matter B-E). It also recomputes
the curves of the comparison figure of v2 (LSD_vs_single_image_pop).
Old (v2) curves, drawn thin: LSD Eq. (13) with the T_min degradation, counting
with rho_img = 6 / 3 and no background, dedicated single-lens forecasts.
New curves, thick:
  * optimal count: images above the trials threshold a* = sqrt(2 ln(10 N_trials)),
    N_trials = N_ev T/t_corr (0.1 expected false alarms, CLs 90% limit),
    best of the windows T = 100 s, 1 h, 1 d, 10 d;
  * mixture likelihood: equivalent count N_eff = f I_f from the exact per-bin
    Fisher weight W(a, lam) = lam * int (L1-L0)^2/p dz, same population
    pipeline (forecast.single_image_rates_grid) with the step function in y
    replaced by W; f_90 = 2.3/(N_eff R0), solved self-consistently in f.
Magnification bias (MAGBIAS=True): the primary is detected if rho0 sqrt(mu_+(y)) > 8
and the secondary has a = rho0 sqrt|mu_-(y)|, rho0 = w rho_opt the unlensed SNR;
without it (as in v2) detection is rho0 > 8 and a = rho0 sqrt|mu_-/mu_+|.
NETS=LVK_O4 (comma separated) in the environment runs other networks and
writes to a tagged file (data/forecast/lsd_mixture_<tags>.npz).
RATE_Z=MD (or MDk2.5, PL2.5) changes the redshift evolution of the merger rate
for the new (thick) curves and R02=30 normalizes it at z = 0.2 instead of
z = 0, both tagged as in forecast_mixture.py; the old (thin) curves follow
only for MD (cached V_sfr integrals).
A_MIN=3 drops from the mixture the images with a < 3 (tag *_amin3): test of
how much of the limit rests on the mean shift of bins by images far below
the noise, which a search without the arrival phase cannot use (it is what
makes the mass-independent shoulder of ET/CE below 3e3 Msun).
The Letter uses A_MIN=3 and RATE_Z=MD (see scripts/run_forecasts.sh).
About 8 min and 5 GB of memory per network: never two at a time.
Run from the repo root."""
import os, sys, time, numpy as np; sys.path.insert(0, '.'); sys.stdout.reconfigure(line_buffering=True)
import lsd, forecast as fc
from scipy.integrate import simpson as simps
from scipy.interpolate import interp1d
from scipy.stats import poisson
from scipy.optimize import brentq
import astropy.units as u, astropy.constants as const
from astropy.cosmology import Planck18 as cosmo

R0, SNR_th, tmin, t_corr = 30., 8., 1., 0.01
M0s = np.geomspace(1e2, 1e9, 16); ms = np.geomspace(1e2, 1e9, 40)
m1_g = np.linspace(3.01, 40, 16); q_g = np.linspace(0.1, 1, 5)
Ts = [100., 3600., 86400., 10*86400.]
nets = [('LVK_O5', 'navy'), ('ET', 'purple')]
MAGBIAS = True
OUT = 'data/forecast/lsd_mixture' + ('' if MAGBIAS else '_nomagbias')
if 'NETS' in os.environ:                           # other networks, tagged output
    nets = [(n, 'k') for n in os.environ['NETS'].split(',')]
    OUT += '_' + '_'.join(n for n, _ in nets)
A_MIN = float(os.environ.get('A_MIN', 0.))         # floor on the image SNR used by the mixture
if A_MIN: OUT += f'_amin{A_MIN:g}'
T0 = time.time()

# ---- exact per-bin Fisher weight table W(a, ln lam) ------------------------
# lam capped at e^-0.5 = 0.6 images/bin: at lam -> 1 the per-bin mixture weight
# diverges (p -> L1, int L0^2/L1 ~ e^{a^2}) and the one-image-per-bin model
# is meaningless anyway (only reached at f ~ 1, M < 1e3)
a_g = np.arange(0., 60.0001, 0.05); ll_g = np.arange(-50., -0.5+0.0001, 0.25)
zg = np.arange(-10., 70., 0.01); L0 = np.exp(-zg**2/2)/np.sqrt(2*np.pi)
L1 = np.exp(-(zg[None, :]-a_g[:, None])**2/2)/np.sqrt(2*np.pi)      # (a, z)
lnW = np.empty((len(a_g), len(ll_g)))
for j, ll in enumerate(ll_g):
    lam = np.exp(ll); p = (1-lam)*L0[None, :] + lam*L1
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(p > 1e-300, (L1-L0[None, :])**2/p, 0.)
    lnW[:, j] = np.log(np.maximum(lam*np.trapz(q, zg, axis=1), 1e-300))
print(f"W table done ({time.time()-T0:.0f} s)")

def W(a, lnlam):
    """bilinear interpolation of ln W on the uniform (a, ln lam) grids"""
    ia = np.clip((a - a_g[0])/0.05, 0, len(a_g)-1.001); il = np.clip((lnlam - ll_g[0])/0.25, 0, len(ll_g)-1.001)
    i0 = ia.astype(int); j0 = il.astype(int); fa = ia - i0; fl = il - j0
    v = (lnW[i0, j0]*(1-fa)*(1-fl) + lnW[i0+1, j0]*fa*(1-fl)
         + lnW[i0, j0+1]*(1-fa)*fl + lnW[i0+1, j0+1]*fa*fl)
    return np.exp(v)

def s90_cls(b, n):
    return brentq(lambda s: poisson.cdf(n, s+b)/poisson.cdf(n, b) - 0.1, 0., 60.)

# ---- mixture: population-averaged equivalent count ------------------------
ys = np.geomspace(1e-3, 1e3, 220); y2 = ys**2
mu_p, mu_m = lsd.mu_pl(ys); mu_m = np.abs(mu_m)
r_y = mu_m/mu_p; Phi = lsd.dt_pl(ys); dPhi = np.gradient(Phi, ys)
dy2dPhi = 2*ys/dPhi                                     # d(y^2)/d(Phi)
a_y = np.sqrt(mu_m) if MAGBIAS else np.sqrt(r_y)        # a = rho0 * a_y
# inverses (all decreasing in y): y^2 at which mu_+, |mu_-|, r reach a value
y2_of_mup = interp1d(mu_p[::-1], y2[::-1], bounds_error=False, fill_value=(np.inf, 0.))
y2_of_mum = interp1d(mu_m[::-1], y2[::-1], bounds_error=False, fill_value=(np.inf, 0.))
y2_of_r = interp1d(r_y[::-1], y2[::-1], bounds_error=False, fill_value=(np.inf, 0.))
y2_of_a = y2_of_mum if MAGBIAS else y2_of_r
zs = np.geomspace(0.01, 30)
dVz = (4*np.pi*u.sr/(1+zs)*cosmo.differential_comoving_volume(zs)/u.Gpc**3).decompose().value
def rate_shape(z, model):
    """merger rate relative to z = 0: '' constant, 'MD' Madau-Dickinson,
    'MDk<k>' the same form with low-redshift slope k (peak kept near z = 2),
    'PL<k>' pure power law (1+z)^k"""
    if model == '': return np.ones_like(z)
    if model == 'MD': return fc.sfr_norm(z)
    k = float(model.lstrip('MDkPL'))
    if model.startswith('PL'): return (1. + z)**k
    f = lambda x: (1. + x)**k/(1. + ((1. + x)/2.9)**(k + 2.9))
    return f(z)/f(0.)
RATE_Z = os.environ.get('RATE_Z', '')              # '' (constant), 'MD', 'MDk2.5', 'PL2.5'
dVz = dVz*rate_shape(zs, RATE_Z); OUT += '_' + RATE_Z if RATE_Z else ''
if 'R02' in os.environ:                            # rate normalized at z = 0.2
    R0 = float(os.environ['R02'])/float(rate_shape(np.array([0.2]), RATE_Z)[0]); OUT += '_R02-' + os.environ['R02']
print(f"rate {RATE_Z or 'constant'}: R0 = {R0:.1f}, R(0.2) = {R0*float(rate_shape(np.array([0.2]), RATE_Z)[0]):.1f}")
SFX = 'V_sfr' if RATE_Z == 'MD' else 'V_eff'       # cached integrals for the old curves
tau = lsd.tau_pl_v(zs)
zl_ref = np.array([(lambda zl, d: zl[np.argmax(d)])(*lsd.tau_pl(z, give_integrand=True)) for z in zs])
t0s = (4*(M0s*u.solMass*const.G/const.c**3/u.s).decompose()).value
tz = t0s[:, None]*(1+zl_ref)[None, :]                   # (M0, z)
M1, Q = np.meshgrid(m1_g, q_g); prob = fc.p_pow_peak(M1, Q); w2d = prob/simps(simps(prob, x=m1_g), x=q_g)
MC, ETA = fc.to_chirp_eta(M1, Q)
_snr_cache = {}
def snr_opt_ij(net, i, j):
    key = (net['name'], i, j)
    if key not in _snr_cache: _snr_cache[key] = fc.compute_snr_opt(net, zs, {'Mc': MC[i, j], 'eta': ETA[i, j]})
    return _snr_cache[key]
def det_bounds(rho0):
    """(det mask, upper y^2 bound from detection) for the unlensed SNR rho0 (w, z)"""
    if MAGBIAS: return np.ones_like(rho0, bool), np.where(rho0 > SNR_th, np.inf, y2_of_mup((SNR_th/np.maximum(rho0, 1e-30))**2))
    return rho0 > SNR_th, np.full_like(rho0, np.inf)
def win_bounds(tmin_, tmax_):
    lo = lsd.Phi2y(np.clip(tmin_/tz, lsd.dt_pl(1e-10), None))**2        # (M0, z)
    hi = lsd.Phi2y(np.clip(tmax_/tz, None, lsd.dt_pl(1e3)))**2
    return lo, hi
def pop_avg(Nijk):
    return simps(simps(Nijk*w2d[:, :, None], x=m1_g, axis=1), x=q_g, axis=0)

def n_events(net):
    """detected events/yr (rho0 > SNR_th, unlensed) with the adopted rate evolution"""
    ws, dPdw = net['w'], net['dP/dw']; N = np.zeros(Q.shape + (1,))
    for i in range(MC.shape[0]):
        for j in range(MC.shape[1]):
            rho0 = ws[:, None]*snr_opt_ij(net, i, j)[None, :]
            N[i, j, 0] = simps(dVz*simps(dPdw[:, None]*(rho0 > SNR_th), x=ws, axis=0), x=zs)
    return pop_avg(N)[0]*R0

def count_rates_grid(net, thr, tmax):
    """images/yr per f_c and per unit R0 above image SNR thr in [tmin, tmax], with/without magnification bias"""
    y2lo, y2hi = win_bounds(tmin, tmax); ws, dPdw = net['w'], net['dP/dw']
    N = np.zeros(Q.shape + (len(M0s),))
    for i in range(MC.shape[0]):
        for j in range(MC.shape[1]):
            rho0 = ws[:, None]*snr_opt_ij(net, i, j)[None, :]
            det, y2det = det_bounds(rho0)
            y2img = y2_of_a((thr/np.maximum(rho0, 1e-30))**2)
            up = np.minimum(y2img, y2det)                                   # (w, z)
            eff = np.clip(np.minimum(up[None], y2hi[:, None, :]) - y2lo[:, None, :], 0, None)*det[None]
            avg = simps(dPdw[None, :, None]*eff, x=ws, axis=1)
            N[i, j] = simps(dVz*tau*avg, x=zs, axis=-1)
    return pop_avg(N)

def mixture_rates_grid(net, f, tmax):
    """equivalent counted images/yr per unit R0 from the mixture likelihood at abundance f"""
    lnlam = np.log(f*tau[None, :, None]*dy2dPhi[None, None, :]/tz[:, :, None]*t_corr)   # (M0, z, y)
    y2lo, y2hi = win_bounds(tmin, tmax); ws, dPdw = net['w'], net['dP/dw']
    def cum_at(cum, y2b):
        """cum (w, z, y) cumulative integral on the y2 grid, evaluated at bounds y2b (w, z)"""
        idx = np.clip(np.searchsorted(y2, y2b) - 1, 0, len(y2)-2)
        fr = np.clip((y2b - y2[idx])/(y2[idx+1] - y2[idx]), 0, 1)
        c0 = np.take_along_axis(cum, idx[..., None], axis=-1)[..., 0]; c1 = np.take_along_axis(cum, idx[..., None]+1, axis=-1)[..., 0]
        return c0*(1-fr) + c1*fr
    Neff = np.zeros(Q.shape + (len(M0s),))
    for i in range(MC.shape[0]):
        for j in range(MC.shape[1]):
            rho0 = ws[:, None]*snr_opt_ij(net, i, j)[None, :]
            det, y2det = det_bounds(rho0)
            a = np.minimum(rho0[:, :, None]*a_y[None, None, :], 60.)        # (w, z, y)
            for k in range(len(M0s)):
                wt = W(a, lnlam[k][None])                                   # (log interpolation: a < 0.05 drops out)
                if A_MIN: wt = wt*(a >= A_MIN)
                cum = np.concatenate([np.zeros(wt.shape[:2] + (1,)), np.cumsum(0.5*(wt[..., 1:] + wt[..., :-1])*np.diff(y2), axis=-1)], axis=-1)
                hi = np.minimum(y2hi[k][None, :], y2det); lo = np.minimum(y2lo[k][None, :]*np.ones_like(rho0), hi)
                cs = (cum_at(cum, hi) - cum_at(cum, lo))*det
                avg = simps(dPdw[:, None]*cs, x=ws, axis=0)
                Neff[i, j, k] = simps(dVz*tau*avg, x=zs)
    return pop_avg(Neff)

# ---- old curves: Eq. 13 degradation (notebook fc_degrade) ------------------
def fc_degrade(ms, tmin, zS=1., N_zLs=25, ymax=1000):
    out = []
    for M0 in ms:
        dat = lsd.lsd_monochromatic(zS, M0, 1, N_zLs=N_zLs, ymax=ymax, ymin=1e-3, Ny=500)
        out.append(simps(dat['drho2/dt']*(dat['t'] > tmin), x=dat['t'])/simps(dat['drho2/dt'], x=dat['t']))
    return np.array(out)
def extend_data(dat, new_x_max=1e10):
    new_x = np.linspace(dat[-1, 0], new_x_max, 100)
    return np.vstack((dat, np.column_stack((new_x, np.full_like(new_x, dat[-1, 1])))))
f_eff = fc_degrade(ms, tmin); print(f"f_eff done ({time.time()-T0:.0f} s)")

res = {}
for name, color in nets:
    net = np.load(f'data/network_data_{name}.npy', allow_pickle=True).item()
    rates = np.load(f'data/rates_{name}.npy', allow_pickle=True).item()
    N_ev = rates['integrals'][SFX + ' [Gpc^3]']*R0
    if RATE_Z:
        print(f"{name}: N_ev = {n_events(net):.4g}/yr from the grid, {N_ev:.4g} from the cached {SFX}")
        N_ev = n_events(net)
    d = {'N_ev': N_ev, 'eq13': 2.3/((3./2.)*rates['integrals']['rho^2_lds*' + SFX]*R0)/f_eff}
    for thr in (6., 3.):
        r = fc.single_image_rates_grid(net, m1_g, q_g, M0s, snr_th=SNR_th, snr_th_img=thr, tmin=tmin)
        d[f'count_old_{thr:.0f}'] = 2.3/np.maximum(r['N_img*' + SFX]*R0, 1e-30)
    # optimal count with noise, best window
    fT = []
    for T in Ts:
        Ntr = N_ev*(T - tmin)/t_corr; astar = np.sqrt(2*np.log(10*Ntr)); b = 0.1
        s90 = s90_cls(b, 0)
        fT.append(s90/np.maximum(count_rates_grid(net, astar, T)*R0, 1e-30))
        print(f"\n{name}: T={T:.0f} s a*={astar:.2f} s90={s90:.2f} f90(1e6)={fT[-1][np.argmin(abs(M0s-1e6))]:.2e} ({time.time()-T0:.0f} s)")
    fT = np.array(fT); d['count_T'] = fT; d['count_opt'] = fT.min(axis=0); d['count_bestT'] = np.array(Ts)[fT.argmin(axis=0)]
    # mixture, self-consistent in f (3 passes), window up to 10 d
    # mixture: N_eff(f) on a grid of f, then solve f = 2.3/(N_eff(f) R0) per mass
    fvals = np.geomspace(1e-6, 1., 7)
    tab = np.array([mixture_rates_grid(net, fv, 10*86400.) for fv in fvals])*R0    # (f, M0) images/yr
    print(f"{name}: N_eff(f=1e-3)/yr at 1e4,1e6,1e8 = " + ", ".join(f"{tab[3, np.argmin(abs(M0s-m))]:.0f}" for m in (1e4, 1e6, 1e8)) + f" ({time.time()-T0:.0f} s)")
    f_mix = np.ones(len(M0s)); Neff = np.zeros(len(M0s))
    for k in range(len(M0s)):
        lnN = lambda lf: np.interp(lf, np.log(fvals), np.log(np.maximum(tab[:, k], 1e-30)))
        g = lambda lf: lf - np.log(2.3) + lnN(lf)
        if g(np.log(fvals[0])) > 0: f_mix[k] = fvals[0]
        elif g(0.) < 0: f_mix[k] = 1.
        else: f_mix[k] = np.exp(brentq(g, np.log(fvals[0]), 0.))
        Neff[k] = np.exp(lnN(np.log(f_mix[k])))
    d['mix'] = f_mix; d['Neff'] = Neff; d['Neff_tab'] = tab; d['fvals'] = fvals
    print(f"{name}: mixture f90(1e4,1e6,1e8) = " + ", ".join(f"{f_mix[np.argmin(abs(M0s-m))]:.2e}" for m in (1e4, 1e6, 1e8)))
    res[name] = d
np.savez(OUT + '.npz', M0s=M0s, ms=ms, f_eff=f_eff, Ts=Ts, **{f'{n}_{k}': v for n, dd in res.items() for k, v in dd.items()})

print("\nplateaus (f_c at 1e8) and gains:")
for name, _ in nets:
    d = res[name]; k = np.argmin(abs(M0s-1e8)); k6 = np.argmin(abs(M0s-1e6)); k4 = np.argmin(abs(M0s-1e4))
    print(f"{name}: Eq13 {d['eq13'][-1]:.2e} | old count6 {d['count_old_6'][k]:.2e} | opt count {d['count_opt'][k]:.2e} (T={d['count_bestT'][k]:.0f}) | mixture {d['mix'][k]:.2e} | gain mix/count at 1e4,1e6,1e8: "
          + ", ".join(f"{d['count_opt'][kk]/d['mix'][kk]:.2f}" for kk in (k4, k6, k)))
print(f"total {time.time()-T0:.0f} s")
