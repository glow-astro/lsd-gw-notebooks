# -*- coding: utf-8 -*-
"""
Wave-optics (WO) vs geometric-optics (GO) secondary image of a point lens
at the edge of the LSD window, t = T_min.

The exact amplification factor F(w, y) is compared with the GO sum
sqrt(mu+) - i sqrt(|mu-|) exp(i w dT). The secondary signal is defined as
(F - sqrt(mu+)) h, and it is matched against the primary's template h,
maximizing over arrival time and phase as the search does.

Run from the repo root (needs pycbc and mpmath).
"""
import os
import numpy as np
import mpmath as mp
from pycbc import psd as ppsd
from pycbc.waveform import get_fd_waveform
from scipy.optimize import brentq

T0 = 1.970e-5  # 4 G Msun / c^3 [s]
TMIN = float(os.environ.get('TMIN', 1.))


def images(y):
    s = np.sqrt(y*y + 4.)
    xp, xm = (y + s)/2., (y - s)/2.
    mup = 0.5 + (y*y + 2.)/(2.*y*s)
    dT = y*s/2. + np.log((s + y)/(s - y))
    return xp, mup, mup - 1., dT


def hyp1f1_asym(a, z, nmax=60):
    """1F1(a; 1; z) for z = i x with large x > 0 (two asymptotic series,
    truncated at their smallest term)"""
    x = z.imag
    def series(c, u):
        tot, term = mp.mpf(0), mp.mpf(1)
        for n in range(nmax):
            tot += term
            new = term*(c + n)**2/((n + 1)*u)
            if abs(new) > abs(term):
                break
            term = new
        return tot
    lz, lmz = mp.log(x) + 1j*mp.pi/2, mp.log(x) - 1j*mp.pi/2
    return (mp.exp(z + (a - 1)*lz)/mp.gamma(a)*series(1 - a, z)
            + mp.exp(-a*lmz)/mp.gamma(1 - a)*series(a, -z))


def F_exact(w, y):
    """point lens, phase such that the primary arrives at t = 0"""
    xp = (y + np.sqrt(y*y + 4.))/2.
    phim = (xp - y)**2/2. - np.log(xp)
    a = mp.mpc(0, w/2.)
    z = mp.mpc(0, w*y*y/2.)
    try:
        hyp = mp.hyp1f1(a, 1, z)
    except mp.libmp.libhyper.NoConvergence:
        if w*y*y/2. > 50.*(1. + w*w/4.):       # asymptotic series valid
            hyp = hyp1f1_asym(a, z)
        else:
            hyp = mp.hyp1f1(a, 1, z, maxterms=10**7)
    val = (mp.exp(mp.pi*w/4. + 1j*(w/2.)*(mp.log(w/2.) - 2.*phim))
           * mp.gamma(1 - a)*hyp)
    return complex(val)


def run(det, flow, m_det, Mlz, nf=240):
    fhigh = min(1024., 0.08/(m_det*4.925e-6))   # past the ringdown
    f = np.geomspace(flow, fhigh, nf)
    df = 0.125
    N = int(2048/df) + 1
    S = getattr(ppsd, det)(N, df, flow*0.8)
    hp, _ = get_fd_waveform(approximant='IMRPhenomD', mass1=m_det/2.,
                            mass2=m_det/2., delta_f=df, f_lower=flow*0.8,
                            distance=1000.)
    ff = np.arange(N)*df
    A2 = np.interp(f, ff[:len(hp)], np.abs(hp.numpy())**2)
    Sn = np.interp(f, ff, S.numpy())
    wgt = A2/Sn                      # |h|^2/S_n
    t0 = T0*Mlz
    y = brentq(lambda y: images(y)[3]*t0 - TMIN, 1e-3, 1e3)
    xp, mup, mum, dT = images(y)
    w = 2*np.pi*f*t0
    Fx = np.array([F_exact(wi, y) for wi in w])
    # secondary, with the GO delay and Morse phase removed: GO gives 1
    r = (Fx - np.sqrt(mup))/(-1j*np.sqrt(mum)*np.exp(1j*w*dT))
    # full lensed signal against the GO lensed signal
    Fg = np.sqrt(mup) - 1j*np.sqrt(mum)*np.exp(1j*w*dT)
    norm = np.trapz(wgt, f)
    ovl = lambda dt: np.trapz(wgt*r*np.exp(2j*np.pi*f*dt), f)
    dts = np.linspace(-0.05, 0.05, 4001)
    o = np.array([ovl(d) for d in dts])
    i = np.argmax(np.abs(o))
    snr_ratio = np.sqrt(np.trapz(wgt*np.abs(r)**2, f)/norm)
    match = np.abs(o[i])/norm/snr_ratio          # shape only
    recovered = np.abs(o[i])/norm                # SNR found / GO SNR
    fixed = np.abs(ovl(0.))/norm                 # no time shift
    mm_full = 1 - np.abs(np.trapz(wgt*Fx*np.conj(Fg), f))/np.sqrt(
        np.trapz(wgt*np.abs(Fx)**2, f)*np.trapz(wgt*np.abs(Fg)**2, f))
    return dict(y=y, amp=np.sqrt(mum/mup), w_low=w[0], ft=flow*TMIN,
                mismatch=1 - match, snr_loss=1 - recovered,
                snr_loss_fixed=1 - fixed, dt_ms=dts[i]*1e3,
                mm_full=mm_full, dev_low=abs(r[0] - 1))


DETS = [('aLIGOAPlusDesignSensitivityT1800042', 'O5 (A+)', 20.),
        ('EinsteinTelescopeP1600143', 'ET', 5.),
        ('CosmicExplorerP1600143', 'CE', 5.)]
if __name__ == '__main__':
    print('T_min = %g s' % TMIN)
    print('%-8s %6s %8s | %5s %6s %6s | %9s %9s %9s %7s %9s' % (
        'det', 'm_det', 'M_lz', 'y', 'amp', 'w_low', 'mismatch', 'SNRloss',
        'loss(t=0)', 'dt[ms]', 'mm_full'))
    for det, name, flow in DETS:
        for m_det in (40., 120., 240.):
            for Mlz in (5e2, 1e3, 2e3, 5e3, 1e4, 3e4):
                d = run(det, flow, m_det, Mlz)
                print('%-8s %6g %8.0e | %5.2f %6.3f %6.2f | %9.1e %9.1e '
                      '%9.1e %7.2f %9.1e' % (
                          name, m_det, Mlz, d['y'], d['amp'], d['w_low'],
                          d['mismatch'], d['snr_loss'], d['snr_loss_fixed'],
                          d['dt_ms'], d['mm_full']))
