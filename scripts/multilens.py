# -*- coding: utf-8 -*-
"""Exact images of a random field of equal point lenses (theta_E = 1),
for the statistics of the LSD power (Fig. N0_SNR of the Letter).

Complex notation, source at the origin:
    0 = f(z) = a z - conj(S(z)),   S(z) = sum_i 1/(z - z_i),
with a = 1 - kappa_s for an optional smooth sheet (kappa_s = -kappa_c
compensates the mean density of the lenses). The Jacobian gives
    1/mu = a^2 - |T|^2,   T(z) = sum_i 1/(z - z_i)^2,
and the Fermat potential is phi = a |z|^2/2 - sum_i ln|z - z_i|.

Images are found by damped Newton iterations from (i) the analytic
position of the saddle next to each lens, (ii) rings of seeds around the
lenses within R_seed of the source and (iii) a grid over that disk, where
the additional images of overlapping lenses form. Completeness is tested
with the parity count (N_saddle - N_min = N - 1) and by doubling the seeds.

Lenses: Poisson number with mean kappa_c R^2, uniform in the disk y < R
(a uniform disk deflects as a sheet of convergence kappa_c inside it).
The lenses beyond R add kappa_c/R^2 to the mean power (|mu_-| -> y^-4).
"""
import numpy as np


def draw_lenses(kappa, R, rng):
    """Poisson field of lenses in the disk of radius R"""
    N = rng.poisson(kappa*R**2)
    r = R*np.sqrt(rng.random(N)); th = 2*np.pi*rng.random(N)
    return r*np.exp(1j*th)


def mu_minus(y):
    """|mu_-| of an isolated point lens at offset y"""
    y = np.asarray(y, float)
    return 0.5*((y**2 + 2)/(y*np.sqrt(y**2 + 4)) - 1)


def _ST(z, zl):
    d = 1./(z[:, None] - zl[None, :])
    return d.sum(1), (d*d).sum(1)


def newton(z, zl, a=1., n_it=80, tol=1e-11, max_step=0.4):
    """damped Newton iteration of the lens equation from the seeds z"""
    z = z.astype(complex).copy()
    act = np.ones(len(z), bool)
    for _ in range(n_it):
        if not act.any(): break
        S, T = _ST(z[act], zl)
        f = a*z[act] - np.conj(S)
        dz = (-a*f + np.conj(T)*np.conj(f))/(a*a - abs(T)**2)
        bad = ~np.isfinite(dz); dz[bad] = 0.
        s = abs(dz); big = s > max_step
        dz[big] *= max_step/s[big]
        z[act] += dz
        done = (abs(f) < tol) | bad
        idx = np.flatnonzero(act); act[idx[done]] = False
    S, T = _ST(z, zl)
    ok = abs(a*z - np.conj(S)) < 1e-9
    return z[ok]


def seeds(zl, a=1., R_seed=8., h=0.25, n_ring=8):
    """starting points of the Newton iterations"""
    N = len(zl)
    out = [np.zeros(1, complex)]
    if N:
        # saddle next to each lens, in the field of the others
        S_oth = (1./(zl[:, None] - zl[None, :] + np.eye(N))).sum(1) - 1.
        w = a*zl - np.conj(S_oth)                 # offset seen by lens i
        w = np.where(abs(w) < 1e-3, 1e-3, w)
        aw = abs(w)
        d = 0.5*(aw - np.sqrt(aw**2 + 4*a))/a     # image at z_i + d w/|w|
        z0 = zl + d*w/aw
        out.append(z0)
        ph = np.exp(2j*np.pi*np.arange(4)/4)
        out.append((zl[:, None] + 0.5*abs(d)[:, None]*ph[None, :]).ravel())
        near = zl[abs(zl) < R_seed + 2.]
        ph = np.exp(2j*np.pi*(np.arange(n_ring) + 0.5)/n_ring)
        for r in (0.35, 0.8, 1.2, 1.7):
            out.append((near[:, None] + r*ph[None, :]).ravel())
    g = np.arange(-R_seed, R_seed + h/2, h)
    X, Y = np.meshgrid(g, g); G = (X + 1j*Y).ravel()
    out.append(G[abs(G) <= R_seed])
    return np.concatenate(out)


def unique(z, tol=1e-6):
    if len(z) == 0: return z
    key = np.round(z.real/tol) + 1j*np.round(z.imag/tol)
    _, i = np.unique(key, return_index=True)
    z = z[np.sort(i)]
    # second pass: neighbors across a rounding boundary
    o = np.argsort(z.real); z = z[o]; keep = np.ones(len(z), bool)
    for k in range(1, len(z)):
        j = k - 1
        while j >= 0 and z[k].real - z[j].real < 4*tol:
            if keep[j] and abs(z[k] - z[j]) < 4*tol: keep[k] = False; break
            j -= 1
    return z[keep]


def images(zl, a=1., R_seed=8., h=0.25, n_ring=8, chunk=4000):
    """all images found: positions, signed magnifications, Fermat phi"""
    s = seeds(zl, a, R_seed, h, n_ring)
    if len(zl) == 0:
        return np.zeros(1, complex), np.array([1./a**2]), np.zeros(1)
    z = np.concatenate([newton(s[i:i + chunk], zl, a)
                        for i in range(0, len(s), chunk)])
    z = unique(z)
    S, T = _ST(z, zl)
    mu = 1./(a*a - abs(T)**2)
    phi = 0.5*a*abs(z)**2 - np.log(abs(z[:, None] - zl[None, :])).sum(1)
    return z, mu, phi


def lsd_power(zl, a=1., R_max=None, **kw):
    """sum of |mu| over the secondary images, the isolated-lens value,
    diagnostics (number of images, parity defect) and the magnification
    of the primary (first) image. With R_max the sum over the images
    with |z| < R_max (inside the disk of lenses) is appended"""
    z, mu, phi = images(zl, a, **kw)
    mins = mu > 0
    if not mins.any():
        return np.nan, mu_minus(abs(zl)).sum(), len(z), 99, np.nan
    prim = np.flatnonzero(mins)[np.argmin(phi[mins])]
    rho2 = abs(mu).sum() - abs(mu[prim])
    defect = (~mins).sum() - mins.sum() - (len(zl) - 1)
    out = (rho2, mu_minus(abs(zl)).sum(), len(z), defect, abs(mu[prim]))
    if R_max is not None:
        ins = abs(z) < R_max; ins[prim] = False
        out += (abs(mu[ins]).sum(),)
    return out
