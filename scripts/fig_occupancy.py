# -*- coding: utf-8 -*-
"""Fig. 6 of the Letter (End Matter C, LSD_occupancy).
Images per bin for ET in the plane (M_l, t/t_M), at f_c = 1.

    lambda(M, t) = f_c * dN/dt * t_corr = t_corr/(t_0 M) * G(t/t_M),
    G(x) = int dz_l (dtau/dz_l) 2y/[(1+z_l) sqrt(y^2+4)],
    y = y(x (1+z_ref)/(1+z_l)),
with t_M = t_0 (1+z_ref) on the axis (z_ref: peak of dtau/dz_l) and the
lens redshift integrated.  G -> 2 tau_{-1} for t >> t_M (constant rate:
the delay of a far image measures an area) and G -> x tau_{-2} (1+z_ref)/2
for t << t_M.  The contours of lambda are therefore vertical above the
ankle (lambda = 142 Msun/M at any delay) and bend to M ~ t/t_M below
it (lambda ~ t/M^2).

Overlays: delays t = 1 s and 1 d (the search window is the band between
them), w = 1 (images unresolved to the left), t = t_M,
and on the right axis the amplitude of the faint image relative to the
primary, sqrt(mu_-/mu_+) at y(t/t_M), which is the SNR ratio a/rho_obs.

ET: z_S = 3 (tau = 0.29), t_corr = 10 ms, w = 1 at 150 Msun.
Run from the repo root, 5 s.
LETTER=1 (default) writes the End Matter version of the Letter (LSD_occupancy):
notation of the Letter (delay scale tilde t_l, no symbol w, which is the
antenna factor there) and the window of the forecasts, 1 s to 10 d."""
import os, sys, numpy as np; sys.path.insert(0, '.')
import lsd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from scipy.integrate import simpson as simps

T0 = 4*6.674e-11*1.989e30/2.998e8**3             # 4GM_sun/c^3 = 1.97e-5 s
LETTER = os.environ.get('LETTER', '1') == '1'
out = 'plots/supplemental/' + ('LSD_occupancy' if LETTER
                                   else 'images_per_bin_2d')
TM = r'\tilde t_l' if LETTER else 't_M'          # symbol of the delay scale
zS, tc, Mw, rho_obs, a_min = 3., 1e-2, 150., 30., 3.
T1, T2 = 1., 86400.*(10. if LETTER else 1.)       # search window [s]
# range of t/t_M drawn (Letter: narrower)
XLO, XHI = (1e-3, 1e5) if LETTER else (1e-4, 1e8)
# Letter: BAR=1 keeps the color bar and does not veil the unobservable
# part of the window (wide version, LSD_occupancy_bar); default: no bar,
# observable wedges highlighted, single column
BAR = os.environ.get('BAR', '0' if LETTER else '1') == '1'
if LETTER and BAR: out += '_bar'

# inverse Fermat potential on a wide grid (lsd.Phi2y stops at y = 1e3)
yg = np.geomspace(1e-12, 1e12, 6000)
sq = np.sqrt(yg**2 + 4)
Pg = 0.5*yg*sq + 2*np.log((sq + yg)/2)           # = lsd.dt_pl, stable
Phi2y = lambda P: np.exp(np.interp(np.log(P), np.log(Pg), np.log(yg)))


def amp(y):
    """amplitude of the faint image over the primary, sqrt(mu_-/mu_+)"""
    return 4/(np.sqrt(y**2 + 4) + y)**2           # = (s - y)/(s + y)


# line of sight
zl = np.linspace(1e-3, zS, 200)
_, dtau = lsd.tau_pl(zS, give_integrand=True, zLs=zl)
tau = simps(dtau, x=zl)
tau1, tau2 = simps(dtau/(1 + zl), x=zl), simps(dtau/(1 + zl)**2, x=zl)
zref = zl[np.argmax(dtau)]
tM = lambda M: T0*M*(1 + zref)

xg = np.geomspace(1e-4, 1e8, 500)                 # t/t_M
Mg = np.geomspace(10., 1e10, 400)
y = Phi2y(xg[:, None]*(1 + zref)/(1 + zl[None, :]))
G = simps(dtau*2*y/((1 + zl)*np.sqrt(y**2 + 4)), x=zl, axis=1)
lam = tc/(T0*Mg[None, :])*G[:, None]              # (x, M)
x_of_r = lambda r: np.exp(np.interp(np.log(r), np.log(amp(yg))[::-1],
                                    np.log(Pg)[::-1]))

log = open(out + '.log', 'w')


def say(s):
    print(s); log.write(s + '\n')


say(f'ET: z_S = {zS:g}, tau = {tau:.3f}, tau_-1 = {tau1:.3f}, tau_-2 = '
    f'{tau2:.3f}, z_ref = {zref:.2f}, t_M = {tM(1.):.3g} s (M/Msun)')
say(f'plateau: lambda = {2*tau1*tc/T0:.4g} Msun/M;  t << t_M: lambda = '
    f'{tau2*(1 + zref)*tc/(2*T0):.4g} (t/t_M) Msun/M')
say('  t/t_M   rate/plateau   y(z_ref)   amplitude')
for x in (0.1, 0.3, 1., 2., 3., 5., 10., 30., 100.):
    yy = Phi2y(x)
    say(f'  {x:5.1f}     {np.interp(x, xg, G)/(2*tau1):.3f}        '
        f'{yy:6.3f}     {amp(yy):.4f}')
xa = x_of_r(a_min/rho_obs)
say(f'a = {a_min:g} at rho_obs = {rho_obs:g} (amplitude {a_min/rho_obs:.2f})'
    f': t/t_M = {xa:.2f}, rate/plateau = {np.interp(xa, xg, G)/(2*tau1):.2f}')
for T in (tc, T1, T2):
    say(f't = {T:g} s equals t_M at M = {T/tM(1.):.3g} Msun')

# ------------------------------------------------------------- figure
plt.style.use('sty.mplstyle')
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 17,
                     'xtick.labelsize': 14, 'ytick.labelsize': 14})
gray, ink = '0.35', '0.15'
cmap = LinearSegmentedColormap.from_list(
    'et', ['#ffffff', '#ffe3db', '#ffb3a1', '#ff6a47', '#d92600', '#7a1500'])
fig, ax = plt.subplots(figsize=(10.5, 7.) if BAR else (7.6, 7.))
VMAX = 10. if LETTER else 1e2    # Letter: bar ends at the highest value shown
pc = ax.pcolormesh(Mg, xg, lam, norm=LogNorm(1e-10, VMAX), cmap=cmap,
                   shading='auto', rasterized=True, zorder=1)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(Mg[0], Mg[-1]); ax.set_ylim(XLO, XHI)
ax.set_xticks(10.**np.arange(1, 11, 1))
ax.set_yticks(10.**np.arange(-3, np.log10(XHI) + 0.5, 1) if LETTER
              else 10.**np.arange(-4, 9, 2))
ax.set_xlabel(r'lens mass $M_l$ [$M_\odot$]')
ax.set_ylabel(r'delay $t/%s$' % TM)
ax.tick_params(which='both', right=False, top=False)
ax.set_axisbelow(False)
if BAR:
    cb = fig.colorbar(pc, ax=ax, pad=0.16, aspect=28, extend='both')
    cb.set_label(r'images per bin, $\lambda$ (ET, $z_S=%g$, $f_c=1$)' % zS
                 if LETTER else r'images per bin, $\lambda$ (ET, $f_c=1$)')
    cb.set_ticks(10.**np.arange(-10, np.log10(VMAX) + 0.5, 2))
fig.canvas.draw()                                 # freeze the layout


def angle(M, x, sM, sx):
    """screen angle [deg] of the direction (dlnM, dlnx) = (sM, sx)"""
    p1 = ax.transData.transform((M, x))
    p2 = ax.transData.transform((M*10.**sM, x*10.**sx))
    return np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))


# outside the search window, and unresolved images
xT = lambda T: T/tM(Mg)
veil = dict(color='w', alpha=0.62, lw=0, zorder=1.5)
ax.fill_between(Mg, xg[0], xT(T1), **veil)
ax.fill_between(Mg, xT(T2), xg[-1], **veil)
tF = tM(Mw)                    # 1/(2 pi f): delay of one radian of phase
if LETTER:                     # wave optics set by the Fresnel scale: an
    # image is resolved if its delay exceeds 1/(2 pi f), i.e. if the lens
    # lies outside the Fresnel zone, whatever its mass
    ax.fill_between(Mg, xg[0], xT(tF), color='0.4', alpha=0.28, lw=0,
                    zorder=1.6)
    say(f'wave optics below t = {tF*1e3:.2f} ms, f = {1/(2*np.pi*tF):.1f} Hz')
else:
    ax.fill_betweenx(xg, Mg[0], Mw, color='w', alpha=0.45, lw=0, zorder=1.5)
txt = dict(color=ink, zorder=5, fontsize=13.5)
for T, lab, M_, off in (                 # Letter: labels at the lower right,
        ((T1, r'$t=1$ s', 3e6, 0.6),     # clear of the contours
         (T2, r'$t=10$ d', 4e8, 1.8)) if LETTER else
        ((T1, r'$t=1$ s', 600., 0.6), (T2, r'$t=1$ d', 6e4, 1.8))):
    ax.plot(Mg, xT(T), c=ink, lw=1.4, zorder=4)
    ax.text(M_, off*T/tM(M_), lab, rotation=angle(M_, T/tM(M_), 1, -1),
            rotation_mode='anchor', ha='center',
            va='top' if off < 1 else 'bottom', **txt)
Ms, xs = (4e5, 4e2) if LETTER else (1.2e5, 2.2e3)
ax.text(Ms, xs, 'search window', ha='center', va='center',
        rotation=angle(Ms, xs, 1, -1), rotation_mode='anchor', **txt)
if LETTER:
    ax.plot(Mg, xT(tF), c=ink, lw=1.4, ls='-.', zorder=4)
    M_ = 1.5e3
    ax.text(M_, 0.55*tF/tM(M_), r'wave optics: $2\pi f\,t<1$',
            rotation=angle(M_, tF/tM(M_), 1, -1), rotation_mode='anchor',
            ha='center', va='top', **txt)
else:
    ax.axvline(Mw, c=ink, lw=1.4, zorder=4)
    ax.text(Mw*0.72, 4e-4, r'$w<1$: unresolved', rotation=90, ha='right',
            va='bottom', **txt)

# contours of lambda (separable: M = t_corr G(x)/(t_0 lambda))
for v in 10.**np.arange(-8, 1, 2):
    Mv = tc*G/(T0*v)
    bold = v == 1 and not LETTER    # Letter: lambda = 1 is not special
    # Letter: no contours where the images are not resolved
    Mp = np.where(xg*tM(Mv) > tF, Mv, np.nan) if LETTER else Mv
    ax.plot(Mp, xg, c=ink, lw=2. if bold else 0.9,
            ls='--' if bold else '-', zorder=4)
    lab = r'$\lambda=1$' if v == 1 else r'$10^{%d}$' % np.log10(v)
    if Mv[-1] < Mg[-1]:                           # on the vertical part
        ax.text(Mv[-1]*(0.82 if v == 1 else 1.2), 0.4*XHI, lab, rotation=90,
                ha='right' if v == 1 else 'left', va='top', **txt)
    else:                                         # on the slanted part
        xl = 0.02
        Ml = np.interp(xl, xg, Mv)
        ax.text(Ml*1.25, xl, lab, rotation=angle(Ml, xl, 1, 1),
                rotation_mode='anchor', ha='center', va='top', **txt)

# the ankle and the faintest counted image
ax.axhline(1., c=gray, lw=0.9, ls=':', zorder=4)
if LETTER:                     # the line that ends the limits: bold, and
    # a dot where it leaves the search window (lightest lens counted)
    for rho, lw, va, off in ((rho_obs, 2.2, 'top', 0.78),
                             (100., 1.4, 'bottom', 1.3)):   # louder event
        xr = x_of_r(a_min/rho)
        Mx = T1/(xr*tM(1.))
        ax.axhline(xr, c=ink, lw=lw, ls='--', zorder=4)
        # observable wedge: inside the window and image above a_min
        # (t/t_M < xr), with its tip at the dot. The rest of the window
        # is veiled, more lightly between the two lines
        lo = np.maximum(xT(T1), xr)
        if not BAR:
            ax.fill_between(Mg, lo, np.maximum(xT(T2), lo), color='w',
                            alpha=0.3, lw=0, zorder=1.7)
        ax.plot([Mx], [xr], 'o', c=ink, ms=7 if rho == rho_obs else 5,
                zorder=6)
        say(f'a = {a_min:g}, rho_obs = {rho:g}: t/t_M = {xr:.2f}, meets '
            f't = {T1:g} s at M = {Mx:.3g} Msun')
        ax.text(1.4e7, xr*off, r'$\rho_{\rm obs}=%g$' % rho,
                ha='center', va=va, **txt)       # between two contours
    ax.text(1.4e5, xr*off, r'$a=%g$' % a_min, ha='center', va=va, **txt)
else:
    ax.axhline(xa, c=gray, lw=0.9, ls='--', zorder=4)
    ax.text(1.3e7, xa*1.25, r'$a=%g,\ \rho_{\rm obs}=%g$'
            % (a_min, rho_obs), ha='center', va='bottom', fontsize=12,
            color=gray, zorder=5)
ax.text(2.5e6, 0.8, r'$t=%s$' % TM, ha='center', va='top', fontsize=12,
        color=gray, zorder=5)

# right axis: amplitude of the faint image (same coordinate, relabelled)
ar = ax.twinx(); ar.set_yscale('log'); ar.set_ylim(XLO, XHI)
rt = [0.99, 0.9, 0.5, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
rt = [r for r in rt if XLO < x_of_r(r) < XHI]
ar.set_yticks([x_of_r(r) for r in rt])
ar.set_yticklabels([('%g' % r) if r >= 0.1 else r'$10^{%d}$' % np.log10(r)
                    for r in rt])
ar.minorticks_off()
ar.tick_params(which='both', top=False)
ax.tick_params(axis='y', which='both', left=True)
ar.set_ylabel(r'faint image over primary, $a/\rho_{\rm obs}$', labelpad=8)
sec = ax.secondary_xaxis('top', functions=(tM, lambda t: t/tM(1.)))
sec.set_xlabel(r'$%s=4GM_l(1+z_l)/c^3$ [s]' % TM, labelpad=6)
fig.savefig(out + '.pdf', bbox_inches='tight', dpi=200)
fig.savefig(out + '.png', dpi=130, bbox_inches='tight')
log.close()
