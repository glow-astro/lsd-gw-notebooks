# -*- coding: utf-8 -*-
"""Population-averaged LSD power for different merger-rate redshift
evolutions, on the same (m1,q) grid as data/rates_*.npy.

The redshift evolution enters Eq. (11) of the paper only as a weight
f_merge(z) inside the redshift integral, while the expensive part (the
optimal SNR over redshift) is independent of it. This script therefore
evaluates the three cases in a single pass:

    const : f_merge = 1        (constant comoving rate, the fiducial)
    MD    : Madau & Dickinson star formation rate, normalized to z=0
    PL    : pure power law (1+z)^2.7

Output: data/merger_rate_models.npy, a dict
    {network: {'const': I, 'MD': I, 'PL': I}}
with I the population-averaged  rho^2_lds * V  [Gpc^3], i.e. the
quantity that enters f_c^90 = 2.3/((3/2) I R0 T_obs).

Run time ~15 min per network (1000 SNR evaluations each).
"""

import numpy as np
from scipy.integrate import simpson as simps

import lsd
import forecast as fc

NETWORKS = ['LVK_O5', 'ET', 'CE']
ZS = np.geomspace(0.01, 30)          # same grid as forecast.LSD_rates

# y-integral of the magnification ratio: <rho^2_LSD>/rho_0^2 per unit tau
_ys = np.geomspace(1e-3, 100, 500)
SNR2_TH_INT = 2*simps(_ys*lsd.rmu_pl(_ys), x=_ys)

WEIGHTS = {'const': lambda z: np.ones_like(z),
           'MD':    lambda z: fc.sfr_norm(z, model='MD'),
           'PL':    lambda z: fc.sfr_norm(z, model='PL', k=2.7)}


def rates_all_models(net_name, snr_th=8):
    '''population-averaged rho^2_lds*V for each merger-rate evolution'''
    network = np.load('data/network_data_%s.npy' % net_name,
                      allow_pickle=True).item()
    cached = np.load('data/rates_%s.npy' % net_name,
                     allow_pickle=True).item()
    grid = cached['data']
    M1, q, w2d = grid['m1'], grid['q'], grid['P(m1,q)']
    m1 = M1[0]

    # second moment of the antenna-pattern projection factor
    bar_w2 = simps(network['dP/dw']*network['w']**2, x=network['w'])

    dVz = fc.LSD_rates(network, snr_th, new_params={'Mc': 20., 'eta': .24},
                       zs=ZS)['dV/dz [Gpc^3]']
    tau = lsd.tau_pl_v(ZS)
    weights = {k: f(ZS) for k, f in WEIGHTS.items()}

    per_point = {k: np.zeros_like(w2d) for k in WEIGHTS}
    MC, ETA = fc.to_chirp_eta(M1, grid['q'][:, None]*np.ones_like(M1))

    for i in range(M1.shape[0]):
        print('.', end='', flush=True)
        for j in range(M1.shape[1]):
            dat = fc.LSD_rates(network, snr_th, zs=ZS,
                               new_params={'Mc': MC[i, j],
                                           'eta': ETA[i, j]})
            base = (tau*SNR2_TH_INT*dVz*bar_w2
                    * dat['SNR_opt']**2 * dat['P_det'])
            for k in WEIGHTS:
                per_point[k][i, j] = simps(base*weights[k], x=ZS)

    print('')
    return {k: simps(simps(per_point[k]*w2d, x=m1), x=q)
            for k in WEIGHTS}


if __name__ == '__main__':
    out = {}
    for name in NETWORKS:
        print(name, end=' ')
        out[name] = rates_all_models(name)
        cached = np.load('data/rates_%s.npy' % name,
                         allow_pickle=True).item()['integrals']
        # sanity: 'const'/'MD' must reproduce the cached V_eff/V_sfr
        print('  const %.5g (cached V_eff %.5g), MD %.5g '
              '(cached V_sfr %.5g), PL %.5g'
              % (out[name]['const'], cached['rho^2_lds*V_eff'],
                 out[name]['MD'], cached['rho^2_lds*V_sfr'],
                 out[name]['PL']))
    np.save('data/merger_rate_models.npy', out, allow_pickle=True)
    print('saved data/merger_rate_models.npy')
