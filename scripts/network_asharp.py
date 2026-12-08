# -*- coding: utf-8 -*-
"""
Antenna pattern and rates for an A# network: LIGO Hanford, Livingston and
India at the A# design sensitivity (LIGO-T2300041), Virgo and KAGRA as in
O5. Same events as generate_antenna_patterns.py. Run from the repo root.
"""
import sys; sys.path.insert(0, '.')
import os, copy
import numpy as np
import scipy.integrate as _si
# gwfast 1.1.2 still calls the names removed in scipy 1.14
if not hasattr(_si, 'cumtrapz'):
    _si.cumtrapz = _si.cumulative_trapezoid
if not hasattr(_si, 'simps'):
    _si.simps = _si.simpson
import forecast as fc
import gwfast.gwfastGlobals as glob
from astropy.cosmology import Planck18

np.random.seed(2026)
nevents = 10000
zs = 0.1*np.ones(nevents)
dLs = Planck18.luminosity_distance(zs).value/1000
Mcs = 30
events_rand = {'Mc': Mcs*(1.+zs),
               'eta': 0.25*np.ones_like(zs),
               'dL': dLs,
               'theta': np.arccos(np.random.uniform(-1., 1., nevents)),
               'phi': np.random.uniform(0., 2.*np.pi, nevents),
               'iota': np.arccos(np.random.uniform(-1., 1., nevents)),
               'psi': np.random.uniform(0., 2.*np.pi, nevents),
               'tcoal': np.random.uniform(0., 1., nevents),
               'Phicoal': np.random.uniform(0., 2.*np.pi, nevents),
               'chi1z': np.zeros(nevents),
               'chi2z': np.zeros(nevents),
               }
ASHARP = os.path.abspath('data/external/sensitivities/asharp/'
                         'Asharp_strain.txt')
obs = os.path.join(glob.detPath, 'observing_scenarios_paper')
dets = {d: copy.deepcopy(glob.detectors[d])
        for d in ['L1', 'H1', 'LIGOI', 'Virgo', 'KAGRA']}
for d in ('L1', 'H1', 'LIGOI'):
    dets[d]['psd_path'] = ASHARP
dets['Virgo']['psd_path'] = os.path.join(obs, 'avirgo_O5high_NEW.txt')
dets['KAGRA']['psd_path'] = os.path.join(obs, 'kagra_128Mpc.txt')
net = fc.network_data(dets, events_rand, 'LVK_Asharp', savedict=True)
print('snr_opt', net['snr_opt'])

m1 = np.linspace(3.01, 40, 100)
q = np.linspace(0.1, 1, 10)
integrals, results = fc.p_pow_peak_grid(net, m1, q, return_integrand=True)
np.save('data/rates_LVK_Asharp', {'integrals': integrals, 'data': results,
                                  'network': net}, allow_pickle=True)
print('rates saved')
