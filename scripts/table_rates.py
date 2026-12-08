# -*- coding: utf-8 -*-
"""Table I of the Letter (End Matter D): 90% limits on f_c after 1 yr on
the high-mass plateau (grid point next to M_l = 1e8 Msun) for the star-formation rate (MD,
fiducial) and a constant comoving merger rate, from the cached runs of
forecast_mixture.py (A_MIN=3). Run from the repo root."""
import numpy as np

D = 'data/forecast/lsd_mixture_'
FILES = {'MD': {'LVK_O5': 'LVK_O5_ET_CE_amin3_MD', 'ET': 'LVK_O5_ET_CE_amin3_MD',
                'CE': 'LVK_O5_ET_CE_amin3_MD',
                'LVK_Asharp': 'LVK_Asharp_amin3_MD'},
         'const': {'LVK_O5': 'LVK_O5_amin3', 'ET': 'ET_CE_amin3',
                   'CE': 'ET_CE_amin3'}}
M_REF = 1e8


def limit(net, rate):
    d = np.load(D + FILES[rate][net] + '.npz')
    i = np.argmin(abs(np.log(d['M0s']/M_REF)))     # grid point, 1.2e8 Msun
    return float(d[net + '_mix'][i])


print('%-11s %10s %10s %6s' % ('network', 'SFR', 'constant', 'ratio'))
for net in ('LVK_O5', 'LVK_Asharp', 'ET', 'CE'):
    md = limit(net, 'MD')
    if net in FILES['const']:
        c = limit(net, 'const')
        print('%-11s %10.1e %10.1e %6.1f' % (net, md, c, c/md))
    else:
        print('%-11s %10.1e %10s' % (net, md, '-'))
