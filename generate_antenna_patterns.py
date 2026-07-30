

# ## Generate SNR distributions

import forecast as fc

import sys

import gwfast.gwfastGlobals as glob
import numpy as np
import copy
import os
import matplotlib.pyplot as plt


from gwfast.waveforms import IMRPhenomD_NRTidalv2
from gwfast.signal import GWSignal
from gwfast.network import DetNet
from gwfast.fisherTools import CovMatr, compute_localization_region, check_covariance, fixParams
from astropy.cosmology import Planck18


from gwfast.waveforms import TaylorF2_RestrictedPN
from gwfast.signal import GWSignal
from gwfast.network import DetNet


from scipy.integrate import cumtrapz,simps

from scipy.ndimage import gaussian_filter1d




alldetectors = copy.deepcopy(glob.detectors)
print('All available detectors are: '+str(list(alldetectors.keys())))

print('')

# #### Generate N events


nevents=10000
zs = 0.1*np.ones(nevents) #np.random.uniform(1e-2, 3., nevents)
dLs = Planck18.luminosity_distance(zs).value/1000
Mcs = 30 #np.random.normal(loc=1.156, scale=0.056, size=nevents)

print('generating %i events at z=%g, DL=%g, with M_chirp = %g'%(nevents,zs[0],dLs[0],Mcs))


events_rand = {'Mc': Mcs*(1.+zs),
               'eta': 0.25*np.ones_like(zs), #np.random.uniform(0.24, 0.25, nevents),
               'dL': dLs,
               'theta':np.arccos(np.random.uniform(-1., 1., nevents)),
               'phi':np.random.uniform(0., 2.*np.pi, nevents),
               'iota':np.arccos(np.random.uniform(-1., 1., nevents)),
               'psi':np.random.uniform(0., 2.*np.pi, nevents),
               'tcoal':np.random.uniform(0., 1., nevents),
               'Phicoal': np.random.uniform(0., 2.*np.pi, nevents),
               'chi1z':np.random.uniform(-.0, .0, nevents),
               'chi2z':np.random.uniform(-.0, .0, nevents),
#                'Lambda1':np.random.uniform(0., 2000., nevents),
#                'Lambda2':np.random.uniform(0., 2000., nevents),
         }


# LV(K)
print('computing LVK - O4')
# select only LIGO and Virgo
LVKdetectors = {det:alldetectors[det] for det in ['L1', 'H1', 'Virgo','KAGRA']}
# print('Using detectors '+str(list(LVKdetectors.keys())))

# We use the O4 psds
LVKdetectors['L1']['psd_path'] = os.path.join(glob.detPath, 'observing_scenarios_paper', 'AplusDesign.txt')
LVKdetectors['H1']['psd_path'] = os.path.join(glob.detPath, 'observing_scenarios_paper', 'AplusDesign.txt')
LVKdetectors['Virgo']['psd_path'] = os.path.join(glob.detPath,  'observing_scenarios_paper', 'avirgo_O5high_NEW.txt')
LVKdetectors['KAGRA']['psd_path'] = os.path.join(glob.detPath,  'observing_scenarios_paper', 'kagra_128Mpc.txt')


fc.network_data(LVKdetectors, events_rand,'LVK_O5',savedict=True)

print('ending program')

sys.exit()

# #### ET
print('')
    
print('computing ET')
# Configure ET and the PSD
ETdet = {'ET': copy.deepcopy(glob.detectors).pop('ETS') }
ETdet['ET']['psd_path'] = os.path.join(glob.detPath, 'ET-0000A-18.txt')

fc.network_data(ETdet, events_rand,'ET',savedict=True)

print('')


print('computing CE')
# Configure ET and the PSD
CEdet = {'CE': copy.deepcopy(glob.detectors).pop('CE1Id') }
CEdet['CE']['psd_path'] = os.path.join(glob.detPath, 'ce_strain/cosmic_explorer.txt')

fc.network_data(CEdet, events_rand,'CE',savedict=True)

print('')

# LV(K)
print('computing LVK - O4')
# select only LIGO and Virgo
LVKdetectors = {det:alldetectors[det] for det in ['L1', 'H1', 'Virgo','KAGRA']}
# print('Using detectors '+str(list(LVKdetectors.keys())))

# We use the O4 psds
LVKdetectors['L1']['psd_path'] = os.path.join(glob.detPath, 'observing_scenarios_paper', 'aligo_O4high.txt')
LVKdetectors['H1']['psd_path'] = os.path.join(glob.detPath, 'observing_scenarios_paper', 'aligo_O4high.txt')
LVKdetectors['Virgo']['psd_path'] = os.path.join(glob.detPath,  'observing_scenarios_paper', 'avirgo_O4high_NEW.txt')
LVKdetectors['KAGRA']['psd_path'] = os.path.join(glob.detPath,  'observing_scenarios_paper', 'kagra_25Mpc.txt')


fc.network_data(LVKdetectors, events_rand,'LVK_O4',savedict=True)

print('')


# %%
