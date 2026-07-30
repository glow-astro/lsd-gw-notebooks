#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 22 18:03:53 2023

@author: miguel
"""

import numpy as np
import forecast as fc

m1 = np.linspace(3.01,40,100)
q = np.linspace(0.1,1,10)


ET_net = np.load('data/network_data_ET.npy',allow_pickle=True).item();
CE_net = np.load('data/network_data_CE.npy',allow_pickle=True).item();
LVK_net = np.load('data/network_data_LVK_O4.npy',allow_pickle=True).item();
LVKO5_net = np.load('data/network_data_LVK_O5.npy',allow_pickle=True).item();

for network_data in [LVKO5_net]: #,ET_net,CE_net]:

    integrals, results = fc.p_pow_peak_grid(network_data,m1,q, return_integrand=True)
    
    full_results = {'integrals' : integrals, 'data' : results, 'network': network_data}
    np.save('data/rates_%s'%network_data['name'],full_results,allow_pickle=True)