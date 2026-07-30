#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  5 16:43:35 2023

@author: miguel
Mostly inherited from GSHE project, drawing from Chen, Holz+ distancetools
"""

import os
import sys

import numpy as np
from scipy.interpolate import griddata, interp1d
from scipy.ndimage import gaussian_filter1d
# SciPy >= 1.14 removed simps/cumtrapz; keep the old names locally
from scipy.integrate import cumulative_trapezoid as cumtrapz
from scipy.integrate import simpson as simps

import pandas as pd

import matplotlib.pyplot as plt

import lsd as lsd

from astropy import units as u
from astropy import constants as const
from astropy.cosmology import Planck18 as cosmo
from astropy.cosmology import  z_at_value

repo_dir = os.path.dirname(os.path.abspath(__file__))

# Optional external dependencies. Locations can be overridden with
# environment variables before importing this module:
#   DISTANCETOOL_PATH  -> Chen & Holz distancetool (old code path only)
#   GWFAST_PATH        -> gwfast source dir (only if not pip-installed)
#   GLOW_SENSITIVITIES -> directory with aplus.txt / et.txt PSDs

gwhorbase = os.environ.get('DISTANCETOOL_PATH',
                           os.path.expanduser('~/code/utils/distancetool'))
try:
    sys.path.insert(0,gwhorbase+'/codes')
    import find_horizon_range_de as gwhor
    gwhor.base_dir = gwhorbase
except ImportError:
    gwhor = None
    print('forecast: distancetool not found; old code path disabled '
          '(LSD_rates_old, SNR_opt, guess_z_horizon, prob_detect)')


sensitivities_dir = os.environ.get(
    'GLOW_SENSITIVITIES',
    os.path.join(repo_dir,'glow','sensitivities')) + os.sep

gwfast_path = os.environ.get('GWFAST_PATH')
if gwfast_path:
    sys.path.insert(0,gwfast_path)
try:
    import gwfast.gwfastGlobals as glob
    from gwfast.waveforms import IMRPhenomD_NRTidalv2,IMRPhenomD,TaylorF2_RestrictedPN
    from gwfast.signal import GWSignal
    from gwfast.network import DetNet
    try:
        from fisherTools import CovMatr, compute_localization_region, check_covariance, fixParams
    except ImportError:  # pip-installed gwfast keeps it as a submodule
        from gwfast.fisherTools import CovMatr, compute_localization_region, check_covariance, fixParams
except ImportError:
    print('forecast: gwfast not found; network_data() disabled and cached '
          'network_data_*.npy files cannot be unpickled')




def LSD_rates(network_data, snr_th, new_params = {}, zs = None, zmax = 30, return_arrays=False,
              sfr_model='MD', sfr_k=2.7):
    ''' new computation based on GWfast results for detector networks
        sfr_model/sfr_k -> redshift evolution of the merger rate (see sfr_norm)
    '''

    results = {}

    if zs is None:
        zs = np.geomspace(0.01,zmax)

    #results based on GWfast
    snr_opt = compute_snr_opt(network_data, zs, new_params)
    w = snr_th/snr_opt
    #interpolate and fix the limits
    P_det = griddata(network_data['w'],network_data['P(w)'], w)
    P_det[w<network_data['w']] = 1
    P_det[w>network_data['w']] = 0

    #second momentum, computed consistently
    bar_w2 = simps(network_data['dP/dw']*network_data['w']**2,network_data['w'])

    SFR = sfr_norm(zs, model=sfr_model, k=sfr_k)
    #dV_c/dz in Gpc^3, including redshift factor for time delay
    dVz = (4*np.pi*u.sr/(1+zs)*cosmo.differential_comoving_volume(zs)/u.Gpc**3).decompose().value
    
    results['params_opt'] = network_data['params_opt']
    # results['psd_file'] = psd_file
    results['network'] = network_data['name']
    results['SNR_opt'] = snr_opt
    results['zs'] = zs
    results['dV/dz [Gpc^3]'] = dVz
    results['P_det'] = P_det
    results['SFR'] = SFR
    
    results['V_eff [Gpc^3]'] = simps(dVz*P_det,zs)
    results['V_sfr [Gpc^3]'] = simps(dVz*P_det*SFR,zs)
    
    #CHECK expression
    results['rho^2*V_eff'] = simps(dVz*bar_w2*snr_opt**2*P_det,zs)
    results['rho^2*V_sfr'] = simps(dVz*bar_w2*snr_opt**2*P_det*SFR,zs)
    
    #tau is Nbar
    tau = lsd.tau_pl_v(zs)
    
    ys = np.geomspace(1e-3,100,500)
    SNR2_th_int = 2*simps(ys*lsd.rmu_pl(ys),ys)
    
    results['tau'] = tau
    
    #average contribution per event, normalized
    results['rho_tilde^2_lsd'] = tau*SNR2_th_int
    
    #total rho^2 for LSD, fc=1
    results['rho^2_lds*V_eff'] = simps(tau*SNR2_th_int*dVz*bar_w2*snr_opt**2*P_det,zs)
    results['rho^2_lds*V_sfr'] = simps(tau*SNR2_th_int*dVz*bar_w2*snr_opt**2*P_det*SFR,zs)
    
    return results


def compute_snr_opt(network_data, zs, new_params = {}):

    pars = network_data['params_opt']
    pars.update(new_params)
    det = network_data['detector_net']

    DLs = cosmo.luminosity_distance(zs).value/1000
    zfid = z_at_value(cosmo.luminosity_distance,pars['dL']*u.Gpc)

    events = {}
    rel_z = (1+zs)/(1+zfid)
    for k in pars.keys():
        if k == 'dL':
            events[k] = DLs
        elif k in ['Mc','m1','m2']:
            events[k] = pars[k]*rel_z*np.ones_like(zs)
        else:
            events[k] = pars[k]*np.ones_like(DLs)
            
    return det.SNR(events)


def single_image_rates(network_data, snr_th, snr_th_img=8, M0=None,
                       tmin=0, tmax=np.inf, new_params = {}, zs = None,
                       zmax = 30, sfr_model='MD', sfr_k=2.7):
    ''' rate of individually detectable secondary images: the brightest
        image of a single lens above snr_th_img, following a detected
        event (snr_th). This is the high-mass limit of standard
        strong-lensing searches, to be compared with the total-LSD
        statistic of LSD_rates.
        M0 [Msun] + tmin/tmax [s] restrict images to the observable
        time-delay window (M0=None ignores the window).
        'N_img*V_sfr' -> expected images/yr per unit local merger rate
        [Gpc^3] and per f_c.
    '''
    results = {}

    if zs is None:
        zs = np.geomspace(0.01,zmax)

    snr_opt = compute_snr_opt(network_data, zs, new_params)

    SFR = sfr_norm(zs, model=sfr_model, k=sfr_k)
    #dV_c/dz in Gpc^3, including redshift factor for time delay
    dVz = (4*np.pi*u.sr/(1+zs)*cosmo.differential_comoving_volume(zs)/u.Gpc**3).decompose().value
    tau = lsd.tau_pl_v(zs)

    #invert r(y) = |mu_-/mu_+| (decreasing in y)
    ys = np.geomspace(1e-3,1e6,3000)
    rs = lsd.rmu_pl(ys)
    y2_of_r = interp1d(rs[::-1], ys[::-1]**2,
                       bounds_error=False, fill_value=(ys[-1]**2, 0.))

    #time-delay window -> excluded impact parameters, y < y(tmin)
    if M0 is not None:
        t0 = (4*(M0*u.solMass*const.G/const.c**3/u.s).decompose()).value
        #reference lens redshift: maximum of the differential optical depth
        y2_tmin = np.zeros_like(zs)
        y2_tmax = np.full_like(zs, np.inf)
        for i,z in enumerate(zs):
            zl, dtau = lsd.tau_pl(z, give_integrand=True)
            zl_ref = zl[np.argmax(dtau)]
            if tmin > 0:
                y2_tmin[i] = lsd.Phi2y(tmin/t0/(1+zl_ref))**2
            if np.isfinite(tmax):
                y2_tmax[i] = lsd.Phi2y(tmax/t0/(1+zl_ref))**2
    else:
        y2_tmin = np.zeros_like(zs)
        y2_tmax = np.full_like(zs, np.inf)

    #average y_cr^2 over the antenna-pattern distribution, requiring the
    #main event above snr_th and the secondary above snr_th_img
    ws = network_data['w']
    dPdw = network_data['dP/dw']

    N_img_z = np.zeros_like(zs)
    for i,z in enumerate(zs):
        rho0 = ws*snr_opt[i]
        det = rho0 > snr_th
        ycr2 = y2_of_r((snr_th_img/np.maximum(rho0,1e-30))**2)
        ycr2 = np.clip(np.minimum(ycr2, y2_tmax[i]) - y2_tmin[i], 0, None)
        N_img_z[i] = simps(dPdw*det*ycr2, ws)

    results['zs'] = zs
    results['SNR_opt'] = snr_opt
    results['tau'] = tau
    results['<y_cr^2>'] = N_img_z
    results['dN_img/dz'] = dVz*SFR*tau*N_img_z
    results['N_img*V_eff'] = simps(dVz*tau*N_img_z, zs)
    results['N_img*V_sfr'] = simps(dVz*SFR*tau*N_img_z, zs)

    return results


def single_image_rates_grid(network_data, m1, q, M0s, snr_th=8, snr_th_img=8,
                            tmin=0, tmax=np.inf, zs=None, zmax=30,
                            sfr_model='MD', sfr_k=2.7, **kwargs):
    ''' population-averaged version of single_image_rates, for consistency
        with the Fig. 4 pipeline (p_pow_peak_grid): the expected number of
        individually detectable secondary images is averaged over the
        Talbot & Thrane binary distribution p_pow_peak(m1,q) and evaluated
        for an array of lens masses M0s at once.
        Vectorized: one detector-network SNR evaluation per (m1,q) point;
        the lens-mass window enters only through y(tmin)/y(tmax).
        kwargs are passed to p_pow_peak.
        Returns dict with 'N_img*V_eff' and 'N_img*V_sfr' arrays over M0s
        (expected images/yr per unit local merger rate [Gpc^3] per f_c).
    '''
    if zs is None:
        zs = np.geomspace(0.01,zmax)

    M0s = np.atleast_1d(np.asarray(M0s, dtype=float))

    SFR = sfr_norm(zs, model=sfr_model, k=sfr_k)
    dVz = (4*np.pi*u.sr/(1+zs)*cosmo.differential_comoving_volume(zs)/u.Gpc**3).decompose().value
    tau = lsd.tau_pl_v(zs)

    #invert r(y) = |mu_-/mu_+| (decreasing in y)
    ys = np.geomspace(1e-3,1e6,3000)
    rs = lsd.rmu_pl(ys)
    y2_of_r = interp1d(rs[::-1], ys[::-1]**2,
                       bounds_error=False, fill_value=(ys[-1]**2, 0.))

    #reference lens redshift per source redshift (max of dtau/dz_l)
    zl_ref = np.zeros_like(zs)
    for i,z in enumerate(zs):
        zl, dtau = lsd.tau_pl(z, give_integrand=True)
        zl_ref[i] = zl[np.argmax(dtau)]

    #observable-window cuts in y^2, per (M0, z) -- independent of the binary
    t0s = (4*(M0s*u.solMass*const.G/const.c**3/u.s).decompose()).value
    y2_tmin = np.zeros((len(M0s),len(zs)))
    y2_tmax = np.full((len(M0s),len(zs)), np.inf)
    for k,t0 in enumerate(t0s):
        if tmin > 0:
            y2_tmin[k] = lsd.Phi2y(np.clip(tmin/t0/(1+zl_ref),
                                           lsd.dt_pl(1e-10), None))**2
        if np.isfinite(tmax):
            y2_tmax[k] = lsd.Phi2y(np.clip(tmax/t0/(1+zl_ref),
                                           None, lsd.dt_pl(1e3)))**2

    ws = network_data['w']
    dPdw = network_data['dP/dw']

    M1,Q = np.meshgrid(m1,q)
    prob = p_pow_peak(M1,Q,**kwargs)
    norm = simps(simps(prob,m1), q)
    MC, ETA = to_chirp_eta(M1,Q)

    N_eff = np.zeros((Q.shape[0],Q.shape[1],len(M0s)))
    N_sfr = np.zeros_like(N_eff)

    for i in range(MC.shape[0]):
        print('.',end='')
        for j in range(MC.shape[1]):
            snr_opt = compute_snr_opt(network_data, zs,
                                      {'Mc': MC[i,j], 'eta': ETA[i,j]})
            rho0 = ws[:,None]*snr_opt[None,:]              #(w, z)
            det = rho0 > snr_th
            ycr2 = y2_of_r((snr_th_img/np.maximum(rho0,1e-30))**2)
            #window per lens mass: (M0, w, z)
            eff = np.clip(np.minimum(ycr2[None,:,:], y2_tmax[:,None,:])
                          - y2_tmin[:,None,:], 0, None)*det[None,:,:]
            avg = simps(dPdw[None,:,None]*eff, ws, axis=1)  #(M0, z)
            N_eff[i,j] = simps(dVz*tau*avg, zs, axis=-1)
            N_sfr[i,j] = simps(dVz*SFR*tau*avg, zs, axis=-1)

    print('')
    w2d = prob/norm
    results = {'M0s': M0s, 'm1': M1, 'q': Q, 'P(m1,q)': w2d,
               'N_img(m1,q)*V_sfr': N_sfr}
    results['N_img*V_eff'] = simps(simps(N_eff*w2d[:,:,None],m1,axis=1), q, axis=0)
    results['N_img*V_sfr'] = simps(simps(N_sfr*w2d[:,:,None],m1,axis=1), q, axis=0)

    return results


# def fun(m,dm):
#     return dm/m-dm/(m-dm)

# def Sfun(m,m_min,dm):
#     return 1/(np.exp(fun(m-m_min,dm))+1)


def p_pow_peak(m1,q=1,
               norm = 1,
               alpha=1.5, m_max = 35, 
               lamb = 0.1, m_pp = 35, sig_pp = 1,
               beta = 2, 
               m_min = 3 , dm=5):
    '''primary mass from Talbot & Thrane 2018, 
       eq 9 https://arxiv.org/abs/1801.02699
       fiducial values are bottom of table 2, published version
       NOTE: the function S did not reproduce Fig1, so I'm just using a step function
    '''
    
    S = np.heaviside(m1-m_min,0) #*Sfun(m1,m_min,dm)
    
    p_pow = m1**-alpha*S*np.heaviside(m_max-m1,0)
    
    p_pp = np.exp(-(m1-m_pp)**2/(2*sig_pp)**2)*S
    
    p = (1-lamb)*p_pow + lamb*p_pp

    p*=(q)**beta*np.heaviside(1-q,1) #*Sfun(q*m1,m_min,dm)
    
    return p

def p_pow_peak_norm(**kwargs):

    m1 = np.linspace(3,45,100)
    q = np.linspace(0.01,1,30)

    M1,Q = np.meshgrid(m1,q)

    prob = p_pow_peak(M1,Q,**kwargs)

    return simps(simps(prob,m1), q), [prob, M1, Q]



def to_chirp_eta(m1, q):
    m2 = m1 * q
    total_mass = m1 + m2
    eta = (m1 * m2) / (total_mass ** 2)
    Mc = total_mass * np.sqrt(eta) * (eta ** (3 / 5))
    return Mc, eta


def p_pow_peak_grid(network, m1, q, SNR_th=8,
                    output=None,
                    return_integrand = False,
                    sfr_model='MD', sfr_k=2.7,
                    **kwargs):
    ''' computes the rate of events, total SNR, SNR_LSD
        accross the binary population
        sfr_model/sfr_k -> merger-rate z-evolution (see sfr_norm)
        kwargs are passed to the mass function p_pow_peak
    '''
    
    if output is None:
        output = ['V_eff [Gpc^3]', 'V_sfr [Gpc^3]', 
                  'rho^2*V_eff', 'rho^2*V_sfr',
                  'rho^2_lds*V_eff', 'rho^2_lds*V_sfr']
    
    M1,Q = np.meshgrid(m1,q)

    prob = p_pow_peak(M1,Q,**kwargs)
    norm = simps(simps(prob,m1), q)
    
    # plt.pcolor(M1,Q,prob/norm)
    
    MC, ETA = to_chirp_eta(M1,Q)
    

    results = {var: np.zeros_like(prob) for var in output}
    results['m1'] = M1
    results['q'] = q
    results['P(m1,q)'] = prob/norm
    
    integrals = {var: np.zeros_like(prob) for var in output}
    
    for i in range(MC.shape[0]):
        print('.',end='')
        for j in range(MC.shape[1]):
            new_params = {'Mc': MC[i, j], 'eta': ETA[i, j]}

            dat = LSD_rates(network, SNR_th, new_params=new_params,
                            sfr_model=sfr_model, sfr_k=sfr_k)
            for var in output:
                results[var][i,j] = dat[var]
    
    for var in output:
        integrals[var] = simps(simps(results[var]*prob/norm,m1), q)
        
    if return_integrand:
        return integrals, results
    else:
        return integrals

##OLD CODE BASED ON CHEN, HOLZ+


def LSD_rates_old(M_tot, psd_fun, psd_file, snr_th, zs = None, zmax = 30, return_arrays=False):
    ''' Old computation based on Chen, Holz+, for a single detector
    '''
    if zs is None:
        if zmax is None:
            zmax = guess_z_horizon(M_tot/2.,M_tot/2,psd_file) #too slow
        zs = np.geomspace(0.01,zmax,30)
    
    results = {}
    
    #results based on CHEN+
    snr_opt = SNR_opt(zs,M_tot,psd_file)
    P_det = prob_detect(snr_th/snr_opt)
    SFR = sfr_norm(zs)    
    #dV_c/dz in Gpc^3, including redshift factor for time delay
    dVz = (4*np.pi*u.sr/(1+zs)*cosmo.differential_comoving_volume(zs)/u.Gpc**3).decompose().value
    
    results['M_tot'] = M_tot
    results['psd_file'] = psd_file
    results['SNR_opt'] = snr_opt
    results['zs'] = zs
    results['dV/dz [Gpc^3]'] = dVz
    results['P_det'] = P_det
    results['SFR'] = SFR
    
    results['V_eff [Gpc^3]'] = simps(dVz*P_det,zs)
    results['V_sfr [Gpc^3]'] = simps(dVz*P_det*SFR,zs)
    
    #CHECK expression
    results['rho^2*V_eff'] = simps(dVz*bar_w2*snr_opt**2*P_det,zs)
    results['rho^2*V_sfr'] = simps(dVz*bar_w2*snr_opt**2*P_det*SFR,zs)
    
    #tau is Nbar
    tau = lsd.tau_pl_v(zs)
    
    ys = np.geomspace(1e-3,100,500)
    SNR2_th_int = 2*simps(ys*lsd.rmu_pl(ys),ys)
    
    results['tau'] = tau
    
    #average contribution per event, normalized
    results['rho_tilde^2_lsd'] = tau*SNR2_th_int
    
    #total rho^2 for LSD, fc=1
    results['rho^2_lds*V_eff'] = simps(tau*SNR2_th_int*dVz*bar_w2*snr_opt**2*P_det,zs)
    results['rho^2_lds*V_sfr'] = simps(tau*SNR2_th_int*dVz*bar_w2*snr_opt**2*P_det*SFR,zs)
    
    return results


def network_data(detector,events_rand,name='test',N_hist=50,sigma=1,
                 savedict=False, savetxt=False, plot=False,):
    """
    Computes network data for a given set of detectors and events.

    Args:
        detector (dict): A dictionary containing information about the detectors.
        events_rand (dict): A dictionary containing information about the events.
        name (str, optional): A name for the network data. Defaults to 'test'.
        N_hist (int, optional): The number of histogram bins. Defaults to 50.
        sigma (int, optional): The standard deviation of the Gaussian filter used to smooth the histogram. Defaults to 1.
        savedict (bool, optional): Whether to save the network data as a dictionary. Defaults to False.
        savetxt (bool, optional): Whether to save the network data as a text file. Defaults to False.
        plot (bool, optional): Whether to plot the network data. Defaults to False.

    Returns:
        dict: A dictionary containing the network data.
    """
    mySignals = {}
    results = {}
    
    results['name'] = name
    
    for d in detector.keys():

        mySignals[d] = GWSignal(IMRPhenomD(),
                    psd_path= detector[d]['psd_path'],
                    detector_shape = detector[d]['shape'],
                    det_lat= detector[d]['lat'],
                    det_long=detector[d]['long'],
                    det_xax=detector[d]['xax'],
                    verbose=True,
                    useEarthMotion = False,
                    fmin=2.,
                    IntTablePath=None)

    detector_Net = DetNet(mySignals)

    results['detector_net'] = detector_Net
    results['detector'] = detector

    snrs = detector_Net.SNR(events_rand)
    results['snr_opt'] = snrs.max()

    index_opt = np.argmax(snrs)
    results['params_opt'] = {k:events_rand[k][index_opt] for k in events_rand.keys()}

    # results['']

    hist, bin_edges = np.histogram(snrs,N_hist,density=True)

    # Smooth histogram
    smooth_hist = gaussian_filter1d(hist, sigma=sigma)

    #compute P(>w)
    w = bin_edges[1:]/bin_edges[-1]
    Pw = cumtrapz(smooth_hist[::-1],-w[::-1],initial=0)[::-1]

    results['w'] = w
    results['P(w)'] = Pw/Pw[0]
    results['dP/dw'] = smooth_hist/simps(smooth_hist,w)

    if plot:
        plt.plot(w,smooth_hist/smooth_hist.max())
        plt.plot(w,Pw/Pw[0])
    
    if savetxt==True:
        X = np.array([results['w'],results['P(w)'],results['dP/dw']]).T
        np.savetxt('data/antenna_pattern_%s.txt'%name, X)
    if savedict==True:
        np.save('data/network_data_%s'%name,results,allow_pickle=True)
    
    return results






try:
    psd_LIGO_read=pd.read_csv(sensitivities_dir+"aplus.txt", sep=" ", header=None ,index_col=None)
    psd_LIGO_arr=np.transpose(psd_LIGO_read.to_numpy(dtype=float))
    psd2=interp1d(psd_LIGO_arr[0],psd_LIGO_arr[1],kind='linear', fill_value='extrapolate')

    ET_file = sensitivities_dir+"et.txt"
    psd_ET_read = pd.read_csv(ET_file, sep=" ", header=None ,index_col=None)
    psd_ET_arr=np.transpose(psd_ET_read.to_numpy(dtype=float))
    psd_ET2=interp1d(psd_ET_arr[0],psd_ET_arr[1],kind='linear', fill_value='extrapolate')
except (FileNotFoundError, OSError):
    psd2 = psd_ET2 = None
    print('forecast: sensitivity files not found in %s; '
          'psd_LIGO/psd_ET disabled'%sensitivities_dir)


def psd_LIGO(f):
    '''Power spectral density from https://dcc.ligo.org/LIGO-T1500293/public'''
    return float(psd2(f)**2)

def psd_ET(f):
    '''Power spectral density for ET'''
    return float(psd_ET2(f)**2)

psd_LIGO = np.vectorize(psd_LIGO)
psd_ET = np.vectorize(psd_ET)

if gwhor is not None:
    aligo_file = gwhor.base_dir+'/data/aLIGO/Advanced_LIGO_Design.txt'
    CE1_file = gwhor.base_dir+'/data/CE1_strain.txt'
    CE2_file = gwhor.base_dir+'/data/CE1_strain.txt'

def psd_from_file(asdfile,fmin=0):

    input_freq,strain=np.loadtxt(asdfile,unpack=True,usecols=[0,1])
    if fmin==0:
        fmin = np.min(input_freq)
    minimum_freq=np.maximum(min(input_freq),fmin)
    maximum_freq=np.minimum(max(input_freq),5000.)
    interpolate_psd = interp1d(input_freq, strain**2,kind='linear', fill_value='extrapolate')
    return interpolate_psd

if gwhor is not None:
    psd_CE = psd_from_file(CE1_file)


def sfr(z):
    '''star formation rate de Mandau & Dickinson, 
    special case of eq. 2 de https://arxiv.org/pdf/2003.12152.pdf'''
    return 0.015*(1.+z)**2.7/(1.+((1.+z)/2.9)**5.6)

def sfr_norm(z, model='MD', k=2.7):
    '''merger rate density relative to z=0
    model = 'MD' -> Madau & Dickinson star formation rate (default)
    model = 'PL' -> power law (1+z)^k; LVK population analyses constrain
                    the low-z slope (k ~ 2.7) but not the peak'''
    if model == 'PL':
        return (1.+z)**k
    return sfr(z)/sfr(0)


#from Chen, Holz+
#sampled universal antenna power pattern for code sped up
if gwhor is not None:
    w_sample,P_sample=np.genfromtxt(gwhor.base_dir+"/data/Pw_single.dat",unpack=True)
    P_detect=interp1d(w_sample, P_sample,bounds_error=False,fill_value=0.0)
    dP_sample = np.gradient(P_sample,w_sample)
    dP_dw = interp1d(w_sample,-dP_sample,bounds_error=False,fill_value=0.0)

    #second momentum of the distribution
    bar_w2 = simps(-dP_sample*w_sample**2,w_sample)

def prob_detect(w):
    '''
    detection probability
    w = snr_th/snr_opt
    '''
    P = griddata(w_sample,P_sample,w)
    P[w>w_sample.max()] = 0
    P[w<w_sample.min()] = 1
    return P




def guess_z_horizon(m1,m2, asdfile, snr_th = 8,fmin=10.,fref=10.,df=1.,maximum_freq = 1e3,approx = None):

    if approx is None:
        approx = gwhor.ls.IMRPhenomD

    input_freq,strain=np.loadtxt(asdfile,unpack=True,usecols=[0,1])
    print(min(input_freq))
    minimum_freq=np.maximum(min(input_freq),fmin)
    maximum_freq=np.minimum(max(input_freq),5000.)
    interpolate_psd = interp1d(input_freq, strain**2)
    
    #initial guess of horizon redshift and luminosity distance
    z0=1.0
    input_dist=gwhor.de.luminosity_distance_de(z0,**gwhor.cosmo)	
    hplus_tilda,hcross_tilda,freqs= gwhor.get_htildas((1.+z0)*m1,(1.+z0)*m2 ,input_dist,iota=0.,fmin=fmin,fref=fref,df=df,approx=approx)
    fsel=np.logical_and(freqs>minimum_freq,freqs<maximum_freq)
    psd_interp = interpolate_psd(freqs[fsel]) 	
    input_snr=gwhor.compute_horizonSNR(hplus_tilda,psd_interp,fsel,df)

    input_redshift=z0; guess_snr=0; njump=0
    #evaluate the horizon recursively
    while abs(guess_snr-snr_th)>snr_th*0.001 and njump<10: #require the error within 0.1%
        try:
            guess_redshift,guess_dist=gwhor.horizon_dist_eval(input_dist,input_snr,input_redshift) #horizon guess based on the old SNR		
            hplus_tilda,hcross_tilda,freqs= gwhor.get_htildas((1.+guess_redshift)*m1,(1.+guess_redshift)*m2 ,guess_dist,iota=0.,fmin=fmin,fref=fref,df=df,approx=approx)
        except:
            njump=10
            print("Will try interpolation.")		
        fsel=np.logical_and(freqs>minimum_freq,freqs<maximum_freq)
        psd_interp = interpolate_psd(freqs[fsel]) 		
        guess_snr=gwhor.compute_horizonSNR(hplus_tilda,psd_interp,fsel,df) #calculate the new SNR

        input_snr=guess_snr
        input_redshift=guess_redshift
        input_dist=guess_dist
        njump+=1
        #print(njump,guess_snr,guess_redshift)
    horizon_redshift=guess_redshift



	#at high redshift the recursive jumps lead to too big a jump for each step, and the recursive loop converge slowly.
    #so I interpolate the z-SNR curve directly.	
    if njump>=10:
        print("Recursive search for the horizon failed. Interpolation instead.")
        try:
            interp_z = np.linspace(0.001,120,1000)
            interp_snr = np.zeros(interp_z.size)
            for i in range(0, interp_z.size):
                hplus_tilda,hcross_tilda,freqs= gwhor.get_htildas((1.+interp_z[i])*m1,(1.+interp_z[i])*m2 ,gwhor.de.luminosity_distance_de(interp_z[i],**gwhor.cosmo),fmin=fmin,fref=fref,df=df,approx=approx)
                fsel=np.logical_and(freqs>minimum_freq,freqs<maximum_freq)
                psd_interp = interpolate_psd(freqs[fsel]) 	

                interp_snr[i]=gwhor.compute_horizonSNR(hplus_tilda,psd_interp,fsel,df)	
            interpolate_snr = interp1d(interp_snr[::-1],interp_z[::-1])
            horizon_redshift= interpolate_snr(snr_th)	
        except RuntimeError: #If the sources lie outside the given interpolating redshift the sources can not be observe, so I cut down the interpolation range.
            print("some of the SNR at the interpolated redshifts cannot be calculated.")
            interpolate_snr = interp1d(interp_snr[::-1],interp_z[::-1])
            horizon_redshift= interpolate_snr(snr_th)	
        except ValueError:	#horizon outside the interpolated redshifts. Can potentially modify the interpolation range, but we basically can not observe the type of source or the source has to be catastrophically close.
            print("Horizon further than z=120 or less than z=0.001")
            return	
    #horizon_redshift=30.
    hplus_tilda,hcross_tilda,freqs= gwhor.get_htildas((1.+horizon_redshift)*m1,(1.+horizon_redshift)*m2 ,gwhor.de.luminosity_distance_de(horizon_redshift,**gwhor.cosmo),fmin=fmin,fref=fref,df=df,approx=approx)
    fsel=np.logical_and(freqs>minimum_freq,freqs<maximum_freq)
    psd_interp = interpolate_psd(freqs[fsel]) 	

    print("SNR ",gwhor.compute_horizonSNR(hplus_tilda,psd_interp,fsel,df), ' at z=',horizon_redshift)
    return horizon_redshift 


def SNR_opt(z,M,asdfile,q=1,fmin=10.,fref=10.,df=1.,maximum_freq = 5e3,approx = None):
    """
    optimal SNR(z)
    accounts for source's redshift
    NOTE: might have problems if redshift is too high
    """
    if approx is None:
        approx = gwhor.ls.IMRPhenomD
    m1 = M*(1-q/2)
    m2 = m1/q
    snr_th = 8
    input_freq,strain=np.loadtxt(asdfile,unpack=True,usecols=[0,1])
    minimum_freq=np.maximum(min(input_freq),fmin)
    maximum_freq=np.minimum(max(input_freq),5000.)
    interpolate_psd = interp1d(input_freq, strain**2)
    optsnr_z = np.zeros_like(z)

    for i in range(0,np.size(z)):	
        hplus_tilda,hcross_tilda,freqs = gwhor.get_htildas((1.+z[i])*m1,(1.+z[i])*m2, gwhor.de.luminosity_distance_de(z[i],**gwhor.cosmo) ,fmin=fmin,fref=fref,df=df,approx=approx)
        fsel = np.logical_and(freqs>minimum_freq,freqs<maximum_freq)
        psd_interp = interpolate_psd(freqs[fsel])  
        optsnr_z[i]= gwhor.compute_horizonSNR(hplus_tilda,psd_interp,fsel,df)
    return optsnr_z
