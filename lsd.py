# -*- coding: utf-8 -*-

import numpy as np

# SciPy >= 1.14 removed simps/cumtrapz; keep the old names locally
from scipy.integrate import simpson as simps
from scipy.integrate import cumulative_trapezoid as cumtrapz
from astropy.cosmology import Planck18 as cosmo
import astropy.units as u
import astropy.constants as c


import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, jacfwd, jacrev


def latex_float(f):
    float_str = "{0:.2g}".format(f)
    if "e" in float_str:
        base, exponent = float_str.split("e")
        if base==1:
            return r"10^{{{0}}}".format(int(exponent))
        if base==-1:
            return r"-10^{{{0}}}".format(int(exponent))
        else:
            return r"{0} \cdot 10^{{{1}}}".format(base, int(exponent))
    else:
        return float_str


def imgs_pl(y):
    '''images for a point lens
       beta = source position in units of Einstein radius
    '''
    det = np.sqrt(y**2+4)
    x1 = (y+det)/2
    x2 = (y-det)/2
    return x1,x2
    
def mu_pl(y):
    '''magnifications'''
    y = np.asarray(y)
    y_safe = np.where(y == 0, np.finfo(float).tiny, y)
    f = (y_safe**2+2)/(2*y_safe*np.sqrt(y_safe**2+4))
    return np.array([0.5+f,0.5-f])

def rmu_pl(y):
    '''magnification ratio'''
    mp,mm = mu_pl(y)
    return np.abs(mm/mp)

def dt_pl(y):
    sq = np.sqrt(y**2+4)
    return 0.5*y*sq+np.log((sq+y)/(sq-y))

#invert the fermat potential of a point lens
from scipy.interpolate import interp1d
y_arr = np.geomspace(1e-10,1e3,100)
Phi2y = interp1d(dt_pl(y_arr),y_arr)


#optical depth

H0kmsMpa = cosmo.h*u.km/u.s/u.Mpc
# cosmo = co.FlatLambdaCDM(H0kmsMpc,Om)

def tau_pl(z_s,f=1,weigh_zL=0, give_integrand = False, zLs = None): 
    if np.any(np.asarray(z_s) <= 0):
        raise ValueError("z_s must be > 0")
    ''' standard lensing optical depth integral for point lenses (dimensionless)
        weigh_zL = factor (1+zL)^weigh_zL
        NOTE: to compute for array of zLs use `tau_pl_v`!
    '''
    
    if zLs is None:
        zLs = np.linspace(1e-3*z_s,z_s,100)
    
    DL = cosmo.angular_diameter_distance(zLs)
    DLS = cosmo.angular_diameter_distance_z1z2(zLs,z_s*np.ones_like(zLs))
    DS = cosmo.angular_diameter_distance(z_s)

    #convert by hand
    H = cosmo.H(zLs)/(3e5*u.km/u.s)
    H0 = cosmo.H(0)/(3e5*u.km/u.s)

    integrand = (H0**2*(1+zLs)**2/H*(DL*DLS/DS)*(1+zLs)**weigh_zL).decompose().value
    
    if give_integrand:
        return zLs, 1.5*cosmo.Odm0*f*integrand
    else:
        return 1.5*cosmo.Odm0*f*simps(integrand,x=zLs)

tau_pl_v = np.vectorize(tau_pl)


##Point lens with external convergence & shear

def fermat_pot(x,y,kappa=0,gamma=0):
    '''fermat potential for perturbed point lens (Chang Refsdal)
       first coordinate is in the direction of the shear
    '''
    x = jnp.array(x)
    y = jnp.array(y)
    
    r2 = jnp.sum(x**2)
    
    return 1/2.*jnp.sum((x-y)**2)-1/2.*jnp.log(r2) - 1/2.*kappa*r2**2 -1/2.*gamma*(x[0]**2-x[1]**2)

lens_eq = grad(fermat_pot,argnums=0)
lens_jacobian = jacfwd(lens_eq,argnums=0)

def det_jacob(x,y,kappa,gamma):
    return jnp.linalg.det(jnp.array(lens_jacobian(x,y,kappa,gamma)))


def newton_method_2D(f, initial_guess, args=(), num_iterations=40, tol=1e-6):
    def jacobian(f, x):
        return jax.jacobian(f)(x)

    def solve_linear_system(A, b):
        return jnp.linalg.solve(A, b)

    def step(f, x):
        J = jacobian(f, x)
        dx = solve_linear_system(J, -f(x))
#         print('.',dx)
        return x + dx

    x = initial_guess
    for i in range(num_iterations):
#         print(x)
        x_new = step(lambda x: f(x, *args), x)
        if jnp.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    return x


def find_minus_image(y0,kappa=0,gamma=0):
    '''finds the image close to the lens at large impact parameter'''

    y0 = jnp.array(y0)
    #start at the unperturbed position
    ymod = jnp.linalg.norm(y0)
    x0 = 0.5*(ymod-jnp.sqrt(ymod**2+4))*y0/ymod

    x = newton_method_2D(lens_eq,x0,[y0,kappa,gamma])

    return x

# FUNCTIONS FOR DOUBLE POINT LENS!
# import matplotlib.pyplot as plt

# def solve_lens_eq(y,m=0,xm=[0,0],give_x3=False):
#     args = ([y,0.],m,xm)
#     initial_guess = jnp.array([1/2*(y+jnp.sqrt(y**2+4.)),0.])
#     x1 = newton_method_2D(lens_eq, initial_guess, args=args)
    
#     initial_guess = jnp.array([1/2*(y-jnp.sqrt(y**2+4.)),0.])
#     x2 = newton_method_2D(lens_eq, initial_guess, args=args)
    
#     if give_x3 and m !=0:
#         x3_lin = x3_linear(xm, m, [y,0.])
#         x3 = newton_method_2D(lens_eq, x3_lin, args=args)
#         return x1,x2,x3
    
#     return x1,x2

# def solve_lens_eq_linear(xm,m,y0,give_x3=False):
#         '''linearly perturbed images
#         '''
        
#         xm = jnp.array(xm)
#         y0 = jnp.array(y0)
        
#         images = []
        
#         for x0 in imgs_pl(jnp.linalg.norm(y0)):
#             dx2 = (x0 - xm[0])**2 + xm[1]**2
#             x1 = x0 + m*(x0-xm[0])/dx2/(1+1/x0**2)
#             x2 = m*(0-xm[1])/dx2/(1-1./x0**2)
#             images.append([x1,x2])
        
#         if give_x3:
#             images.append(x3_linear(xm, m, y0))

#         return jnp.array(images)

#perturber sensitivity

def dt_perturber_lin(x1,x2,y,m):
    '''perturber time delay
       convenient function to use on a meshgrid
    '''
    xm = [x1,x2]
    y0 = [y,0]
    
    
    xs_lin = jnp.array(solve_lens_eq_linear(xm,m,y0,give_x3=True))
    Phi_lin = jnp.array([fermat_pot(x,y0,m,xm) for x in xs_lin])
    
    dts = (Phi_lin[1]-Phi_lin[0]-dt_pl(y0[0]))
    dt3s = (Phi_lin[2]-Phi_lin[0])
    
    return dts, dt3s

dt_perturber_lin_v = np.vectorize(dt_perturber_lin)



def lsd_monochromatic(zS, M0=None, f0=1, y=None, N_zLs = 25,ymax=300,ymin=1e-3,Ny=100):
    '''returns the LSD of a monochromatic mass distribution '''
    
    if y is None:
        y = np.geomspace(ymin,ymax,Ny)
        
    zLs = np.linspace(0.01,zS,N_zLs)
    
    DPhi = dt_pl(y)
    DPhi_prime = np.gradient(DPhi,y)

    dN = np.zeros_like(y)
    Ncum = np.zeros_like(y)
    drho2 = np.zeros_like(y)
    mup = np.zeros_like(y)

    zLs, dtau_dzL = tau_pl(zS,give_integrand=True, zLs=zLs)
    tau = tau_pl(zS)
    tau_1 = tau_pl(zS,weigh_zL=-1)
    
    #zL_ref-> maximum of the diff optical depth
    zL_ref = zLs[np.argmax(dtau_dzL)]
    
    if M0 is None:
        t0 = 1
    else:
        t0 = (4*(M0*u.solMass*c.G/c.c**3/u.s).decompose()).value
    t = t0*DPhi
    
    results = {'y': y,
               'z_s' : zS,
               'z_ls' : zLs,
               'Phi': DPhi,
               'dPhi/dy': DPhi_prime,
               't': t,
               't0' : t0,
               'dtau/dz_l': dtau_dzL,
               'tau' : tau,
               'tau_1' : tau_1,
               'z_l_ref': zL_ref,
              }

    for i,zL in enumerate(zLs):

        dtau = dtau_dzL[i]

        #t[y] gets redshifted
        t2 = t0*DPhi*(1+zL)

        #old expression was integrated over y!
        # dN_i = 1/(1+zL)*y**2/DPhi_prime*dtau
        # drho2_i = 1/(1+zL)*y**2/DPhi_prime*rmu_pl(y)*dtau
        
        #factor dN/dy = 2y!
        dN_i = 1/(1+zL)*2*y/DPhi_prime*dtau
        dNcum_i = 1/(1+zL)*y**2/DPhi_prime*dtau
        drho2_i = 1/(1+zL)*2*y/DPhi_prime*rmu_pl(y)*dtau

        #needs to interpolate from t2 -> t
        # griddata does not support extrapolation for 1D; use interp1d instead.
        dN += interp1d(t2, dN_i, bounds_error=False, fill_value='extrapolate')(t)
        Ncum += interp1d(t2, dNcum_i, bounds_error=False, fill_value='extrapolate')(t)
        drho2 += interp1d(t2, drho2_i, bounds_error=False, fill_value='extrapolate')(t)

#         #test that the shift works
#         if i%5==0:
#     #         plt.plot(t2,y2**2/DPhi_prime,'--',c='C%i'%(i/5)) #,label='dN/dt')
#             plt.loglog(t2,y**2/DPhi_prime*rmu_pl(y),'-',c='C%i'%(i/5))#,label='drho^2/dt')

    #assumes equal spacing!
    dN *= (zLs[1] - zLs[0])
    Ncum *= (zLs[1] - zLs[0])
    drho2 *= (zLs[1] - zLs[0])

    results['dN/dt'] = f0*dN
    results['N(t)'] = f0*Ncum
    results['drho2/dt'] = f0*drho2
    
    return results


def lsd_massfunction(zS, Ms, pM, f0=1, t=None, Nt=300, **kwargs):
    '''LSD of an extended lens mass function, as the superposition of
       monochromatic components (the result is linear in the mass function).

       Ms -> lens masses [Msun]
       pM -> mass function dp/dM at Ms; normalized internally so that
             int pM dM = 1 (f0 sets the total compact fraction)
       t  -> output time grid [s]; default spans all components
       kwargs are passed to lsd_monochromatic (N_zLs, ymax, ymin, Ny)

       returns dict with 't', 'dN/dt', 'N(t)', 'drho2/dt' and the list of
       monochromatic 'components'
    '''
    Ms = np.atleast_1d(np.asarray(Ms, dtype=float))
    pM = np.atleast_1d(np.asarray(pM, dtype=float))

    comps = [lsd_monochromatic(zS, M0, f0=1, **kwargs) for M0 in Ms]

    if t is None:
        t = np.geomspace(min(d['t'].min() for d in comps),
                         max(d['t'].max() for d in comps), Nt)

    results = {'t': t, 'z_s': zS, 'Ms': Ms,
               'tau': comps[0]['tau'], 'components': comps}

    for key in ['dN/dt', 'N(t)', 'drho2/dt']:
        #interpolate each component on the common grid (0 outside support)
        vals = np.array([interp1d(d['t'], d[key], bounds_error=False,
                                  fill_value=0.)(t) for d in comps])
        if len(Ms) == 1:
            results[key] = f0*vals[0]
        else:
            norm = simps(pM, x=Ms)
            results[key] = f0*simps(pM[:,None]*vals, x=Ms, axis=0)/norm

    return results


def generate_lsd_mono_realiz(zs,f0=1, y_max=None, N_goal = 100, M=0):
    '''
    generates a poisson realization for impact parameters of the LSD
    User gives source redshift to generate lens redshifts, according to the optical depth 
    y_max (then code computes avg N and draws the actual N)
    N_goal (then code computes y_max)
    M -> mass of the BH to rescale the time delays
    '''
    if M==0:
        dt0 = 1
    else:
        dt0 = (4*c.G/c.c**3*M*u.Msun/u.s).decompose().value
    
    N_bar = f0*tau_pl_v(zs)        
    
    if y_max is None:
        #compute the maximum y 
        y_max=np.sqrt(N_goal/N_bar)
    
    #draw N_img from a Poisson distribution with rate N_bar*y_max**2
    N_img = np.random.poisson(N_bar*y_max**2)
    # bar N(<y) = N_bar y^2
#     y_max = np.sqrt(N_img/N_bar)
    
    #distribution for redshift
    zls, dtau = tau_pl_v(zs,give_integrand=True)
    prob = dtau*np.gradient(zls)
    
    #generate with density ~ y
    y = np.random.power(2,N_img)*y_max
    zl = np.random.choice(zls, size=N_img, replace=True, p=prob/np.sum(prob))
    dt = dt_pl(y)*(1+zl)
    r = rmu_pl(y)
    
    return y, dt0, dt, r, zl


def generate_lsd_approx_realiz(N_bar, y_max = 0, N_goal = 100, M=0):
    '''
    generates a poisson realization for impact parameters of the LSD
    User gives N_bar (rate for y <1) and either 
    y_max (then code computes avg N and draws the actual N)
    N_goal (then code computes y_max)
    M -> mass of the BH to rescale the time delays
    '''
    if M==0:
        dt0 = 1
    else:
        dt0 = (4*c.G/c.c**3*M*u.Msun/u.s).decompose().value
    
    if y_max == 0:
        #compute the maximum y 
        y_max=np.sqrt(N_goal/N_bar)
    
    #draw N_img from a Poisson distribution with rate N_bar*y_max**2
    N_img = np.random.poisson(N_bar*y_max**2)
    # bar N(<y) = N_bar y^2
#     y_max = np.sqrt(N_img/N_bar)
    
    #generate with density ~ y
    y = np.random.power(2,N_img)*y_max
    dt = dt_pl(y)
    r = rmu_pl(y)
    
    return y, dt0, dt, r