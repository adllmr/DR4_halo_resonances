"""Milky Way potential family used in the resonance fit.

Fixed part (file hunter24_baryons_axi.ini): all baryons of the Hunter et al. (2024) potential as implemented in
Agama (example_mw_potential_hunter24.py), axisymmetrised: Sormani+22 bar, Sgr A*, nuclear star cluster, nuclear
stellar disc, thin and thick stellar discs, HI and H2 gas discs.
Free part: a spherical NFW dark halo multiplied by exp[-(r/r_t)^2].

Parameters
    V0    circular speed at the Sun, v_c(R0)             [km/s]
    V20   circular speed at 20 kpc, v_c(20 kpc)          [km/s]
    x     20 kpc / r_t   (x = 0: no truncation; x = 1: r_t = 20 kpc; x = 1.6: r_t = 12.5 kpc)
The halo scale radius and density are solved so that the total circular speed equals V0 at R0 and V20 at 20 kpc.
"""
import os
import numpy as np
import agama
from scipy.optimize import brentq

agama.setUnits(length=1, mass=1, velocity=1)      # kpc, Msun, km/s
HERE = os.path.dirname(os.path.abspath(__file__))
R0, R_OUT = 8.277, 20.0
PARAMS = ['V0', 'V20', 'x']
_baryons = None


def baryons():
    global _baryons
    if _baryons is None:
        _baryons = agama.Potential(os.path.join(HERE, 'hunter24_baryons_axi.ini'))
    return _baryons


def vc2(pot, R):
    R = np.atleast_1d(np.asarray(R, float))
    return -R * pot.force(np.column_stack([R, 0*R, 0*R]))[:, 0]


def vcirc(pot, R):
    return np.sqrt(vc2(pot, R))


def halo(rho, a, x):
    kw = dict(type='Spheroid', densityNorm=rho, alpha=1, beta=3, gamma=1, scaleRadius=a)
    if x > 1e-3:
        kw.update(outerCutoffRadius=20./x, cutoffStrength=2)
    return agama.Potential(type='Multipole', density=agama.Density(**kw), lmax=0, gridSizeR=40, rmin=0.01, rmax=1000)


def make(V0=233.0, V20=216.0, x=0.0, return_halo=False, **ignored):
    """Return the agama potential; raises ValueError if no halo can match the two circular speeds."""
    bar = baryons()
    Rk = np.array([R0, R_OUT])
    need = np.array([V0, V20])**2 - vc2(bar, Rk)
    if (need <= 0).any():
        raise ValueError('baryons exceed the rotation curve')
    ratio = lambda la: (lambda v: v[1]/v[0])(vc2(halo(1e7, 10**la, x), Rk)) - need[1]/need[0]
    try:
        la = brentq(ratio, -0.3, 2.6, xtol=1e-4)      # scale radius between 0.5 and 400 kpc
    except ValueError:
        raise ValueError('no NFW halo with scale radius 0.5-400 kpc matches these circular speeds')
    rho = 1e7 * need[0] / vc2(halo(1e7, 10**la, x), Rk)[0]
    h = halo(rho, 10**la, x)
    pot = agama.Potential(bar, h)
    return (pot, dict(scale_radius=10**la, rho0=rho, halo=h)) if return_halo else pot
