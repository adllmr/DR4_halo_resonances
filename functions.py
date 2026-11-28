import numpy as np
import agama

'''Define functions to calculate score and resonant frequency'''

def score(ang, phi, l, m=2):
    Theta = l*ang[:,0] + m*(ang[:,2] - phi)
    return np.exp(1j * m * phi) * np.sin(Theta)

def Omega_res(freq, l, m=2):
    return freq[:,2] + freq[:,0] * l/m

def make_kernel(omega, w=1.0, dbin=0.02):
    """Precompute bin edges and the (n_omega x n_bins) Gaussian kernel matrix. Reuse for every call."""
    edges   = np.arange(omega.min() - 6*w, omega.max() + 6*w + dbin, dbin)
    centres = 0.5*(edges[1:] + edges[:-1])
    Kmat    = np.exp(-0.5*((omega[:, None] - centres[None, :])/w)**2)
    return dict(edges=edges, nb=len(centres), Kmat=Kmat, Kmat2=Kmat**2)

def asymmetry_binned(Om_res, s, kern, weights=None):
    """Returns (A_deb, A_raw, S, sumK) using a precomputed kernel from make_kernel()."""
    ok = np.isfinite(Om_res) & np.isfinite(s)
    Om_res, s = Om_res[ok], s[ok]
    wt = np.ones(len(s)) if weights is None else weights[ok]
    idx = np.digitize(Om_res, kern['edges']) - 1
    inside = (idx >= 0) & (idx < kern['nb'])
    idx, s, wt = idx[inside], s[inside], wt[inside]
    nb = kern['nb']
    B  = np.bincount(idx, (wt*s).real, nb) + 1j*np.bincount(idx, (wt*s).imag, nb)
    B1 = np.bincount(idx, wt, nb)
    B2 = np.bincount(idx, wt**2*np.abs(s)**2, nb)
    num, sumK, noise = np.abs(kern['Kmat'] @ B), kern['Kmat'] @ B1, kern['Kmat2'] @ B2
    A_deb = (num**2 - noise)/sumK**2
    return A_deb, num/sumK, num/np.sqrt(noise), sumK


def find_omega_peak(ang, freq, phi, l, m=2, omega_grid=np.arange(20, 45.001, 0.02),
                    w=1.0, N_bootstrap=100, nmin=100, rng=None):
    """Peak of the debiased A(omega). Returns (peak, peak_err, A_deb, A_lo, A_hi, S, sumK)."""
    s  = score(ang, phi, l, m=m)
    Om = Omega_res(freq, l=l, m=m)

    def locate(A, sumK):
        y = np.where(sumK >= nmin, A, -np.inf)
        k = int(np.argmax(y))
        if k == 0 or k == len(y) - 1 or not np.isfinite(y[k-1]) or not np.isfinite(y[k+1]):
            return np.nan
        a, b, c = y[k-1:k+2]
        den = a - 2*b + c
        return omega_grid[k] + (0.5*(a - c)/den*(omega_grid[1] - omega_grid[0]) if den != 0 else 0.)

    kern = make_kernel(omega_grid, w=w)
    A_deb, A, S, sumK = asymmetry_binned(Om, s, kern)
    w_hat = locate(A_deb, sumK)

    w_err, A_lo, A_hi = np.nan, np.full_like(A_deb, np.nan), np.full_like(A_deb, np.nan)
    if N_bootstrap > 0:
        rng = rng or np.random.default_rng()
        A_boot, w_boot = np.empty((N_bootstrap, len(omega_grid))), np.empty(N_bootstrap)
        for k in range(N_bootstrap):
            Ab, _, _, sKb = asymmetry_binned(Om, s, kern,
                                             weights=rng.poisson(1., len(s)).astype(float))
            A_boot[k], w_boot[k] = Ab, locate(Ab, sKb)
        A_lo, A_hi = np.nanpercentile(A_boot, [16, 84], axis=0)
        w_err = 0.5*np.subtract(*np.nanpercentile(w_boot, [84, 16]))
    return w_hat, w_err, A_deb, A_lo, A_hi, S, sumK

'''Function to calculate NFW scale radius given masses at two radii'''
from scipy.optimize import brentq

def nfw_menc(a, r):
    return np.log1p(r/a) - r/(a + r)          # M(<r) / (4 pi rho0 a^3)

def calc_NFW_params(M_inner, M_outer, r_inner=8.2, r_outer=15., a_lo=0.1, a_hi=1e4):
    target = M_outer / M_inner
    f = lambda la: nfw_menc(np.exp(la), r_outer) / nfw_menc(np.exp(la), r_inner) - target
    if not (f(np.log(a_lo)) < 0 < f(np.log(a_hi))):      # ratio increases with a
        return None
    a = np.exp(brentq(f, np.log(a_lo), np.log(a_hi), xtol=1e-10))
    rho0 = M_inner / (4*np.pi*a**3 * nfw_menc(a, r_inner))
    return rho0, a

def make_pot(vcirc_sun, Delta_vcirc, pot_axi_baryon, R_sun=8.2, R_outer=15.):
    vcirc_outer = vcirc_sun + Delta_vcirc
    """Fixed baryons + NFW halo matching v_c(R_sun) and v_c(R_outer)."""
    vb = lambda R: np.sqrt(-R * pot_axi_baryon.force(np.array([R, 0., 0.]))[0])
    vd2_sun, vd2_out = vcirc_sun**2 - vb(R_sun)**2, vcirc_outer**2 - vb(R_outer)**2
    if vd2_sun <= 0 or vd2_out <= 0:
        return None
    par = calc_NFW_params(R_sun*vd2_sun/agama.G, R_outer*vd2_out/agama.G, r_inner=R_sun, r_outer=R_outer)
    if par is None:
        return None
    rho0, a = par
    halo = agama.Potential(type='Spheroid', densityNorm=rho0, alpha=1, beta=3, gamma=1, scaleRadius=a)
    return agama.Potential(pot_axi_baryon, halo)


def find_gap(ang, freq, phi, kern, m=2, omega_grid=np.arange(20, 45.001, 0.02),
             w=1.0, N_bootstrap=100, nmin=100, rng=None):
    """Gap = omega_peak(OLR) - omega_peak(CR) and its joint bootstrap uncertainty.
    Returns (gap, gap_err, w_CR, w_CR_err, w_OLR, w_OLR_err)."""

    def locate(A, sumK):
        y = np.where(sumK >= nmin, A, -np.inf)
        k = int(np.argmax(y))
        if k == 0 or k == len(y) - 1 or not np.isfinite(y[k-1]) or not np.isfinite(y[k+1]):
            return np.nan
        a, b, c = y[k-1:k+2]
        den = a - 2*b + c
        return omega_grid[k] + (0.5*(a - c)/den*(omega_grid[1] - omega_grid[0]) if den != 0 else 0.)

    # score and resonant frequency for each resonance (same stars)
    S_l  = {l: score(ang, phi, l, m=m)      for l in (0, 1)}
    Om_l = {l: Omega_res(freq, l=l, m=m)    for l in (0, 1)}

    def both_peaks(weights=None):
        out = []
        for l in (0, 1):
            A_deb, _, _, sumK = asymmetry_binned(Om_l[l], S_l[l], kern, weights=weights)
            out.append(locate(A_deb, sumK))
        return np.array(out)

    w_CR, w_OLR = both_peaks()
    gap = w_OLR - w_CR

    gap_err = w_CR_err = w_OLR_err = np.nan
    if N_bootstrap > 0:
        rng = rng or np.random.default_rng()
        boot = np.array([both_peaks(rng.poisson(1., len(phi)).astype(float))   # SAME weights for CR and OLR
                         for _ in range(N_bootstrap)])
        rob = lambda x: 0.5*np.subtract(*np.nanpercentile(x, [84, 16]))
        w_CR_err, w_OLR_err = rob(boot[:, 0]), rob(boot[:, 1])
        gap_err = rob(boot[:, 1] - boot[:, 0])
    return gap, gap_err, w_CR, w_CR_err, w_OLR, w_OLR_err

'''Function to evaluate quantities over grid'''

def calc_grid(xv, vcirc_sun_array, Delta_vcirc_array, pot_axi_baryon, N_bootstrap=50, omega_grid=np.arange(20, 45.001, 0.05)):

    N_grid_x = len(vcirc_sun_array)
    N_grid_y = len(Delta_vcirc_array)

    gap_grid = np.zeros((N_grid_x, N_grid_y))
    gap_err_grid = np.zeros((N_grid_x, N_grid_y))

    w_CR_grid = np.zeros((N_grid_x, N_grid_y))
    w_CR_err_grid = np.zeros((N_grid_x, N_grid_y))

    logL_grid = np.zeros((N_grid_x, N_grid_y))

    kern = make_kernel(omega_grid, w=1.0)

    for i in range(N_grid_x):
        for j in range(N_grid_y):
            pot_ij = make_pot(vcirc_sun_array[i], Delta_vcirc_array[j], pot_axi_baryon=pot_axi_baryon)

            af = agama.ActionFinder(pot_ij)
            act, ang, freq = af(xv, angles=True)
            phi = np.arctan2(xv[:,1], xv[:,0])

            gap, gap_err, w_CR, w_CR_err, _, _ = find_gap(ang, freq, phi, kern, N_bootstrap=N_bootstrap, omega_grid=omega_grid)

            gap_grid[i,j] = gap
            gap_err_grid[i,j] = gap_err

            w_CR_grid[i,j] = w_CR
            w_CR_err_grid[i,j] = w_CR_err

            logL_grid[i,j] = -0.5 * gap**2 / gap_err**2 - np.log(gap_err)

    return logL_grid, gap_grid, gap_err_grid, w_CR_grid, w_CR_err_grid