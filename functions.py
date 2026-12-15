import numpy as np
import agama
from scipy.optimize import brentq, minimize
from scipy.special import gammainc

"""Resonance statistic A(omega), peak finding, potential family and response-surface fit.

Method (December 2026):
  * Angles and frequencies come from orbit integration for every star (no Staeckel approximation).
  * A(omega) is the kernel-weighted mean of s = sin[l theta_r + m (theta_phi - phi)], times a fixed sign eta
    for each resonance sample (signed statistic; valid for samples within ~20 deg of the Sun's azimuth).
  * Peaks are located at the highest interior local maximum of A (centroid of its top 20%).
  * Potential: fixed axisymmetric baryons + a spherical halo, parametrised by v_c(R_sun), v_c(R_outer = 20 kpc)
    and one shape parameter. Two halo families (keyword halo=...):
      'nfw'      NFW x exp[-(r/r_t)^2]; shape parameter x = R_outer / r_t (earlier fits; not used in the paper)
      'einasto'  (the default, used in the paper)
                 rho ~ exp{-(2/alpha) [(r/r_-2)^alpha - 1]}; shape parameter log10(alpha). alpha ~ 0.17 is a
                 standard cold-dark-matter halo, alpha ~ 0.25 is indistinguishable from NFW over 8-30 kpc, and
                 alpha ~ 1 gives the steeply declining ('cored Einasto') rotation curves.
  * Fit: peaks are measured in a set of potentials (Sobol design), a quadratic surface in the three parameters
    is fitted to each peak (and to each bootstrap replicate), and the likelihood is
        log L = -1/2 sum_k { [omega_k(theta) - Omega_b]^2 / sigma_k(theta)^2 + log(2 pi sigma_k(theta)^2) }.
The previous version (debiased modulus statistic, CR-OLR gap likelihood on a regular grid) is kept in
functions_before_response_surface.py.
"""

OMEGA_GRID = np.arange(12, 45.001, 0.05)      # default omega grid: low enough for OLR peaks far below the CR


"""Score, resonant frequency and A(omega)"""

def score(ang, phi, l, m=2):
    """s = sin[l theta_r + m (theta_phi - phi)]: odd under v_R -> -v_R, zero at pericentre and apocentre."""
    return np.sin(l*ang[:, 0] + m*(ang[:, 2] - phi))

def Omega_res(freq, l, m=2):
    return freq[:, 2] + freq[:, 0] * l/m

def make_kernel(omega, w=1.0, dbin=0.02):
    """Precompute bin edges and the (n_omega x n_bins) Gaussian kernel matrix. Reuse for every call."""
    edges   = np.arange(omega.min() - 6*w, omega.max() + 6*w + dbin, dbin)
    centres = 0.5*(edges[1:] + edges[:-1])
    Kmat    = np.exp(-0.5*((omega[:, None] - centres[None, :])/w)**2)
    return dict(edges=edges, nb=len(centres), Kmat=Kmat, Kmat2=Kmat**2)

def asymmetry_binned(Om_res, s, kern, weights=None):
    """Signed statistic A = sum(K s) / sum(K) using a precomputed kernel from make_kernel().

    Returns (A, S, sumK): A before the sign eta is applied, its significance S = sum(K s) / sqrt(sum(K^2 s^2)),
    and the kernel-weighted number of stars. A phase-mixed sample has zero mean A, so no noise term is subtracted.
    """
    ok = np.isfinite(Om_res) & np.isfinite(s)
    Om_res, s = Om_res[ok], s[ok]
    wt = np.ones(len(s)) if weights is None else weights[ok]
    idx = np.digitize(Om_res, kern['edges']) - 1
    inside = (idx >= 0) & (idx < kern['nb'])
    idx, s, wt = idx[inside], s[inside], wt[inside]
    nb = kern['nb']
    num   = kern['Kmat'] @ np.bincount(idx, wt*s, nb)
    sumK  = kern['Kmat'] @ np.bincount(idx, wt, nb)
    noise = kern['Kmat2'] @ np.bincount(idx, wt**2*s**2, nb)
    return num/np.maximum(sumK, 1e-12), num/np.sqrt(np.maximum(noise, 1e-300)), sumK


def locate_peak(A, omega_grid, ok, fallback=True, top=0.8):
    """Peak of A within the boolean mask ok: the highest interior local maximum, refined to the centroid of
    the contiguous region around it where A exceeds `top` times the maximum.
    If there is no interior maximum: the largest value in the mask (fallback=True) or NaN."""
    idx = np.flatnonzero(ok)
    if len(idx) < 3:
        return np.nan
    B = np.where(ok, A, -np.inf)
    loc = [k for k in idx[1:-1] if B[k] > B[k-1] and B[k] >= B[k+1]]
    if not loc and not fallback:
        return np.nan
    k = max(loc, key=lambda q: B[q]) if loc else idx[np.argmax(B[idx])]
    a = b = k
    while a > idx[0] and B[a-1] > top*B[k] and B[a-1] <= B[a]:
        a -= 1
    while b < idx[-1] and B[b+1] > top*B[k] and B[b+1] <= B[b]:
        b += 1
    return (omega_grid[a:b+1]*A[a:b+1]).sum()/A[a:b+1].sum()


def _search_mask(window, omega_grid, sumK, nmin):
    """Where to look for a peak: a fixed (lo, hi) window, None (whole grid), or 'stars' (frequencies holding
    at least 40% of the maximum smoothed star count, for resonances whose position moves a lot)."""
    ok = sumK >= nmin
    if isinstance(window, str):
        return ok & (sumK >= 0.4*sumK.max()) & (omega_grid >= omega_grid[0] + 0.5) & (omega_grid <= omega_grid[-1] - 0.5), False
    if window is not None:
        ok = ok & (omega_grid >= window[0]) & (omega_grid <= window[1])
    return ok, True


def find_omega_peak(ang, freq, phi, l, m=2, eta=1, omega_grid=np.arange(12, 45.001, 0.02),
                    w=1.0, N_bootstrap=100, nmin=100, window=None, rng=None):
    """A(omega) = eta * sum(K s)/sum(K) for one resonance and the position of its peak.

    eta     +1 if the resonant stars near the Sun move inward (s > 0), -1 if outward (e.g. corotation at high L_z)
    window  (lo, hi) range of omega searched for the peak, None for the whole grid, or 'stars'
    Returns (peak, peak_err, A, A_lo, A_hi, S, sumK); A_lo, A_hi are the 16th and 84th bootstrap percentiles.
    """
    s  = score(ang, phi, l, m=m)
    Om = Omega_res(freq, l=l, m=m)
    kern = make_kernel(omega_grid, w=w)

    def one(weights=None):
        A, S, sumK = asymmetry_binned(Om, s, kern, weights=weights)
        ok, fb = _search_mask(window, omega_grid, sumK, nmin)
        return eta*A, eta*S, sumK, locate_peak(eta*A, omega_grid, ok, fallback=fb)

    A, S, sumK, w_hat = one()
    w_err, A_lo, A_hi = np.nan, np.full_like(A, np.nan), np.full_like(A, np.nan)
    if N_bootstrap > 0:
        rng = rng or np.random.default_rng()
        A_boot, w_boot = np.empty((N_bootstrap, len(omega_grid))), np.empty(N_bootstrap)
        for k in range(N_bootstrap):
            A_boot[k], _, _, w_boot[k] = one(rng.poisson(1., len(s)).astype(float))
        A_lo, A_hi = np.nanpercentile(A_boot, [16, 84], axis=0)
        w_err = 0.5*np.subtract(*np.nanpercentile(w_boot, [84, 16]))
    return w_hat, w_err, A, A_lo, A_hi, S, sumK


DEFAULT_WINDOW = {0: (24., 38.), 1: (22., 39.), 2: 'stars'}      # search window for each radial index l

def find_peaks(ang, freq, phi, kern, l=(0, 1), eta=None, m=2, omega_grid=OMEGA_GRID, masks=None, windows=None,
               N_bootstrap=100, nmin=100, min_ok=0.8, seed=None, rng=None, return_boot=False):
    """Peak positions of A(omega) for several resonance samples, with a joint bootstrap.

    l          radial index of each sample, e.g. (0, 0, 1, 1, 2, 0)
    eta        sign for each sample (default +1 for all); -1 for corotation at high L_z
    masks      list (same length as l) of boolean arrays selecting the stars of each sample (None = all stars)
    windows    list of search windows, each (lo, hi), None or 'stars'; default DEFAULT_WINDOW[l]
    min_ok     a sample whose peak is found in fewer than this fraction of resamples is returned as NaN
    seed       seed of the bootstrap. Use the SAME seed in every potential: resample j then picks the same
               stars everywhere, which is what the response-surface fit needs. A star that belongs to two
               samples gets the same weight in both.

    Returns peaks (n,), peak_err (n,) [robust bootstrap sd], cov (n, n) [bootstrap covariance],
    and, if return_boot, the peaks of every resample, shape (N_bootstrap, n).
    """
    if len(omega_grid) != kern['Kmat'].shape[0]:
        raise ValueError('kern was built on a different omega_grid')
    l = np.atleast_1d(l); nl = len(l)
    eta = np.ones(nl) if eta is None else np.atleast_1d(eta)
    masks = [None]*nl if masks is None else masks
    windows = [DEFAULT_WINDOW.get(int(li)) for li in l] if windows is None else windows

    sel = [np.ones(len(phi), bool) if mk is None else np.asarray(mk, bool) for mk in masks]
    S  = [score(ang[s], phi[s], li, m=m) for li, s in zip(l, sel)]
    Om = [Omega_res(freq[s], l=li, m=m) for li, s in zip(l, sel)]

    def all_peaks(weights=None):
        out = np.full(nl, np.nan)
        for k in range(nl):
            A, _, sK = asymmetry_binned(Om[k], S[k], kern, weights=None if weights is None else weights[sel[k]])
            ok, fb = _search_mask(windows[k], omega_grid, sK, nmin)
            out[k] = locate_peak(eta[k]*A, omega_grid, ok, fallback=fb)
        return out

    peaks = all_peaks()
    peak_err, cov, boot = np.full(nl, np.nan), np.full((nl, nl), np.nan), np.full((N_bootstrap, nl), np.nan)
    if N_bootstrap > 0:
        rng = np.random.default_rng(seed) if rng is None else rng
        boot = np.array([all_peaks(rng.poisson(1., len(phi)).astype(float)) for _ in range(N_bootstrap)])
        good = np.isfinite(peaks) & (np.isfinite(boot).mean(0) >= min_ok)
        peaks[~good] = np.nan
        for k in np.flatnonzero(good):
            bk = boot[np.isfinite(boot[:, k]), k]
            peak_err[k] = 0.5*np.subtract(*np.percentile(bk, [84, 16]))
        for a_ in np.flatnonzero(good):                     # pairwise covariance over resamples finding both
            for b_ in np.flatnonzero(good):
                okab = np.isfinite(boot[:, a_]) & np.isfinite(boot[:, b_])
                cov[a_, b_] = np.cov(boot[okab, a_], boot[okab, b_])[0, 1]
    return (peaks, peak_err, cov, boot) if return_boot else (peaks, peak_err, cov)


"""Potential: fixed baryons + truncated NFW halo"""

def _vc2(pot, R):
    R = np.atleast_1d(np.asarray(R, float))
    return -R * pot.force(np.column_stack([R, 0*R, 0*R]))[:, 0]

def _halo(rho0, a, x_trunc, R_outer=20.):
    """Spherical NFW x exp[-(r/r_t)^2] with r_t = R_outer / x_trunc (x_trunc = 0: no truncation)."""
    kw = dict(type='Spheroid', densityNorm=rho0, alpha=1, beta=3, gamma=1, scaleRadius=a)
    if x_trunc > 1e-3:
        kw.update(outerCutoffRadius=R_outer/x_trunc, cutoffStrength=2)
    return agama.Potential(type='Multipole', density=agama.Density(**kw), lmax=0, gridSizeR=40, rmin=0.01, rmax=1000)

LOG_R2_RANGE = (np.log(0.5), np.log(2000.))     # ln of the Einasto r_-2 in kpc

def _einasto(rho2, r2, alpha):
    """Spherical Einasto halo, rho = rho2 exp{-(2/alpha) [(r/r2)^alpha - 1]} (rho2 = density at r2 = r_-2)."""
    dens = agama.Density(type='Spheroid', densityNorm=rho2*np.exp(2./alpha), gamma=0, beta=0, alpha=1, scaleRadius=1.,
                         outerCutoffRadius=r2*(alpha/2.)**(1./alpha), cutoffStrength=alpha)
    return agama.Potential(type='Multipole', density=dens, lmax=0, gridSizeR=60, rmin=0.003, rmax=3000)

def _einasto_mratio(lr2, alpha, R_sun, R_outer):
    """M(<R_outer) / M(<R_sun) of an Einasto halo with ln r_-2 = lr2 (analytic)."""
    s = lambda R: (2./alpha)*(R/np.exp(lr2))**alpha
    return gammainc(3./alpha, s(R_outer))/gammainc(3./alpha, s(R_sun))

def _einasto_r2(target, alpha, R_sun, R_outer):
    """ln r_-2 giving the mass ratio `target` between R_outer and R_sun, or None if there is none in range."""
    f = lambda lr2: _einasto_mratio(lr2, alpha, R_sun, R_outer) - target
    lo, hi = f(LOG_R2_RANGE[0]), f(LOG_R2_RANGE[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo*hi > 0:
        return None
    return brentq(f, *LOG_R2_RANGE, xtol=1e-6)

LOG_A_RANGE = (-0.3, 2.6)       # log10 of the halo scale radius in kpc: 0.5 to 400 kpc

def make_pot(vcirc_sun, vcirc_outer, pot_axi_baryon, x_trunc=0., R_sun=8.277, R_outer=20., return_halo=False,
             halo='einasto'):
    """Fixed baryons + spherical halo matching v_c(R_sun) = vcirc_sun and v_c(R_outer) = vcirc_outer.

    halo='einasto' (the default): Einasto halo; the third parameter (x_trunc) is log10 of its index alpha, so
    always pass x_trunc (its default of 0 means alpha = 1). None is returned if no r_-2 between 0.5 and
    2000 kpc matches both speeds.
    halo='nfw': x_trunc = R_outer / r_t, where the halo density is NFW x exp[-(r/r_t)^2]; 0 means no truncation.
    Returns None if no halo with scale radius 0.5-400 kpc matches both speeds.
    NOTE: the second argument is now the circular speed at R_outer = 20 kpc itself, not the difference
    v_c(15 kpc) - v_c(R_sun) used by the previous version.
    """
    if vcirc_outer < 50:
        raise ValueError('make_pot now takes v_c(R_outer) in km/s as its second argument, not a difference')
    Rk = np.array([R_sun, R_outer])
    need = np.array([vcirc_sun, vcirc_outer])**2 - _vc2(pot_axi_baryon, Rk)
    if (need <= 0).any():
        return None
    if halo == 'einasto':
        alpha = 10.**x_trunc
        lr2 = _einasto_r2(need[1]*R_outer/(need[0]*R_sun), alpha, R_sun, R_outer)
        if lr2 is None:
            return None
        h = _einasto(1., np.exp(lr2), alpha)
        h = _einasto(need[0]/_vc2(h, R_sun)[0], np.exp(lr2), alpha)
        pot = agama.Potential(pot_axi_baryon, h)
        return (pot, h) if return_halo else pot
    if halo != 'nfw':
        raise ValueError("halo must be 'nfw' or 'einasto'")
    ratio = lambda la: (lambda v: v[1]/v[0])(_vc2(_halo(1e7, 10**la, x_trunc, R_outer), Rk)) - need[1]/need[0]
    try:
        la = brentq(ratio, *LOG_A_RANGE, xtol=1e-4)
    except ValueError:
        return None
    rho0 = 1e7 * need[0] / _vc2(_halo(1e7, 10**la, x_trunc, R_outer), Rk)[0]
    halo = _halo(rho0, 10**la, x_trunc, R_outer)
    pot = agama.Potential(pot_axi_baryon, halo)
    return (pot, halo) if return_halo else pot

def enclosed_mass(vcirc_outer, pot_axi_baryon, R_outer=20.):
    """Total mass inside a sphere of radius R_outer. With fixed baryons and a spherical halo this depends only
    on v_c(R_outer): M = M_baryons(<R_outer) + R_outer [v_c^2 - v_c,baryons^2] / G."""
    vb2 = _vc2(pot_axi_baryon, R_outer)[0]
    return pot_axi_baryon.enclosedMass(R_outer) + R_outer*(np.asarray(vcirc_outer, float)**2 - vb2)/agama.G

_ratio_tables = {}
def halo_exists(vcirc_sun, vcirc_outer, x_trunc, pot_axi_baryon, R_sun=8.277, R_outer=20., halo='einasto'):
    """Fast test of whether make_pot would find a halo (no potential is built after the first call)."""
    if halo == 'einasto':
        key = ('baryons', id(pot_axi_baryon), R_sun, R_outer)
        if key not in _ratio_tables:
            _ratio_tables[key] = _vc2(pot_axi_baryon, np.array([R_sun, R_outer]))
        need = np.array([vcirc_sun, vcirc_outer])**2 - _ratio_tables[key]
        if (need <= 0).any() or not (-1.5 <= x_trunc <= 0.8):
            return False
        return _einasto_r2(need[1]*R_outer/(need[0]*R_sun), 10.**x_trunc, R_sun, R_outer) is not None
    key = (id(pot_axi_baryon), R_sun, R_outer)
    if key not in _ratio_tables:
        xs = np.arange(0., 2.01, 0.05); Rk = np.array([R_sun, R_outer])
        rr = np.array([[(lambda v: v[1]/v[0])(_vc2(_halo(1e7, 10**la, x, R_outer), Rk)) for la in LOG_A_RANGE] for x in xs])
        _ratio_tables[key] = (xs, rr, _vc2(pot_axi_baryon, Rk))
    xs, rr, vb2 = _ratio_tables[key]
    need = np.array([vcirc_sun, vcirc_outer])**2 - vb2
    if (need <= 0).any() or not (xs[0] <= x_trunc <= xs[-1]):
        return False
    return np.interp(x_trunc, xs, rr[:, 0]) < need[1]/need[0] < np.interp(x_trunc, xs, rr[:, 1])


'''Angles and frequencies from orbit integration'''

def _orbit_frequencies(t, X, sgn=None, pad=16, Or_lo=3., Or_hi=400.):
    """Omega_r, Omega_phi and theta_r, theta_phi (at t=0) from sampled orbits X (n_orb, n_t, 6).

    sgn  sign of L_z for each orbit (+1 prograde, -1 retrograde). L_z is conserved in an axisymmetric
         potential, so the azimuth changes monotonically and is unwrapped in that direction. This stays
         correct for near-radial orbits that pass close to the z axis, where phi jumps by up to ~pi per step.
    """
    if sgn is None:
        sgn = np.sign(X[:, 0, 0]*X[:, 0, 4] - X[:, 0, 1]*X[:, 0, 3])
    r   = np.linalg.norm(X[..., :3], axis=-1)
    az  = np.arctan2(X[..., 1], X[..., 0])
    daz = np.diff(az, axis=1)
    daz = np.where(np.asarray(sgn)[:, None] >= 0, np.mod(daz, 2*np.pi), -np.mod(-daz, 2*np.pi))
    ph  = np.concatenate([az[:, :1], az[:, :1] + np.cumsum(daz, axis=1)], axis=1)
    tt  = t - t[0]
    win = np.sin(np.pi*tt/tt[-1])**2; win /= win.sum()
    tm  = (win*tt).sum()
    Op  = ((win*(tt - tm))*(ph - (win*ph).sum(1, keepdims=True))).sum(1) / (win*(tt - tm)**2).sum()
    rr  = r - (win*r).sum(1, keepdims=True)
    om  = 2*np.pi*np.fft.rfftfreq(pad*len(tt), d=tt[1] - tt[0])
    F   = np.abs(np.fft.rfft(rr*win, n=pad*len(tt), axis=1))
    F[:, (om < Or_lo) | (om > Or_hi)] = 0
    k   = np.clip(F.argmax(1), 1, F.shape[1] - 2); i = np.arange(len(k))
    a, b, c = (np.log(F[i, k + d] + 1e-300) for d in (-1, 0, 1))
    Or  = om[k] + np.clip(0.5*(a - c)/(a - 2*b + c), -1, 1)*(om[1] - om[0])
    thr = np.mod(np.angle(-(win*rr*np.exp(-1j*Or[:, None]*tt[None, :])).sum(1)), 2*np.pi)   # 0 at pericentre
    thp = np.mod((win*(ph - Op[:, None]*tt[None, :])).sum(1), 2*np.pi)
    return Or, Op, thr, thp


def angles_freqs(xv, pot, integrate_mask=None, Tint=8., n_t=1401, batch=1000, verbose=False):
    """Radial and azimuthal angles and frequencies of every star, from orbit integration in pot.

    Each orbit is integrated for Tint (about 8 Gyr) and sampled at n_t times; the frequencies are read from the
    orbit itself (_orbit_frequencies), so no Staeckel approximation is involved.
    integrate_mask   optional boolean array: integrate only these stars (the rest are returned as NaN)
    Returns ang, freq of shape (N, 3) in agama order [r, z, phi]. The vertical angle and frequency are not
    computed and are NaN.
    """
    xv = np.asarray(xv, dtype=float)
    ang, freq = np.full((len(xv), 3), np.nan), np.full((len(xv), 3), np.nan)
    idx = np.arange(len(xv)) if integrate_mask is None else np.flatnonzero(integrate_mask)
    Lz = xv[:, 0]*xv[:, 4] - xv[:, 1]*xv[:, 3]
    for k0 in range(0, len(idx), batch):
        sl = idx[k0:k0 + batch]
        res = agama.orbit(potential=pot, ic=xv[sl], time=Tint, trajsize=n_t, verbose=False)
        t, X = res[0][0], np.stack([q[1] for q in res])
        freq[sl, 0], freq[sl, 2], ang[sl, 0], ang[sl, 2] = _orbit_frequencies(t, X, sgn=np.sign(Lz[sl]))
        if verbose:
            print(f'{min(k0 + batch, len(idx))} of {len(idx)} orbits integrated', flush=True)
    return ang, freq


def actions_angles_freqs(xv, pot, integrate_mask=None, Tint=8., n_t=1401, batch=1000, verbose=True):
    """Actions from the Staeckel approximation (only for selecting samples, e.g. cuts in J_z or J_r) together
    with the orbit-integrated angles and frequencies of angles_freqs().

    Returns act, ang, freq (agama order [r, z, phi]) and a boolean array marking the stars that were integrated
    (all of them unless integrate_mask is given).
    """
    act = agama.ActionFinder(pot)(np.asarray(xv, dtype=float))
    ang, freq = angles_freqs(xv, pot, integrate_mask=integrate_mask, Tint=Tint, n_t=n_t, batch=batch)
    integrated = np.ones(len(act), bool) if integrate_mask is None else np.asarray(integrate_mask, bool)
    if verbose:
        print(f'{integrated.sum()} of {len(act)} stars integrated')
    return act, ang, freq, integrated


"""Peaks over a set of potentials, response surfaces, likelihood and sampling"""

def sobol_design(n, lo, hi, pot_axi_baryon, seed=0, **pot_kwargs):
    """n potentials spread through the box lo..hi in (v_c(R_sun), v_c(R_outer), x_trunc) with a Sobol sequence,
    discarding combinations for which no halo exists. Returns theta of shape (n, 3).
    The halo family is passed on as halo=... (default 'einasto': the third parameter is log10(alpha))."""
    from scipy.stats import qmc
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    eng, out = qmc.Sobol(3, seed=seed), []
    while len(out) < n:
        th = lo + (hi - lo)*eng.random(1)[0]
        if halo_exists(th[0], th[1], th[2], pot_axi_baryon, **pot_kwargs):
            out.append(th)
    return np.array(out)


def calc_peaks(xv, theta, pot_axi_baryon, l=(0, 1), eta=None, masks=None, windows=None, N_bootstrap=300,
               omega_grid=OMEGA_GRID, seed=1, verbose=True, halo='einasto', **orbit_kwargs):
    """Peak positions for the full sample and for every bootstrap resample, in each potential of theta.

    xv         the FIXED star sample (cut once, e.g. in the fiducial potential)
    theta      (n_pot, 3) array of (v_c(R_sun), v_c(R_outer), x_trunc), e.g. from sobol_design()
    halo       'einasto' (default; third parameter log10 alpha) or 'nfw' (third parameter x_trunc)
    l, eta, masks, windows   the resonance samples (see find_peaks)
    orbit_kwargs   passed to angles_freqs (Tint, n_t, batch); every star is orbit-integrated in every potential
    The same bootstrap resamples (seed) are used in every potential.

    Returns peaks of shape (n_pot, n_samples, 1 + N_bootstrap); column 0 is the full sample.
    Invalid potentials and unreliable peaks are NaN.
    """
    theta = np.atleast_2d(theta); nl = len(np.atleast_1d(l))
    out = np.full((len(theta), nl, 1 + N_bootstrap), np.nan)
    kern = make_kernel(omega_grid, w=1.0)
    phi = np.arctan2(xv[:, 1], xv[:, 0])
    for i, th in enumerate(theta):
        pot_i = make_pot(th[0], th[1], pot_axi_baryon, x_trunc=th[2], halo=halo)
        if pot_i is not None:
            ang, freq = angles_freqs(xv, pot_i, **orbit_kwargs)
            pk, _, _, boot = find_peaks(ang, freq, phi, kern, l=l, eta=eta, masks=masks, windows=windows,
                                        omega_grid=omega_grid, N_bootstrap=N_bootstrap, seed=seed, return_boot=True)
            out[i, :, 0], out[i, :, 1:] = pk, boot.T
        if verbose:
            print(f'potential {i+1}/{len(theta)} done: peaks {np.round(out[i, :, 0], 2)}', flush=True)
    return out


def _features(theta, cen, scl):
    u = (np.atleast_2d(theta) - cen)/scl; n = u.shape[1]
    return np.array([np.ones(len(u))] + [u[:, i] for i in range(n)]
                    + [u[:, i]*u[:, j] for i in range(n) for j in range(i, n)]).T

def fit_surfaces(theta, peaks, lo=None, hi=None, ridge=1e-3):
    """Weighted least-squares quadratic surface in theta for each peak and each bootstrap resample.

    theta (n_pot, 3), peaks (n_pot, n_samples, 1 + N_bootstrap) from calc_peaks().
    A potential is left out of a peak's fit where the peak is not reliably found there (missing in more than
    5% of resamples, bootstrap error above max(2.5 x median, 1.5), or a gross outlier in cross-validation).
    Returns a dict; cv_rms is the rms error of predicting each potential from a fit to the others.
    """
    theta, Y = np.asarray(theta, float), np.asarray(peaks, float)
    lo = theta.min(0) if lo is None else np.asarray(lo, float)
    hi = theta.max(0) if hi is None else np.asarray(hi, float)
    cen, scl = 0.5*(lo + hi), 0.5*(hi - lo)
    Y0 = np.nan_to_num(Y, nan=0.)
    sig = np.nanstd(Y[:, :, 1:], axis=2)
    good = ((np.isfinite(Y[:, :, 1:]).mean(2) > 0.95) & np.isfinite(Y[:, :, 0])
            & (sig <= np.maximum(2.5*np.nanmedian(sig, 0), 1.5)))

    def solve(rows, i, all_boot=False):
        A = _features(theta[rows], cen, scl); w = 1/np.maximum(sig[rows, i], 0.15); Aw = A*w[:, None]
        reg = ridge*np.eye(A.shape[1]); reg[0, 0] = 0
        y = Y0[rows, i, :] if all_boot else Y0[rows, i, :1]
        return np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ (y*w[:, None])).T

    def cross_validate(k=10):
        out = np.full(Y.shape[:2], np.nan)
        for i in range(Y.shape[1]):
            idx = np.random.default_rng(0).permutation(np.flatnonzero(good[:, i]))
            for f in range(min(k, len(idx))):
                te = idx[f::k]; tr = np.setdiff1d(idx, te)
                out[te, i] = Y0[te, i, 0] - _features(theta[te], cen, scl) @ solve(tr, i)[0]
        return out

    for _ in range(3):                                      # reject gross outliers
        cv = cross_validate()
        for i in range(Y.shape[1]):
            r = cv[good[:, i], i]; rob = 1.4826*np.nanmedian(abs(r - np.nanmedian(r)))
            good[:, i] &= ~(abs(cv[:, i]) > 4*max(rob, 0.05))
    cv = cross_validate()
    coef = np.array([solve(np.flatnonzero(good[:, i]), i, all_boot=True) for i in range(Y.shape[1])])
    cv_rms = np.array([np.sqrt(np.nanmean(cv[good[:, i], i]**2)) for i in range(Y.shape[1])])
    return dict(coef=coef, cen=cen, scl=scl, lo=lo, hi=hi, good=good, cv_rms=cv_rms, n_used=good.sum(0))

def predict_peaks(surf, theta):
    """Peak positions at theta from the fitted surfaces: (n_samples, 1 + N_bootstrap); column 0 is the full sample."""
    return np.einsum('f,ibf->ib', _features(theta, surf['cen'], surf['scl'])[0], surf['coef'])


def log_likelihood(theta, surf, use=None, extra_err=None):
    """log L of equation (12) of the paper, with sigma_k(theta) the scatter of the bootstrap-replicate surfaces at theta and
    Omega_b integrated out analytically (flat prior). Returns (log L, Omega_b, error on Omega_b, chi^2):
    Omega_b here is the best value at this theta and its error at fixed theta.

    extra_err   optional extra error on the peak positions [km/s/kpc], added in quadrature to sigma_k(theta):
                one number for all peaks, or one per peak in the order of the surfaces (before `use` is applied).
                For scatter that the bootstrap does not capture, e.g. between realisations of the distance errors."""
    p = predict_peaks(surf, theta)
    extra = np.zeros(len(p)) if extra_err is None else np.broadcast_to(np.asarray(extra_err, dtype=float), (len(p),))
    if use is not None:
        p, extra = p[np.asarray(use)], extra[np.asarray(use)]
    om, var = p[:, 0], p[:, 1:].var(1) + extra**2
    q = (1/var).sum(); mu = (om/var).sum()/q; chi2 = ((om - mu)**2/var).sum()
    return -0.5*chi2 - 0.5*np.log(var).sum() - 0.5*np.log(q), mu, 1/np.sqrt(q), chi2


def sample_posterior(surf, pot_axi_baryon, use=None, vc_prior=(234., 6.), rt_prior='log-uniform', rt_max=1000.,
                     n_steps=120000, burn=30000, n_start=12, seed=1, R_sun=8.277, R_outer=20.,
                     halo='einasto', alpha_prior='log-uniform', extra_err=None):
    """Metropolis sampling of (v_c(R_sun), v_c(R_outer), x_trunc) and Omega_b.

    vc_prior   (mean, sd) Gaussian prior on v_c(R_sun), or None. Default: 234 +- 6 km/s, as for the DR4 fit
    rt_prior   (halo='nfw' only) 'log-uniform' in r_t between its smallest sampled value and rt_max [kpc], or
               'flat-x' (flat in R_outer/r_t)
    halo='einasto' (default): the third parameter is log10(alpha) and rt_prior is ignored; alpha_prior is 'log-uniform'
               (flat in log10 alpha) or 'uniform' (flat in alpha)
    extra_err  extra error on the peak positions, added in quadrature (see log_likelihood)
    The parameters are confined to the box covered by the potentials (surf['lo'], surf['hi']) and to
    combinations for which a halo exists.
    Returns chain of shape (n_steps - burn, 5): v_c(R_sun), v_c(R_outer), x_trunc (or log10 alpha), Omega_b, chi^2,
    and the best-fitting theta. Convert with r_t = R_outer / x_trunc and enclosed_mass(v_c(R_outer), ...).
    """
    lo, hi, scl = surf['lo'].copy(), surf['hi'], surf['scl']
    if halo == 'nfw' and rt_prior == 'log-uniform':
        lo[2] = max(lo[2], R_outer/rt_max)

    def lnp(th):
        if (th < lo).any() or (th > hi).any() or not halo_exists(th[0], th[1], th[2], pot_axi_baryon, R_sun, R_outer, halo):
            return -np.inf
        l = log_likelihood(th, surf, use, extra_err)[0]
        if vc_prior is not None:
            l -= 0.5*((th[0] - vc_prior[0])/vc_prior[1])**2
        if halo == 'nfw' and rt_prior == 'log-uniform':
            l -= np.log(th[2])
        if halo == 'einasto' and alpha_prior == 'uniform':
            l += np.log(10.)*th[2]
        return l

    rng = np.random.default_rng(seed); starts = []
    while len(starts) < n_start:                            # best of several optimisations from random starts
        st = lo + (hi - lo)*rng.random(3)
        if np.isfinite(lnp(st)):
            f = lambda t: (-lnp(np.clip(t, lo, hi)) if np.isfinite(lnp(np.clip(t, lo, hi))) else 1e6) \
                          + 1e3*(((t - np.clip(t, lo, hi))/scl)**2).sum()
            r = minimize(f, st, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-4, maxiter=6000, maxfev=6000))
            starts.append((r.fun, np.clip(r.x, lo, hi)))
    best = min(starts, key=lambda o: o[0])[1]

    th, l, ch, L = best.copy(), lnp(best), [], None
    for it in range(n_steps):
        if it in (6000, 20000):                             # adapt the proposal to the chain so far
            L = 2.4/np.sqrt(3)*np.linalg.cholesky(np.cov(np.array(ch)[1500:, :3].T) + 1e-10*np.eye(3))
        prop = th + (L @ rng.normal(size=3) if L is not None else 0.1*scl*rng.normal(size=3))
        lp = lnp(prop)
        if np.log(rng.random()) < lp - l:
            th, l = prop, lp
        _, mu, sd, c2 = log_likelihood(th, surf, use, extra_err)
        ch.append(np.r_[th, mu + sd*rng.normal(), c2])
    return np.array(ch)[burn:], best


def rotation_curves(samples, pot_axi_baryon, R_grid=np.linspace(0.1, 30, 200), n_max=500, seed=2, halo='einasto'):
    """v_c(R) and M(<r) for posterior samples (rows of (v_c(R_sun), v_c(R_outer), x_trunc, ...)).
    At most n_max randomly chosen samples are used. Returns vc, menc, keep (indices of the samples used)."""
    samples = np.atleast_2d(samples)
    rows = np.sort(np.random.default_rng(seed).choice(len(samples), min(n_max, len(samples)), replace=False))
    vc, menc, keep = [], [], []
    for n in rows:
        pot_k = make_pot(samples[n, 0], samples[n, 1], pot_axi_baryon, halo=halo,
                         x_trunc=samples[n, 2] if halo == 'einasto' else max(samples[n, 2], 0.))
        if pot_k is None:
            continue
        vc.append(np.sqrt(_vc2(pot_k, R_grid)))
        menc.append(pot_k.enclosedMass(R_grid))
        keep.append(n)
    return np.array(vc), np.array(menc), np.array(keep)


def add_distance_errors(xv, pos_sun, v_sun, frac_err=0.05, rv_err=0., pm_err=0., mirror=True, rng=None):
    """Observe stars from the Sun with errors and return the 'observed' phase-space coordinates.

    xv        (N, 6) positions [kpc] and velocities [km/s] in the simulation (bar) frame
    pos_sun   (3,) Sun's position; v_sun (3,) Sun's velocity, both in the same frame
    frac_err  fractional Gaussian distance error (e.g. 0.05 = 5%)
    rv_err    radial-velocity error [km/s];  pm_err  proper-motion error [mas/yr]
    mirror    if True, stars closer to the mirrored Sun (rotated by pi about z) are observed from there
    """
    rng = rng or np.random.default_rng()
    xs = np.broadcast_to(pos_sun, xv[:, :3].shape).copy()
    vs = np.broadcast_to(v_sun,   xv[:, 3:].shape).copy()
    if mirror:   # second Sun at the other end of the bar: rotate by pi about z
        flip = np.linalg.norm(xv[:, :3] - pos_sun*[-1, -1, 1], axis=1) < np.linalg.norm(xv[:, :3] - pos_sun, axis=1)
        xs[flip, :2] *= -1; vs[flip, :2] *= -1

    dx = xv[:, :3] - xs; dv = xv[:, 3:] - vs
    d = np.linalg.norm(dx, axis=1); n = dx/d[:, None]
    v_los = (dv*n).sum(1); v_tan = dv - v_los[:, None]*n            # heliocentric radial + tangential velocity

    d_obs = d*(1 + frac_err*rng.standard_normal(len(d)))
    d_obs = np.abs(d_obs)                                           # guard against (rare) negative draws
    mu = v_tan/(4.74047*d[:, None])                                 # proper motion vector [mas/yr], on the sky
    if pm_err > 0:
        e = rng.standard_normal(mu.shape)*pm_err; mu += e - (e*n).sum(1)[:, None]*n   # keep it tangential
    v_los = v_los + rv_err*rng.standard_normal(len(d))

    out = np.empty_like(xv)
    out[:, :3] = xs + d_obs[:, None]*n
    out[:, 3:] = vs + v_los[:, None]*n + 4.74047*d_obs[:, None]*mu
    return out