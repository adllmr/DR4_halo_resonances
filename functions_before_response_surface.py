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


def find_omega_peak(ang, freq, phi, l, m=2, omega_grid=np.arange(12, 45.001, 0.02),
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

def make_pot(vcirc_sun, Delta_vcirc, pot_axi_baryon, R_sun=8.277, R_outer=15.):
    """Fixed baryons + NFW halo matching v_c(R_sun) and v_c(R_outer). None if no NFW solution."""
    vcirc_outer = vcirc_sun + Delta_vcirc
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


'''Angles and frequencies: Staeckel where accurate, orbit integration elsewhere'''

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


def actions_angles_freqs(xv, pot, Lz_min=150., Jz_max=200., Jr_max=1500., integrate_mask=None,
                         integrate_angles=True, Tint=10., n_t=2001, batch=1000, verbose=True):
    """Staeckel actions/angles/frequencies, replaced by orbit integration where Staeckel is inaccurate.

    Staeckel is trusted only where |J_phi| > Lz_min, J_z < Jz_max and J_r < Jr_max; everything else
    (including low-|L_z| and retrograde low-|L_z| orbits) is integrated.
    integrate_mask   optional boolean array: integrate only these stars (e.g. those passing your cuts)
    integrate_angles replace theta_r, theta_phi by the integrated ones too (default True: for |L_z| < 150
                     Staeckel theta_phi is off by ~0.3 rad, enough to flip sin(Theta) for ~25% of stars)
    Returns act, ang, freq (agama order [r, z, phi]) and a boolean array `integrated`.
    Actions are always the Staeckel ones.
    """
    act, ang, freq = agama.ActionFinder(pot)(xv, angles=True)
    accurate = (np.abs(act[:, 2]) > Lz_min) & (act[:, 1] < Jz_max) & (act[:, 0] < Jr_max)
    integrated = ~accurate if integrate_mask is None else (~accurate & integrate_mask)
    idx = np.flatnonzero(integrated)
    if verbose:
        print(f'{len(idx)} of {len(xv)} stars integrated')
    Lz = xv[:, 0]*xv[:, 4] - xv[:, 1]*xv[:, 3]
    for k0 in range(0, len(idx), batch):
        sl = idx[k0:k0 + batch]
        res = agama.orbit(potential=pot, ic=xv[sl], time=Tint, trajsize=n_t, verbose=False)
        t, X = res[0][0], np.stack([q[1] for q in res])
        Or, Op, thr, thp = _orbit_frequencies(t, X, sgn=np.sign(Lz[sl]))
        freq[sl, 0], freq[sl, 2] = Or, Op
        if integrate_angles:
            ang[sl, 0], ang[sl, 2] = thr, thp
    return act, ang, freq, integrated


OMEGA_GRID = np.arange(12, 45.001, 0.05)      # default omega grid: low enough for OLR peaks far below the CR


def find_gap(ang, freq, phi, kern, m=2, omega_grid=OMEGA_GRID,
             w=1.0, N_bootstrap=100, nmin=100, olr_window=10.0, min_ok=0.8, rng=None):
    """Gap = omega_peak(OLR) - omega_peak(CR) and its joint bootstrap uncertainty.

    kern        from make_kernel(omega_grid): must be built on the SAME omega_grid
    olr_window  the OLR peak is searched only within +-olr_window of the CR peak
    min_ok      if fewer than this fraction of bootstrap resamples find both peaks,
                the node is unreliable and everything is returned as NaN

    Returns (gap, gap_err, w_CR, w_CR_err, w_OLR, w_OLR_err).
    """
    if len(omega_grid) != kern['Kmat'].shape[0]:
        raise ValueError('kern was built on a different omega_grid')

    def locate(A, sumK, centre=None, half=None):
        ok = sumK >= nmin
        if centre is not None:
            if not np.isfinite(centre):
                return np.nan
            ok &= np.abs(omega_grid - centre) <= half
        y = np.where(ok, A, -np.inf)
        k = int(np.argmax(y))
        if k == 0 or k == len(y) - 1 or not np.isfinite(y[k-1]) or not np.isfinite(y[k+1]):
            return np.nan                                   # edge of grid or of the window
        a, b, c = y[k-1:k+2]
        den = a - 2*b + c
        return omega_grid[k] + (0.5*(a - c)/den*(omega_grid[1] - omega_grid[0]) if den != 0 else 0.)

    S_l  = {l: score(ang, phi, l, m=m)   for l in (0, 1)}
    Om_l = {l: Omega_res(freq, l=l, m=m) for l in (0, 1)}

    def both_peaks(weights=None):
        A_CR,  _, _, sK_CR  = asymmetry_binned(Om_l[0], S_l[0], kern, weights=weights)
        A_OLR, _, _, sK_OLR = asymmetry_binned(Om_l[1], S_l[1], kern, weights=weights)
        w_CR  = locate(A_CR, sK_CR)
        w_OLR = locate(A_OLR, sK_OLR, centre=w_CR, half=olr_window)
        return np.array([w_CR, w_OLR])

    nan6 = (np.nan,)*6
    w_CR, w_OLR = both_peaks()
    if not (np.isfinite(w_CR) and np.isfinite(w_OLR)):
        return nan6
    gap = w_OLR - w_CR

    gap_err = w_CR_err = w_OLR_err = np.nan
    if N_bootstrap > 0:
        rng = rng or np.random.default_rng()
        boot = np.array([both_peaks(rng.poisson(1., len(phi)).astype(float))   # same weights for CR and OLR
                         for _ in range(N_bootstrap)])
        ok = np.isfinite(boot).all(1)
        if ok.mean() < min_ok:
            return nan6
        boot = boot[ok]
        rob = lambda x: 0.5*np.subtract(*np.percentile(x, [84, 16]))
        w_CR_err, w_OLR_err = rob(boot[:, 0]), rob(boot[:, 1])
        gap_err = rob(boot[:, 1] - boot[:, 0])
    return gap, gap_err, w_CR, w_CR_err, w_OLR, w_OLR_err


def find_peaks(ang, freq, phi, kern, l=(0, 1), m=2, omega_grid=OMEGA_GRID, masks=None,
               w=1.0, N_bootstrap=100, nmin=100, window=10.0, min_ok=0.8, rng=None):
    """Peak positions of A_(l,m)(omega) for several resonances, with a joint bootstrap.

    l          sequence of radial indices, e.g. (0, 1) for CR and OLR, (0, 1, 2) to add the 1:1
    masks      optional list (same length as l) of boolean arrays selecting the stars used for each
               resonance (None = all stars); the bootstrap weights are shared across resonances
    window     every peak after the first is searched within +-window of the first resonance's peak
               (None = search the whole omega grid)
    min_ok     a resonance whose peak is found in fewer than this fraction of resamples is returned as NaN
               (the other resonances are unaffected; if the first one fails, all after it fail too)

    Returns peaks (n_l,), peak_err (n_l,) [robust bootstrap sd], cov (n_l, n_l) [bootstrap covariance].
    """
    if len(omega_grid) != kern['Kmat'].shape[0]:
        raise ValueError('kern was built on a different omega_grid')
    l = np.atleast_1d(l); nl = len(l)
    masks = [None]*nl if masks is None else masks

    def locate(A, sumK, centre=None, half=None):
        ok = sumK >= nmin
        if centre is not None and half is not None:
            if not np.isfinite(centre):
                return np.nan
            ok &= np.abs(omega_grid - centre) <= half
        y = np.where(ok, A, -np.inf)
        k = int(np.argmax(y))
        if k == 0 or k == len(y) - 1 or not np.isfinite(y[k-1]) or not np.isfinite(y[k+1]):
            return np.nan                                   # edge of grid or of the window
        a, b, c = y[k-1:k+2]
        den = a - 2*b + c
        return omega_grid[k] + (0.5*(a - c)/den*(omega_grid[1] - omega_grid[0]) if den != 0 else 0.)

    sel = [np.ones(len(phi), bool) if mk is None else np.asarray(mk, bool) for mk in masks]
    S  = [score(ang[s], phi[s], li, m=m) for li, s in zip(l, sel)]
    Om = [Omega_res(freq[s], l=li, m=m) for li, s in zip(l, sel)]

    def all_peaks(weights=None):
        out = np.full(nl, np.nan)
        for k in range(nl):
            wk = None if weights is None else weights[sel[k]]
            A, _, _, sK = asymmetry_binned(Om[k], S[k], kern, weights=wk)
            out[k] = locate(A, sK) if k == 0 else locate(A, sK, centre=out[0], half=window)
        return out

    peaks = all_peaks()
    peak_err, cov = np.full(nl, np.nan), np.full((nl, nl), np.nan)
    if N_bootstrap > 0:
        rng = rng or np.random.default_rng()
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
    return peaks, peak_err, cov


'''Function to evaluate quantities over grid'''

def calc_grid(xv, vcirc_sun_array, Delta_vcirc_array, pot_axi_baryon, l=(0, 1), masks=None, N_bootstrap=50,
              omega_grid=OMEGA_GRID, window=10.0, integrate=True, seed=None, verbose=True, **aaf_kwargs):
    """Resonance peak positions and their uncertainties at every (v_c(R0), Delta) node.

    xv         the FIXED star sample (cut once, e.g. in the fiducial potential)
    l          resonances to measure (radial index l, m = 2), e.g. (0, 1) or (0, 1, 2)
    masks      optional per-resonance star selections (see find_peaks)
    integrate  orbit-integrate stars where Staeckel is inaccurate; aaf_kwargs go to actions_angles_freqs
               (e.g. integrate_mask=..., n_t=1001)
    Invalid potentials and unreliable nodes are NaN: run fill_nan() on each peak map before interpolating.

    Returns peaks, peak_err of shape (n_v, n_D, n_l) and cov of shape (n_v, n_D, n_l, n_l).
    """
    l = np.atleast_1d(l); nl = len(l)
    nv, nd = len(vcirc_sun_array), len(Delta_vcirc_array)
    peaks, peak_err = np.full((nv, nd, nl), np.nan), np.full((nv, nd, nl), np.nan)
    cov = np.full((nv, nd, nl, nl), np.nan)
    kern = make_kernel(omega_grid, w=1.0)
    phi = np.arctan2(xv[:, 1], xv[:, 0])
    rng = np.random.default_rng(seed)

    for i, v in enumerate(vcirc_sun_array):
        for j, d in enumerate(Delta_vcirc_array):
            pot_ij = make_pot(v, d, pot_axi_baryon=pot_axi_baryon)
            if pot_ij is None:
                continue
            if integrate:
                _, ang, freq, _ = actions_angles_freqs(xv, pot_ij, verbose=False, **aaf_kwargs)
            else:
                _, ang, freq = agama.ActionFinder(pot_ij)(xv, angles=True)
            peaks[i, j], peak_err[i, j], cov[i, j] = find_peaks(ang, freq, phi, kern, l=l, masks=masks,
                                                                omega_grid=omega_grid, N_bootstrap=N_bootstrap,
                                                                window=window, rng=rng)
        if verbose:
            print(f'v_c(R0) = {v:.1f} done; unreliable/invalid nodes so far: '
                  f'{np.isnan(peaks[:i+1, :, 0]).sum()}', flush=True)
    return peaks, peak_err, cov


def fill_nan(a):
    """Replace NaN nodes by the median of their finite neighbours (repeat until none are left)."""
    from scipy.ndimage import generic_filter
    a = np.array(a, float)
    for _ in range(max(a.shape)):
        bad = ~np.isfinite(a)
        if not bad.any():
            break
        f = generic_filter(np.where(bad, np.nan, a), np.nanmedian, size=3, mode='nearest', cval=np.nan)
        a = np.where(bad, f, a)
    return a


def gridded_logL(gap, gap_err, vcirc_sun_array, Delta_vcirc_array, vf, df, delta=0.0):
    """Fill bad nodes, interpolate gap and ln(sigma) onto the fine grid (vf, df), return log-likelihood."""
    from scipy.interpolate import RegularGridInterpolator as RGI
    axes = (vcirc_sun_array, Delta_vcirc_array)
    g = fill_nan(gap)
    ls = fill_nan(np.where(gap_err > 0, np.log(gap_err), np.nan))
    VF, DF = np.meshgrid(vf, df, indexing='ij')
    pts = np.column_stack([VF.ravel(), DF.ravel()])
    gap_f = RGI(axes, g)(pts).reshape(VF.shape)
    sig_f = np.exp(RGI(axes, ls)(pts).reshape(VF.shape))
    return -0.5*((gap_f - delta)/sig_f)**2 - np.log(sig_f), VF, DF


from scipy.interpolate import RegularGridInterpolator as RGI
def draw_samples(p, vf, df, axes, w_CR, w_CR_err, N_samp=10000, seed=1,
                 v_lim=None, d_lim=None, check_valid=False, pot_axi_baryon=None):
    """Draw (v_c(R0), Delta) samples from a gridded posterior and the implied Omega_b.

    p           posterior on the fine grid (vf x df), normalised to sum to 1
    vf, df      fine-grid axes in v_c(R0) and Delta
    axes        coarse-grid axes (vcirc_sun_array, Delta_vcirc_array) for w_CR, w_CR_err
    v_lim/d_lim (min, max) to clip the cell jitter to; defaults to the fine-grid range
    check_valid if True, drop samples for which make_pot returns None

    Returns v_s, d_s, Omegab_samples.
    """
    rng = np.random.default_rng(seed)
    VF, DF = np.meshgrid(vf, df, indexing='ij')

    k = rng.choice(p.size, size=N_samp, p=p.ravel())
    v_s = VF.ravel()[k] + rng.uniform(-0.5, 0.5, N_samp)*(vf[1] - vf[0])
    d_s = DF.ravel()[k] + rng.uniform(-0.5, 0.5, N_samp)*(df[1] - df[0])
    v_s = np.clip(v_s, *(v_lim or (vf[0], vf[-1])))
    d_s = np.clip(d_s, *(d_lim or (df[0], df[-1])))

    if check_valid:
        ok = np.array([make_pot(v, d, pot_axi_baryon) is not None for v, d in zip(v_s, d_s)])
        v_s, d_s = v_s[ok], d_s[ok]

    P = np.column_stack([v_s, d_s])
    Omegab_samples = RGI(axes, w_CR)(P) + rng.normal(0, RGI(axes, w_CR_err)(P))
    return v_s, d_s, Omegab_samples

def rotation_curves(v_s, d_s, pot_axi_baryon, R_grid=np.linspace(0, 20, 200)):
    """v_c(R) and M(<r) for each (v_c(R0), Delta) sample. Invalid potentials are skipped."""
    xyz = np.column_stack([R_grid, 0*R_grid, 0*R_grid])
    vc, menc, keep = [], [], []
    for n, (v, d) in enumerate(zip(v_s, d_s)):
        pot_k = make_pot(v, d, pot_axi_baryon)
        if pot_k is None:
            continue
        vc.append(np.sqrt(-xyz[:, 0]*pot_k.force(xyz)[:, 0]))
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