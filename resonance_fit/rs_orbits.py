"""Orbit-integrated frequencies and angles, and the resonance peak finder."""
import numpy as np
import agama

# frequency grids (km/s/kpc): fine grid for A(omega), 0.1-wide bins smoothed with a Gaussian of width 1
OMEGA = np.arange(18, 45.001, 0.05)
_EDGES = np.arange(8, 60.001, 0.1)
_CEN = 0.5*(_EDGES[1:] + _EDGES[:-1])
_KERN = np.exp(-0.5*((OMEGA[:, None] - _CEN[None, :])/1.0)**2)
WINDOW = {'CRin': (24., 38.), 'OLR': (22., 39.), 'tilt': (24., 38.), 'CRout': (24., 38.)}


def _orbits(pot, xv, T, n):
    try:
        o = agama.orbit(potential=pot, ic=xv, time=T, trajsize=n, verbose=False, accuracy=1e-7, separateTime=False)
        return np.array([q[1] for q in o])
    except TypeError:                                   # older agama without separateTime
        o = agama.orbit(potential=pot, ic=xv, time=T, trajsize=n, verbose=False, accuracy=1e-7)
        return np.array([q[1] for q in o])


def frequencies_angles(pot, xv, f_guess, T, n, pad=8, tol=0.45):
    """Fundamental frequencies (Omega_r, Omega_z, Omega_phi) and angles at t = 0 from windowed Fourier analysis.
    theta_r = 0 at pericentre, theta_z = 0 at upward plane crossing. f_guess: rough (Omega_r, Omega_z) per star."""
    tr = _orbits(pot, xv, T, n)
    t = np.linspace(0, T, n); dt = t[1] - t[0]
    r = np.linalg.norm(tr[:, :, :3], axis=2)
    c = tr[:, :, 2]/r
    ph = np.unwrap(np.arctan2(tr[:, :, 1], tr[:, :, 0]), axis=1)
    w = np.hanning(n); tc = t - T/2

    def line(x, fg):
        x = (x - (x*w).sum(1, keepdims=True)/w.sum())*w
        F = np.fft.rfft(x, n*pad, axis=1); om = 2*np.pi*np.fft.rfftfreq(n*pad, dt)
        A = np.abs(F); A = np.where(abs(om[None, :]/fg[:, None] - 1) < tol, A, 0)
        k = np.clip(A.argmax(1), 1, len(om) - 2); i = np.arange(len(x))
        la, lb, lc = (np.log(A[i, k+s] + 1e-300) for s in (-1, 0, 1))
        d = np.clip(0.5*(la - lc)/(la - 2*lb + lc), -1, 1); d = np.where(np.isfinite(d), d, 0)
        Om = om[k] + d*(om[1] - om[0])
        cc = (x*np.exp(-1j*Om[:, None]*tc[None, :])).sum(1)
        return Om, np.angle(cc) - Om*T/2

    Or, pr = line(r, f_guess[:, 0]); Oz, pz = line(c, f_guess[:, 1])
    W = w**2; tm = (W*tc).sum()/W.sum(); pm = (ph*W).sum(1)/W.sum()
    Op = ((ph - pm[:, None])*(tc - tm)*W).sum(1)/((tc - tm)**2*W).sum(); p0 = pm - Op*(tm + T/2)
    ang = np.mod(np.column_stack([pr + np.pi, pz + np.pi/2, p0]), 2*np.pi)
    return np.column_stack([Or, Oz, Op]), ang


def _interior_peak(c, mask, fallback=False):
    """Highest interior local maximum of c within mask, then centroid of the contiguous top 20%.
    If there is no interior maximum: NaN, or (fallback=True) the global maximum within the mask."""
    idx = np.flatnonzero(mask)
    if len(idx) < 3:
        return np.nan
    B = np.where(mask, c, -np.inf)
    loc = [k for k in idx[1:-1] if B[k] > B[k-1] and B[k] >= B[k+1]]
    if not loc and not fallback:
        return np.nan
    k = max(loc, key=lambda q: B[q]) if loc else idx[np.argmax(B[idx])]; a = b = k
    while a > idx[0] and B[a-1] > 0.8*B[k] and B[a-1] <= B[a]:
        a -= 1
    while b < idx[-1] and B[b+1] > 0.8*B[k] and B[b+1] <= B[b]:
        b += 1
    return (OMEGA[a:b+1]*c[a:b+1]).sum()/c[a:b+1].sum()


def measure_peaks(data, result):
    """Peak position of A(omega) for every resonance and every bootstrap replicate.

    data    contents of samples.pkl;  result  {sample: (freq, ang)} with NaN rows for stars not integrated.
    Returns P of shape (n_peaks, 1 + n_bootstrap); column 0 is the full sample. For the 1:1 the search window
    follows the stars (frequencies holding at least 40% of the maximum smoothed star count); for the others it
    is the fixed window in WINDOW.
    """
    Wt = np.asarray(data['boot_weights'], float); nb = Wt.shape[1]; out = []
    for pk in data['peaks']:
        s = data['samples'][pk['sample']]; f, a = (np.asarray(q, float) for q in result[pk['sample']])
        xv = s['xv']; phi = np.arctan2(xv[:, 1], xv[:, 0]); Lz = xv[:, 0]*xv[:, 4] - xv[:, 1]*xv[:, 3]
        ok = np.isfinite(f).all(1) & np.isfinite(a).all(1) & s['use']
        if 'near' in s:
            ok &= s['near']
        if pk['Lz'] is not None:
            ok &= (Lz > pk['Lz'][0]) & (Lz < pk['Lz'][1])
        lr, lz = pk['l_r'], pk['l_z']
        om = f[ok, 2] + (lr*f[ok, 0] + lz*f[ok, 1])/2
        sc = pk['sign']*np.sin(lr*a[ok, 0] + lz*a[ok, 1] + 2*(a[ok, 2] - phi[ok]))
        i = np.digitize(om, _EDGES) - 1; g = (i >= 0) & (i < len(_CEN))
        num = np.zeros((nb, len(_CEN))); den = np.zeros((nb, len(_CEN)))
        np.add.at(num, (s['group'][ok][g], i[g]), sc[g]); np.add.at(den, (s['group'][ok][g], i[g]), 1.)
        C = np.array([(_KERN @ (w @ num))/np.maximum(_KERN @ (w @ den), 1e-9) for w in Wt])
        if pk['sample'] == '1:1':
            cnt = _KERN @ den.sum(0)
            m = (cnt >= 0.4*cnt.max()) & (OMEGA >= OMEGA[0] + 0.5) & (OMEGA <= OMEGA[-1] - 0.5)
        else:
            lo, hi = WINDOW[pk['sample']]; m = (OMEGA >= lo) & (OMEGA <= hi)
        out.append([_interior_peak(c, m, fallback=pk['sample'] != '1:1') for c in C])
    return np.array(out)
