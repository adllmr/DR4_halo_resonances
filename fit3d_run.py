#!/usr/bin/env python3
"""Resonance peaks on a 3D design in (v_c(R0), Delta v_c, f) for the DR4 full sample.

Peaks measured at every design point: CR, OLR (standard selection), 1:1 (L_z list, integrated orbits)
and the vertical resonance (l, n, m) = (-2, +2, 2) (inclined L_z 500-900 sample, integrated orbits).

f = disc fraction at FIXED in-plane rotation curve: the Hunter+24 axisymmetric baryons are scaled by f and
a spherical component with the in-plane rotation curve of (1 - f) x baryons makes up the remainder.

Usage (from DR4_halo_resonances/):
    python fit3d_run.py --test      # ~1-2 min check on a 10% subsample, 2 potentials
    python fit3d_run.py             # full run; resumable (finished potentials are skipped)
    NPROC=10 python fit3d_run.py    # choose the number of processes
Then:  python fit3d_posterior.py
"""
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'            # one thread per process; parallelism is over processes
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA, POTS = os.path.join(HERE, 'data'), os.path.join(HERE, 'agama_potentials')
OUT = os.path.join(DATA, 'fit3d')

# ---------------- settings ----------------
R_SUN, Z_SUN, V_SUN, PHI_SUN = 8.277, 0.0, [11.1, 251.5, 7.25], -np.pi/6     # as in data_fit.ipynb
B_MIN      = 10.          # |b| > B_MIN deg for every sample
L_MAX      = 800.         # standard selection: L_z > 150, J_z < 200, |L| < L_MAX (Hunter+24 actions)
ONE_LZ     = (100., 350.) # 1:1 list
ONE_E      = (-1.2e5, -0.6e5)
V_LZ, V_TILT, V_DMAX, V_DPHI, V_SN, V_RVERR, V_D = (500., 900.), 20., 3.5, 30., 10., 5., (5., 18.)
N_BOOT     = 50
WINDOW     = 5.           # OLR, 1:1 and vertical peaks are searched within +-WINDOW of the CR peak
T_VERT, T_PLANAR, N_T, BATCH = 6., 6., 2001, 400

V_LEVELS = (223., 233., 243.)        # v_c(R0)
D_LEVELS = (-19., -12., -5.)         # v_c(15) - v_c(R0)
F_LEVELS = (0.82, 0.96, 1.10)        # disc fraction


def design():
    """3 x 3 x 3 points ordered: centre, 6 face centres, 8 corners, 12 edge midpoints.
    The first 15 already determine the quadratic emulator; the rest improve it."""
    pts = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    order = {0: 0, 1: 1, 3: 2, 2: 3}
    pts.sort(key=lambda p: order[abs(p[0]) + abs(p[1]) + abs(p[2])])
    return [(V_LEVELS[i+1], D_LEVELS[j+1], F_LEVELS[k+1]) for i, j, k in pts]


def run_name(v, d, f, out=OUT):
    return os.path.join(out, f'run_v{v:.1f}_d{d:+.1f}_f{f:.3f}.npz')


# ---------------- potentials ----------------
_cache = {}

def _agama():
    import agama
    agama.setUnits(length=1, velocity=1, mass=1)
    return agama


def _bary():
    if 'bary' not in _cache:
        agama = _agama()
        _cache['bary'] = agama.Potential(os.path.join(POTS, 'MWPotentialHunter24_baryon_axi.ini'))
    return _cache['bary']


def _scaled_ini(src, dst, f):
    """Write a copy of a coefficient-table ini with every coefficient multiplied by f."""
    out = []
    for line in open(src):
        s = line.strip(); parts = s.split()
        if len(parts) > 1 and not s.startswith('#') and '=' not in s:
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                out.append(line); continue
            out.append('\t'.join([parts[0]] + [repr(x*f) for x in vals[1:]]) + '\n')
        else:
            out.append(line)
    open(dst, 'w').writelines(out)


def _scaled_baryons(f):
    agama = _agama(); bary = _bary()
    test = np.array([[8., 0., 0.], [5., 0., 2.], [3., 1., 0.5]])
    F0 = bary.force(test)
    try:                                              # native modifier (recent agama)
        p = agama.Potential(potential=bary, scale=[f, 1.0])
        if np.allclose(p.force(test), f*F0, rtol=1e-6):
            return p
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)                   # fallback: rescale the coefficient tables
    dst = os.path.join(OUT, f'_bary_f{f:.4f}_{os.getpid()}.ini')
    _scaled_ini(os.path.join(POTS, 'MWPotentialHunter24_baryon_axi.ini'), dst, f)
    p = agama.Potential(dst)
    if not np.allclose(p.force(test), f*F0, rtol=1e-5):
        raise RuntimeError('could not build scaled baryons')
    return p


def _sphere(amp):
    """Spherical component whose rotation curve is sqrt(amp) x the baryons' in-plane rotation curve."""
    agama = _agama(); bary = _bary()

    def g(r):                                         # r v_c^2 of the baryons in the plane
        return -r**2*bary.force(np.column_stack([r, 0*r, 0*r]))[:, 0]

    def rho(xyz):
        xyz = np.atleast_2d(xyz)
        r0 = np.sqrt((xyz**2).sum(1))
        r = np.maximum(r0, 3e-5); h = 1e-3
        out = amp*(g(r*(1 + h)) - g(r*(1 - h)))/(2*h*r)/(4*np.pi*agama.G*r**2)
        return np.where(r0 < 45., out, 0.)            # the baryon tables have a force jump at R = 50 kpc

    return agama.Potential(type='Multipole', density=rho, symmetry='Spherical', lmax=0,
                           gridSizeR=160, rmin=1e-4, rmax=100.)


def vc_plane(pot, R):
    R = np.atleast_1d(np.asarray(R, float))
    return np.sqrt(-R*pot.force(np.column_stack([R, 0*R, 0*R]))[:, 0])


def make_pot3(v, d, f, check=True):
    """Hunter+24 baryons x f + compensating sphere + NFW halo fixed by v_c(R0) = v and v_c(15) = v + d."""
    agama = _agama()
    from functions import make_pot, calc_NFW_params
    bary = _bary()
    full = make_pot(v, d, bary, R_sun=R_SUN)
    if full is None:
        return None
    if abs(f - 1) < 1e-9:
        return full
    vb = lambda R: vc_plane(bary, R)[0]
    par = calc_NFW_params(R_SUN*(v**2 - vb(R_SUN)**2)/agama.G, 15.*((v + d)**2 - vb(15.)**2)/agama.G,
                          r_inner=R_SUN, r_outer=15.)
    rho0, a = par
    halo = agama.Potential(type='Spheroid', densityNorm=rho0, alpha=1, beta=3, gamma=1, scaleRadius=a)
    pot = agama.Potential(_scaled_baryons(f), _sphere(1 - f), halo)
    if check:
        R = np.array([1., 2., 3., 4., 6., R_SUN, 10., 12., 15., 20.])
        dv = np.abs(vc_plane(pot, R) - vc_plane(full, R)).max()
        if dv > 1.5:
            raise RuntimeError(f'in-plane rotation curve changed by {dv:.2f} km/s at f = {f}')
        if dv > 0.3:
            print(f'  warning: in-plane v_c differs by up to {dv:.2f} km/s at f = {f}', flush=True)
    return pot


# ---------------- orbit frequencies including the vertical one ----------------
def _vertical_line(t, X, pad=16, lo=3., hi=400.):
    """Omega_z and theta_z (at t = 0; zero at an upward plane crossing) from the fundamental line of z/r."""
    r = np.linalg.norm(X[..., :3], axis=-1)
    u = X[..., 2]/r
    tt = t - t[0]
    win = np.sin(np.pi*tt/tt[-1])**2; win /= win.sum()
    uu = u - (win*u).sum(1, keepdims=True)
    om = 2*np.pi*np.fft.rfftfreq(pad*len(tt), d=tt[1] - tt[0])
    F = np.abs(np.fft.rfft(uu*win, n=pad*len(tt), axis=1))
    F[:, (om < lo) | (om > hi)] = 0
    k = np.clip(F.argmax(1), 1, F.shape[1] - 2); i = np.arange(len(k))
    a, b, c = (np.log(F[i, k + s] + 1e-300) for s in (-1, 0, 1))
    Oz = om[k] + np.clip(0.5*(a - c)/(a - 2*b + c), -1, 1)*(om[1] - om[0])
    amp = (win*uu*np.exp(-1j*Oz[:, None]*tt[None, :])).sum(1)
    return Oz, np.mod(np.angle(amp) + 0.5*np.pi, 2*np.pi)


def freqs3d(xv, pot, Tint=T_VERT, n_t=N_T, batch=BATCH):
    """Orbit-integrated (Omega_r, Omega_z, Omega_phi) and (theta_r, theta_z, theta_phi), agama order."""
    agama = _agama()
    from functions import _orbit_frequencies
    n = len(xv)
    freq, ang = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    Lz = xv[:, 0]*xv[:, 4] - xv[:, 1]*xv[:, 3]
    for k0 in range(0, n, batch):
        sl = np.arange(k0, min(k0 + batch, n))
        ic = xv[sl] if len(sl) > 1 else np.vstack([xv[sl], xv[sl]])      # agama.orbit needs >= 2 orbits here
        res = agama.orbit(potential=pot, ic=ic, time=Tint, trajsize=n_t, verbose=False)
        t, X = res[0][0], np.stack([q[1] for q in res])[:len(sl)]
        Or, Op, thr, thp = _orbit_frequencies(t, X, sgn=np.sign(Lz[sl]))
        Oz, thz = _vertical_line(t, X)
        freq[sl] = np.column_stack([Or, Oz, Op]); ang[sl] = np.column_stack([thr, thz, thp])
    return freq, ang


# ---------------- sample preparation (once; cached) ----------------
def _rot():
    cs, sn = np.cos(PHI_SUN), np.sin(PHI_SUN)
    return np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])


def _prep_chunk(a):
    """Bar-frame coordinates for one chunk; keep only stars that can enter any of the three samples."""
    idx, ra, dec, dist, pmra, pmdec, rv, plx_sn, rv_err = a
    import astropy.units as u
    from astropy.coordinates import SkyCoord, Galactocentric, CartesianDifferential
    frame = Galactocentric(galcen_distance=np.hypot(R_SUN, Z_SUN)*u.kpc, z_sun=Z_SUN*u.kpc,
                           galcen_v_sun=CartesianDifferential(V_SUN*u.km/u.s))
    g = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, distance=dist*u.kpc, pm_ra_cosdec=pmra*u.mas/u.yr,
                 pm_dec=pmdec*u.mas/u.yr, radial_velocity=rv*u.km/u.s).transform_to(frame)
    x = np.column_stack([-g.x.to_value(u.kpc), g.y.to_value(u.kpc), g.z.to_value(u.kpc),
                         -g.v_x.to_value(u.km/u.s), g.v_y.to_value(u.km/u.s), g.v_z.to_value(u.km/u.s)])
    Rot = _rot()
    xv = np.empty_like(x); xv[:, :3], xv[:, 3:] = x[:, :3] @ Rot.T, x[:, 3:] @ Rot.T
    L = np.cross(xv[:, :3], xv[:, 3:]); Lz, Lm = L[:, 2], np.linalg.norm(L, axis=1)
    dphi = np.degrees(np.angle(np.exp(1j*(np.arctan2(xv[:, 1], xv[:, 0]) - PHI_SUN))))
    tilt = np.degrees(np.arccos(np.clip(Lz/Lm, -1, 1)))
    pA = (Lz > 150) & (Lm < L_MAX)
    pB = (Lz > ONE_LZ[0]) & (Lz < ONE_LZ[1])
    pC = ((Lz > V_LZ[0]) & (Lz < V_LZ[1]) & (tilt > V_TILT) & (dist < V_DMAX) & (np.abs(dphi) < V_DPHI)
          & (plx_sn > V_SN) & (rv_err < V_RVERR))
    k = pA | pB | pC
    return idx[k], xv[k], pA[k], pB[k], pC[k]


def _fid_chunk(xv):
    agama = _agama()
    if 'fid' not in _cache:
        _cache['fid'] = agama.Potential(os.path.join(POTS, 'MWPotentialHunter24_axi.ini'))
        _cache['af'] = agama.ActionFinder(_cache['fid'])
    act = _cache['af'](xv)
    E = 0.5*(xv[:, 3:]**2).sum(1) + _cache['fid'].potential(xv[:, :3])
    return act, E


def _fidD_chunk(xv):
    agama = _agama()
    if 'fid' not in _cache:
        _cache['fid'] = agama.Potential(os.path.join(POTS, 'MWPotentialHunter24_axi.ini'))
    freq, _ = freqs3d(xv, _cache['fid'])
    return freq[:, 0] - freq[:, 1]


def prepare(pool, fn):
    t0 = time.time()
    d = np.load(os.path.join(DATA, 'dr4_full_minimal.npz'))
    cols = {k: d[k] for k in ('ra', 'dec', 'dist', 'pmra', 'pmdec', 'rv', 'plx_sn', 'rv_err')}
    a_ngp, d_ngp = np.radians(192.85948), np.radians(27.12825)
    ra, dec = np.radians(cols['ra'].astype(float)), np.radians(cols['dec'].astype(float))
    b = np.degrees(np.arcsin(np.sin(dec)*np.sin(d_ngp) + np.cos(dec)*np.cos(d_ngp)*np.cos(ra - a_ngp)))
    keep = np.flatnonzero((np.abs(b) > B_MIN) & np.isfinite(cols['dist']) & (cols['dist'] > 0))
    del ra, dec, b
    print(f'{len(keep):,} of {len(cols["dist"]):,} stars at |b| > {B_MIN:.0f}; transforming '
          f'({time.time()-t0:.0f} s)', flush=True)
    order = ('ra', 'dec', 'dist', 'pmra', 'pmdec', 'rv', 'plx_sn', 'rv_err')
    chunks = ((keep[i:i+500_000],) + tuple(cols[k][keep[i:i+500_000]].astype(float) for k in order)
              for i in range(0, len(keep), 500_000))
    res = list(pool.imap(_prep_chunk, chunks))
    idx = np.concatenate([r[0] for r in res]); xv = np.concatenate([r[1] for r in res])
    pA, pB, pC = (np.concatenate([r[k] for r in res]) for k in (2, 3, 4))
    del res, cols
    print(f'{len(xv):,} candidates; Hunter+24 actions ({time.time()-t0:.0f} s)', flush=True)
    res = pool.map(_fid_chunk, [xv[i:i+50_000] for i in range(0, len(xv), 50_000)])
    act = np.concatenate([r[0] for r in res]); E = np.concatenate([r[1] for r in res])
    mA = pA & (act[:, 2] > 150) & (act[:, 1] < 200)
    mB = pB & (E > ONE_E[0]) & (E < ONE_E[1])
    iC = np.flatnonzero(pC)
    print(f'{len(iC):,} vertical candidates; integrating in Hunter+24 ({time.time()-t0:.0f} s)', flush=True)
    D = np.concatenate(pool.map(_fidD_chunk, [xv[iC[i:i+2000]] for i in range(0, len(iC), 2000)]))
    mC = np.zeros(len(xv), bool); mC[iC[(D > V_D[0]) & (D < V_D[1])]] = True
    u = mA | mB | mC
    np.savez(fn, xv=xv[u], idx=idx[u], mA=mA[u], mB=mB[u], mC=mC[u])
    print(f'sample saved: standard {mA.sum():,} (note: 633,846), 1:1 list {mB.sum():,} (24,573), '
          f'vertical {mC.sum():,} (20,319); {time.time()-t0:.0f} s', flush=True)


# ---------------- one potential ----------------
def _locate(A, sumK, grid, centre=None, half=None, nmin=100):
    ok = sumK >= nmin
    if centre is not None:
        if not np.isfinite(centre):
            return np.nan
        ok = ok & (np.abs(grid - centre) <= half)
    y = np.where(ok, A, -np.inf)
    k = int(np.argmax(y))
    if k == 0 or k == len(y) - 1 or not np.isfinite(y[k-1]) or not np.isfinite(y[k+1]):
        return np.nan
    a, b, c = y[k-1:k+2]
    den = a - 2*b + c
    return grid[k] + (0.5*(a - c)/den*(grid[1] - grid[0]) if den != 0 else 0.)


def run_one(job):
    v, d, f, sample_fn, out, nboot, sub = job
    fn = run_name(v, d, f, out)
    if os.path.exists(fn):
        return fn, 0.
    t0 = time.time()
    _agama()
    from functions import (actions_angles_freqs, score, Omega_res, make_kernel, asymmetry_binned, OMEGA_GRID)
    if sample_fn not in _cache:
        s = np.load(sample_fn)
        _cache[sample_fn] = {k: s[k] for k in ('xv', 'mA', 'mB', 'mC')}
    s = _cache[sample_fn]
    xv, n = s['xv'], len(s['xv'])
    iA, iB, iC = (np.flatnonzero(s[k])[::sub] for k in ('mA', 'mB', 'mC'))
    phi = np.arctan2(xv[:, 1], xv[:, 0])
    pot = make_pot3(v, d, f)
    if pot is None:
        return fn, -1.

    _, angA, freqA, _ = actions_angles_freqs(xv[iA], pot, verbose=False, Tint=T_PLANAR, n_t=N_T, batch=BATCH)
    _, angB, freqB, _ = actions_angles_freqs(xv[iB], pot, verbose=False, Lz_min=np.inf,      # integrate all
                                             Tint=T_PLANAR, n_t=N_T, batch=BATCH)
    freqC, angC = freqs3d(xv[iC], pot)
    ThC = -2*angC[:, 0] + 2*angC[:, 1] + 2*(angC[:, 2] - phi[iC])
    SC = np.exp(2j*phi[iC])*np.sin(ThC)
    OmC = freqC[:, 2] - freqC[:, 0] + freqC[:, 1]
    OmC[np.abs(freqC[:, 0] - freqC[:, 1]) < 2] = np.nan            # corotation leakage
    res = [(iA, score(angA, phi[iA], 0), Omega_res(freqA, 0)),
           (iA, score(angA, phi[iA], 1), Omega_res(freqA, 1)),
           (iB, score(angB, phi[iB], 2), Omega_res(freqB, 2)),
           (iC, SC, OmC)]

    kern = make_kernel(OMEGA_GRID, w=1.0)

    def all_peaks(w=None):
        p, cur = np.full(4, np.nan), []
        for k, (ii, S, Om) in enumerate(res):
            A, _, Sig, sK = asymmetry_binned(Om, S, kern, weights=None if w is None else w[ii])
            p[k] = (_locate(A, sK, OMEGA_GRID) if k == 0 else
                    _locate(A, sK, OMEGA_GRID, centre=p[0], half=WINDOW))
            cur.append((A, Sig))
        return p, cur

    peaks, cur = all_peaks()
    rng = np.random.default_rng(int(1000*v + 100*abs(d) + 1e4*f))
    boot = np.array([all_peaks(rng.poisson(1., n).astype(float))[0] for _ in range(nboot)])
    err, cov = np.full(4, np.nan), np.full((4, 4), np.nan)
    good = np.isfinite(peaks) & (np.isfinite(boot).mean(0) >= 0.8)
    for k in np.flatnonzero(good):
        err[k] = 0.5*np.subtract(*np.percentile(boot[np.isfinite(boot[:, k]), k], [84, 16]))
    for a in np.flatnonzero(good):
        for b in np.flatnonzero(good):
            ok = np.isfinite(boot[:, a]) & np.isfinite(boot[:, b])
            cov[a, b] = np.cov(boot[ok, a], boot[ok, b])[0, 1]
    peaks[~good] = np.nan
    Kz = pot.force(np.array([[5., 0., 2.]]))[0, 2]
    dt = time.time() - t0
    np.savez(fn, par=[v, d, f], peaks=peaks, err=err, cov=cov, boot=boot, Kz=Kz,
             A=np.array([c[0] for c in cur]), S=np.array([c[1] for c in cur]), omega=OMEGA_GRID,
             n=[len(iA), len(iB), len(iC)], time=dt)
    return fn, dt


def main():
    test = '--test' in sys.argv
    nproc = int(os.environ.get('NPROC', max(1, (os.cpu_count() or 2) - 1)))
    out = os.path.join(OUT, 'test') if test else OUT
    os.makedirs(out, exist_ok=True)
    sample_fn = os.path.join(OUT, 'sample.npz')
    jobs = design()
    if test:
        jobs = [jobs[0], (V_LEVELS[1], D_LEVELS[1], 1.10)]
    print(f'{nproc} processes; {len(jobs)} potentials', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(nproc) as pool:
        if not os.path.exists(sample_fn):
            prepare(pool, sample_fn)
        args = [(v, d, f, sample_fn, out, 5 if test else N_BOOT, 10 if test else 1) for v, d, f in jobs]
        for i, (fn, dt) in enumerate(pool.imap_unordered(run_one, args), 1):
            if dt < 0:
                print(f'[{i}/{len(jobs)}] {os.path.basename(fn)}: no NFW solution, skipped', flush=True)
                continue
            r = np.load(fn)
            print(f'[{i}/{len(jobs)}] {os.path.basename(fn)}  CR {r["peaks"][0]:.2f}  OLR {r["peaks"][1]:.2f}  '
                  f'1:1 {r["peaks"][2]:.2f}  vert {r["peaks"][3]:.2f}   errors '
                  + ' '.join(f'{e:.2f}' for e in r['err']) + f'   ({float(r["time"]):.0f} s; elapsed '
                  f'{(time.time()-t0)/60:.1f} min)', flush=True)
    print('done. Next: python fit3d_posterior.py' + (' --test' if test else ''))


if __name__ == '__main__':
    main()
