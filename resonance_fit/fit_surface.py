"""Fit a response surface to the measured resonance peaks and sample the posterior.

    python fit_surface.py                    # DR4 data: results_data/ -> fit_output_data/, prior v_c(R0) = 233 +- 4 km/s
    python fit_surface.py --mock             # simulation: results_mock/ -> fit_output_mock/, prior 229 +- 6, truth overlaid
    python fit_surface.py --vc-prior 229 6
    python fit_surface.py --no-vc-prior
    python fit_surface.py --all-peaks        # also fit the vertical resonance and tilted corotation

Writes summary.txt, surface_check.txt, chain.npz, corner.pdf, rotation_curve.pdf.

Model: three halo parameters theta = (v_c(R0), v_c(20 kpc), 20 kpc / r_t); baryons fixed (see rs_model.py).
Every peak k has position w_k(theta) = quadratic in theta, fitted to the positions measured in the design
potentials. The likelihood asks that all w_k(theta) equal one pattern speed Omega_b, which is marginalised.
"""
import os, glob, json, argparse, pickle
import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = ['V0', 'V20', 'x']
LABELS = ['v_c(R0) [km/s]', 'v_c(20 kpc) [km/s]', '20 kpc / r_t', 'Omega_b [km/s/kpc]']
LO, HI = np.array([218., 198., 0.]), np.array([248., 230., 1.7])        # sampled ranges
PLANAR_ONLY = ('vertical', 'CR tilted')      # peaks left out of the main fit (kept as cross-checks)
OU24 = np.array([[6.3,231.1,1.3],[6.8,230.9,1.0],[7.3,232.9,1.1],[7.9,234.1,0.6],[8.2,232.8,0.6],[8.7,231.3,0.5],[9.2,230.5,0.4],[9.7,229.2,0.5],[10.2,229.4,0.2],[10.7,228.0,0.5],[11.2,227.1,0.4],[11.7,227.2,0.4],[12.2,226.9,0.4],[12.7,225.6,0.6],[13.2,225.0,0.7],[13.7,222.8,0.7],[14.2,222.1,1.0],[14.7,220.1,0.6],[15.2,218.2,1.1],[15.7,221.2,1.1],[16.2,218.3,2.2],[16.8,217.1,1.4],[17.2,219.6,1.8],[17.8,215.5,2.0],[18.2,214.6,2.2],[18.7,210.9,1.4],[19.2,208.5,2.2],[19.7,206.0,1.2],[20.2,203.0,1.6],[20.7,195.2,2.6],[21.2,200.2,2.8],[21.7,201.1,2.7],[22.3,196.8,4.8],[22.7,218.6,14.9],[23.4,192.5,4.2],[25.0,191.5,6.4],[27.3,173.0,15.8]])
JIAO23 = np.array([[9.5,221.8,3.2],[10.5,223.3,3.0],[11.5,220.7,3.5],[12.5,222.9,3.2],[13.5,224.2,3.5],[14.5,221.6,4.2],[15.5,218.8,4.8],[16.5,216.4,5.0],[17.5,213.5,6.1],[18.5,209.2,4.4],[19.5,206.2,4.6],[20.5,202.5,4.4],[21.5,197.6,4.6],[22.5,197.0,3.8],[23.5,191.6,13.0],[24.5,187.1,8.1],[25.5,181.4,19.6],[26.5,175.7,24.7]])


# ---------------------------------------------------------------- data
def load_points(results_dir):
    pts, names = [], None
    for fn in sorted(glob.glob(os.path.join(results_dir, 'p???.pkl'))):
        d = pickle.load(open(fn, 'rb')); names = d['names']
        pts.append((os.path.basename(fn)[:-4], d['par'], np.asarray(d['peaks'], float)))
    if not pts:
        raise IOError('no results found in %s: run run_design.py first' % results_dir)
    TH = np.array([[p[q] for q in PARAMS] for _, p, _ in pts])
    Y = np.array([P for _, _, P in pts])                       # (n_points, n_peaks, 1 + n_boot)
    return [t for t, _, _ in pts], names, TH, Y


_valid = None
def valid(th):
    """True where an NFW halo exists for these parameters (boundary tabulated in validity.npz)."""
    global _valid
    if _valid is None:
        v = np.load(os.path.join(HERE, 'validity.npz'))
        _valid = RegularGridInterpolator((v['V0'], v['x']), v['V20max'], bounds_error=False, fill_value=None)
    return th[1] <= float(_valid([[th[0], th[2]]])[0])


# ---------------------------------------------------------------- surface
class Surface:
    """Quadratic response surface for each peak (and each bootstrap replicate)."""
    def __init__(self, TH, Y, lo=LO, hi=HI, ridge=1e-3):
        self.lo, self.hi = lo, hi; self.cen, self.scl = 0.5*(lo + hi), 0.5*(hi - lo); self.ridge = ridge
        self.TH = TH; self.Y = np.nan_to_num(Y, nan=0.)
        self.sig = np.nanstd(Y[:, :, 1:], axis=2)
        found = np.isfinite(Y[:, :, 1:]).mean(2) > 0.95
        y = Y[:, :, 0]
        # a peak measurement is used only where the peak is reliably found
        self.good = found & np.isfinite(y) & (self.sig <= np.maximum(2.5*np.nanmedian(self.sig, 0), 1.5)) & (y > 18.6) & (y < 44.4)
        for _ in range(3):                                     # reject gross outliers from the cross-validation
            cv = self.cross_validate()
            for i in range(Y.shape[1]):
                r = cv[self.good[:, i], i]; rob = 1.4826*np.nanmedian(abs(r - np.nanmedian(r)))
                self.good[:, i] &= ~(abs(cv[:, i]) > 4*max(rob, 0.05))
        self.cv = self.cross_validate()
        self.emu_err = np.array([np.sqrt(np.nanmean(self.cv[self.good[:, i], i]**2)) for i in range(Y.shape[1])])
        self.coef = np.array([self._solve(np.flatnonzero(self.good[:, i]), i, all_boot=True) for i in range(Y.shape[1])])

    def features(self, TH):
        u = (np.atleast_2d(TH) - self.cen)/self.scl; n = u.shape[1]
        return np.array([np.ones(len(u))] + [u[:, i] for i in range(n)] + [u[:, i]*u[:, j] for i in range(n) for j in range(i, n)]).T

    def _solve(self, rows, i, all_boot=False):
        A = self.features(self.TH[rows]); w = 1/np.maximum(self.sig[rows, i], 0.15); Aw = A*w[:, None]
        reg = self.ridge*np.eye(A.shape[1]); reg[0, 0] = 0
        y = self.Y[rows, i, :] if all_boot else self.Y[rows, i, :1]
        return np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ (y*w[:, None])).T

    def cross_validate(self, k=10, seed=0):
        out = np.full(self.Y.shape[:2], np.nan)
        for i in range(self.Y.shape[1]):
            idx = np.random.default_rng(seed).permutation(np.flatnonzero(self.good[:, i]))
            for f in range(min(k, len(idx))):
                te = idx[f::k]; tr = np.setdiff1d(idx, te)
                out[te, i] = self.Y[te, i, 0] - self.features(self.TH[te]) @ self._solve(tr, i)[0]
        return out

    def predict(self, th):                                     # (n_peaks, 1 + n_boot)
        return np.einsum('f,ibf->ib', self.features(th)[0], self.coef)

    def table(self, names, used=None):
        rows = ['%-24s %9s %10s %16s %8s' % ('peak', 'used', 'CV rms', 'median boot err', 'in fit')]
        for i, nm in enumerate(names):
            rows.append('%-24s %4d/%-4d %10.2f %16.2f %8s' % (nm, self.good[:, i].sum(), len(self.TH), self.emu_err[i],
                        np.median(self.sig[self.good[:, i], i]), '' if used is None else ('yes' if i in used else 'no')))
        return '\n'.join(rows)


# ---------------------------------------------------------------- posterior
class Posterior:
    def __init__(self, surf, use, vc_prior=(233., 4.)):
        self.s, self.use, self.vc_prior = surf, np.asarray(use), vc_prior; self.one = np.ones(len(use)); self.Ci = None

    def set_covariance(self, th):
        p = self.s.predict(th)[self.use]; self.Ci = np.linalg.inv(np.cov(p[:, 1:]) + np.diag(self.s.emu_err[self.use]**2))

    def chi2(self, th):
        p = self.s.predict(th)[self.use, 0]; q = self.one @ self.Ci @ self.one; mu = (self.one @ self.Ci @ p)/q; r = p - mu
        return r @ self.Ci @ r, mu, 1/np.sqrt(q)               # chi2, Omega_b and its error at this potential

    def lnp(self, th):
        if (th < self.s.lo).any() or (th > self.s.hi).any() or not valid(th):
            return -np.inf
        l = -0.5*self.chi2(th)[0]
        if self.vc_prior: l -= 0.5*((th[0] - self.vc_prior[0])/self.vc_prior[1])**2
        return l

    def best(self, n=16, seed=5):
        rng = np.random.default_rng(seed); lo, hi, scl = self.s.lo, self.s.hi, self.s.scl; out = []
        while len(out) < n:
            st = lo + (hi - lo)*rng.random(len(lo))
            if not valid(st): continue
            f = lambda t: (-self.lnp(np.clip(t, lo, hi)) if valid(np.clip(t, lo, hi)) else 1e6) + 1e3*(((t - np.clip(t, lo, hi))/scl)**2).sum()
            r = minimize(f, st, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-4, maxiter=6000, maxfev=6000))
            out.append((r.fun, np.clip(r.x, lo, hi)))
        return min(out, key=lambda o: o[0]), out

    def sample(self, th0, n=120000, burn=30000, seed=1):
        rng = np.random.default_rng(seed); nd = len(th0); th = th0.copy(); l = self.lnp(th); ch = []; L = None
        for it in range(n):
            if it in (6000, 20000):
                L = 2.4/np.sqrt(nd)*np.linalg.cholesky(np.cov(np.array(ch)[1500:, :nd].T) + 1e-10*np.eye(nd))
            prop = th + (L @ rng.normal(size=nd) if L is not None else 0.1*self.s.scl*rng.normal(size=nd)); lp = self.lnp(prop)
            if np.log(rng.random()) < lp - l:
                th, l = prop, lp
            c, mu, sd = self.chi2(th); ch.append(np.r_[th, mu + sd*rng.normal(), c])
        return np.array(ch)[burn:]


# ---------------------------------------------------------------- derived quantities and plots
def rotation_curves(chain, n=300, seed=2, R=np.linspace(3, 30, 82)):
    """Circular-speed curves for a random subset of the posterior samples: returns R, v_c (n x len(R))."""
    import rs_model
    rows = chain[np.random.default_rng(seed).choice(len(chain), min(n, len(chain)), replace=False)]; V = []
    for row in rows:
        try: V.append(rs_model.vcirc(rs_model.make(V0=row[0], V20=row[1], x=max(row[2], 0.)), R))
        except ValueError: pass
    return R, np.array(V)


def corner(chain, fn=None, truth=None, vc_prior=None, lo=LO, hi=HI):
    """Corner plot; truth = optional list of 4 true values (None to skip), drawn in red. Returns the figure."""
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    n = 4; lim = [(lo[i] - 0.04*(hi[i] - lo[i]), hi[i] + 0.04*(hi[i] - lo[i])) for i in range(3)] + [tuple(np.percentile(chain[:, 3], [0.2, 99.8]))]
    fig, ax = plt.subplots(n, n, figsize=(11, 11))
    for i in range(n):
        for j in range(n):
            a = ax[i, j]
            if j > i: a.axis('off'); continue
            a.set_xlim(*lim[j])
            if i == j:
                h, e = np.histogram(chain[:, i], 60, range=lim[i]); h = gaussian_filter(h.astype(float), 1.2); a.plot(0.5*(e[1:] + e[:-1]), h/h.max(), 'C0', lw=2); a.set_ylim(0, 1.12); a.set_yticks([])
                if i == 0 and vc_prior: xx = np.linspace(*lim[0], 200); a.plot(xx, np.exp(-0.5*((xx - vc_prior[0])/vc_prior[1])**2), 'k--', lw=1.2)
                if i == 2:
                    t = a.twiny(); t.set_xlim(*lim[2]); rt = [100, 40, 25, 20, 15, 12]; t.set_xticks([20./r for r in rt]); t.set_xticklabels(['%d' % r for r in rt], fontsize=8); t.set_xlabel('r_t [kpc]', fontsize=9)
            else:
                H, xe, ye = np.histogram2d(chain[:, j], chain[:, i], 45, range=[lim[j], lim[i]]); H = gaussian_filter(H, 1.3)
                s = np.sort(H.ravel())[::-1]; cs = np.cumsum(s)/s.sum(); lv = [s[np.searchsorted(cs, 0.95)], s[np.searchsorted(cs, 0.68)], H.max()]
                X, Y = 0.5*(xe[1:] + xe[:-1]), 0.5*(ye[1:] + ye[:-1])
                a.contourf(X, Y, H.T, levels=lv, colors=['C0', 'C0'], alpha=0.3); a.contourf(X, Y, H.T, levels=lv[1:], colors=['C0'], alpha=0.5); a.set_ylim(*lim[i])
                if i < 3: [a.axhline(b, color='0.6', lw=0.8, ls=':') for b in (lo[i], hi[i])]
                if truth is not None and truth[i] is not None and truth[j] is not None: a.plot(truth[j], truth[i], 'r*', ms=12)
            if j < 3: [a.axvline(b, color='0.6', lw=0.8, ls=':') for b in (lo[j], hi[j])]
            if truth is not None and truth[j] is not None and i == j: a.axvline(truth[j], color='r', lw=1.2)
            if i == n - 1: a.set_xlabel(LABELS[j])
            else: a.set_xticklabels([])
            if j == 0 and i > 0: a.set_ylabel(LABELS[i])
            elif i != j: a.set_yticklabels([])
    fig.subplots_adjust(wspace=0.08, hspace=0.08)
    if fn: fig.savefig(fn, bbox_inches='tight')
    return fig


def rotation_curve(chain, fn=None, truth=None, jeans=True, n=300):
    """Rotation-curve band; truth = optional (R, v_c) of the true potential. Returns (figure, R, v_c samples)."""
    import matplotlib.pyplot as plt
    R, V = rotation_curves(chain, n); b = np.percentile(V, [2.5, 16, 50, 84, 97.5], axis=0)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.fill_between(R, b[0], b[4], color='C0', alpha=0.15, lw=0); ax.fill_between(R, b[1], b[3], color='C0', alpha=0.35, lw=0, label='resonances (68% and 95%)'); ax.plot(R, b[2], 'C0', lw=2)
    if truth is not None: ax.plot(truth[0], truth[1], 'r-', lw=2, label='true potential')
    for T, mk, nm in ((OU24, 's', 'Ou+24 (Jeans)'), (JIAO23, '^', 'Jiao+23 (Jeans)')) if jeans else ():
        ax.errorbar(T[:, 0], T[:, 1], yerr=T[:, 2], fmt=mk, ms=5, color='0.35', mfc='w', lw=1, label=nm)
    ax.set_xlim(3, 30); ax.set_ylim(160, 250); ax.set_xlabel('R [kpc]'); ax.set_ylabel('v_c [km/s]'); ax.legend(frameon=False, loc='lower left')
    if fn: fig.savefig(fn, bbox_inches='tight')
    return fig, R, V


# ---------------------------------------------------------------- main
def fit(results_dir=None, mock=False, vc_prior='default', exclude=PLANAR_ONLY, n_steps=120000, verbose=True):
    """Fit the surfaces and sample the posterior.

    mock       use results_mock/ (the simulation) instead of results_data/
    vc_prior   (mean, sigma) on v_c(R0) in km/s, or None; default (233, 4) for the data, (229, 6) for the mock
    exclude    peaks whose names start with these strings are not fitted (default: vertical resonance and tilted
               corotation, leaving six planar peaks); exclude=() fits every peak
    Returns a dict: chain (columns V0, V20, x, Omega_b, chi2), surface, posterior, names, used, summary (text),
    R and vc (rotation curves of posterior samples).
    """
    results_dir = results_dir or os.path.join(HERE, 'results_mock' if mock else 'results_data')
    if isinstance(vc_prior, str): vc_prior = (229., 6.) if mock else (233., 4.)
    tags, names, TH, Y = load_points(results_dir)
    used = [i for i, nm in enumerate(names) if not (exclude and nm.startswith(tuple(exclude)))]
    if len(TH) < 20: print('WARNING: only %d potentials for a 10-term surface; results will not be reliable' % len(TH))
    surf = Surface(TH, Y)
    if verbose: print(surf.table(names, used), flush=True)
    post = Posterior(surf, used, vc_prior)
    th = np.array([232., 214., 0.3]); post.set_covariance(th)
    for _ in range(2):
        (f, th), _ = post.best(n=8); post.set_covariance(th)
    (f, th), starts = post.best(n=12)
    chain = post.sample(th, n=n_steps)
    R, V = rotation_curves(chain)
    q = lambda a: (np.mean(a), np.std(a), *np.percentile(a, [2.5, 97.5]))
    vat = lambda r: V[:, np.argmin(abs(R - r))]
    L = ['%d potentials from %s; %d peaks fitted: %s' % (len(tags), results_dir, len(used), ', '.join(names[i] for i in used)),
         'prior on v_c(R0): %s' % (vc_prior,), '', '%-28s %9s %8s %22s' % ('quantity', 'mean', 'sd', '95% range')]
    for i, lab in enumerate(LABELS):
        m = q(chain[:, i]); edge = '   <- reaches edge of sampled range' if i < 3 and (m[2] < LO[i] + 0.05*(HI[i] - LO[i]) or m[3] > HI[i] - 0.05*(HI[i] - LO[i])) else ''
        L.append('%-28s %9.3f %8.3f %10.3f .. %-9.3f%s' % (lab, *m, edge))
    for lab, a in (('v_c(R0)/Omega_b [kpc]', chain[:, 0]/chain[:, 3]), ('v_c(15) - v_c(R0) [km/s]', vat(15) - vat(8.277)), ('v_c(15 kpc) [km/s]', vat(15)),
                   ('v_c(18 kpc) [km/s]', vat(18)), ('v_c(25 kpc) [km/s]', vat(25)), ('v_c(30 kpc) [km/s]', vat(30))):
        L.append('%-28s %9.3f %8.3f %10.3f .. %-9.3f' % (lab, *q(a)))
    x95 = np.percentile(chain[:, 2], 95)
    L.append('truncation: 20/r_t < %.2f, i.e. r_t > %.1f kpc (95%%); r_t < 20 kpc in %.0f%% of the posterior (flat prior alone: %.0f%%)' % (x95, 20/x95, 100*(chain[:, 2] > 1).mean(), 100*(HI[2] - 1)/HI[2]))
    L.append('multi-start check: %d of %d random starts end within 0.5 of the best -ln(posterior)' % (sum(o[0] < f + 0.5 for o in starts), len(starts)))
    sub = chain[np.random.default_rng(3).choice(len(chain), 400, replace=False)]
    cross = [i for i in range(len(names)) if i not in used]
    if cross:
        L += ['', 'cross-check peaks (not fitted): predicted position minus Omega_b over the posterior']
        for i in cross:
            d = np.array([surf.predict(r[:3])[i, 0] - r[3] for r in sub]); e = np.mean([surf.predict(r[:3])[i, 1:].std() for r in sub[:40]])
            L.append('  %-24s %+6.2f +- %.2f   (measurement error %.2f)' % (names[i], d.mean(), d.std(), e))
    summary = '\n'.join(L)
    if verbose: print('\n' + summary)
    return dict(chain=chain, surface=surf, posterior=post, names=names, used=used, tags=tags, summary=summary, R=R, vc=V, vc_prior=vc_prior)


def main():
    import matplotlib; matplotlib.use('Agg')
    ap = argparse.ArgumentParser()
    ap.add_argument('--mock', action='store_true', help='fit the simulation (results_mock/) and overlay the true values')
    ap.add_argument('--results', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--vc-prior', type=float, nargs=2, default=None, metavar=('MEAN', 'SIGMA'))
    ap.add_argument('--no-vc-prior', action='store_true')
    ap.add_argument('--all-peaks', action='store_true', help='also fit the vertical resonance and tilted corotation')
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, 'fit_output_mock' if args.mock else 'fit_output_data'); os.makedirs(out, exist_ok=True)
    prior = None if args.no_vc_prior else (tuple(args.vc_prior) if args.vc_prior else 'default')
    r = fit(args.results, args.mock, prior, () if args.all_peaks else PLANAR_ONLY)
    truth = json.load(open(os.path.join(HERE, 'mock_truth.json'))) if args.mock else None
    open(os.path.join(out, 'summary.txt'), 'w').write(r['summary'] + '\n')
    open(os.path.join(out, 'surface_check.txt'), 'w').write(r['surface'].table(r['names'], r['used']) + '\n')
    np.savez(os.path.join(out, 'chain.npz'), chain=r['chain'][::10], columns=PARAMS + ['Omega_b', 'chi2'], R=r['R'], vc=r['vc'])
    corner(r['chain'][::10], os.path.join(out, 'corner.pdf'), truth=[truth['V0'], truth['V20'], None, truth['Omega_b']] if truth else None, vc_prior=r['vc_prior'])
    rotation_curve(r['chain'], os.path.join(out, 'rotation_curve.pdf'), truth=(truth['R'], truth['vc']) if truth else None, jeans=not args.mock)
    print('\nwritten to', out)


if __name__ == '__main__':
    main()
