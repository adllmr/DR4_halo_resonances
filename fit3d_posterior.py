#!/usr/bin/env python3
"""Posterior on (v_c(R0), Delta v_c, f, Omega_b) from the runs written by fit3d_run.py.

ln L = -1/2 sum_k [omega_k(theta) + delta_k - Omega_b]^2 / sigma_k^2 - sum_k ln sigma_k,
Omega_b marginalised analytically (flat prior), Gaussian prior on v_c(R0), flat priors on Delta v_c and f
inside the design box. omega_k: quadratic emulator in the three parameters; ln sigma_k: linear.

    python fit3d_posterior.py            # uses data/fit3d/run_*.npz
    python fit3d_posterior.py --test     # uses data/fit3d/test/ (only checks that the files read)
"""
import os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'fit3d')
NAMES = ['CR', 'OLR', '1:1', 'vertical']

VC_PRIOR = (233., 4.)                       # km/s
DELTA_MAIN = np.array([0., 0., 0., 0.30])   # calibration offsets: Omega_b = omega_k + delta_k
N_FINE = 61


def load(out):
    P, W, E, C = [], [], [], []
    for fn in sorted(glob.glob(os.path.join(out, 'run_*.npz'))):
        r = np.load(fn)
        P.append(r['par']); W.append(r['peaks']); E.append(r['err']); C.append(r['cov'])
    return np.array(P), np.array(W), np.array(E), np.array(C)


def basis(X, order=2):
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    cols = [np.ones_like(x), x, y, z]
    if order == 2:
        cols += [x*x, y*y, z*z, x*y, x*z, y*z]
    return np.stack(cols, -1)


def main():
    out = os.path.join(OUT, 'test') if '--test' in sys.argv else OUT
    P, W, E, C = load(out)
    print(f'{len(P)} potentials read from {out}')
    if len(P) < 5:
        print('too few potentials for an emulator; peaks:\n', np.column_stack([P, W])); return
    lo, hi = P.min(0), P.max(0)
    mid, half = 0.5*(lo + hi), np.where(hi > lo, 0.5*(hi - lo), 1.)
    X = (P - mid)/half

    # emulators
    coef, lcoef, rms = [], [], []
    for k in range(4):
        ok = np.isfinite(W[:, k]) & np.isfinite(E[:, k]) & (E[:, k] > 0)
        order = 2 if ok.sum() >= 12 else 1
        if order == 1:
            print(f'  {NAMES[k]}: only {ok.sum()} usable potentials, linear emulator')
        B = basis(X[ok], order); w = 1/np.maximum(E[ok, k], 0.05)
        c = np.linalg.lstsq(B*w[:, None], W[ok, k]*w, rcond=None)[0]
        c = np.concatenate([c, np.zeros(10 - len(c))])
        lc = np.linalg.lstsq(basis(X[ok], 1), np.log(E[ok, k]), rcond=None)[0]
        coef.append(c); lcoef.append(lc)
        rms.append(np.sqrt(np.mean((basis(X[ok], 2) @ c - W[ok, k])**2)))
        print(f'  {NAMES[k]:8s}: {ok.sum()} potentials, emulator rms {rms[-1]:.3f}, median peak error '
              f'{np.median(E[ok, k]):.2f}; d(peak)/d(v_c, Delta, f) at centre = '
              f'{c[1]/half[0]:+.3f} per km/s, {c[2]/half[1]:+.3f} per km/s, {c[3]/half[2]:+.2f} per unit f')
    coef, lcoef = np.array(coef), np.array(lcoef)

    # bootstrap correlation between peaks (median over potentials)
    with np.errstate(invalid='ignore', divide='ignore'):
        corr = np.nanmedian(C/(E[:, :, None]*E[:, None, :]), axis=0)
    print('  bootstrap correlation between peaks:\n' + np.array2string(corr, precision=2, suppress_small=True))

    # fine grid
    ax = [np.linspace(lo[i], hi[i], N_FINE) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    XF = (G - mid)/half
    om = basis(XF, 2) @ coef.T                     # (..., 4)
    sig = np.exp(basis(XF, 1) @ lcoef.T)
    sig = np.sqrt(sig**2 + np.array(rms)**2)       # emulator error added in quadrature
    lnprior = -0.5*((G[..., 0] - VC_PRIOR[0])/VC_PRIOR[1])**2

    def posterior(use, delta, label):
        o, s = om[..., use] + delta[use], sig[..., use]
        iw = 1/s**2
        S0, S1, S2 = iw.sum(-1), (iw*o).sum(-1), (iw*o**2).sum(-1)
        lnL = -0.5*(S2 - S1**2/S0) - np.log(s).sum(-1) - 0.5*np.log(S0)
        lp = lnL + lnprior
        p = np.exp(lp - lp.max()); p /= p.sum()
        Ob_hat, Ob_err = S1/S0, 1/np.sqrt(S0)
        rng = np.random.default_rng(1)
        k = rng.choice(p.size, size=200_000, p=p.ravel())
        jit = [rng.uniform(-0.5, 0.5, len(k))*(a[1] - a[0]) for a in ax]
        s3 = [np.clip(G[..., i].ravel()[k] + jit[i], lo[i], hi[i]) for i in range(3)]
        Ob = rng.normal(Ob_hat.ravel()[k], Ob_err.ravel()[k])
        q = lambda a: np.percentile(a, [16, 50, 84])
        fmt = lambda a, n=2: (lambda t: f'{t[1]:.{n}f} +{t[2]-t[1]:.{n}f} -{t[1]-t[0]:.{n}f}')(q(a))
        chi2 = (S2 - S1**2/S0).ravel()[np.argmax(lp)]
        edge = [np.mean((a < lo[i] + 0.05*(hi[i]-lo[i])) | (a > hi[i] - 0.05*(hi[i]-lo[i]))) for i, a in enumerate(s3)]
        print(f'\n{label}\n  v_c(R0) = {fmt(s3[0], 1)}   Delta v_c = {fmt(s3[1], 1)}   v_c(15) = {fmt(s3[0]+s3[1], 1)}'
              f'\n  f = {fmt(s3[2], 3)}   Omega_b = {fmt(Ob)}   chi^2 at maximum = {chi2:.2f}'
              f'\n  corr(f, Omega_b) = {np.corrcoef(s3[2], Ob)[0, 1]:+.2f}   corr(f, Delta) = '
              f'{np.corrcoef(s3[2], s3[1])[0, 1]:+.2f}   corr(v_c, Omega_b) = {np.corrcoef(s3[0], Ob)[0, 1]:+.2f}'
              f'\n  posterior mass within 5% of the box edges (v_c, Delta, f): '
              + ', '.join(f'{e:.2f}' for e in edge))
        return s3, Ob, p

    have_vert = np.isfinite(coef[3]).all() and np.isfinite(W[:, 3]).sum() >= 5
    posterior([0, 1, 2], np.zeros(4), 'Planar peaks only (CR, OLR, 1:1), no offsets: f is not expected to be constrained')
    if not have_vert:
        print('vertical peak not usable'); return
    for dv in (0., 0.45):
        dl = DELTA_MAIN.copy(); dl[3] = dv
        posterior([0, 1, 2, 3], dl, f'Four peaks, vertical offset {dv:+.2f}')
    s3, Ob, p = posterior([0, 1, 2, 3], DELTA_MAIN, f'MAIN: four peaks, vertical offset {DELTA_MAIN[3]:+.2f}')
    np.savez(os.path.join(out, 'posterior_samples.npz'), vc=s3[0], dvc=s3[1], f=s3[2], Omega_b=Ob)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        lab = [r'$v_c(R_0)$', r'$v_c(15)-v_c(R_0)$', 'disc fraction $f$', r'$\Omega_b$']
        S = s3 + [Ob]
        fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
        for a, (i, j) in zip(axs[:3], [(0, 1), (1, 2), (2, 3)]):
            a.hist2d(S[i], S[j], bins=60, cmap='Blues'); a.set_xlabel(lab[i]); a.set_ylabel(lab[j])
        axs[3].hist(Ob, bins=80, histtype='step', density=True); axs[3].set_xlabel(lab[3])
        fig.tight_layout()
        os.makedirs(os.path.join(HERE, 'figs'), exist_ok=True)
        fig.savefig(os.path.join(HERE, 'figs', 'fit3d_posterior.png'), dpi=150)
        print('\nfigure: figs/fit3d_posterior.png; samples: data/fit3d/posterior_samples.npz')
    except Exception as e:
        print('figure skipped:', e)


if __name__ == '__main__':
    main()
