"""Full DR4 RVS sample, minimal columns (no subsampling, no frame transform).

Cuts: unreliable_astrometry == 0, RUWE < 1.4, finite RV, corrected parallax S/N > 5
(parallax - tentative_parallax_bias), globular clusters (2 x rmax, position only) removed.
Columns (float32): ra, dec [deg], dist [kpc] = 1/corrected parallax, rv [km/s], pmra, pmdec [mas/yr], plx_sn.
Run until ALLDONE, then with --combine.
"""
import sys, os, time, glob
import numpy as np, h5py
H5, OUT, GCF, CH = '../DR4_data/dr4_rv_ap_actions_poe5.h5', 'data/_dr4_full_parts', 'data/GC_catalogue.txt', 1048576
COLS = ['ra', 'dec', 'parallax', 'parallax_error', 'pmra', 'pmdec', 'radial_velocity', 'ruwe',
        'tentative_parallax_bias', 'unreliable_astrometry']
KEYS = ['ra', 'dec', 'dist', 'rv', 'pmra', 'pmdec', 'plx_sn']

def gc_unit_vectors():
    gc = np.genfromtxt(GCF, names=True, dtype=None, encoding=None)
    ra, de = np.radians(gc['ra']), np.radians(gc['dec'])
    return np.column_stack([np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)]), np.radians(2*gc['rmax']/60.)

def run(budget=140.):
    t0 = time.time(); gcu, gcr = gc_unit_vectors(); f = h5py.File(H5, 'r'); N = f['ra'].shape[0]
    for i0 in range(0, N, CH):
        fn = f'{OUT}/p{i0:09d}.npz'
        if os.path.exists(fn): continue
        if time.time() - t0 > budget: print('MORE'); return
        d = {c: f[c][i0:i0+CH] for c in COLS}
        plx = d['parallax'] - d['tentative_parallax_bias']; sn = plx/d['parallax_error']
        ok = (d['unreliable_astrometry'] == 0) & (d['ruwe'] < 1.4) & np.isfinite(d['radial_velocity']) & np.isfinite(plx) & (sn > 5)
        ra, de = np.radians(d['ra']), np.radians(d['dec'])
        st = np.column_stack([np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)])
        in_gc = np.zeros(len(ra), bool)
        for k in range(len(gcr)):
            in_gc |= st @ gcu[k] > np.cos(gcr[k])
        k = ok & ~in_gc
        out = dict(ra=d['ra'][k], dec=d['dec'][k], dist=1./plx[k], rv=d['radial_velocity'][k],
                   pmra=d['pmra'][k], pmdec=d['pmdec'][k], plx_sn=sn[k])
        np.savez(fn + '.tmp.npz', n_ok=ok.sum(), n_gc=(ok & in_gc).sum(), **{c: v.astype('f4') for c, v in out.items()})
        os.rename(fn + '.tmp.npz', fn)
    print('ALLDONE')

def combine(outfile='data/dr4_full_minimal.npz'):
    parts = sorted(glob.glob(f'{OUT}/p*.npz'))
    res = {c: np.concatenate([np.load(p)[c] for p in parts]) for c in KEYS}
    n_ok, n_gc = (sum(int(np.load(p)[k]) for p in parts) for k in ('n_ok', 'n_gc'))
    np.savez(outfile, **res)
    print(f'pass quality {n_ok}, removed near GCs {n_gc}, saved {len(res["dist"])} stars')

if __name__ == '__main__':
    combine() if '--combine' in sys.argv else run()
