"""Add rv_err (radial_velocity_error, km/s) to data/dr4_full_minimal.npz.

Recomputes the row mask of reduce_dr4_full.py chunk by chunk (same cuts, same order), saves the RV errors of the
kept rows to data/_dr4_full_parts/e*.npy, checks each against the existing part, then appends rv_err to the npz.
Run until ALLDONE, then with --combine.
"""
import sys, os, time, glob, zipfile
import numpy as np, h5py
from reduce_dr4_full import H5, OUT, CH, gc_unit_vectors
COLS = ['ra', 'dec', 'parallax', 'parallax_error', 'radial_velocity', 'radial_velocity_error', 'ruwe',
        'tentative_parallax_bias', 'unreliable_astrometry']

def run(budget=1e9):
    t0 = time.time(); gcu, gcr = gc_unit_vectors(); f = h5py.File(H5, 'r'); N = f['ra'].shape[0]
    for i0 in range(0, N, CH):
        fn = f'{OUT}/e{i0:09d}.npy'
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
        p = np.load(f'{OUT}/p{i0:09d}.npz')
        assert np.array_equal(p['rv'], d['radial_velocity'][k].astype('f4')), f'row mismatch in chunk {i0}'
        np.save(fn + '.tmp.npy', d['radial_velocity_error'][k].astype('f4')); os.rename(fn + '.tmp.npy', fn)
        print(i0, k.sum(), flush=True)
    print('ALLDONE')

def combine(outfile='data/dr4_full_minimal.npz'):
    parts = sorted(glob.glob(f'{OUT}/e*.npy')); e = np.concatenate([np.load(p) for p in parts])
    with zipfile.ZipFile(outfile) as z:
        assert 'rv_err.npy' not in z.namelist(), 'rv_err already present'
    n = len(np.load(outfile)['rv']); assert n == len(e), (n, len(e))
    np.save('data/_dr4_full_parts/rv_err.npy', e)
    with zipfile.ZipFile(outfile, 'a', zipfile.ZIP_STORED, allowZip64=True) as z:
        z.write('data/_dr4_full_parts/rv_err.npy', 'rv_err.npy')
    Z = np.load(outfile); print('keys', Z.files, 'N', len(Z['rv_err']), 'median rv_err %.2f' % np.nanmedian(Z['rv_err']), 'NaN', int(np.isnan(Z['rv_err']).sum()))

if __name__ == '__main__':
    combine() if '--combine' in sys.argv else run()
