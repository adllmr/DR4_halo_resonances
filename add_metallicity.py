"""Add XP metallicities (Ji et al., Zenodo 10.5281/zenodo.24978461, v0.4A) to data/dr4_full_minimal.npz.

Stage 1 (ids):   recompute the row mask of reduce_dr4_full.py chunk by chunk (same cuts, same order), check each
                 chunk against the existing part, and save the Gaia DR4 source_id of the kept rows (s*.npy).
Stage 2 (match): read the catalogue one row group at a time and match on source_id (m*.npz).
Stage 3 (--combine): append the new arrays to the npz. Rows with no match get NaN (floats), 0 (tier) or False.
New keys: source_id, mh (step 1, adopted), s2_mh (step 2, APOGEE-like scale), s2_mh_tier (1 good, 2 lower, 0 don't
use), flags c_star_clean, phot_variable, wise_used, ebv3d_gt05, xp_matched.
Run `python add_metallicity.py ids` and `... match` until each prints ALLDONE, then `... --combine`.
"""
import sys, os, time, glob, zipfile
import numpy as np, h5py
from reduce_dr4_full import H5, OUT, CH, gc_unit_vectors
PQ = '../DR4_data/gaiadr4_xgb_v0.4A.parquet'
COLS = ['source_id', 'ra', 'dec', 'parallax', 'parallax_error', 'radial_velocity', 'ruwe',
        'tentative_parallax_bias', 'unreliable_astrometry']
NEW = [('mh', 'f4'), ('s2_mh', 'f4'), ('s2_mh_tier', 'i1'), ('c_star_clean', '?'), ('phot_variable', '?'),
       ('wise_used', '?'), ('ebv3d_gt05', '?')]

def ids(budget=140.):
    t0 = time.time(); gcu, gcr = gc_unit_vectors(); f = h5py.File(H5, 'r'); N = f['ra'].shape[0]
    for i0 in range(0, N, CH):
        fn = f'{OUT}/s{i0:09d}.npy'
        if os.path.exists(fn): continue
        if time.time() - t0 > budget: print('MORE', i0, N); return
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
        np.save(fn + '.tmp.npy', d['source_id'][k].astype('i8')); os.rename(fn + '.tmp.npy', fn)
    print('ALLDONE')

def all_ids():
    return np.concatenate([np.load(p) for p in sorted(glob.glob(f'{OUT}/s*.npy'))])

def match(budget=140.):
    import pyarrow.parquet as pq
    t0 = time.time(); sid = all_ids(); assert np.all(np.diff(sid) > 0), 'source_id not sorted'
    pf = pq.ParquetFile(PQ)
    for g in range(pf.metadata.num_row_groups):
        fn = f'{OUT}/m{g:04d}.npz'
        if os.path.exists(fn): continue
        if time.time() - t0 > budget: print('MORE', g, pf.metadata.num_row_groups); return
        st = pf.metadata.row_group(g).column(0).statistics
        j0, j1 = np.searchsorted(sid, [st.min, st.max]); out = dict(idx=np.zeros(0, 'i8'), **{c: np.zeros(0, t) for c, t in NEW})
        if j1 >= j0 and j0 < len(sid):
            t = pf.read_row_group(g, columns=['source_id'] + [c for c, _ in NEW])
            s = t['source_id'].to_numpy(); j = np.searchsorted(sid, s); j[j == len(sid)] = 0; hit = sid[j] == s
            out = dict(idx=j[hit], **{c: t[c].to_numpy(zero_copy_only=False)[hit].astype(ty) for c, ty in NEW})
        np.savez(fn + '.tmp.npz', **out); os.rename(fn + '.tmp.npz', fn)
    print('ALLDONE')

def combine(outfile='data/dr4_full_minimal.npz'):
    sid = all_ids(); n = len(sid)
    with zipfile.ZipFile(outfile) as z:
        names = z.namelist(); assert 'mh.npy' not in names, 'mh already present'
    assert len(np.load(outfile)['rv']) == n, 'row count differs'
    parts = sorted(glob.glob(f'{OUT}/m*.npz')); res = {c: (np.full(n, np.nan, t) if t == 'f4' else np.zeros(n, t)) for c, t in NEW}
    res['xp_matched'] = np.zeros(n, bool); res['source_id'] = sid
    for p in parts:
        d = np.load(p); i = d['idx']; assert not res['xp_matched'][i].any(), 'duplicate match'
        res['xp_matched'][i] = True
        for c, _ in NEW: res[c][i] = d[c]
    with zipfile.ZipFile(outfile, 'a', zipfile.ZIP_STORED, allowZip64=True) as z:
        for c, v in res.items():
            tmp = f'{OUT}/_new_{c}.npy'; np.save(tmp, v); z.write(tmp, c + '.npy')
    Z = np.load(outfile); print('keys', Z.files); print('matched', int(Z['xp_matched'].sum()), 'of', n)

if __name__ == '__main__':
    combine() if '--combine' in sys.argv else match() if 'match' in sys.argv else ids()
