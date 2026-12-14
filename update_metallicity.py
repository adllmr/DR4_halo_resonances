"""Replace the XP metallicities in data/dr4_full_minimal.npz with those of a newer catalogue version
(Ji et al., Zenodo 10.5281/zenodo.24978461). Same keys as add_metallicity.py; rows are matched on source_id.

`python update_metallicity.py match`      read the catalogue one row group at a time (repeat until ALLDONE)
`python update_metallicity.py --combine`  write a new npz with the metallicity arrays replaced, check it, swap it in
"""
import sys, os, time, glob, zipfile, shutil
import numpy as np
from add_metallicity import NEW, OUT
PQ = '../DR4_data/gaiadr4_xgb_v0.6A_r4.parquet'
TAG = 'v06A_r4'
NPZ = 'data/dr4_full_minimal.npz'

def match(budget=140.):
    import pyarrow.parquet as pq
    t0 = time.time(); sid = np.load(NPZ)['source_id']; assert np.all(np.diff(sid) > 0), 'source_id not sorted'
    pf = pq.ParquetFile(PQ); ng = pf.metadata.num_row_groups
    for g in range(ng):
        fn = f'{OUT}/{TAG}_m{g:04d}.npz'
        if os.path.exists(fn): continue
        if time.time() - t0 > budget: print('MORE', g, ng); return
        st = pf.metadata.row_group(g).column(0).statistics
        j0, j1 = np.searchsorted(sid, [st.min, st.max]); out = dict(idx=np.zeros(0, 'i8'), **{c: np.zeros(0, t) for c, t in NEW})
        if j1 >= j0 and j0 < len(sid):
            t = pf.read_row_group(g, columns=['source_id'] + [c for c, _ in NEW])
            s = t['source_id'].to_numpy(); j = np.searchsorted(sid, s); j[j == len(sid)] = 0; hit = sid[j] == s
            out = dict(idx=j[hit], **{c: t[c].to_numpy(zero_copy_only=False)[hit].astype(ty) for c, ty in NEW})
        np.savez(fn + '.tmp.npz', **out); os.rename(fn + '.tmp.npz', fn)
    print('ALLDONE')

def combine():
    sid = np.load(NPZ)['source_id']; n = len(sid)
    parts = sorted(glob.glob(f'{OUT}/{TAG}_m*.npz')); assert len(parts) == 300, len(parts)
    res = {c: (np.full(n, np.nan, t) if t == 'f4' else np.zeros(n, t)) for c, t in NEW}; res['xp_matched'] = np.zeros(n, bool)
    for p in parts:
        d = np.load(p); i = d['idx']; assert not res['xp_matched'][i].any(), 'duplicate match'
        res['xp_matched'][i] = True
        for c, _ in NEW: res[c][i] = d[c]
    new = NPZ + '.new'
    with zipfile.ZipFile(NPZ) as zi, zipfile.ZipFile(new, 'w', zipfile.ZIP_STORED, allowZip64=True) as zo:
        for name in zi.namelist():
            if name[:-4] in res: continue
            with zi.open(name) as a, zo.open(name, 'w', force_zip64=True) as b: shutil.copyfileobj(a, b, 1 << 24)
        for c, v in res.items():
            with zo.open(c + '.npy', 'w', force_zip64=True) as b: np.lib.format.write_array(b, v, allow_pickle=False)
    print('written', new, 'matched', int(res['xp_matched'].sum()), 'of', n)

if __name__ == '__main__':
    combine() if '--combine' in sys.argv else match()
