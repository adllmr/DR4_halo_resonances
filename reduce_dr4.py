"""Reduce dr4_rv_ap_actions_poe5.h5 to the columns needed for the resonance analysis.

Per star: quality cuts, parallax-bias correction, inverse-parallax distance, globular-cluster removal,
Galactocentric phase space in the bar frame (GRAVITY 2022 solar parameters), subsampling.
Run repeatedly until it prints ALLDONE (it stops after `budget` seconds and resumes), then run with --combine.
"""
import sys, os, time, glob
import numpy as np, h5py
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric, CartesianDifferential

H5   = os.path.expanduser('~/mnt/DR4_data/dr4_rv_ap_actions_poe5.h5') if not os.path.exists('../DR4_data') else '../DR4_data/dr4_rv_ap_actions_poe5.h5'
OUT  = 'data/_dr4_parts'
GCF  = 'data/GC_catalogue.txt'
CH   = 1048576                                   # rows per chunk (= HDF5 chunk size)

# ---- settings ----
SN_MIN   = 5.        # corrected parallax / error
RUWE_MAX = 1.4
LZ_KEEP  = 1200.     # keep every star with L_z < LZ_KEEP [kpc km/s]
SUB      = 19        # ... and 1 in SUB of the rest (source_id % SUB == 0), with weight SUB
R_sun, z_sun = 8.277, 0.0208                     # GRAVITY Collaboration (2022)
v_sun = [11.1, 251.5, 7.25]                      # (U, v_phi, W); v_phi = Sgr A* PM (Reid & Brunthaler 2020) x R_sun
phi_sun = -np.pi/6                               # Sun 30 deg behind the bar

COLS = ['source_id', 'ra', 'dec', 'parallax', 'parallax_error', 'pmra', 'pmdec', 'radial_velocity',
        'radial_velocity_error', 'ruwe', 'tentative_parallax_bias', 'unreliable_astrometry',
        'phot_g_mean_mag', 'mh_gspspec_calib', 'alphafe_gspspec_calib']

def gc_unit_vectors():
    gc = np.genfromtxt(GCF, names=True, dtype=None, encoding=None)
    ra, de = np.radians(gc['ra']), np.radians(gc['dec'])
    return np.column_stack([np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)]), np.radians(2*gc['rmax']/60.)

def process(d, gcu, gcr):
    plx = d['parallax'] - d['tentative_parallax_bias']
    good = ((d['unreliable_astrometry'] == 0) & (d['ruwe'] < RUWE_MAX) & np.isfinite(d['radial_velocity'])
            & np.isfinite(plx) & (plx/d['parallax_error'] > SN_MIN))
    d = {k: v[good] for k, v in d.items()}; plx = plx[good]
    # globular clusters: within 2 x rmax of any cluster centre (position only)
    ra, de = np.radians(d['ra']), np.radians(d['dec'])
    st = np.column_stack([np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de)])
    in_gc = np.zeros(len(plx), bool)
    for k in range(len(gcr)):
        in_gc |= st @ gcu[k] > np.cos(gcr[k])
    d = {k: v[~in_gc] for k, v in d.items()}; plx = plx[~in_gc]
    dist = 1./plx
    c = SkyCoord(ra=d['ra']*u.deg, dec=d['dec']*u.deg, distance=dist*u.kpc,
                 pm_ra_cosdec=d['pmra']*u.mas/u.yr, pm_dec=d['pmdec']*u.mas/u.yr,
                 radial_velocity=d['radial_velocity'].astype(float)*u.km/u.s)
    g = c.transform_to(Galactocentric(galcen_distance=np.hypot(R_sun, z_sun)*u.kpc, z_sun=z_sun*u.kpc,
                                      galcen_v_sun=CartesianDifferential(v_sun*u.km/u.s)))
    xv = np.column_stack([g.x.to_value(u.kpc), g.y.to_value(u.kpc), g.z.to_value(u.kpc),
                          g.v_x.to_value(u.km/u.s), g.v_y.to_value(u.km/u.s), g.v_z.to_value(u.km/u.s)])
    xv[:, [0, 3]] *= -1                                   # Sun at +R0, prograde L_z > 0
    cs, sn = np.cos(phi_sun), np.sin(phi_sun); Rot = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
    xv[:, :3] = xv[:, :3] @ Rot.T; xv[:, 3:] = xv[:, 3:] @ Rot.T
    Lz = xv[:, 0]*xv[:, 4] - xv[:, 1]*xv[:, 3]
    keep = (Lz < LZ_KEEP) | (d['source_id'] % SUB == 0)
    w = np.where(Lz < LZ_KEEP, 1., float(SUB))
    out = dict(source_id=d['source_id'], ra=d['ra'], dec=d['dec'], parallax=plx, parallax_error=d['parallax_error'],
               pmra=d['pmra'].astype('f4'), pmdec=d['pmdec'].astype('f4'), radial_velocity=d['radial_velocity'],
               radial_velocity_error=d['radial_velocity_error'], ruwe=d['ruwe'], phot_g_mean_mag=d['phot_g_mean_mag'],
               mh=d['mh_gspspec_calib'], alphafe=d['alphafe_gspspec_calib'],
               dist=dist.astype('f4'), xv=xv.astype('f4'), weight=w.astype('f4'))
    return {k: v[keep] for k, v in out.items()}, good.size, good.sum(), in_gc.sum()

def run(budget=140.):
    t0 = time.time(); gcu, gcr = gc_unit_vectors()
    f = h5py.File(H5, 'r'); N = f['source_id'].shape[0]
    for i0 in range(0, N, CH):
        fn = f'{OUT}/p{i0:09d}.npz'
        if os.path.exists(fn): continue
        if time.time() - t0 > budget: print('MORE'); return
        d = {c: f[c][i0:i0+CH] for c in COLS}
        out, n, ngood, ngc = process(d, gcu, gcr)
        np.savez(fn + '.tmp.npz', n_in=n, n_good=ngood, n_gc=ngc, **out); os.rename(fn + '.tmp.npz', fn)
    print('ALLDONE')

def combine(outfile='data/dr4_reduced.npz'):
    parts = sorted(glob.glob(f'{OUT}/p*.npz'))
    keys = [k for k in np.load(parts[0]).files if not k.startswith('n_')]
    res = {k: np.concatenate([np.load(p)[k] for p in parts]) for k in keys}
    stats = np.array([[np.load(p)[k] for k in ('n_in', 'n_good', 'n_gc')] for p in parts]).sum(0)
    np.savez(outfile, **res, R_sun=R_sun, z_sun=z_sun, v_sun=v_sun, phi_sun=phi_sun, LZ_KEEP=LZ_KEEP, SUB=SUB, SN_MIN=SN_MIN)
    print(f'rows in file {stats[0]}, pass quality {stats[1]}, removed near GCs {stats[2]}, kept {len(res["dist"])} '
          f'(weight 1: {(res["weight"] == 1).sum()}, weight {SUB}: {(res["weight"] == SUB).sum()})')

if __name__ == '__main__':
    combine() if '--combine' in sys.argv else run()
