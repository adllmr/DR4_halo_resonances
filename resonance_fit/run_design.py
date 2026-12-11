"""Measure the resonance peaks in every potential of a design.

    python run_design.py                                   # the DR4 data: design_data.json -> results_data/
    python run_design.py --mock                            # the simulation: samples_mock.pkl, design_mock.json -> results_mock/
    python run_design.py --ncores 8
    python run_design.py --only 0                          # one potential, as a test
    python run_design.py --fraction 0.2 --out results_test # quick, noisy test with a fifth of the stars

Each potential is saved to <out>/pNNN.pkl as soon as it finishes, and potentials that already have a file
are skipped, so the run can be stopped and restarted. Nothing outside this folder is read or written.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')      # one thread per worker process
import argparse, json, pickle, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def _work(task):
    """Integrate one chunk of stars in one potential (runs in a worker process)."""
    import rs_model, rs_orbits
    tag, par, xv, f_guess, T, n = task
    if tag not in _cache:
        _cache.clear(); _cache[tag] = rs_model.make(**par)
    return rs_orbits.frequencies_angles(_cache[tag], xv, f_guess, T, n)


def run_potential(pool, data, tag, par, chunk=500):
    S = data['samples']; idx = {k: np.flatnonzero(s['use']) for k, s in S.items()}
    jobs = [(k, j) for k in S for j in range(0, len(idx[k]), chunk)]
    out = pool.map(_work, [(tag, par, S[k]['xv'][idx[k][j:j+chunk]], S[k]['f_guess'][idx[k][j:j+chunk]],
                            S[k]['T'], S[k]['n']) for k, j in jobs], chunksize=1)
    result = {}
    for k in S:
        f = np.full((len(S[k]['xv']), 3), np.nan, 'f4'); a = np.full((len(S[k]['xv']), 3), np.nan, 'f4')
        f[idx[k]] = np.concatenate([o[0] for o, (kk, j) in zip(out, jobs) if kk == k])
        a[idx[k]] = np.concatenate([o[1] for o, (kk, j) in zip(out, jobs) if kk == k])
        result[k] = (f, a)
    return result


def run(mock=False, design=None, out=None, ncores=None, only=None, fraction=1.0, samples=None):
    """Run every potential in a design (callable from a notebook). Finished potentials are skipped.
    mock=True uses the simulation (samples_mock.pkl, design_mock.json, results_mock/) instead of the DR4 data.
    fraction < 1 uses a random subset of the stars (for quick tests only)."""
    import rs_model, rs_orbits
    tag = 'mock' if mock else 'data'
    design = design or os.path.join(HERE, 'design_%s.json' % tag)
    out = out or os.path.join(HERE, 'results_%s' % tag)
    samples = samples or os.path.join(HERE, 'samples_mock.pkl' if mock else 'samples.pkl')
    ncores = ncores or max(1, mp.cpu_count() - 2)
    os.makedirs(out, exist_ok=True)
    if isinstance(design, str):
        design = json.load(open(design))
    data = pickle.load(open(samples, 'rb'))
    if fraction < 1:
        rng = np.random.default_rng(0)
        for s in data['samples'].values():
            s['use'] = s['use'] & (rng.random(len(s['xv'])) < fraction)
    todo = [i for i in (only if only else range(len(design))) if not os.path.exists(os.path.join(out, 'p%03d.pkl' % i))]
    print('%d potentials in the design, %d to run, %d processes' % (len(design), len(todo), ncores), flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(ncores) as pool:
        for m, i in enumerate(todo):
            par = design[i]; t1 = time.time()
            try:
                rs_model.make(**par)
            except ValueError as e:
                print('p%03d skipped: %s' % (i, e), flush=True); continue
            result = run_potential(pool, data, 'p%03d' % i, par)
            P = rs_orbits.measure_peaks(data, result)
            tmp = os.path.join(out, 'p%03d.tmp' % i)
            pickle.dump(dict(par=par, peaks=P, names=[p['name'] for p in data['peaks']], result=result), open(tmp, 'wb'), protocol=4)
            os.replace(tmp, os.path.join(out, 'p%03d.pkl' % i))
            left = (time.time() - t0)/(m + 1)*(len(todo) - m - 1)
            print('p%03d  %s  %.0f s  | peaks %s | about %.0f min left' % (i, ' '.join('%s=%.3g' % kv for kv in par.items()), time.time() - t1,
                  ' '.join('%.1f' % v for v in P[:, 0]), left/60), flush=True)
    print('finished', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mock', action='store_true', help='run the simulation instead of the DR4 data')
    ap.add_argument('--design', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--samples', default=None)
    ap.add_argument('--ncores', type=int, default=None)
    ap.add_argument('--only', type=int, nargs='*', help='indices of design potentials to run (default: all)')
    ap.add_argument('--fraction', type=float, default=1.0, help='use this fraction of the stars (quick tests only)')
    args = ap.parse_args()
    run(args.mock, args.design, args.out, args.ncores, args.only, args.fraction, args.samples)


if __name__ == '__main__':
    main()
