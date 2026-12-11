# Resonance fit (halo-only model)

Self-contained: nothing here imports from, or writes to, the rest of the project. It replaces the earlier
`response_surface/` folder (six-parameter model with a free disc), which is now obsolete and can be deleted.

## Model
- **Baryons fixed** to the Hunter et al. (2024) potential as implemented in Agama
  (`example_mw_potential_hunter24.py`), axisymmetrised: bar, nuclear components, thin and thick stellar discs,
  HI and H2 gas discs (`hunter24_baryons_axi.ini`).
- **Halo:** spherical NFW multiplied by exp[-(r/r_t)^2].
- **Three free parameters:** `V0` = v_c(R0 = 8.277 kpc), `V20` = v_c(20 kpc), `x` = 20 kpc / r_t
  (x = 0 is no truncation, x = 1 is r_t = 20 kpc, x = 1.7 is r_t = 11.8 kpc). Sampled ranges: V0 218-248,
  V20 198-230, x 0-1.7. Not every combination has a halo solution (a strongly truncated halo cannot keep
  v_c(20 kpc) high); the allowed region is tabulated in `validity.npz`.
- **Fitted peaks (six, planar):** corotation at low L_z (100-350, 350-600) and high L_z (800-1700), the OLR
  (L_z < 300, > 300), the 1:1. The vertical resonance and tilted corotation are measured in every potential
  but only used as cross-checks.
- **Prior:** v_c(R0) = 233 +- 4 km/s for the data (229 +- 6 for the simulation).

## Files
| File | What it is |
|---|---|
| `run_design.py` | Orbit integrations and peak measurement, one potential at a time (`run(...)`) |
| `fit_surface.py` | Quadratic response surface per peak, posterior sampling, plots (`fit(...)`, `corner(...)`, `rotation_curve(...)`) |
| `rs_model.py` | The potential family (`make(V0, V20, x)`) |
| `rs_orbits.py` | Orbit-integrated frequencies and angles; the peak finder |
| `resonance_fit.ipynb` | The whole workflow as a notebook |
| `samples.pkl` | DR4 star samples (53,700 stars), peak definitions, bootstrap weights |
| `samples_mock.pkl` | The same samples cut from simulation snapshot 10, every star in each box (73,841 stars) |
| `design_data.json`, `design_mock.json` | 40 potentials each |
| `mock_truth.json` | True Omega_b (30.15), v_c(R0), v_c(20 kpc) and rotation curve of the simulation |
| `hunter24_baryons_axi.ini`, `validity.npz` | Fixed baryons; region where a halo solution exists |

Needs `numpy`, `scipy`, `matplotlib`, `agama`.

## Command line
```
python run_design.py            # DR4: 40 potentials -> results_data/   (about 14 core-minutes each)
python fit_surface.py           # -> fit_output_data/

python run_design.py --mock     # simulation: 40 potentials -> results_mock/   (about 20 core-minutes each)
python fit_surface.py --mock    # -> fit_output_mock/, true values overlaid
```
On 14 cores each orbit run is roughly a minute per potential, so 40-45 minutes for the data and about half an
hour for the simulation. The fit takes under a minute. Runs can be interrupted and restarted.
Options: `--ncores N`, `--only 0` (one potential, as a test), `--fraction 0.2` (a fifth of the stars, quick and
noisy), `--vc-prior MEAN SIGMA`, `--no-vc-prior`, `--all-peaks`.

## Output of the fit
- `summary.txt`: v_c(R0), v_c(20 kpc), 20/r_t, Omega_b with errors and 95% ranges (flagged where a parameter
  runs into the edge of its sampled range); derived v_c(R0)/Omega_b, v_c(15) - v_c(R0), v_c at 15, 18, 25 and
  30 kpc; the limit on r_t; a multi-start check; and where the cross-check peaks fall relative to Omega_b.
- `surface_check.txt`: per peak, how many potentials it was reliably measured in and the cross-validated error
  of its surface.
- `corner.pdf`, `rotation_curve.pdf` (with the Ou+24 and Jiao+23 Jeans points, or the true curve for the mock).
- `chain.npz`: posterior samples and their rotation curves.

## Notes
- The simulation's true potential has an Einasto halo, so it is close to but not exactly inside the fitted
  NFW family (the baryons are identical).
- In the simulation the well-measured peaks lie 0.4-1.1 km/s/kpc below the true pattern speed in the true
  potential (the bar is decelerating), so Omega_b is expected to come out low by about that much.
