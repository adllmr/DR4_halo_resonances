# Tuning the Milky Way with bar resonances in *Gaia* DR4

Code for Dillamore, Davies & Hunt (2026), *Tuning the Milky Way with bar resonances in Gaia DR4*.

Stars trapped in resonances of the Galactic bar are not spread evenly in orbital phase. This code finds
the orbital frequency at which that unevenness is strongest for each resonance, and uses the requirement
that every resonance must give the same bar pattern speed to constrain the Milky Way's potential.

**Main results**

| Quantity | Value |
|---|---|
| Bar pattern speed, Ω<sub>b</sub> | 30.4 (+1.2, −1.1) km s⁻¹ kpc⁻¹ |
| Circular speed at 20 kpc | 214.9 (+3.4, −3.6) km s⁻¹ |
| Mass within 20 kpc | (2.06 ± 0.07) × 10¹¹ M☉ |

The pattern speed assumes a prior of 234 ± 6 km s⁻¹ on the circular speed at the Sun, and rises by about
1 km s⁻¹ kpc⁻¹ for every 5 km s⁻¹ increase in that speed.

---

## Just want the potential?

The best-fitting (median) axisymmetric potential is in
[`agama_potentials/MWPotentialDillamore26_axi.ini`](agama_potentials/MWPotentialDillamore26_axi.ini).
It needs only [Agama](https://github.com/GalacticDynamics-Oxford/Agama):

```python
import agama
agama.setUnits(length=1, velocity=1, mass=1)          # kpc, km/s, Msun
pot = agama.Potential('agama_potentials/MWPotentialDillamore26_axi.ini')

print(pot.enclosedMass(20.))                           # 2.06e11 Msun
print((-8.277 * pot.force([8.277, 0, 0])[0])**0.5)     # circular speed at the Sun: 233.7 km/s
```

It consists of the baryonic components of Hunter et al. (2024), as implemented in Agama and azimuthally
averaged, plus a spherical Einasto dark matter halo:

ρ(r) = ρ₋₂ exp{ −(2/α) [ (r/r₋₂)^α − 1 ] },  with α = 0.31, r₋₂ = 11.39 kpc, ρ₋₂ = 5.133 × 10⁶ M☉ kpc⁻³.

The file is axisymmetric: it contains no bar. It is meant for actions, frequencies and orbits in the
smooth potential.

---

## What is in this repository

| File | What it does |
|---|---|
| `functions.py` | The method: angles and frequencies from orbit integration, the angle asymmetry function A(ω), peak finding, the potential family, and the fit. |
| `resonance_plotter.ipynb` | Maps of the moving groups in the data and the simulation (Figs 1 and 2). |
| `sim_fit.ipynb` | Tests on mock data from the simulation, and the systematic errors (Figs 3, 4 and 5). |
| `data_fit.ipynb` | The fit to *Gaia* DR4 and all the results (Figs 6–10 and A1). |
| `reduce_dr4_full.py`, `add_rv_err.py` | Build the reduced DR4 file used by the notebooks. |
| `add_metallicity.py`, `update_metallicity.py` | Add metallicities from the Ji et al. (2026) catalogue to that file. |
| `agama_potentials/` | Potential files: the model from this paper, Hunter et al. (2024), McMillan (2017), and others shipped with Agama. |
| `figs/` | The figures of the paper. |

Which notebook makes which figure:

| Figure | File in `figs/` | Notebook |
|---|---|---|
| 1 | `IoM_space.pdf` | `resonance_plotter` |
| 2 | `IoM_space_metallicity.pdf` | `resonance_plotter` |
| 3 | `pattern_speed_peaks.pdf` | `sim_fit` |
| 4 | `wrong_potential.pdf` | `sim_fit` |
| 5 | `sim_constraints.pdf` | `sim_fit` |
| 6 | `dr4_peaks_fiducial.pdf` | `data_fit` |
| 7 | `dr4_potential.pdf` | `data_fit` |
| 8 | `dr4_pattern_speed.pdf` | `data_fit` |
| 9 | `pattern_speed_comparison.pdf` | `data_fit` |
| 10 | `IoM_space_best_fit.pdf` | `data_fit` |
| A1 | `dr4_corner.pdf` | `data_fit` |

---

## Requirements

- Python 3.10 or later
- `numpy`, `scipy`, `matplotlib`, `seaborn`, `astropy`
- [Agama](https://github.com/GalacticDynamics-Oxford/Agama)
- `h5py` and `pyarrow`, only for the scripts that build the reduced data file
- A LaTeX installation, because the notebooks draw figure text with LaTeX. Without one, set
  `plt.rcParams['text.usetex'] = False` in the second cell of each notebook.

---

## Using the method on your own stars

All you need is an array `xv` of Galactocentric positions and velocities, shape (N, 6), and a trial
axisymmetric potential.

```python
import numpy as np, agama
from functions import angles_freqs, find_omega_peak

agama.setUnits(length=1, velocity=1, mass=1)
pot = agama.Potential('agama_potentials/MWPotentialDillamore26_axi.ini')

ang, freq = angles_freqs(xv, pot)              # orbit integration; slow for large samples
phi = np.arctan2(xv[:, 1], xv[:, 0])           # Galactocentric azimuth of each star

omega = np.arange(20, 45.001, 0.05)
peak, peak_err, A, A_lo, A_hi, _, _ = find_omega_peak(
    ang, freq, phi, l=0,                       # l = 0: corotation; 1: outer Lindblad; 2: 1:1
    eta=1,                                     # sign of the group: +1 if its stars move inward, -1 if outward
    omega_grid=omega, window=(24, 38),         # where to look for the peak
    N_bootstrap=100)
```

`peak` is the pattern speed implied by that resonance in that potential, `A` is the angle asymmetry
function on `omega`, and `A_lo`, `A_hi` are its bootstrap band.

Things to know:

- **Coordinates.** The code uses a left-handed Galactocentric frame in which the disc has positive
  L<sub>z</sub>: `x` is the negative of Astropy's Galactocentric `x`. `data_fit.ipynb` (third cell) shows
  the transformation from sky coordinates.
- **Units.** kpc, km s⁻¹ and M☉ throughout; frequencies in km s⁻¹ kpc⁻¹; energies in the figures in
  10⁵ km² s⁻².
- **Select one group at a time.** The statistic is meant for the stars of a single moving group,
  chosen by a range of L<sub>z</sub> and energy, within about 20° of the Sun's Galactocentric azimuth.

The full fit of the potential is a sequence of five functions, used in this order in `data_fit.ipynb`:
`sobol_design` (choose trial potentials), `calc_peaks` (peak of every group in every potential),
`fit_surfaces` (interpolate between potentials), `sample_posterior` (the posterior), and
`rotation_curves` / `enclosed_mass` (derived quantities). Their defaults are the settings of the paper.

---

## Reproducing the paper

### Data

The input files are too large for GitHub and are not tracked. The notebooks expect:

| File | What it is | How to get it |
|---|---|---|
| `data/dr4_full_minimal.npz` | *Gaia* DR4 stars with radial velocities: positions, proper motions, velocities, quality columns, metallicities (59 million rows, 3.2 GB) | Built by `reduce_dr4_full.py`, `add_rv_err.py`, `add_metallicity.py` and `update_metallicity.py` from an HDF5 extract of the *Gaia* DR4 radial-velocity sample and the metallicity catalogue (paths are set at the top of each script) |
| `data/GC_catalogue.txt` | Globular clusters to mask | Vasiliev & Baumgardt (2021) |
| `data/eilers2019_rotcurve.txt` | Rotation-curve points plotted in Fig. 7 | Eilers et al. (2019) |
| `sims/trajs_Hunter_flattened.npy` | The test-particle simulation of a halo with a decelerating bar | See [decelerating_bar_code](https://github.com/adllmr/decelerating_bar_code) |
| `data/peaks_dr4_einasto.npy`, `data/theta_dr4_einasto.npy` | Peaks of the four groups in 40 trial potentials | Written by `data_fit.ipynb` |
| `sims/peaks_mock_einasto.npy`, `sims/theta_mock_einasto.npy`, `sims/systematics_*.npy` | The same for the mock data, and the systematic errors | Written by `sim_fit.ipynb` |

Metallicities are from v0.6A of the catalogue of Ji et al. (2026),
[doi:10.5281/zenodo.24978461](https://doi.org/10.5281/zenodo.24978461).

### Order

1. `reduce_dr4_full.py`, then `add_rv_err.py`, `add_metallicity.py` and `update_metallicity.py`. They work
   through the catalogue in chunks and are run repeatedly until they print `ALLDONE`; the docstring at the
   top of each file gives the exact commands.
2. `sim_fit.ipynb`. Run it before `data_fit.ipynb`, which reads the systematic errors it saves.
3. `data_fit.ipynb`.
4. `resonance_plotter.ipynb`, in any order relative to the others.

### How long it takes

Almost all the time goes on orbit integration. Measuring the peaks in 40 potentials takes roughly two to
three hours per notebook on a multi-core laptop (Agama runs the orbits in parallel). Each notebook saves
the peaks as it goes, and `data_fit.ipynb` has a cell to reload them, so the posterior and the figures
can then be remade in a few minutes.

---

## Citing

If you use this code or the potential, please cite

> Dillamore A. M., Davies E. Y., Hunt J. A. S., 2026, *Tuning the Milky Way with bar resonances in Gaia DR4*

and, for the potential, Hunter et al. (2024, A&A, 692, A216) for the baryonic components and
Vasiliev (2019, MNRAS, 482, 1525) for Agama.

## Contact

Adam Dillamore, a.dillamore@surrey.ac.uk

---

*This README was written by Claude (Anthropic), an AI assistant.*
