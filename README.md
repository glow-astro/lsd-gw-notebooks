# lsd-gw-notebooks — Lens Stochastic Diffraction

Notebooks reproducing the results of

> **Lens Stochastic Diffraction: A Signature of Compact Objects in
> Gravitational-Wave Data**, Miguel Zumalacárregui,
> [arXiv:2404.17405](https://arxiv.org/abs/2404.17405).

Lens Stochastic Diffraction (LSD) is the Poisson-distributed series of faint
repeated signals that follows a gravitational-wave event when compact objects
(black holes, dense dark-matter halos) along the line of sight produce 
additional lensed images. Its amplitude and time-delay distribution encode 
the mass and abundance of the lenses. This repository computes the LSD 
time-delay density, draws Poisson realizations, and forecasts constraints on 
the compact dark-matter fraction `f_c` for current and future detector networks 
(LVK O4/O5, Einstein Telescope, Cosmic Explorer).

<picture>
  <source srcset="plots/lsd_animation_rho.webp" type="image/webp">
  <img src="plots/lsd_animation_rho.gif"
       alt="Animation: compact lenses appearing along the line of sight, each
            adding a faint delayed repetition of the gravitational-wave signal">
</picture>

*Each compact object near the line of sight (left) deflects part of the
signal, producing a delayed and demagnified copy of the waveform (right),
color-coded by its time delay and arriving in order of alignment.
Standard lensing searches keep only copies loud enough to be detected
individually (green region: counterpart SNR above 6, for a primary signal
detected at SNR 15) — everything fainter is discarded. LSD instead combines
the faint copies: their accumulated amplitude ρ<sub>LSD</sub> (dashed red)
stays below the single-image threshold for any one event, but its power
accumulates across the whole catalogue of detected events.* 

*Note that ρ<sub>LSD</sub> usually converges after the closest few lenses: the main
sensitivity gain comes from collecting counter-images from *every* detected
GW event. The thin gray dashed line is the mean amplitude density of the
lens population, √(dρ²/dt), which composes the number of counter-images per
unit delay (∝ t at low t, then constant) with the amplitude of each one
(constant at low t, then ∝ 1/t).
In this example all lenses are 10⁶ solar masses, so amplitudes and delays
vary only through the lens offset and redshift.*

## Notebooks

| Notebook | Contents | Paper figures |
|---|---|---|
| `LSD_realizations.ipynb` | GLoW ray tracing of lens realizations and their image statistics | Figs. 1, 4 (`images_realizations`, `N0_SNR_distrib_4`) |
| `LSD_generalizations.ipynb` | Extended lens profiles and the wave-optics Green's function | Figs. 9, 10 (`extended_lens_images`, `wolf_greens_function`) |
| `LSD_exploration.ipynb` | Time-domain picture and extended lens mass functions | Figs. 2, 8 (`LSD_pedagogical_bands`, `LSD_massfunction`) |
| `LSD_forecast.ipynb` | Forecasts with the detection statistic, comparison with image pairs, occupancy, window and merger-rate checks, cached-data pipeline | Figs. 3, 5, 6, 7, Table I (`LSD_vs_standard`, `LSD_likelihood`, `LSD_occupancy`, `LSD_tmin_sensitivity`) |
| `LSD_animation.ipynb` | The animation above: lensed "echoes" accumulating into the LSD signal | — (`plots/lsd_animation_rho.*`) |

The animation is written in four formats: `.webp` and `.gif` are what render
above (GitHub strips `<video>` tags), while `.mp4` (H.264) and `.webm` (VP9)
are the versions to use in talks or on a web page, together with
`_still.png` as the poster frame:

```html
<video class="center" width="780" autoplay muted loop playsinline
       poster="imgs/lsd_animation_rho_still.png">
  <source src="imgs/lsd_animation_rho.webm" type="video/webm">
  <source src="imgs/lsd_animation_rho.mp4"  type="video/mp4">
</video>
```

`muted` is required for autoplay, `playsinline` stops iOS Safari going
fullscreen, and the video is encoded with one keyframe group per loop so the
restart does not stutter. Encoding needs `imageio-ffmpeg` (`pip install
imageio-ffmpeg`); without it the notebook still writes the `.webp` and `.gif`.

Each notebook opens with a table linking every paper figure to the section
that produces it (the figure captions in the paper link back to the same
sections).

Reference outputs are committed under `plots/paper/` (Figs. 1--4)
and `plots/supplemental/` (End Matter Figs. 5--10, robustness checks and
alternative versions), so you can compare regenerated figures against them.

## Modules and data

- `lsd.py` — point-lens images, magnifications and time delays; optical depth
  `tau_pl`; the LSD density `lsd_monochromatic`; Poisson realization
  generators; JAX-based perturbed point lens.
- `forecast.py` — detector-network forecasts built on
  [gwfast](https://github.com/CosmoStatGW/gwfast): SNR distributions,
  detection probabilities, population-averaged LSD rates.
- `generate_antenna_patterns.py`, `generate_rates_pop.py`,
  `generate_merger_rate_models.py` — drivers that regenerate the cached inputs
  in `data/` (`network_data_*.npy`, `rates_*.npy`,
  `merger_rate_models.npy`). The notebooks read the cached files by default,
  so they run without repeating the expensive steps.
- `data/external/` — vendored third-party inputs: GWTC event catalog
  ([GWOSC](https://gwosc.org/eventapi/csv/GWTC/)), PBH bound compilations
  (from [PBHbounds](https://github.com/bradkav/PBHbounds) and the paper's
  companion data), detector sensitivity curves,
  digitized current limits (`gw_space_lensing/`, `LVK_O3_lensing/`, with the
  sources in each file or README).

## Setup

Python ≥ 3.10 with the packages in `requirements.txt`:

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

Note that `gwfast` pins `numpy<=1.26.4`, `jax<=0.4.30` and `astropy~6.0`, so
a dedicated environment is recommended. Loading the cached
`data/network_data_*.npy` files also requires `gwfast` to be importable.

Ray tracing and wave-optics computations use
[GLoW](https://github.com/miguelzuma/GLoW_public), expected at `../glow`
(the `glow` symlink in this repo):

```bash
git clone https://github.com/miguelzuma/GLoW_public ../glow
pip install "setuptools<80"
(cd ../glow && pip install . --no-build-isolation)   # needs GSL
```

Figures use `sty.mplstyle` (requires a LaTeX installation for
`text.usetex`).

## Reproducing the paper figures

Run the notebooks top to bottom (`jupyter lab`). Expensive steps
(realization sweeps, population-rate grids) are guarded by `recompute_*`
flags that default to loading the cached results committed in `data/`; set
them to `True` to regenerate from scratch.

## Scripts for the revised version

The revised version of the paper (third version, 2026) replaces the
sensitivity estimate by an explicit detection statistic, the likelihood of
the matched-filter output after each event, and compares LSD with the
standard analysis of image pairs. Its new figures are produced by the
scripts in `scripts/`, run from the repository root. Each figure script
reads cached results and takes a few seconds:

| Paper item | Command | Reads |
|---|---|---|
| Fig. 3 (`LSD_vs_standard`) | `python scripts/fig_lsd_vs_pairs.py` | `data/forecast/lsd_mixture_*.npz`, `data/forecast/pairs*.npz`, current limits in `data/external/` |
| Fig. 4 (`N0_SNR_distrib_4`) | `python scripts/fig_snr_distribution.py` | `data/N0_SNR2_exact_disk.npz`, `data/N0_SNR2_statistics_mu.txt` |
| Fig. 5 (`LSD_likelihood`) | `python scripts/fig_likelihood.py` | nothing (analytic) |
| Fig. 6 (`LSD_occupancy`) | `python scripts/fig_occupancy.py` | nothing (uses `lsd.py`) |
| Fig. 7 (`LSD_tmin_sensitivity`) | `python scripts/fig_tmin_window.py` | `data/forecast/tmin_mismatch.npz` |
| Table I | `python scripts/table_rates.py` | `data/forecast/lsd_mixture_*.npz` |

Figures 3 and 4 are written to `plots/paper/`, the others to
`plots/supplemental/`. Figures 1, 2 and 8 to 10 are unchanged and come from
the notebooks above. `LSD_forecast.ipynb` and `LSD_realizations.ipynb` run
these scripts in the sections linked from the figure captions, so the
notebooks show every figure of the paper.

The cached results are regenerated by:

| Cached file | Command | Cost |
|---|---|---|
| `data/forecast/lsd_mixture_*.npz`, `pairs*.npz` | `scripts/run_forecasts.sh` (calls `network_asharp.py`, `forecast_mixture.py`, `forecast_pairs.py`) | 8 to 20 min and 5 GB of memory per call of `forecast_mixture.py`, seconds for the pairs |
| `data/N0_SNR2_exact_disk.npz` | `python scripts/snr_sweep.py` (exact images of random lens fields, `multilens.py`) | about 2.5 h on 4 cores |
| `data/forecast/tmin_mismatch.npz` | `STEP=calc python scripts/fig_tmin_window.py` (needs `pycbc` and `mpmath`) | minutes |

The scripts take their options from environment variables, documented in
each docstring. The defaults reproduce the paper.

## Citing

If you use this code, please cite the paper:

```bibtex
@article{Zumalacarregui:2024ocb,
    author = "Zumalac\'arregui, Miguel",
    title = "{Lens Stochastic Diffraction: A Signature of Compact Objects
              in Gravitational-Wave Data}",
    eprint = "2404.17405",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    year = "2024"
}
```
