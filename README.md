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
| `LSD_realizations.ipynb` | GLoW ray tracing of lens realizations and their image statistics | Figs. 1, 4 (`images_realizations`, `N0_SNR_distrib_3`) |
| `LSD_generalizations.ipynb` | Extended lens profiles and the wave-optics Green's function | Figs. 8, 9 (`extended_lens_images`, `wolf_greens_function`) |
| `LSD_exploration.ipynb` | Time-domain picture, temporal distribution of the LSD power, extended mass functions, optical depth, magnification statistics, GWTC events | Figs. 2, 6 (`LSD_pedagogical_bands`, `LSD_massfunction`) |
| `LSD_forecast.ipynb` | Population-averaged `f_c` sensitivity, window robustness, single-image comparison, cached-data pipeline | Figs. 3, 5, 7 (`LSD_forecasts`, `LSD_tmin_sensitivity`, `LSD_vs_single_image_pop`) |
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
sections); material under *Validation and extras* consists of commented
cross-checks and exploratory plots, not needed for the figures.

Reference outputs are committed under `plots/paper/` (Figs. 1--4)
and `plots/supplemental/` (End Matter Figs. 5--9, robustness checks and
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
  companion data), detector sensitivity curves.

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
