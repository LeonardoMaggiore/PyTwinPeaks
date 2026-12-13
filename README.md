# PyTwinPeaks

**A tunnel void finder for flat-sky weak-lensing convergence maps.**

[**v1.0.0**](https://github.com/LeonardoMaggiore/PyTwinPeaks/releases/tag/v1.0.0) · [Zenodo DOI 10.5281/zenodo.25162135](https://doi.org/10.5281/zenodo.25162135)

PyTwinPeaks finds extended underdensities in the signal-to-noise field of a convergence map. It measures their angular radii and stacks the tangential shear around the selected centres. Start with one simulated lightcone, inspect why individual candidates survive, then repeat the measurement over an explicit list of FITS files.

[Quick start](#quick-start) · [API reference](docs/api.md) · [Parameters](docs/parameters.md) · [Method](docs/methodology.md) · [Outputs](docs/outputs.md) · [Reproducibility](docs/reproducibility.md) · [Changes](CHANGELOG.md)

![Same LC00 field in the original and revised finder. The two catalogues contain 85 and 79 tunnels. The scatter plot compares radii at 79 shared centres.](docs/figures/lc00-comparison.png)

Both catalogues use the **same convergence map, shape-noise realisation and smoothing**. The map comes from the DUSTGRAIN-pathfinder simulations described by [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465). The circles are the final catalogues. For the 79 shared centres, the median fractional change in radius is +14.37%. This is a regression example for one field. The comparison and its limitations are described [here](docs/reproducibility.md).

## Quick start

Use Python 3.11 for the reference environment. The checkout includes the [example map and its attribution](data/README.md). The Python package itself contains only the library.

```bash
git clone https://github.com/LeonardoMaggiore/PyTwinPeaks.git
cd PyTwinPeaks
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e ".[notebooks]"
python -m jupyter lab
```

For a library-only installation, run `python -m pip install .` from the checkout. On Windows, use `.venv\Scripts\Activate.ps1` to activate the environment in PowerShell. The plots use Matplotlib's built-in maths fonts.

| Notebook | Question | Example on LCDM LC00 |
| --- | --- | --- |
| [Tunnel_void_finder.ipynb](notebooks/Tunnel_void_finder.ipynb) | Which tunnels survive the radius and coverage cuts? | Direct seed `1234`. 86 candidates, 79 tunnels, 79 profiles. |
| [All_maps.ipynb](notebooks/All_maps.ipynb) | How can I repeat the same analysis over a suite of maps? | Base seed `1234`. The derived seed gives 95 candidates, 75 tunnels, 74 profiles. |

Open either notebook and run all cells. Both use `data/LCDM/00/2_kappaBApp.fits`. **00 is the lightcone**, 2 identifies the source map. The FITS header gives $z_s=1.00094343049$. The batch starts with this one job. Additional maps are never selected implicitly.

## Run one map from Python

```python
from pathlib import Path
import numpy as np
from pyTwinPeaks import Finder_functions as mystery

image = Path("data/LCDM/00/2_kappaBApp.fits")
cfg = mystery.FinderConfig(n_seed=1234, noise_seed_strategy="direct")
out = mystery.run_map(image, cosmology="LCDM", lightcone="00", map_id="2", config=cfg)

catalogue = mystery.load_void_catalogue(out / "txt_map" / "voids_radii.txt")
r, gt = np.loadtxt(out / "txt_map" / "map_00_mean_shear.dat",
                   skiprows=1, usecols=(0, 1), unpack=True)
print(len(catalogue), r[gt.argmin()], gt.min())
# 79  1.015625  -0.0068553
```

### `run_map`

Add galaxy shape noise (GSN) to a simulated convergence map, smooth it, identify the tunnels and measure their shear. Use the [prepared-map route](docs/api.md#prepare_observed_convergence_map) when the data already contain GSN.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filin` | `str or Path` | Two-dimensional convergence FITS. |
| `output_root` | `str or Path` | Parent of the results and manifests. Default `"outputs"`. |
| `cosmology` | `str` | Simulation label. Default `"LCDM"`. |
| `lightcone` | `str or int` | Realisation ID. Default `"00"`. |
| `map_id` | `str or int` | Map identifier. Default `"2"`. |
| `source_index` | `int or None` | Fixed source slot for the derived seed. The supplied map uses slot 1. |
| `config` | `FinderConfig` | [Detection, profile and reproducibility settings](docs/parameters.md). |
| `survey_mask` | `np.ndarray or None` | Boolean valid-pixel mask. Supplying it also enables mask-normalised smoothing. |

**Returns** — A `pathlib.Path` to the source directory containing `run_config.json`, `txt_map/`, catalogues, individual profiles and figures.

## Run a batch

```python
from pyTwinPeaks import Finder_functions as mystery

results = mystery.run_batch("data", cosmologies=["LCDM"],
                            lightcones=["00"], map_ids=["2"])
```

The batch derives a separate GSN stream for each lightcone and source slot. At fixed lightcone and slot, cosmologies share a seed. Switching between the example and the batch changes the GSN realisation. To reproduce a batch job with `run_map`, pass `FinderConfig(noise_seed_strategy="derived")` and the same identifiers.

Each job is a **single-map measurement**. A repeat run verifies the configuration, the input and the saved files. An incompatible run stops before overwriting anything.

## Where to look

| Question | Relevant product |
| --- | --- |
| Which centre and radius did the finder retain? | `txt_map/voids_radii.txt` and `voids_map_00.pdf` |
| Why was a candidate rejected? | `txt_map/voids_diagnostics.txt` |
| How many tunnels fall in each radius interval? | `txt_map/VSF.txt` |
| Which profiles contribute to the stack? | `voids_*/void_*.txt` and `txt_map/map_shear_profiles` |
| How deep is the mean tangential shear? | `txt_map/map_00_mean_shear.dat` |
| How complete are the outer shells? | `txt_map/profile_coverage_00.txt` |
| Which exact map, parameters and seeds were used? | `run_config.json` |

See the [complete output tree](docs/outputs.md) for every table and figure. The [API reference](docs/api.md) lists parameter types, units and returned arrays for the individual stages.

## Check the installation

```bash
python -m unittest discover -s tests -v
PYTWINPEAKS_FULL=1 python -m unittest discover -s tests -v
```

The second command also runs both LC00 cases and checks that each can be resumed. See the [numerical checks](docs/reproducibility.md) for the reference environment and optional file hashes.

## Licence and example data

The [MIT licence](LICENSE) covers the PyTwinPeaks source code, notebooks and accompanying documentation. Keep the copyright and permission notices with copies or substantial portions of the software.

**The DUSTGRAIN-pathfinder FITS file is excluded from the MIT licence.** If you use this map, please acknowledge the simulation team and cite [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465). No permission to redistribute the simulation data is granted by this software release. See the [map provenance and usage information](data/README.md).

## Citation

If you use PyTwinPeaks in your research, please cite both the software version and the method paper.

- **Software** — Maggiore, L. (2026). *PyTwinPeaks: a tunnel void finder for flat-sky weak-lensing convergence maps* (v1.0.0). Zenodo. [DOI 10.5281/zenodo.25162135](https://doi.org/10.5281/zenodo.25162135).
- **Method** — Maggiore, L., Contarini, S., Giocoli, C. & Moscardini, L. (2025). *Astronomy & Astrophysics*, 701, A55. [DOI 10.1051/0004-6361/202554968](https://doi.org/10.1051/0004-6361/202554968) · [arXiv:2504.02041](https://arxiv.org/abs/2504.02041).
- **Simulations and weak-lensing maps** (if used) — Giocoli, C., Baldi, M. & Moscardini, L. (2018). *Weak lensing light-cones in modified gravity simulations with and without massive neutrinos*. MNRAS, 481, 2813–2828. [DOI 10.1093/mnras/sty2465](https://doi.org/10.1093/mnras/sty2465) · [arXiv:1806.04681](https://arxiv.org/abs/1806.04681).

Use [CITATION.cff](CITATION.cff) for the release citation. The [project DOI 10.5281/zenodo.25162134](https://doi.org/10.5281/zenodo.25162134) covers all versions and resolves to the latest one.

The [original implementation](https://github.com/LeonardoMaggiore/PyTwinPeaks/releases/tag/v0.1.0) remains available. Please report the version and the GSN strategy when comparing results.
