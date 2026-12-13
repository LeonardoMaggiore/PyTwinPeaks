# Output directory and file formats

[Quick start](../README.md) · [Configuration](parameters.md) · [Measurement](methodology.md)

## Example after running both notebooks

Both runs use the same DUSTGRAIN-pathfinder convergence map from [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465).

```text
outputs/
├── _manifests/
│   └── single_finder/
│       └── runs.jsonl
└── single_finder/
    └── ngal_30_ellerr_0.3/
        └── seed_1234/
            ├── direct/
            │   └── natural_signal/smooth_2.5/SNR_threshold_2.5/32shell_5Rv/
            │       └── LCDM/00/source_1.00/
            │           ├── run_config.json
            │           ├── txt_map/
            │           │   ├── PDF.txt
            │           │   ├── Pl.txt
            │           │   ├── VSF.txt
            │           │   ├── voids_radii.txt
            │           │   ├── voids_diagnostics.txt
            │           │   ├── map_00_mean_shear.dat
            │           │   ├── map_shear_profiles
            │           │   ├── cov_mat_00.txt
            │           │   ├── corr_mat_00.txt
            │           │   ├── cov_mean_00.txt
            │           │   └── profile_coverage_00.txt
            │           ├── valleys_2k/
            │           │   └── valleys_SNR2.5_*.txt
            │           ├── voids_2k_SNR2.5_1.0-3.79/
            │           │   ├── void_*.txt
            │           │   └── stack_mean_shear.txt
            │           ├── voids_2k_SNR2.5_3.79-4.85/
            │           ├── voids_2k_SNR2.5_4.85-15.0/
            │           ├── PDF_00.pdf
            │           ├── Pl_00.pdf
            │           ├── voids_map_00.pdf
            │           ├── void_size_function_00.pdf
            │           ├── void_shear_profiles_00.pdf
            │           ├── map_00_mean_shear.pdf
            │           ├── cov_mat_00.pdf
            │           └── corr_mat_00.pdf
            └── cosmo_paired__lc_independent/
                └── natural_signal/smooth_2.5/SNR_threshold_2.5/32shell_5Rv/
                    └── LCDM/00/source_1.00/
                        └── (same layout for the derived draw)
```

The folder `natural_signal` indicates that the input signal amplitude is preserved before GSN and smoothing. The seed folder stores the base seed. The next level distinguishes a direct draw from one paired across cosmologies and independent across lightcones. Only existing source files selected by the user are processed. The source label comes from the header. The two decimal places in the directory name are for display.

## Reading a completed run

```python
import json
import numpy as np
from pyTwinPeaks import Finder_functions as mystery

out = mystery.run_map("data/LCDM/00/2_kappaBApp.fits")
meta = json.loads((out / "run_config.json").read_text())
print(meta["counts"], meta["parameters"]["noise_seed"])
tables = out / "txt_map"
catalogue = mystery.load_void_catalogue(tables / "voids_radii.txt")
vsf = np.loadtxt(tables / "VSF.txt")
stack = np.loadtxt(tables / "map_00_mean_shear.dat", skiprows=1)
profiles = np.loadtxt(tables / "map_shear_profiles", ndmin=2)
```

| File | Contents and units |
| --- | --- |
| `run_config.json` | `parameters` includes exact source redshift, field size, map ID, both seeds, settings and input, mask and finder SHA-256 hashes. `counts` separates candidates, retained tunnels and profiles. `files` gives product checksums. `environment` records library versions. |
| `valleys_2k/` | Nine component catalogues, one per level. A positive label denotes a retained region. A zero label is an empty catalogue placeholder. The historical `SNR2.5` prefix in these intermediate filenames denotes the smoothing width. The trailing number is the level. |
| `voids_diagnostics.txt` | One row per candidate. Includes centre, measured crossing radius, coverage, margin check, maximum tested radius, status and final selection flags. Lines starting with `#` describe the run, followed by the column names. |
| `voids_radii.txt` | Centred x and y offsets and radius, all in arcmin. One header line. |
| `VSF.txt` | Radius-bin centre in arcmin, count and square root of count. |
| `PDF.txt` | Convergence bin centre, raw and final probability densities, S/N bin centre, S/N density. Skip the first row. |
| `Pl.txt` | Multipole, raw power and final power. Skip the first row. |
| `void_*.txt` | One profile per tunnel in the selected intervals. The number is the zero-based index after sorting the retained catalogue by increasing radius. Skip two rows. Columns 2 and 3 are enclosed and shell convergence. Subtract column 3 from column 2 for tangential shear. |
| `stack_mean_shear.txt` | Per non-empty radius class. Normalised radius, mean shear and within-class standard error. |
| `map_shear_profiles` | Headerless matrix of individual shear profiles. Each row is one tunnel, each column one shell. |
| `map_00_mean_shear.dat` | First two columns give normalised radius and the primary unweighted stack. Columns 3–5 give covariance, jackknife and bootstrap errors. Columns 6–7 propagate convergence and GSN estimates. Columns 8–11 give two inverse-variance means and their errors. |
| `cov_mat_00.txt`, `corr_mat_00.txt` | Sample covariance and correlation across individual profiles, in shell order. |
| `cov_mean_00.txt` | Sample covariance divided by the number of stacked profiles. Profiles in one field need not be independent. |
| `profile_coverage_00.txt` | Normalised radius, mean and minimum shell coverage, mean enclosed coverage and number of complete shells. The last column tests geometry and invalid pixels separately from the area estimate. |

Radius classes include their lower edge. Only the last class includes its upper edge. For example, a radius of exactly 3.79 arcmin belongs to the second class.

## Repeating and resuming a run

Each job writes to a temporary directory on the same filesystem. Only a completed directory becomes visible under the final source name. `runs.jsonl` appends a UTC timestamp, relative path, effective GSN seed and counts for each completed or verified job. It is a history of successful calls.

Repeat the same call after an interruption. The driver checks the settings and content hashes, including the core and input. It rejects an altered, incomplete or incompatible destination. Keep personal notes and extra plots outside the result directory. Use a fresh `output_root` when changing settings such as the mask, radius intervals or PDF flag that share a directory name. No hash-named configuration branches are created.

If there are no candidates, the catalogue is empty and there is no radius or shear estimate. A non-empty catalogue can have zero profiles in the chosen intervals. A single profile has no measurable sample covariance. The masked workflow omits the angular spectrum. `save_pdfs=False` skips figure exports.
