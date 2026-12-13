# Parameters and input conventions

[Quick start](../README.md) · [API reference](api.md) · [Method](methodology.md)

## Input FITS

Use a two-dimensional, dimensionless flat-sky convergence image in the primary HDU. The header must give `REDSHIFTSOURCE` and either `PHYSICALSIZE` in degrees or both `PHYSICALSIZEY` and `PHYSICALSIZEX` in degrees. Astropy accepts the corresponding `HIERARCH` keywords. The order for rectangular geometry is always `(y, x)`. Input files are read-only during analysis.

The example `data/LCDM/00/2_kappaBApp.fits` is a DUSTGRAIN-pathfinder convergence map from [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465). It has 2048 × 2048 pixels across 5 × 5 degrees. The header gives $z_s=1.00094343049$. A rounded value appears in the output path. The full value remains in the configuration.

## `FinderConfig`

An immutable configuration is shared by the single-map and batch drivers. Use `dataclasses.replace` to vary one choice.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `n_seed` | `int` | `1234` | Base GSN seed, in the unsigned 32-bit range. |
| `noise_seed_strategy` | `str` | `"direct"` | `"direct"` for a specific draw or `"derived"` for a suite. The default batch configuration uses `"derived"`. |
| `n_gal` | `float` | `30` | Source density [arcmin⁻²] for this map. |
| `sigma_ell` | `float` | `0.3` | Intrinsic ellipticity dispersion in the pixel GSN convention. |
| `smooth_arcmin` | `float` | `2.5` | Gaussian width and minimum radius [arcmin]. |
| `threshold_value` | `int` | `4` | Starting level of the valley search in the sign-reversed S/N map. |
| `stop_th` | `int` | `3` | Final level of the centre search. |
| `SNR_threshold` | `float` | `2.5` | Enclosed mean depth used to measure the radius. |
| `minimum_edge_coverage` | `float` | `0.75` | Minimum covered fraction of a trial disc without an explicit mask. |
| `minimum_mask_coverage` | `float` | `0.99` | Minimum valid fraction of a trial disc with an explicit mask. |
| `minimum_smoothing_support` | `float` | `0.99` | Minimum retained Gaussian kernel weight in masked smoothing. |
| `radius_bin_edges` | `tuple` | `(1.0, 3.79, 4.85, 15.0)` | Angular radius edges [arcmin]. These fixed intervals need not have equal populations. |
| `profile_shells` | `int` | `32` | Number of radial shells. |
| `profile_max_radius` | `float` | `5.0` | Outermost profile radius in units of each tunnel radius. The normalised width must be at least 0.15. |
| `vsf_num_bins` | `int` | `40` | Number of linear radius bins for the size function. |
| `save_pdfs` | `bool` | `True` | Write the available plots alongside the tables. |

**Returns** — A `FinderConfig` instance. Construction validates the physical ranges and radial grid.

## The two seeds in a run

For the tutorial, `noise_seed_strategy="direct"` uses `1234` as the effective GSN seed. Applying this policy to a full suite would repeat the same draw at fixed geometry. The batch therefore requires `"derived"`. Lightcone IDs are interpreted numerically. An independent child stream is associated with a stable source slot.

| Map ID | Source slot | Example source label |
| --- | --- | --- |
| `1` | `0` | `0.50` |
| `2` | `1` | `1.00` |
| `4` | `2` | `2.00` |

These slots are a seeding convention. The FITS header supplies the redshift. Removing a file or changing the order of the batch cannot change the stream of another map. For a custom ID pass an explicit non-negative `source_index` to `run_map` and keep the same assignment across cosmologies.

```python
from dataclasses import replace
from pyTwinPeaks import Finder_functions as mystery

example = mystery.FinderConfig()
batch = replace(example, noise_seed_strategy="derived")
print(mystery.effective_seed(example, "00", 1))  # 1234
print(mystery.effective_seed(batch, "00", 1))    # 2093418128
```

The GSN uses a local NumPy `RandomState` to preserve the historical sequence. The bootstrap seed is the first unsigned 32-bit value from `SeedSequence([effective_seed, 0x425354])`. The bootstrap restores the caller's NumPy state when it finishes. Use separate processes for concurrent jobs and avoid two writers for the same destination.

## Masked example

```python
import numpy as np
from pyTwinPeaks import Finder_functions as mystery

path = "data/LCDM/00/2_kappaBApp.fits"
kappa, zs, shape, scale, field = mystery.read_map(path)
mask = np.isfinite(kappa)
mask[900:1024, 940:1080] = False
out = mystery.run_map(path, "outputs_masked", survey_mask=mask)
```

The example mask is illustrative. On a real field, supply the survey mask and check the source density model. The output root is separate because the mask is recorded in the configuration and shares the same directory selectors. A missing pixel in an unmasked input raises an error.
