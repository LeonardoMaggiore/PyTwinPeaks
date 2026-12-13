# Function reference

[Quick start](../README.md) · [FinderConfig](parameters.md) · [Method](methodology.md) · [Output formats](outputs.md)

Import the library with `from pyTwinPeaks import Finder_functions as mystery`. The high-level drivers manage the run directory. The low-level routines operate on a **fresh working directory** and write intermediate files directly into it. The driver collects map tables in `txt_map/` only after the measurements are complete.

Unless stated otherwise, angles are in arcmin and two-axis quantities use `(y, x)`. The examples use LCDM lightcone 00 from the DUSTGRAIN-pathfinder simulations described by [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465).



**Run a measurement**
[`run_map`](#run_map) · [`run_batch`](#run_batch) · [`effective_seed`](#effective_seed) · [`bootstrap_seed_from_noise_seed`](#bootstrap_seed_from_noise_seed) · [`bootstrap_random_state`](#bootstrap_random_state)


**Read and prepare a field**
[`read_map`](#read_map) · [`write_map`](#write_map) · [`normalise_survey_mask`](#normalise_survey_mask) · [`smooth`](#smooth) · [`masked_gaussian_smooth`](#masked_gaussian_smooth) · [`noise_and_smooth`](#noise_and_smooth) · [`prepare_observed_convergence_map`](#prepare_observed_convergence_map)


**Find and compare tunnels**
[`connected_regions`](#connected_regions) · [`connected_regions_from_prepared_map`](#connected_regions_from_prepared_map) · [`find_peaks`](#find_peaks) · [`void_minima`](#void_minima) · [`void_radii`](#void_radii) · [`load_void_catalogue`](#load_void_catalogue) · [`compare_void_catalogues`](#compare_void_catalogues)


**Measure map and catalogue statistics**
[`compute_PS`](#compute_ps) · [`map_PDF_and_Pl`](#map_pdf_and_pl) · [`map_vsf`](#map_vsf) · [`create_stacks_folders`](#create_stacks_folders) · [`report_void_radius_bins`](#report_void_radius_bins)


**Measure shear and uncertainties**
[`validate_radial_profile_configuration`](#validate_radial_profile_configuration) · [`bin_prof`](#bin_prof) · [`shells_profile`](#shells_profile) · [`load_void_profile`](#load_void_profile) · [`process_shear_map`](#process_shear_map) · [`inverse_variance_stack`](#inverse_variance_stack) · [`calculate_covariance_matrix`](#calculate_covariance_matrix) · [`calculate_stat_error`](#calculate_stat_error) · [`export_shear_diagnostics`](#export_shear_diagnostics)


## Run a measurement

### `run_map`

Measure a simulated convergence field or verify the completed result.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filin` | `str or Path` | Input convergence FITS with angular size and source redshift. |
| `output_root` | `str or Path` | Parent of the results and manifest trees. Default `'outputs'`. |
| `cosmology` | `str` | Simulation label used in the output path. Default `'LCDM'`. |
| `lightcone` | `int or str` | Non-negative realisation ID, formatted with at least two digits. Default `'00'`. |
| `map_id` | `int or str` | Map identifier in the input filename. Default `'2'`. |
| `source_index` | `int or None` | Fixed zero-based source slot. IDs 1, 2 and 4 use slots 0, 1 and 2. Default `None`. |
| `config` | `FinderConfig` | Single-map parameters and seed policy. See [settings](parameters.md). Default `FinderConfig()`. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |

**Returns** — `pathlib.Path` to the source directory.

**Example**

```python
image = "data/LCDM/00/2_kappaBApp.fits"
out = mystery.run_map(image)
catalogue = mystery.load_void_catalogue(out / "txt_map" / "voids_radii.txt")
```

### `run_batch`

Process one job per combination of cosmology, lightcone and map ID. The batch requires derived seeds.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `data_root` | `str or Path` | Parent of `<cosmology>/<lightcone>/<map_id>_kappaBApp.fits`. |
| `output_root` | `str or Path` | Parent of the results and manifest trees. Default `'outputs'`. |
| `cosmologies` | `sequence[str]` | Cosmologies to measure. Default `('LCDM',)`. |
| `lightcones` | `sequence[str or int]` | Lightcone IDs. Include only the files to be processed. Default `('00',)`. |
| `map_ids` | `sequence[str or int]` | Explicit source map IDs, each with a predefined seed slot. Default `('2',)`. |
| `config` | `FinderConfig` | Configuration with `noise_seed_strategy="derived"`. Default `FinderConfig(noise_seed_strategy='derived')`. |

**Returns** — A list of source directories in the order of the input grid.

**Example**

```python
results = mystery.run_batch("data", cosmologies=["LCDM"], lightcones=["00"], map_ids=["2"])
```

### `effective_seed`

Calculate the GSN seed without reading a FITS file.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `config` | `FinderConfig` | Single-map parameters and seed policy. See [settings](parameters.md). |
| `lightcone` | `int or str` | Non-negative realisation ID, formatted with at least two digits. |
| `source_index` | `int or None` | Fixed zero-based source slot. IDs 1, 2 and 4 use slots 0, 1 and 2. |

**Returns** — An unsigned 32-bit seed as a Python `int`.

### `bootstrap_seed_from_noise_seed`

Derive a separate deterministic seed for error resampling.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `noise_seed` | `int` | Effective seed of the map GSN. |

**Returns** — An `int`.

### `bootstrap_random_state`

Temporarily seed the NumPy bootstrap and restore the previous state on exit.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `seed` | `int` | Seed passed to the random number generator. |

**Returns** — A context manager to use with `with`.

## Read and prepare a field

### `read_map`

Read the primary HDU and convert the angular scales to arcmin.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filin` | `str or Path` | Input convergence FITS with angular size and source redshift. |
| `print_summary` | `bool` | Print a short summary of the validated values. Default `True`. |

**Returns** — `(kappa, zs, npixel, pixel_size_arcmin, fov_arcmin)`.

**Example**

```python
kappa, zs, shape, scale, field = mystery.read_map("data/LCDM/00/2_kappaBApp.fits")
```

### `write_map`

Write a two-dimensional FITS image with the geometry required by the reader.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `fileout` | `str or Path` | Output FITS filename. An existing file is replaced. |
| `data` | `np.ndarray` | Two-dimensional input field. |
| `fov` | `float or tuple` | Angular field size in **degrees**. |
| `zs` | `float` | Source redshift to write into the FITS header. |
| `npixel` | `int or tuple` | Image dimensions in pixels, scalar for a square map. Default `None`. |

**Returns** — `None`. The file is written in place.

### `normalise_survey_mask`

Combine finite map pixels with an optional footprint.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `data` | `np.ndarray` | Two-dimensional input field. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |

**Returns** — A Boolean array with the same shape as the data.

### `smooth`

Apply the Gaussian kernel to a complete map.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `map` | `np.ndarray` | Complete input field to smooth. |
| `sigma_in_pix` | `float or tuple` | Gaussian filter width in pixel units before conversion to the SciPy convention. |

**Returns** — Smoothed field with the original shape.

### `masked_gaussian_smooth`

Smooth valid data and divide by the surviving kernel support.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `data` | `np.ndarray` | Two-dimensional input field. |
| `sigma_in_pix` | `float or tuple` | Gaussian filter width in pixel units before conversion to the SciPy convention. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. |
| `minimum_support` | `float` | Minimum fraction of valid Gaussian kernel weight. Default `0.99`. |
| `truncate` | `float` | Cut the discrete kernel at this many SciPy standard deviations. Default `4.0`. |

**Returns** — `(smoothed_map, effective_mask, support_map)`. Unreliable pixels are NaN.

### `noise_and_smooth`

Generate one GSN draw and apply the Gaussian filter.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filin` | `str or Path` | Input convergence FITS with angular size and source redshift. |
| `sigma_ell` | `float` | Intrinsic ellipticity dispersion. Default `0.3`. |
| `sigma_arcmin` | `float` | Gaussian width in arcmin. Pass 2.5 for the reference run. Default `1`. |
| `ngal` | `float` | Source number density [arcmin⁻²]. Default `30`. |
| `seed` | `int` | Seed passed to the random number generator. Default `1234`. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |
| `use_masked_smoothing` | `bool` | Normalise the filtered field by the valid Gaussian weight. Requires a mask. Default `False`. |
| `minimum_smoothing_support` | `float` | Minimum Gaussian support required in masked mode. Default `0.99`. |

**Returns** — `(kappa_noised_smoothed, kappa, fov_arcmin, sigma_noise, npixel, zs)`.

### `prepare_observed_convergence_map`

Smooth an already observed map without adding synthetic GSN.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `kappa_map` | `np.ndarray` | Observed convergence, including the existing measurement noise. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. |
| `sigma_arcmin` | `float` | Gaussian width in arcmin. Pass 2.5 for the reference run. |
| `pixel_size_arcmin` | `float or tuple` | Angular pixel size in arcmin. |
| `minimum_smoothing_support` | `float` | Minimum Gaussian support required in masked mode. Default `0.99`. |

**Returns** — `(smoothed_map, effective_mask, support_map)`. Calibrate the smoothed GSN externally before detection.

**Example**

```python
# Assume observed, footprint and pixel_scale are supplied by the survey.
field, valid, support = mystery.prepare_observed_convergence_map(
    observed, footprint, sigma_arcmin=2.5, pixel_size_arcmin=pixel_scale
)
```

## Find and compare tunnels

### `connected_regions`

Prepare a simulated map and write cleaned connected regions for each S/N level.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filin` | `str or Path` | Input convergence FITS with angular size and source redshift. |
| `folderout` | `str or Path` | Working directory for this map. |
| `ell_err` | `float` | Intrinsic ellipticity dispersion. |
| `smooth_filter_set` | `float` | Gaussian width in arcmin used in the measurement. |
| `n_gal_set` | `float` | Galaxy number density [arcmin⁻²]. |
| `path` | `str or Path` | Directory of the valley catalogues, normally `folderout/valleys_2k`. |
| `p_obj` | `str` | Use `"valleys"` for the tunnel finder. |
| `i_fil` | `str` | Map ID, e.g. `"2"`. |
| `n_seed` | `int` | Effective GSN seed for this call. Default `1234`. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |
| `use_masked_smoothing` | `bool` | Normalise the filtered field by the valid Gaussian weight. Requires a mask. Default `False`. |
| `minimum_smoothing_support` | `float` | Minimum Gaussian support required in masked mode. Default `0.99`. |

**Returns** — `(SNR, final_kappa, kappa, fov_arcmin, npixel)`.

**Example**

```python
from pathlib import Path
work = Path("example_work")
valleys = work / "valleys_2k"
valleys.mkdir(parents=True, exist_ok=True)
sn, final, raw, fov, shape = mystery.connected_regions(
    "data/LCDM/00/2_kappaBApp.fits", work, 0.3, 2.5, 30, valleys, "valleys", "2", n_seed=1234
)
```

### `connected_regions_from_prepared_map`

Detect regions in a field which has already been smoothed. Supply a calibrated scalar GSN amplitude.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `final_kappa` | `np.ndarray` | Prepared convergence including the desired noise and smoothing. |
| `smoothed_signal_kappa` | `np.ndarray` | Same-shaped comparison field. Passed through without a second smoothing operation. |
| `sigma_noise` | `float` | Positive smoothed GSN standard deviation in convergence units. |
| `folderout` | `str or Path` | Working directory for this map. |
| `smooth_filter_set` | `float` | Gaussian width in arcmin used in the measurement. |
| `path` | `str or Path` | Directory of the valley catalogues, normally `folderout/valleys_2k`. |
| `p_obj` | `str` | Use `"valleys"` for the tunnel finder. |
| `i_fil` | `str` | Map ID, e.g. `"2"`. |
| `fov_arcmin` | `float or tuple` | Field size in arcmin. |
| `npixel` | `int or tuple` | Image dimensions in pixels, scalar for a square map. Default `None`. |
| `snr_normalisation` | `float or None` | Override the S/N denominator. The default uses `sigma_noise`. Default `None`. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |

**Returns** — `(SNR, final_kappa, smoothed_signal_kappa, fov_arcmin, npixel)`.

### `find_peaks`

Label eight-connected regions at one threshold and write their properties.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `SNR` | `np.ndarray` | Signed S/N map. Valleys have negative S/N. |
| `npixel` | `int or tuple` | Image dimensions in pixels, scalar for a square map. |
| `fov_arcmin` | `float or tuple` | Field size in arcmin. |
| `threshold` | `float` | Absolute S/N level of the region mask. |
| `kappa` | `np.ndarray` | Reference convergence field aligned with S/N. |
| `str_SNRflag` | `str` | Smoothing label for the component table. |
| `i_fil` | `str` | Map ID, e.g. `"2"`. |
| `case` | `int` | Use −1 for valleys and 1 for peaks. Default `1`. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |

**Returns** — `None`. The output is the threshold catalogue.

### `void_minima`

Associate valley regions as the absolute S/N threshold decreases.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `path` | `str or Path` | Directory of the valley catalogues, normally `folderout/valleys_2k`. |
| `p_obj` | `str` | Use `"valleys"` for the tunnel finder. |
| `smooth_filter_set` | `float` | Gaussian width in arcmin used in the measurement. |
| `SNR` | `np.ndarray` | Signed S/N map. Valleys have negative S/N. |
| `fov_arcmin` | `float or tuple` | Field size in arcmin. |
| `threshold_value` | `int` | Starting absolute S/N level for the centre search. Default `4`. |
| `stop_th` | `int` | Lowest absolute S/N level in the persistence test. Default `3`. |

**Returns** — `(exist, x_v_arc, y_v_arc, snr_map)`. The last array is the sign-reversed S/N field.

### `void_radii`

Grow circular discs, interpolate the crossing, apply coverage and size cuts and remove overlaps.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `exist` | `bool` | Whether the preceding stage found candidates. |
| `folderout` | `str or Path` | Working directory for this map. |
| `snr_map` | `np.ndarray` | Sign-reversed S/N field returned by `void_minima`. |
| `fov_arcmin` | `float or tuple` | Field size in arcmin. |
| `threshold_value` | `int` | Starting absolute S/N level for the centre search. |
| `x_v_arc` | `array-like` | Candidate x offsets from the field centre [arcmin]. |
| `y_v_arc` | `array-like` | Candidate y offsets from the field centre [arcmin]. |
| `npixel` | `int or tuple` | Image dimensions in pixels, scalar for a square map. |
| `SNR_threshold` | `float` | Enclosed depth at the crossing. The reference value is 2.5. |
| `smooth_filter_set` | `float` | Gaussian width in arcmin used in the measurement. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |
| `minimum_edge_coverage` | `float` | Required fraction of the disc for an unmasked field. Default `0.75`. |
| `minimum_mask_coverage` | `float` | Required fraction when an explicit survey mask is supplied. Default `0.99`. |
| `save_diagnostics` | `bool` | Write per-candidate selection flags and coverage. Default `False`. |

**Returns** — `None`. Read the resulting `voids_radii.txt` with `load_void_catalogue`.

**Example**

```python
# Continue the connected_regions example in the same working directory.
found, x, y, depth = mystery.void_minima(valleys, "valleys", 2.5, sn, fov, 4, 3)
if found:
    mystery.void_radii(found, work, depth, fov, 4, x, y, shape,
                       SNR_threshold=2.5, smooth_filter_set=2.5, save_diagnostics=True)
```

### `load_void_catalogue`

Read a saved catalogue, retaining two dimensions even for one row.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `str or Path` | Input text file. |

**Returns** — An `(N, 3)` array of x, y and radius, or an empty `(0, 3)` array.

### `compare_void_catalogues`

Assign one-to-one matches by disc overlap using a linear assignment.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `reference_file` | `str or Path` | Reference catalogue with x, y and radius columns. |
| `detected_file` | `str or Path` | Detected catalogue in the same coordinate system. |
| `folderout` | `str or Path` | Destination of the optional comparison tables. |
| `minimum_iou` | `float` | Minimum disc intersection over union for a match. Default `0.3`. |
| `save_results` | `bool` | Write the comparison summary and one row per accepted pair. Default `True`. |

**Returns** — A dictionary containing indices, IoU, separations, radius ratios, completeness and purity relative to the chosen reference.

## Measure map and catalogue statistics

### `compute_PS`

Bin the Fourier power on a physical flat-sky multipole grid.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `input_map` | `np.ndarray` | Complete finite map in convergence units. |
| `FieldSize` | `float or tuple` | Angular field size in **degrees**. |
| `nbins` | `int` | Number of logarithmic Fourier edges. Default `128`. |
| `lrmin` | `float` | Lower log10 limit for the dimensionless Fourier radius. Default `-2`. |

**Returns** — `(ell, power)`. Empty bins can be non-finite.

### `map_PDF_and_Pl`

Compare the input and final convergence maps on the same field.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `SNR_final` | `np.ndarray` | Final signed signal-to-noise map. |
| `kappa_original` | `np.ndarray` | Original convergence without the added GSN or smoothing. |
| `kappa_final` | `np.ndarray` | Processed convergence in physical convergence units. |
| `fov_arcmin` | `float or tuple` | Field size in arcmin. |
| `smooth_filter_set` | `float` | Gaussian width in arcmin used in the measurement. |
| `points_PDF` | `int` | Histogram edge count, 512 in the driver. |
| `points_Pl` | `int` | Fourier radial edge count, 256 in the driver. |
| `compute_power` | `bool` | Use the complete-field FFT. Disable for masked data. Default `True`. |

**Returns** — `None`. Writes `PDF.txt` and, when requested, `Pl.txt`.

### `map_vsf`

Read `voids_radii.txt` in the working directory and count tunnels.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `num_bins` | `int` | Number of equal-width radius bins. |
| `log` | `bool` | Show the size function on logarithmic axes. Default `True`. |
| `bar` | `bool` | Use bars instead of markers and count errors. Default `False`. |
| `pltshow` | `bool` | Create a size-function plot. Default `True`. |

**Returns** — `(max_r, min_r, centres, counts, poisson_errors)`.

### `create_stacks_folders`

Prepare one profile directory for each radius interval. Explicit edges take precedence.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `min_r` | `float` | Lower radius boundary [arcmin]. |
| `max_r` | `float` | Upper radius boundary [arcmin]. |
| `i_fil` | `str` | Map ID, e.g. `"2"`. |
| `smooth_filter_set` | `float` | Numeric label in the profile directory name. The driver passes the radial S/N threshold. |
| `num_folders` | `int` | Number of radius classes. |
| `manual` | `bool` | Without explicit edges, True requests approximate equal populations and False uses the fixed reference edges. Default `True`. |
| `bin_edges` | `array-like or None` | Physical radius boundaries [arcmin], one more than the number of intervals. Default `None`. |

**Returns** — `(edges, folder_names)`.

### `report_void_radius_bins`

Print the population and measured radius range for every interval.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `void_catalogue` | `np.ndarray` | Columns x, y and radius, all in arcmin. |
| `bin_edges` | `array-like or None` | Physical radius boundaries [arcmin], one more than the number of intervals. |

**Returns** — A list of `(bin_id, lower, upper, actual_min, actual_max, count)` tuples.

## Measure shear and uncertainties

### `validate_radial_profile_configuration`

Validate the radial sampling before extracting profiles.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `profile_shells` | `int` | Number of shells per tunnel. |
| `profile_max_radius` | `float` | Outermost shell edge in units of the tunnel radius. |
| `minimum_normalized_shell_width` | `float` | Minimum permitted width of a shell in normalised units. Default `0.15`. |
| `print_summary` | `bool` | Print a short summary of the validated values. Default `True`. |

**Returns** — The dimensionless shell width.

### `bin_prof`

Bin convergence in annuli and, optionally, compute its cumulative radial mean.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `x` | `np.ndarray` | Per-pixel distance to the centre [arcmin]. |
| `y` | `np.ndarray` | Convergence value at each distance. |
| `nbins` | `int` | Number of **edges**. Use 33 for 32 shells. A negative value requests logarithmic bins. |
| `ngal` | `float` | Source number density [arcmin⁻²]. |
| `sigmagal` | `float` | Intrinsic ellipticity dispersion. |
| `rmin` | `float` | Inner radial edge [arcmin]. |
| `rmax` | `float` | Outer radial edge [arcmin]. |
| `cum` | `int` | Set to 1 to include the enclosed profile. Default `0`. |
| `log` | `bool` | Use logarithmic edges. Requires a strictly positive inner radius. Default `False`. |
| `pixel_area_arcmin2` | `float or None` | Pixel area in arcmin². When supplied, estimate GSN using valid pixel area. Default `None`. |

**Returns** — `(r_shell, k_shell, error_k_shell, std_k_shell, n_pixel_shell, GSN_shell)` when `cum=0`. With `cum=1` the result is `(r_shell, k_shell, error_k_shell, k_cum_shell, error_k_cum_shell, std_k_shell, n_pixel_shell, GSN_shell, GSN_3600_shell)`. The last entry is the historical `GSN_shell / 60` diagnostic.

**Example**

```python
import numpy as np
r = np.linspace(0.01, 5.0, 1000)
kappa = -0.02 * np.exp(-r**2)
profile = mystery.bin_prof(r, kappa, 33, 30., 0.3, 0., 5., cum=1)
gamma_t = profile[3] - profile[1]
```

### `shells_profile`

Measure individual convergence and shear profiles. Replaces earlier individual profile files in the supplied folders.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `i_fil` | `str` | Map ID, e.g. `"2"`. |
| `smooth_filter_set` | `float` | Gaussian width in arcmin used in the measurement. |
| `folder_names` | `sequence[str]` | Profile subdirectories ordered by increasing radius interval. |
| `kappa_final` | `np.ndarray` | Processed convergence in physical convergence units. |
| `equibins` | `array-like` | Physical tunnel radius edges [arcmin]. |
| `fov_arcmin` | `float or tuple` | Field size in arcmin. |
| `npixel` | `int or tuple` | Image dimensions in pixels, scalar for a square map. |
| `n_gal_set` | `float` | Galaxy number density [arcmin⁻²]. |
| `ell_err` | `float` | Intrinsic ellipticity dispersion. |
| `nbins` | `int` | Number of radial shells. |
| `fradius` | `float` | Diameter of the profile region in units of the tunnel radius. Use 10 to reach 5 radii. |
| `graph` | `bool` | Draw the individual profiles. Default `True`. |
| `survey_mask` | `array-like or None` | Valid footprint. True or finite positive pixels are retained. Default `None`. |

**Returns** — `(r_out, nbins, fradius)`. The radial grid is empty when no profile can be measured.

### `load_void_profile`

Check the radial grid and reconstruct the shear of a single tunnel.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `str or Path` | Input text file. |
| `rp` | `np.ndarray` | Required radial centres in units of the tunnel radius. |
| `nbins` | `int` | Number of radial shells. |

**Returns** — `(gamma_t, GSN_shell, shear_error_shell)`.

### `process_shear_map`

Stack profiles by radius class and across the full selected sample.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `l_c` | `str` | Lightcone label used in the stack filename. |
| `dirs` | `sequence[str]` | Radius-class folders in order of increasing radius. |
| `color` | `sequence[str]` | One Matplotlib colour per radius class. |
| `r_out` | `np.ndarray` | Normalised radial centres returned by `shells_profile`. |
| `nbins` | `int` | Number of radial shells. |
| `fradius` | `float` | Diameter of the profile region in units of the tunnel radius. Use 10 to reach 5 radii. |
| `plot` | `bool` | Draw the corresponding diagnostic figures. |
| `bin_edges` | `array-like or None` | Physical radius boundaries [arcmin], one more than the number of intervals. Default `None`. |

**Returns** — `None`. Writes the unweighted and diagnostic weighted stacks and the profile matrix.

### `inverse_variance_stack`

Compute a separate diagnostic weighted stack, excluding non-positive weights.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `values` | `np.ndarray` | Profile values in rows, shell index in columns. |
| `errors` | `np.ndarray` | Per-profile standard errors aligned with `values`. |

**Returns** — `(weighted_mean, weighted_error)`, one value per shell.

### `calculate_covariance_matrix`

Estimate the raw sample covariance across individual profiles.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `profiles` | `np.ndarray` | Matrix of individual profiles with shape `(N, nbins)`. |
| `plot` | `bool` | Draw the corresponding diagnostic figures. Default `False`. |

**Returns** — `(covariance, diagonal, standard_deviation, correlation)`.

**Example**

```python
import numpy as np
profiles = np.loadtxt(out / "txt_map" / "map_shear_profiles", ndmin=2)
cov, diag, sd, corr = mystery.calculate_covariance_matrix(profiles)
error_on_mean = sd / np.sqrt(len(profiles))
```

### `calculate_stat_error`

Estimate the covariance error, jackknife, bootstrap and regularised inverse diagnostics.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `profiles__` | `np.ndarray` | Finite matrix of individual shear profiles, one row per tunnel. |
| `nbins` | `int` | Number of radial shells. |
| `n` | `int` | Number of bootstrap resamples, at least two. |
| `plot_cov` | `bool` | Draw covariance diagnostics. Default `False`. |

**Returns** — `(cov_error, jackknife_error, bootstrap_error, hartlap_error, inverse_covariance)`. The corrected diagnostic requires more than `nbins + 2` profiles.

### `export_shear_diagnostics`

Write class means and, for multiple profiles, sample covariance, correlation and coverage.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `folderout` | `str or Path` | Working directory for this map. |
| `lightcone_id` | `str or int` | Lightcone identifier used in exported filenames. |
| `folder_names` | `sequence[str]` | Profile subdirectories ordered by increasing radius interval. |
| `r_out` | `np.ndarray` | Normalised radial centres returned by `shells_profile`. |
| `nbins` | `int` | Number of radial shells. |

**Returns** — `None`. See [file formats](outputs.md).
