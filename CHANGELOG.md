# Changes

## 1.0.0 · 13 December 2026

### Measurement

- Measure the mean depth in the valid part of a circular disc. Interpolate a bracketed crossing and record the rejection reason for each candidate.
- Separate finite-map edge coverage from explicit survey masks. Support anisotropic flat-sky pixels, mask-normalised smoothing and an additional margin for masked fields.
- Track observed area and shell completeness for individual profiles. Retain raw sample covariance and correlation alongside the map mean.
- Preserve the unweighted stack, the level sequence 4 → 3 and the radius threshold 2.5 in the reference configuration.

### Running the finder

- Use `FinderConfig` and `run_map` for a single field, or `run_batch` for explicit suites. The examples start from the same LCDM lightcone 00.
- Separate the GSN draw and the bootstrap. Record both seeds, the exact input, the configuration and checksums. Verify a completed directory before reuse.
- Replace the former notebook-specific path setup with a portable package and relative output paths. Plotting uses Matplotlib without requiring a system TeX installation.

### Attribution

- Release the software under the MIT licence, excluding the DUSTGRAIN-pathfinder FITS from [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465). Include software and paper references in the GitHub and Zenodo metadata.

### Migration

The import `from pyTwinPeaks import Finder_functions as mystery` is unchanged. The notebooks now use the high-level drivers. Legacy routines for copying and deleting files and the old aggregate plotting helpers are outside the supported API. Low-level radius measurements now require an explicit smoothing scale. Map-level tables are in `txt_map/`. Use the [output guide](docs/outputs.md) when adapting a reader.

For the same LC00 detection field, the revised catalogue has 79 tunnels and the original has 85. See [the controlled comparison](docs/reproducibility.md) before comparing versions.

## 0.1.0 · Historical snapshot

[Tag v0.1.0](https://github.com/LeonardoMaggiore/PyTwinPeaks/tree/v0.1.0) preserves the public code at commit `3f70dfa` of 14 November 2025, including its original notebooks, package and example data.
