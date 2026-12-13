# Reproduce the LC00 example

[Quick start](../README.md) · [Change log](../CHANGELOG.md) · [Method](methodology.md)

## Reference input

The example uses the DUSTGRAIN-pathfinder LCDM convergence map `data/LCDM/00/2_kappaBApp.fits`. See [Giocoli, Baldi & Moscardini (2018)](https://doi.org/10.1093/mnras/sty2465) for the simulations and map construction. The SHA-256 of the input is

```text
cdb1f27e98d21508a2ef3312c6af8c3ae3a7dd184dfa014c36079ddcb49268df
```

Check it with `shasum -a 256 data/LCDM/00/2_kappaBApp.fits` on macOS or `sha256sum` on Linux. The [original file](https://github.com/LeonardoMaggiore/PyTwinPeaks/blob/v0.1.0/data/LCDM/00/2_kappaBApp.fits) is available at the historical tag.

## Reference measurements

| Finder | GSN strategy | Effective GSN seed | Bootstrap seed | Candidates | Retained | Stacked |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [v0.1.0](https://github.com/LeonardoMaggiore/PyTwinPeaks/tree/v0.1.0) | direct | 1234 | — | 86 | 85 | — |
| v1.0.0 | direct | 1234 | 1821758205 | 86 | 79 | 79 |
| v1.0.0 | derived | 2093418128 | 1112721321 | 95 | 75 | 74 |

The first two runs isolate the finder revision. Both start from the same S/N field and the same 86 candidates. In the revised direct run, six candidates fail edge coverage and one is removed for overlap. The retained radius classes contain 14, 26 and 39 tunnels. The minimum of the unweighted stack is −0.0068553 at $r/R_\mathrm{v}=1.015625$.

![Comparison of the historical and revised LC00 catalogues and the radii of matched centres](figures/lc00-comparison.png)

The plot pairs the 79 centres with identical saved x and y coordinates. The reported change is the median of $100(R_\mathrm{new}/R_\mathrm{old}-1)$ over those pairs. Only the displayed background is downsampled. This field illustrates how the radius estimator and coverage criteria affect the catalogue. It cannot establish a population-wide change.

The last two rows show the effect of a different GSN draw at fixed analysis settings. In the derived run a tunnel exceeds the 15 arcmin upper edge of the stack. It remains in the size function. The [seed calculation](parameters.md#the-two-seeds-in-a-run) is independent of which other files are on disk.

## Tests

Use the [reference installation](../README.md#quick-start) with Python 3.11. The checks were run with NumPy 1.24.3, SciPy 1.11.1, Matplotlib 3.7.2, scikit-image 0.20.0 and Astropy 5.3.4. These versions are pinned in [requirements.txt](../requirements.txt).

A second installation with NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, scikit-image 0.26.0 and Astropy 8.0.3 passed the full suite and reproduced both catalogue and stack sizes. The byte-level reference below applies to the pinned environment.

```bash
# Fast tests, including synthetic masks, circle growth and shear.
python -m unittest discover -s tests -v

# Both real GSN strategies, the exported figures and verified reuse.
PYTWINPEAKS_FULL=1 python -m unittest discover -s tests -v

# Additionally require exact bytes for the eleven summary tables per strategy.
PYTWINPEAKS_FULL=1 PYTWINPEAKS_STRICT=1 python -m unittest discover -s tests -v
```

The reference SHA-256 values are stored in [tests/lc00.json](../tests/lc00.json). Byte-level checks can be sensitive to numerical libraries and hardware. Compare the input hash, counts, catalogue, shared radial coordinates and full profiles before interpreting a difference. Files such as logs and rendered PDFs are excluded from the reference hashes.

During release validation, both revised workflows were also compared with the independent single-map implementation on LC00. The direct comparison covered 102 numerical files and the derived comparison covered 97. They include the nine intermediate catalogues, eleven summary tables, three radius-class stacks and all individual profiles in each case. All matched byte for byte in the verification environment.
