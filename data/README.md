# Example convergence map

The single example is [`LCDM/00/2_kappaBApp.fits`](LCDM/00/2_kappaBApp.fits). It is the DUSTGRAIN-pathfinder LCDM convergence field distributed with [the original release](https://github.com/LeonardoMaggiore/PyTwinPeaks/tree/v0.1.0). Its contents are unchanged.

| Field | Value |
| --- | --- |
| Simulation | DUSTGRAIN-pathfinder, LCDM |
| Lightcone | `00` |
| Source map ID | `2` |
| Source redshift from the header | 1.00094343049 |
| SHA-256 | `cdb1f27e98d21508a2ef3312c6af8c3ae3a7dd184dfa014c36079ddcb49268df` |

If you use this map, please acknowledge the DUSTGRAIN-pathfinder team and cite [Giocoli, Baldi & Moscardini (2018)](https://doi.org/10.1093/mnras/sty2465) for the simulations, light cones and construction of the weak-lensing maps. See [Maggiore et al. (2025)](https://doi.org/10.1051/0004-6361/202554968) for the PyTwinPeaks method and its application to these maps.

The [MIT licence](../LICENSE) for PyTwinPeaks does not cover this FITS file and grants no right to redistribute it. Rights in the simulation data remain with their respective holders. Check the applicable permissions before redistributing or reusing the data.

To use your own simulations, place each file under `<root>/<cosmology>/<lightcone>/<map_id>_kappaBApp.fits` and pass the identifiers to [`run_batch`](../docs/api.md#run_batch). For a single map, [`run_map`](../docs/api.md#run_map) accepts any path. See [the FITS conventions](../docs/parameters.md) before replacing the input.
