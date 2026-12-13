# How the finder measures a tunnel

[Quick start](../README.md) · [Parameters](parameters.md) · [API](api.md) · [Output columns](outputs.md)

## 1. Prepare the convergence and detection fields

The [example convergence map](../data/README.md) comes from DUSTGRAIN-pathfinder. See [Giocoli et al. (2018)](https://doi.org/10.1093/mnras/sty2465) for the simulations and map construction, and [Maggiore et al. (2025)](https://doi.org/10.1051/0004-6361/202554968) for the tunnel analysis.

For a simulated field, define $A_\mathrm{pix}$ as the angular pixel area in arcmin², $n_\mathrm{gal}$ as the source density in arcmin⁻², and $\sigma_\epsilon$ as the intrinsic ellipticity dispersion. Draw an independent Gaussian value for the galaxy shape noise (GSN) in each pixel with variance

$$
\sigma^2_\mathrm{pix}=\frac{\sigma_\epsilon^2}{2 n_\mathrm{gal} A_\mathrm{pix}}.
$$

Smooth the sum of the raw convergence and this realisation. The angular filter uses $W(\theta)\propto \exp[-\theta^2/\theta_G^2]$. Thus a width $\theta_G$ corresponds to a SciPy standard deviation of $\theta_G/\sqrt{2}$ in angular units. The discrete width along each axis depends on its pixel scale.

$$
\kappa_\mathrm{final}=W\ast(\kappa_\mathrm{raw}+n),\qquad
\sigma_\mathrm{GSN}^2=\frac{\sigma_\epsilon^2}{4\pi n_\mathrm{gal}\theta_G^2},\qquad
\nu=\frac{\kappa_\mathrm{final}}{\sigma_\mathrm{GSN}}.
$$

Use $\nu$ for detection and $\kappa_\mathrm{final}$ for shear. This distinction keeps the shear dimensionless in the physical convergence normalisation. The GSN normalisation is the analytic value for uniform density. It is not a spatially varying estimate near a mask.

### Survey masks

For an input mask $M$, retain only finite, valid pixels. The filtered map is the ratio of two convolutions, $[W\ast(M\kappa)]/[W\ast M]$. The support map $W\ast M$ must reach `minimum_smoothing_support`. Excluded pixels do not enter the denominator as valid observations. The default unmasked filter has reflective boundaries. Masked smoothing uses zero support outside the footprint. Even an all-true mask activates the stricter survey treatment.

For an observed map with GSN already present, use [the prepared-map interface](api.md#prepare_observed_convergence_map). Adding a second draw would change the detection field.

## 2. Locate the centres

The finder uses the depth field $D=-\nu$. A positive level of 4 corresponds to $\nu\leq-4$. The code records eight-connected components at half-integer levels from 0 through 4. It cleans the component tables, then follows the candidates at 4 through 3.5 to 3 in the reference run. The centres are expressed as offsets from the field centre in arcmin. Increasing column index gives increasing $x$ and increasing row index gives increasing $y$.

A candidate at this stage has no final physical radius. The intermediate area-equivalent radius $\sqrt{A/\pi}$ helps associate regions across levels. The next step determines the catalogue radius.

## 3. Measure the radius in a disc

For a trial disc $C(R)$ and valid pixels $M$, compute

$$
\overline{D}(<R)=
\frac{\sum_{p\in C(R)\cap M}D_p}{|C(R)\cap M|},\qquad
f(R)=\frac{|C(R)\cap M|}{|C(R)|}.
$$

The denominator of the mean counts valid disc pixels. The denominator of the coverage fraction counts the full rasterised disc, including the part outside the image. Pixel distances use the two angular scales. The radius search preserves the original half-pixel convention. Steps are set by the finer pixel scale.

1. Grow the disc while the enclosed mean is at or above the crossing threshold. Check coverage at every trial radius. The default minimum is 0.75 for the unmasked field and 0.99 with a survey mask.
2. Keep the last radius above or equal to 2.5 and the first below it. Interpolate linearly between those measurements. Reject unbracketed crossings.
3. With a survey mask, also require full valid coverage out to $R_\mathrm{v}+\theta_G$. Reject $R_\mathrm{v}<\theta_G$.
4. Process candidates from largest to smallest. A smaller candidate is removed when the centre separation satisfies $d\leq\max[R_\mathrm{large},0.75(R_\mathrm{large}+R_\mathrm{small})]$.

The [diagnostics](outputs.md) report the status of each candidate. The final catalogue can contain a radius outside the range selected for shear.

## 4. Measure abundance and shear

The per-map size function is a **count** in each equal-width radius bin. The limits are the integer part of the smallest radius and one plus the integer part of the largest radius. The `log` option controls the axes only. Combine maps using a common set of bin edges before interpreting changes in abundance. Divide by effective area and bin width if the desired observable is a differential surface density.

For each selected tunnel and shell centre $r_b$, compute

$$
\gamma_{t,b}=\overline{\kappa}_\mathrm{final}(\leq r_b)-
               \langle\kappa_\mathrm{final}\rangle_{\mathrm{shell}\ b}.
$$

The first term includes valid pixels up to the shell **centre**. The second uses all valid pixels in the annulus. Each tunnel has its own angular radius. The default common grid has 32 equally spaced shells from 0 to $5R_\mathrm{v}$. A tunnel with a partially covered outer shell can contribute. Check the coverage file before interpreting the outskirts. An empty shell yields an undefined measurement. The stack requires complete finite profiles.

The main stack is the arithmetic mean of the individual profiles, reconstructed from the saved convergence columns. The weighted estimates are diagnostics. Selecting centres and measuring shear on the same noisy field can produce a conditional GSN component. A deep minimum alone does not quantify the cosmological information.

## 5. Interpret the error estimates

For $N$ individual profiles with mean $\bar\gamma_b$, the raw within-map covariance and the quoted standard error are

$$
C_{bc}=\frac{1}{N-1}\sum_{i=1}^N
(\gamma_{i,b}-\bar\gamma_b)(\gamma_{i,c}-\bar\gamma_c),
\qquad e_b=\sqrt{C_{bb}/N}.
$$

- The full-stack error bars use $e_b$. For each radius class the plot uses leave-one-tunnel-out jackknife errors. For an unweighted mean they agree analytically with the standard error of that sample.
- `ERROR_BOOTSTRAP` uses the sample standard deviation of 100 resampled full-stack means. Resampling uses a separate deterministic seed. The earlier radius-bin calculations consume draws from the same bootstrap stream.
- A single profile has no sample covariance. Its statistical errors are undefined. A constant radial bin can have zero variance and undefined correlations.
- `cov_mat` and `corr_mat` use the raw sample. Regularisation of helper inverse matrices does not enter the saved raw covariance or `gt_MEAN`.
- The VSF bars show $\sqrt{N_b}$. Pixel scatter, area-based GSN estimates and within-map errors ignore different sources of correlation. Tunnels can share pixels and large-scale structure. Use independent realisations to estimate survey-level uncertainty.

## 6. Map statistics

`PDF.txt` reports separate density histograms of the input convergence, final convergence and detection S/N on their common valid pixels. The input curve is unsmoothed. The processed curve includes both smoothing and GSN.

For complete fields, `compute_PS` bins the squared modulus of the two-dimensional FFT divided by the square of the pixel count. The power normalisation is the field area in radians squared divided by $(2\pi)^2$. `Pl.txt` stores the power, while the plot multiplies it by $\ell^2$. Empty or non-positive paired bins are excluded from the exported comparison. The driver omits this FFT estimate for masked maps because it does not correct for the mask window.
