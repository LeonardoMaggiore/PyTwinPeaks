"""Detection and shear measurement for individual flat-sky convergence maps."""

import glob
import hashlib
import io
import json
import os
import re
import tempfile
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path as FilePath

import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.fftpack as fftengine
import skimage.measure
from astropy.io import fits
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import linear_sum_assignment

from . import __version__


def create_equibins(data, min_r, max_r, num_folders):
    if num_folders < 2:
        raise ValueError("The number of folders must be at least 2")

    num_elements_per_folder = len(data) // num_folders

    folder_edges = []

    for i in range(1, num_folders):
        index = i * num_elements_per_folder
        folder_edges.append(round(data[index], 2))

    if any(edge in data for edge in folder_edges):
        for i in range(num_folders):
            start_index = i * num_elements_per_folder
            end_index = start_index + num_elements_per_folder + 1
            if i == num_folders - 1:
                end_index = len(data)
            if i == 0:
                print(
                    f"Stack {i + 1}: {data[start_index:end_index]}, number of elements: {end_index - start_index}"
                )
            else:
                print(
                    f"Stack {i + 1}: {data[start_index + 1 : end_index]}, number of elements: {len(data[start_index + 1 : end_index])}"
                )

    else:
        for i in range(num_folders):
            start_index = i * num_elements_per_folder
            end_index = start_index + num_elements_per_folder
            if i == num_folders - 1:
                end_index = len(data)
            print(
                f"Stack {i + 1}: {data[start_index:end_index]}, number of elements: {end_index - start_index}"
            )

    equibins = [min_r] + folder_edges + [max_r]

    return equibins


def create_stacks_folders(
    folderout, min_r, max_r, i_fil, smooth_filter_set, num_folders, manual=True, bin_edges=None
):
    """
    Create the folders used to stack void profiles in physical-radius bins.
    Explicit bin_edges take precedence over automatically generated or fixed paper bins.
    """
    radii = np.genfromtxt(os.path.join(folderout, "voids_radii.txt"), usecols=2, skip_header=1, ndmin=1)
    radii = np.sort(np.asarray(radii, dtype=float).reshape(-1))
    radii = radii[np.isfinite(radii) & (radii > 0.0)]

    if radii.size == 0:
        raise ValueError("No valid positive void radii were found in voids_radii.txt")
    # Use explicitly supplied physical radius bins when available
    if bin_edges is not None:
        equibins = np.asarray(bin_edges, dtype=float).reshape(-1)
    # Otherwise calculate approximately equally populated radius bins
    elif manual:
        equibins = np.asarray(create_equibins(radii, min_r, max_r, num_folders), dtype=float).reshape(-1)
    # Preserve the fixed radius bins adopted for the paper analysis
    else:
        equibins = np.array([1.0, 3.79, 4.85, 15.0], dtype=float)
    # Check that the supplied number of folders agrees with the radius-bin definition
    if equibins.size != num_folders + 1:
        raise ValueError(
            f"{num_folders} folders require exactly {num_folders + 1} radius-bin edges; found {equibins.size}"
        )
    if np.any(~np.isfinite(equibins)) or np.any(np.diff(equibins) <= 0.0):
        raise ValueError("The void-radius bin edges must be finite and strictly increasing")

    folder_names = []

    # Create one output directory for each physical void-radius interval
    for i in range(equibins.size - 1):
        folder_name = f"voids_{i_fil}k_SNR{smooth_filter_set}_{equibins[i]}-{equibins[i + 1]}"
        folder_names.append(folder_name)
        os.makedirs(os.path.join(folderout, folder_name), exist_ok=True)

    return equibins, folder_names


def validate_radial_profile_configuration(
    profile_shells, profile_max_radius, minimum_normalized_shell_width=0.15, print_summary=True
):
    """
    Validate the radial sampling adopted for the stacked shear profiles.
    Parameters
    ----------
    profile_shells : int
        Number of normalized radial shells.

    profile_max_radius : float
        Maximum profile radius in units of R_v.

    minimum_normalized_shell_width : float, optional
        Minimum allowed shell width in normalized r/R_v units.

    print_summary : bool, optional
        If True, print a summary of the validated configuration.

    Returns
    -------
    normalized_shell_width : float
        Width of each radial shell in normalized r/R_v units.
    """
    # The number of shells must be a strictly positive integer
    if (
        isinstance(profile_shells, (bool, np.bool_))
        or not isinstance(profile_shells, (int, np.integer))
        or profile_shells <= 0
    ):
        raise ValueError("profile_shells must be a positive integer")
    # The maximum normalized radius must be finite and strictly positive
    if (
        not np.isscalar(profile_max_radius)
        or not np.isfinite(profile_max_radius)
        or profile_max_radius <= 0.0
    ):
        raise ValueError("profile_max_radius must be finite and strictly positive")
    # The minimum permitted radial resolution must also be physically meaningful
    if (
        not np.isscalar(minimum_normalized_shell_width)
        or not np.isfinite(minimum_normalized_shell_width)
        or minimum_normalized_shell_width <= 0.0
    ):
        raise ValueError("minimum_normalized_shell_width must be finite and strictly positive")

    # Calculate the normalized width of every radial shell
    normalized_shell_width = float(profile_max_radius) / profile_shells

    # Reject configurations with shells that are too narrow for the map resolution
    if normalized_shell_width < minimum_normalized_shell_width:
        raise ValueError(
            f"The normalized shell width is too small: Δ(r/R_v)={normalized_shell_width:.5f} < {minimum_normalized_shell_width:.2f}. Reduce profile_shells or increase profile_max_radius."
        )
    if print_summary:
        print(
            f"Radial profile configuration: {profile_shells} shells, 0 < r/R_v < {profile_max_radius:g}, Δ(r/R_v)={normalized_shell_width:.5f}"
        )

    return normalized_shell_width


def report_void_radius_bins(void_catalogue, bin_edges):
    """
    Print the nominal and actually populated physical void-radius ranges.
    The interval convention is identical to shells_profile:
    all bins are left-inclusive and right-exclusive, except for the final bin, which includes both boundaries.

    Parameters
    ----------
    void_catalogue : array-like
        Final void catalogue. The third column must contain R_v in arcmin.

    bin_edges : array-like
        Strictly increasing physical void-radius bin edges in arcmin.

    Returns
    -------
    summary : list of tuple
        One tuple per radius bin containing:
        bin number, lower edge, upper edge, actual minimum radius,
        actual maximum radius and number of selected voids.
        Empty bins contain NaN for the actual minimum and maximum.
    """
    void_catalogue = np.asarray(void_catalogue, dtype=float)
    bin_edges = np.asarray(bin_edges, dtype=float).reshape(-1)

    # Preserve a two-dimensional catalogue also when only one void is present
    if void_catalogue.ndim == 1:
        void_catalogue = void_catalogue[np.newaxis, :]

    if void_catalogue.ndim != 2 or void_catalogue.shape[1] < 3:
        raise ValueError("void_catalogue must be a two-dimensional array with at least three columns")
    if void_catalogue.shape[0] == 0:
        raise ValueError("void_catalogue is empty")
    if bin_edges.size < 2:
        raise ValueError("bin_edges must contain at least two radius edges")
    if np.any(~np.isfinite(bin_edges)) or np.any(np.diff(bin_edges) <= 0.0):
        raise ValueError("bin_edges must be finite and strictly increasing")

    catalogue_radii = void_catalogue[:, 2]

    # The final scientific catalogue is expected to contain only finite positive radii
    if np.any(~np.isfinite(catalogue_radii)) or np.any(catalogue_radii <= 0.0):
        raise ValueError("The void catalogue contains non-finite or non-positive radii")

    print(
        f"Actual catalogue range: {np.min(catalogue_radii):.5f} <= R_v <= {np.max(catalogue_radii):.5f} arcmin"
    )
    print(f"Stacking bin edges: {bin_edges.tolist()}")

    summary = []
    total_selected = 0

    for i in range(bin_edges.size - 1):
        min_radius = bin_edges[i]
        max_radius = bin_edges[i + 1]
        final_bin = i == bin_edges.size - 2

        # Use exactly the same boundary convention adopted by shells_profile
        if final_bin:
            selected = (catalogue_radii >= min_radius) & (catalogue_radii <= max_radius)
            nominal_interval = f"[{min_radius}, {max_radius}]"
        else:
            selected = (catalogue_radii >= min_radius) & (catalogue_radii < max_radius)
            nominal_interval = f"[{min_radius}, {max_radius})"

        selected_radii = catalogue_radii[selected]
        total_selected += selected_radii.size

        if selected_radii.size > 0:
            actual_min = np.min(selected_radii)
            actual_max = np.max(selected_radii)
            print(
                f"Bin {i + 1}: nominal {nominal_interval} arcmin, actual [{actual_min:.5f}, {actual_max:.5f}] arcmin, N={selected_radii.size}"
            )
        else:
            actual_min = np.nan
            actual_max = np.nan
            print(f"Bin {i + 1}: nominal {nominal_interval} arcmin, empty")

        summary.append((i + 1, min_radius, max_radius, actual_min, actual_max, selected_radii.size))

    # Report voids falling outside the supplied stacking range
    n_outside = catalogue_radii.size - total_selected

    if n_outside > 0:
        print(f"WARNING: {n_outside} voids fall outside the supplied stacking-bin range")
    else:
        print(f"All {catalogue_radii.size} voids are assigned to one stacking bin")

    return summary


def write_map(fileout, data, fov, zs, npixel=None):
    """
    Write a flat-sky convergence map and its angular geometry to a FITS file.
    fov is expressed in degrees and can be either a scalar or
    (fov_y_deg, fov_x_deg).
    """
    data = np.asarray(data)

    if data.ndim != 2:
        raise ValueError("data must be a two-dimensional map")

    # Validate the optional declared pixel dimensions
    if npixel is not None:
        if np.isscalar(npixel):
            expected_shape = (int(npixel), int(npixel))
        else:
            npixel_values = np.asarray(npixel, dtype=int).reshape(-1)

            if npixel_values.size != 2:
                raise ValueError("npixel must be either a scalar or (npixel_y, npixel_x)")

            expected_shape = (int(npixel_values[0]), int(npixel_values[1]))

        if expected_shape != data.shape:
            raise ValueError("npixel is not consistent with data.shape")

    # Interpret a scalar FOV as a square field and a pair as (FOV_y, FOV_x)
    fov_values = np.asarray(fov, dtype=float)

    if fov_values.ndim == 0:
        fov_y_deg = float(fov_values)
        fov_x_deg = float(fov_values)
    else:
        fov_values = fov_values.reshape(-1)

        if fov_values.size != 2:
            raise ValueError("fov must be either a scalar or (fov_y_deg, fov_x_deg)")

        fov_y_deg = float(fov_values[0])
        fov_x_deg = float(fov_values[1])

    if not np.isfinite(fov_y_deg) or not np.isfinite(fov_x_deg) or fov_y_deg <= 0.0 or fov_x_deg <= 0.0:
        raise ValueError("The angular field dimensions must be finite and positive")

    hdu = fits.PrimaryHDU(data=data)
    header = hdu.header

    # Preserve the original keyword for square angular fields
    if np.isclose(fov_y_deg, fov_x_deg, rtol=0.0, atol=1.0e-14):
        header["HIERARCH PHYSICALSIZE"] = fov_x_deg
    else:
        header["HIERARCH PHYSICALSIZEY"] = fov_y_deg
        header["HIERARCH PHYSICALSIZEX"] = fov_x_deg

    header["HIERARCH REDSHIFTSOURCE"] = zs
    hdu.writeto(fileout, overwrite=True)


def read_map(filin, print_summary=True):
    """
    Read a flat-sky convergence map and return backward-compatible geometry.
    Square maps return scalar geometry values.
    Rectangular maps return values ordered as (y, x).
    """
    with fits.open(filin) as hdul:
        kappa = np.asarray(hdul[0].data)
        hdr = hdul[0].header.copy()

    if kappa.ndim != 2:
        raise ValueError("The FITS map must be two-dimensional")

    map_ny, map_nx = kappa.shape

    # Read the source redshift using either the standard or HIERARCH representation
    if "REDSHIFTSOURCE" in hdr:
        zs = float(hdr["REDSHIFTSOURCE"])
    elif "HIERARCH REDSHIFTSOURCE" in hdr:
        zs = float(hdr["HIERARCH REDSHIFTSOURCE"])
    else:
        raise KeyError("The FITS header does not contain REDSHIFTSOURCE")

    # Read separate rectangular FOV keywords when available
    if "PHYSICALSIZEY" in hdr and "PHYSICALSIZEX" in hdr:
        fov_y_deg = float(hdr["PHYSICALSIZEY"])
        fov_x_deg = float(hdr["PHYSICALSIZEX"])
    elif "HIERARCH PHYSICALSIZEY" in hdr and "HIERARCH PHYSICALSIZEX" in hdr:
        fov_y_deg = float(hdr["HIERARCH PHYSICALSIZEY"])
        fov_x_deg = float(hdr["HIERARCH PHYSICALSIZEX"])
    elif "PHYSICALSIZE" in hdr:
        fov_y_deg = float(hdr["PHYSICALSIZE"])
        fov_x_deg = float(hdr["PHYSICALSIZE"])
    elif "HIERARCH PHYSICALSIZE" in hdr:
        fov_y_deg = float(hdr["HIERARCH PHYSICALSIZE"])
        fov_x_deg = float(hdr["HIERARCH PHYSICALSIZE"])
    else:
        raise KeyError("The FITS header does not contain the angular field size")

    fov_y_arcmin = fov_y_deg * 60.0
    fov_x_arcmin = fov_x_deg * 60.0
    pixel_size_y_arcmin = fov_y_arcmin / map_ny
    pixel_size_x_arcmin = fov_x_arcmin / map_nx

    # Preserve scalar outputs for the original square-map case
    square_geometry = map_ny == map_nx and np.isclose(fov_y_arcmin, fov_x_arcmin, rtol=0.0, atol=1.0e-14)

    if square_geometry:
        npixel = map_nx
        fov_arcmin = fov_x_arcmin
        pixel_size_arcmin = pixel_size_x_arcmin
    else:
        npixel = (map_ny, map_nx)
        fov_arcmin = (fov_y_arcmin, fov_x_arcmin)
        pixel_size_arcmin = (pixel_size_y_arcmin, pixel_size_x_arcmin)

    if print_summary:
        print("fov [deg] = ", fov_x_deg if square_geometry else (fov_y_deg, fov_x_deg))
        print("number of pixels = ", map_nx if square_geometry else (map_ny, map_nx))
        print("zs = ", zs)
        print("pixel size [arcmin] = ", pixel_size_arcmin)
    return kappa, zs, npixel, pixel_size_arcmin, fov_arcmin


def normalise_survey_mask(data, survey_mask=None):
    """
    Build a boolean mask compatible with the data.
    True  = valid pixel
    False = excluded pixel
    If it is None , all finite-pixels are valid.
    """
    data = np.asarray(data)
    finite_data = np.isfinite(data)

    if survey_mask is None:
        return finite_data

    mask = np.asarray(survey_mask)

    if mask.shape != data.shape:
        raise ValueError("survey_mask and data should have the same shape")

    if mask.dtype == np.bool_:
        valid_mask = mask.copy()
    else:
        valid_mask = np.isfinite(mask) & (mask > 0)

    return valid_mask & finite_data


def normalise_flat_sky_geometry(data, fov_arcmin, npixel=None):
    """
    Validate a two-dimensional flat-sky map and return its angular geometry.

    fov_arcmin can be either a scalar for a square angular field or
    (fov_y_arcmin, fov_x_arcmin) for a rectangular angular field.

    npixel can be either a scalar for a square map or
    (npixel_y, npixel_x) for a rectangular map.
    """
    data = np.asarray(data)

    if data.ndim != 2:
        raise ValueError("data must be a two-dimensional map")

    map_ny, map_nx = data.shape

    # Validate the declared map dimensions
    if npixel is not None:
        if np.isscalar(npixel):
            expected_shape = (int(npixel), int(npixel))
        else:
            npixel_values = np.asarray(npixel, dtype=int).reshape(-1)

            if npixel_values.size != 2:
                raise ValueError("npixel must be either a scalar or (npixel_y, npixel_x)")

            expected_shape = (int(npixel_values[0]), int(npixel_values[1]))

        if expected_shape != data.shape:
            raise ValueError("npixel is not consistent with the map shape")

    # Interpret a scalar FOV as a square field and a pair as (FOV_y, FOV_x)
    fov_values = np.asarray(fov_arcmin, dtype=float)

    if fov_values.ndim == 0:
        fov_y_arcmin = float(fov_values)
        fov_x_arcmin = float(fov_values)
    else:
        fov_values = fov_values.reshape(-1)

        if fov_values.size != 2:
            raise ValueError("fov_arcmin must be either a scalar or (fov_y_arcmin, fov_x_arcmin)")

        fov_y_arcmin = float(fov_values[0])
        fov_x_arcmin = float(fov_values[1])

    if (
        not np.isfinite(fov_y_arcmin)
        or not np.isfinite(fov_x_arcmin)
        or fov_y_arcmin <= 0.0
        or fov_x_arcmin <= 0.0
    ):
        raise ValueError("The angular field dimensions must be finite and positive")

    # Calculate the physical angular dimensions and area of one pixel
    pixel_size_y_arcmin = fov_y_arcmin / map_ny
    pixel_size_x_arcmin = fov_x_arcmin / map_nx
    pixel_area_arcmin2 = pixel_size_y_arcmin * pixel_size_x_arcmin

    return (
        map_ny,
        map_nx,
        fov_y_arcmin,
        fov_x_arcmin,
        pixel_size_y_arcmin,
        pixel_size_x_arcmin,
        pixel_area_arcmin2,
    )


def normalise_pixel_sigma(sigma_in_pix):
    """Return a scalar or (sigma_y, sigma_x) Gaussian width in pixel units."""
    sigma_values = np.asarray(sigma_in_pix, dtype=float)

    if sigma_values.ndim == 0:
        sigma_value = float(sigma_values)
        if not np.isfinite(sigma_value) or sigma_value <= 0.0:
            raise ValueError("sigma_in_pix must be finite and positive")
        return sigma_value

    sigma_values = sigma_values.reshape(-1)

    if sigma_values.size != 2:
        raise ValueError("sigma_in_pix must be either a scalar or (sigma_y, sigma_x)")
    if np.any(~np.isfinite(sigma_values)) or np.any(sigma_values <= 0.0):
        raise ValueError("All sigma_in_pix values must be finite and positive")

    # Preserve the original scalar Gaussian-filter path when both axes are equivalent
    if np.isclose(sigma_values[0], sigma_values[1], rtol=0.0, atol=1.0e-14):
        return float(sigma_values[0])

    return float(sigma_values[0]), float(sigma_values[1])


def smooth(map, sigma_in_pix):
    """
    Smooth a flat-sky map with the Gaussian convention used by
    Lin & Kilbinger (2014) and Van Waerbeke (2000).
    sigma_in_pix can be either a scalar or (sigma_y, sigma_x).
    """
    sigma_in_pix = normalise_pixel_sigma(sigma_in_pix)

    # scipy uses exp(-0.5 theta^2/sigma^2), while the adopted filter uses exp(-theta^2/sigma^2)
    sigma_scipy = np.asarray(sigma_in_pix, dtype=float) / np.sqrt(2.0)

    if sigma_scipy.ndim == 0:
        sigma_scipy = float(sigma_scipy)
    else:
        sigma_scipy = tuple(sigma_scipy)
    return scipy.ndimage.gaussian_filter(map, sigma=sigma_scipy)


def masked_gaussian_smooth(data, sigma_in_pix, survey_mask, minimum_support=0.99, truncate=4.0):
    """
    Smooth a flat-sky map using a survey-mask-normalised Gaussian convolution.
    sigma_in_pix can be either a scalar or (sigma_y, sigma_x), allowing an
    isotropic angular filter on maps with different pixel scales along the axes.

    The smoothed field is calculated as
        Gaussian(data * mask) / Gaussian(mask)
    so that masked pixels do not artificially bias the field
    towards zero close to survey edges and internal mask holes.
    Parameters
    ----------
    data : array-like
        Two-dimensional input map.

    sigma_in_pix : float
        Gaussian smoothing scale in pixel units, using the same
        convention as the legacy smooth() function.

    survey_mask : array-like
        Survey mask with the same shape as data.
        True or positive values identify valid pixels.

    minimum_support : float, optional
        Minimum fraction of the Gaussian kernel that must be
        covered by valid pixels. Pixels below this value are
        returned as NaN.

        A value close to 1 is conservative near survey edges.
        Default: 0.99.

    truncate : float, optional
        Gaussian-kernel truncation radius in units of the scipy
        Gaussian standard deviation. Default: 4.0.

    Returns
    -------
    smoothed_map : numpy.ndarray
        Mask-normalised smoothed map. Unreliable or masked pixels
        are set to NaN.

    effective_mask : numpy.ndarray
        Boolean mask identifying pixels retained after the
        smoothing-support cut.

    support_map : numpy.ndarray
        Fraction of the Gaussian kernel covered by valid pixels.
        Values are approximately between 0 and 1.
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError("data must be a two-dimensional array")
    if not 0.0 < minimum_support <= 1.0:
        raise ValueError("minimum_support must satisfy 0 < minimum_support <= 1")
    if not np.isfinite(truncate) or truncate <= 0.0:
        raise ValueError("truncate must be finite and positive")

    sigma_in_pix = normalise_pixel_sigma(sigma_in_pix)
    sigma_scipy = np.asarray(sigma_in_pix, dtype=float) / np.sqrt(2.0)

    if sigma_scipy.ndim == 0:
        sigma_scipy = float(sigma_scipy)
    else:
        sigma_scipy = tuple(sigma_scipy)

    valid_mask = normalise_survey_mask(data, survey_mask)

    # Masked pixels are zeroed only in the numerator
    weighted_data = np.where(valid_mask, data, 0.0)

    # Smooth the weighted field and the corresponding valid-pixel mask
    numerator = scipy.ndimage.gaussian_filter(
        weighted_data, sigma=sigma_scipy, mode="constant", cval=0.0, truncate=truncate
    )
    support_map = scipy.ndimage.gaussian_filter(
        valid_mask.astype(float), sigma=sigma_scipy, mode="constant", cval=0.0, truncate=truncate
    )

    # Retain only pixels with enough valid Gaussian-kernel support
    effective_mask = valid_mask & np.isfinite(support_map) & (support_map >= minimum_support)
    smoothed_map = np.full(data.shape, np.nan, dtype=float)
    np.divide(numerator, support_map, out=smoothed_map, where=effective_mask)

    return smoothed_map, effective_mask, support_map


def noise_and_smooth(
    filin,
    sigma_ell=0.3,
    sigma_arcmin=1,
    ngal=30,
    seed=1234,
    survey_mask=None,
    use_masked_smoothing=False,
    minimum_smoothing_support=0.99,
):
    """
    Add Gaussian shape noise and smooth a flat-sky convergence map.
    Square maps preserve the original scalar code path. Rectangular maps use
    the physical pixel area and axis-dependent Gaussian widths.
    """
    kappa, zs, npixel, pixel_size_arcmin, fov_arcmin = read_map(filin)

    (
        map_ny,
        map_nx,
        fov_y_arcmin,
        fov_x_arcmin,
        pixel_size_y_arcmin,
        pixel_size_x_arcmin,
        pixel_area_arcmin2,
    ) = normalise_flat_sky_geometry(kappa, fov_arcmin, npixel)

    print("fov [arcmin]", fov_arcmin)

    # Convert the same angular Gaussian scale into pixel units along each axis
    sigma_pixel_y = sigma_arcmin / pixel_size_y_arcmin
    sigma_pixel_x = sigma_arcmin / pixel_size_x_arcmin
    sigma_pixel = normalise_pixel_sigma((sigma_pixel_y, sigma_pixel_x))

    # eq. 18 Lin & Kilbinger 2014 see Van Waerbeke (2000) valid formula to describe the final noise if the ellipticities of the source galaxies are assumed to be uncorrelated
    # Expected standard deviation of the final smoothed shape-noise field
    sigma_noise = np.sqrt(sigma_ell**2 / (4 * np.pi * ngal * sigma_arcmin**2))
    print("sigma_noise in arcmin (final N)=", sigma_noise)

    # Generate one shape-noise value per map pixel using the physical pixel area
    generator = np.random.RandomState(seed)
    # GSN per pixel eq. 20 Lin & Kilbinger 2014 see Van Waerbeke (2000)
    sigma_noise_pix = np.sqrt(
        sigma_ell**2 / (2 * ngal * pixel_area_arcmin2)
    )  # computes the standard deviation of the Gaussian distribution that describes #n(\theta)
    print("sigma GSN per pixel =", sigma_noise_pix)

    gaussianNoise = generator.normal(0.0, sigma_noise_pix, kappa.size).reshape(
        kappa.shape
    )  # GSN map n(\theta)

    kappa_noised = (
        kappa + gaussianNoise
    )  # k_n(\theta) = adds the GSN map n(\theta) to the original convergence map k(\theta)

    # Smoothing:
    # Apply mask-normalised smoothing only when explicitly requested
    if use_masked_smoothing:
        if survey_mask is None:
            raise ValueError("survey_mask must be provided when use_masked_smoothing=True")

        valid_mask = normalise_survey_mask(kappa, survey_mask)
        kappa_noised_masked = np.where(valid_mask, kappa_noised, np.nan)

        kappa_noised_smoothed, effective_mask, smoothing_support = masked_gaussian_smooth(
            kappa_noised_masked, sigma_pixel, valid_mask, minimum_smoothing_support
        )

        # Guarantee that all products use the same final valid mask
        kappa_noised_smoothed[~effective_mask] = np.nan

    else:
        # Preserve the original smoothing behaviour
        kappa_noised_smoothed = smooth(
            kappa_noised, sigma_pixel
        )  # K_N(\theta) = smooths k_n(\theta) to reduce GSN impact

    sigma_scipy = np.asarray(sigma_pixel, dtype=float) / np.sqrt(2.0)
    print(
        "sigma of the final smooth filter in pixel =",
        float(sigma_scipy) if sigma_scipy.ndim == 0 else tuple(sigma_scipy),
    )

    return kappa_noised_smoothed, kappa, fov_arcmin, sigma_noise, npixel, zs


def compute_PS(input_map, FieldSize, nbins=128, lrmin=-2):
    """
    Compute the isotropically binned flat-sky angular power spectrum of input_map.
    :param input_map: input map (m x n numpy array)
    FieldSize is expressed in degrees and can be either a scalar or (field_y_deg, field_x_deg).
    :return: l, Pl - the power-spectrum at l
    """
    input_map = np.asarray(input_map, dtype=float)
    if input_map.ndim != 2:
        raise ValueError("input_map must be a two-dimensional array")
    if not np.all(np.isfinite(input_map)):
        raise ValueError("input_map must contain only finite values")
    if not isinstance(nbins, (int, np.integer)) or nbins < 3:
        raise ValueError("nbins must be an integer greater than 2")

    # Interpret a scalar field size as a square field
    field_values = np.asarray(FieldSize, dtype=float)
    if field_values.ndim == 0:
        field_y_deg = float(field_values)
        field_x_deg = float(field_values)
    else:
        field_values = field_values.reshape(-1)
        if field_values.size != 2:
            raise ValueError("FieldSize must be either a scalar or (field_y_deg, field_x_deg)")
        field_y_deg = float(field_values[0])
        field_x_deg = float(field_values[1])

    if (
        not np.isfinite(field_y_deg)
        or not np.isfinite(field_x_deg)
        or field_y_deg <= 0.0
        or field_x_deg <= 0.0
    ):
        raise ValueError("The field dimensions must be finite and positive")

    map_ny, map_nx = input_map.shape
    field_y_rad = np.deg2rad(field_y_deg)
    field_x_rad = np.deg2rad(field_x_deg)

    # Preserve the original discrete Fourier normalization
    fourier_map = fftengine.fftn(input_map) / (map_ny * map_nx)
    fourier_amplitudes = np.abs(fourier_map) ** 2

    # Build the physical multipole grid independently along the two map axes
    ell_y = 2.0 * np.pi * fftengine.fftfreq(map_ny, d=field_y_rad / map_ny)
    ell_x = 2.0 * np.pi * fftengine.fftfreq(map_nx, d=field_x_rad / map_nx)
    ell_x_grid, ell_y_grid = np.meshgrid(ell_x, ell_y)
    ell_norm = np.hypot(ell_x_grid, ell_y_grid)

    # Use a common dimensionless radial coordinate that reduces to the original square-map estimator
    ell_fundamental_y = 2.0 * np.pi / field_y_rad
    ell_fundamental_x = 2.0 * np.pi / field_x_rad
    ell_reference = min(ell_fundamental_y, ell_fundamental_x)
    dimensionless_radius = ell_norm / ell_reference

    half_y = map_ny / 2.0 * ell_fundamental_y / ell_reference
    half_x = map_nx / 2.0 * ell_fundamental_x / ell_reference
    maximum_dimensionless_radius = int(np.sqrt(half_y**2 + half_x**2)) + 1

    bins_dimensionless = np.logspace(lrmin, np.log10(maximum_dimensionless_radius), nbins)
    bin_centres_ell = 0.5 * (bins_dimensionless[1:] + bins_dimensionless[:-1]) * ell_reference
    power_bins, _, _ = scipy.stats.binned_statistic(
        dimensionless_radius.reshape(-1),
        fourier_amplitudes.reshape(-1),
        statistic="mean",
        bins=bins_dimensionless,
    )

    # Generalize the original square-field normalization to the rectangular angular area
    power_normalization = field_y_rad * field_x_rad / (2.0 * np.pi) ** 2

    ell = bin_centres_ell[1:]
    power = power_bins[1:] * power_normalization

    return ell, power


def lcorr(theta):
    theta = theta / 60.0 * np.pi / 180.0
    return 2 * np.pi / (theta)


def oursort(e):
    thresholdString = e.replace(e[-4:], "")
    if thresholdString[-2] != ".":
        thresholdString = thresholdString + ".0"
    key = thresholdString[thresholdString.rfind("_") + 1 :]
    key = int(key.replace(".", ""))
    return key


def find_r_bel_rec(x_c, y_c, raggio, x, y, n, i, r_bel, r_x, r_y):
    """Collect encompassing components in catalogue order without a recursion limit."""
    for j in range(n, len(x)):
        distance = np.sqrt((x[j] - x_c[i]) ** 2 + (y[j] - y_c[i]) ** 2)
        if 0 < raggio[j] and distance < raggio[j]:
            if not any(np.isclose(raggio[j], radius) for radius in r_bel[i]):
                r_bel[i].append(raggio[j])
                r_x[i].append(x[j])
                r_y[i].append(y[j])
    return r_bel, r_x, r_y


def divide_found_circles(found_circles):
    x_values = []
    y_values = []
    raggio_values = []

    for circle in found_circles:
        x_values.append(circle[0])
        y_values.append(circle[1])
        raggio_values.append(circle[2])

    return x_values, y_values, raggio_values


def find_peaks(
    folderout, SNR, npixel, fov_arcmin, threshold, kappa, str_SNRflag, i_fil, case=1, survey_mask=None
):
    """
    Identify connected peak or valley regions and save their physical properties.
    case = -1 finds valleys. The output x coordinates follow map columns and y coordinates follow map rows, both in centred angular coordinates.
    """
    SNR = np.asarray(SNR, dtype=float).copy()
    (
        map_ny,
        map_nx,
        fov_y_arcmin,
        fov_x_arcmin,
        pixel_size_y_arcmin,
        pixel_size_x_arcmin,
        pixel_area_arcmin2,
    ) = normalise_flat_sky_geometry(SNR, fov_arcmin, npixel)
    valid_mask = normalise_survey_mask(SNR, survey_mask)

    if case < 0:
        SNR = -SNR

    # Excluded pixels can't be in a connected region
    SNR[~valid_mask] = np.nan

    # <--- MASKS FOR PEAKS above the SNR threshold --->
    peaks = valid_mask & (SNR >= threshold)

    # Perform connected-component analysis using eight-connectivity
    labeled_image, count = skimage.measure.label(peaks, return_num=True, connectivity=2)
    print(" number of connected regions SNR>=", threshold, ": ", count)

    # Measure raw pixel properties
    object_features_pixel = skimage.measure.regionprops(labeled_image, SNR)
    isotropic_pixels = np.isclose(pixel_size_y_arcmin, pixel_size_x_arcmin, rtol=0.0, atol=1.0e-14)
    # Use physical axis spacing when pixels are not square
    if isotropic_pixels:
        object_features_physical = object_features_pixel
    else:
        object_features_physical = skimage.measure.regionprops(
            labeled_image, SNR, spacing=(pixel_size_y_arcmin, pixel_size_x_arcmin)
        )

    object_label = []
    object_areas = []
    object_perimeters = []
    object_im = []
    object_imax = []
    object_ecc = []
    object_solidity = []
    object_majorL = []
    object_minorL = []
    object_areas_convex = []
    object_areas_bbox = []
    object_feret_dmax = []
    xc = []
    yc = []
    xc_max = []
    yc_max = []

    def physical_region_perimeter(region):
        """Measure a connected-region perimeter in angular coordinates."""

        # Pad the local region so that contours touching its bounding box remain closed
        padded_image = np.pad(region.image.astype(float), 1, mode="constant", constant_values=0.0)
        contours = skimage.measure.find_contours(padded_image, 0.5)
        total_perimeter = 0.0

        # Convert every contour segment to physical angular coordinates
        for contour in contours:
            if contour.shape[0] < 2:
                continue
            row_coordinates = (contour[:, 0] - 1.0 + region.bbox[0]) * pixel_size_y_arcmin
            column_coordinates = (contour[:, 1] - 1.0 + region.bbox[1]) * pixel_size_x_arcmin
            if not np.allclose(contour[0], contour[-1]):
                row_coordinates = np.r_[row_coordinates, row_coordinates[0]]
                column_coordinates = np.r_[column_coordinates, column_coordinates[0]]
            total_perimeter += np.sum(np.hypot(np.diff(column_coordinates), np.diff(row_coordinates)))

        return total_perimeter

    # color each of the colonies a different color

    # Extract one coherent set of physical properties for every connected region
    for region_pixel, region_physical in zip(object_features_pixel, object_features_physical):
        object_label.append(region_pixel.label)
        object_im.append(region_pixel.intensity_mean)
        object_imax.append(region_pixel.intensity_max)
        object_solidity.append(region_pixel.solidity)

        if isotropic_pixels:
            pixel_size_arcmin = pixel_size_x_arcmin
            area_arcmin2 = region_pixel.area * pixel_area_arcmin2
            area_convex_arcmin2 = region_pixel.area_convex * pixel_area_arcmin2
            area_bbox_arcmin2 = region_pixel.area_bbox * pixel_area_arcmin2
            perimeter_arcmin = region_pixel.perimeter * pixel_size_arcmin
            major_axis_arcmin = region_pixel.axis_major_length * pixel_size_arcmin
            minor_axis_arcmin = region_pixel.axis_minor_length * pixel_size_arcmin
            feret_arcmin = region_pixel.feret_diameter_max * pixel_size_arcmin
            centroid_row_arcmin = region_pixel.centroid_weighted[0] * pixel_size_arcmin
            centroid_column_arcmin = region_pixel.centroid_weighted[1] * pixel_size_arcmin
            eccentricity = region_pixel.eccentricity
        else:
            area_arcmin2 = region_physical.area
            area_convex_arcmin2 = region_physical.area_convex
            area_bbox_arcmin2 = region_physical.area_bbox
            perimeter_arcmin = physical_region_perimeter(region_pixel)
            major_axis_arcmin = region_physical.axis_major_length
            minor_axis_arcmin = region_physical.axis_minor_length
            feret_arcmin = region_physical.feret_diameter_max
            centroid_row_arcmin = region_physical.centroid_weighted[0]
            centroid_column_arcmin = region_physical.centroid_weighted[1]
            eccentricity = region_physical.eccentricity

        object_areas.append(area_arcmin2)
        object_areas_convex.append(area_convex_arcmin2)
        object_areas_bbox.append(area_bbox_arcmin2)
        object_perimeters.append(perimeter_arcmin)
        object_majorL.append(major_axis_arcmin)
        object_minorL.append(minor_axis_arcmin)
        object_feret_dmax.append(feret_arcmin)
        object_ecc.append(eccentricity)

        # Map columns define x and map rows define y
        xc.append(centroid_column_arcmin - 0.5 * fov_x_arcmin)
        yc.append(centroid_row_arcmin - 0.5 * fov_y_arcmin)

        # Locate the maximum S/N pixel directly inside the current region
        coordinates = region_pixel.coords
        maximum_index = np.nanargmax(SNR[coordinates[:, 0], coordinates[:, 1]])
        maximum_row = coordinates[maximum_index, 0]
        maximum_column = coordinates[maximum_index, 1]

        xc_max.append((maximum_column - 0.5 * map_nx) * pixel_size_x_arcmin)
        yc_max.append((maximum_row - 0.5 * map_ny) * pixel_size_y_arcmin)

    object_label = np.asarray(object_label, dtype=int)
    object_areas = np.asarray(object_areas, dtype=float)
    object_perimeters = np.asarray(object_perimeters, dtype=float)
    object_im = np.asarray(object_im, dtype=float)
    object_imax = np.asarray(object_imax, dtype=float)
    object_ecc = np.asarray(object_ecc, dtype=float)
    object_solidity = np.asarray(object_solidity, dtype=float)
    object_majorL = np.asarray(object_majorL, dtype=float)
    object_minorL = np.asarray(object_minorL, dtype=float)
    object_areas_convex = np.asarray(object_areas_convex, dtype=float)
    object_areas_bbox = np.asarray(object_areas_bbox, dtype=float)
    object_feret_dmax = np.asarray(object_feret_dmax, dtype=float)
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    xc_max = np.asarray(xc_max, dtype=float)
    yc_max = np.asarray(yc_max, dtype=float)

    # regionprops returns full major and minor axis lengths
    ell_area = 0.25 * np.pi * object_minorL * object_majorL

    # Assign -1 when the axis ratio cannot be defined
    ell_min_over_maj = np.full(object_majorL.shape, -1.0, dtype=float)
    valid_axes = np.isfinite(object_minorL) & np.isfinite(object_majorL) & (object_majorL > 0.0)
    ell_min_over_maj[valid_axes] = 1.0 - object_minorL[valid_axes] / object_majorL[valid_axes]

    # Select the output directory and restore the original valley S/N signs
    if case > 0:
        dir_out = os.path.join(folderout, "peaks_" + i_fil + "k")
        filout = os.path.join(dir_out, "peaks_SNR" + str_SNRflag + "_" + str(threshold) + ".txt")
    else:
        dir_out = os.path.join(folderout, "valleys_" + i_fil + "k")
        filout = os.path.join(dir_out, "valleys_SNR" + str_SNRflag + "_" + str(threshold) + ".txt")
        object_imax = -object_imax
        object_im = -object_im

    os.makedirs(dir_out, exist_ok=True)

    header = "LABEL  AREA[arcmin2]  PERIMETER[arcmin]  XCM[arcmin]  YCM[arcmin]  MAX_SNR  MEAN_SNR  ECCENTRICITY  SOLIDITY  ELLIPTICITY  AREA_CONVEX[arcmin2]  X_MAX[arcmin]  Y_MAX[arcmin]  AREA_BBOX[arcmin2]  AREA_ELL[arcmin2]  FeretDmax[arcmin]"

    # Preserve the existing one-row empty-catalogue format
    if object_label.size == 0:
        output_data = np.zeros((1, 16), dtype=float)
    else:
        output_data = np.c_[
            object_label,
            object_areas,
            object_perimeters,
            xc,
            yc,
            object_imax,
            object_im,
            object_ecc,
            object_solidity,
            ell_min_over_maj,
            object_areas_convex,
            xc_max,
            yc_max,
            object_areas_bbox,
            ell_area,
            object_feret_dmax,
        ]

    np.savetxt(
        filout,
        output_data,
        fmt="%i   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f",
        header=header,
        comments="",
    )


def clean(filin_cat, voids, plot_results=0, final_map=0):
    (
        object_label,
        object_areas,
        object_perimeters,
        xc,
        yc,
        object_imax,
        object_im,
        object_ecc,
        object_solidity,
        ell_min_over_maj,
        object_areas_convex,
        xc_max,
        yc_max,
        object_areas_bbox,
        ell_area,
        object_feret_dmax,
    ) = np.loadtxt(
        filin_cat,
        unpack=True,
        usecols=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        skiprows=1,
    )
    rc = -np.sqrt(object_areas / np.pi)
    n = np.size(object_label)
    object_label = object_label.astype(int)
    # ...sort them in radius...
    if n == 1:
        points = [
            (
                rc,
                object_label,
                object_areas,
                object_perimeters,
                xc,
                yc,
                object_imax,
                object_im,
                object_ecc,
                object_solidity,
                ell_min_over_maj,
                object_areas_convex,
                xc_max,
                yc_max,
                object_areas_bbox,
                ell_area,
                object_feret_dmax,
            )
        ]
    else:
        points = zip(
            rc,
            object_label,
            object_areas,
            object_perimeters,
            xc,
            yc,
            object_imax,
            object_im,
            object_ecc,
            object_solidity,
            ell_min_over_maj,
            object_areas_convex,
            xc_max,
            yc_max,
            object_areas_bbox,
            ell_area,
            object_feret_dmax,
        )
    sorted_points = sorted(points)

    rc = np.array([point[0] for point in sorted_points])
    object_label = np.array([point[1] for point in sorted_points])
    object_areas = np.array([point[2] for point in sorted_points])
    object_perimeters = np.array([point[3] for point in sorted_points])
    xc = np.array([point[4] for point in sorted_points])
    yc = np.array([point[5] for point in sorted_points])
    object_imax = np.array([point[6] for point in sorted_points])
    object_im = np.array([point[7] for point in sorted_points])
    object_ecc = np.array([point[8] for point in sorted_points])
    object_solidity = np.array([point[9] for point in sorted_points])
    ell_min_over_maj = np.array([point[10] for point in sorted_points])
    object_areas_convex = np.array([point[11] for point in sorted_points])
    xc_max = np.array([point[12] for point in sorted_points])
    yc_max = np.array([point[13] for point in sorted_points])
    object_areas_bbox = np.array([point[14] for point in sorted_points])
    ell_area = np.array([point[15] for point in sorted_points])
    object_feret_dmax = np.array([point[16] for point in sorted_points])
    rc = -rc

    #        if(np.size(h)>1):
    #            object_label[h[1:]-1] = -object_label[h[0]-1]

    # The arrays are now sorted by decreasing equivalent radius, index i identifies the current object in every sorted array.
    array_indices = np.arange(n)

    for i in range(n):
        # Objects already assigned to a larger region must not become new parents
        if object_label[i] <= 0:
            continue

        if voids == 1:
            # Use weighted-centroid coordinates
            dist = np.hypot(xc - xc[i], yc - yc[i])
        else:
            # Use maximum-S/N coordinates
            dist = np.hypot(xc_max - xc_max[i], yc_max - yc_max[i])

        # Original overlap scale based on the mean equivalent radius
        rr = 0.5 * (rc + rc[i])

        # Only later entries can be removed because they have equal or smaller radius
        merge = (dist < rr) & (array_indices > i) & (object_label > 0)
        merged_indices = np.flatnonzero(merge)

        # Store the negative label of the larger retained parent
        object_label[merged_indices] = -abs(object_label[i])

    filout_cat = filin_cat
    header = "LABEL  AREA[arcmin2]  PERIMETER[arcmin]  XCM[arcmin]  YCM[arcmin]  MAX_SNR  MEAN_SNR  ECCENTRICITY  SOLIDITY  ELLIPTICITY  AREA_CONVEX[armin2]  X_MAX[arcmin]  Y_MAX[arcmin]  AREA_BBOX[arcmin2]  AREA_ELL[arcmin2]  FeretDmax[arcmin]"
    np.savetxt(
        filout_cat,
        np.c_[
            object_label,
            object_areas,
            object_perimeters,
            xc,
            yc,
            object_imax,
            object_im,
            object_ecc,
            object_solidity,
            ell_min_over_maj,
            object_areas_convex,
            xc_max,
            yc_max,
            object_areas_bbox,
            ell_area,
            object_feret_dmax,
        ],
        fmt="%i   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f   %f  %f  %f  %f  ",
        header=header,
        comments="",
    )


def read_peaks(filin, smooth):
    snr = []
    npk = []
    area = []
    area_convex = []
    for i in range(-1, 10):
        filinpk = filin + "peaks_SNR" + str(smooth) + "_" + str(i + 1) + ".txt"
        idh, a, ac = np.loadtxt(filinpk, unpack=True, usecols=[0, 1, 10], skiprows=1)
        a = a[idh > 0]
        ac = ac[idh > 0]
        snr = np.append(snr, i + 1)
        npk = np.append(npk, np.size(a))
        area = np.append(area, a)
        area_convex = np.append(area_convex, ac)

        if i < 9:
            filinpk = filin + "peaks_SNR" + str(smooth) + "_" + str(i + 1.5) + ".txt"
            idh, a, ac = np.loadtxt(filinpk, unpack=True, usecols=[0, 1, 10], skiprows=1)
            a = a[idh > 0]
            ac = ac[idh > 0]
            snr = np.append(snr, i + 1.5)
            npk = np.append(npk, np.size(a))
            area = np.append(area, a)
            area_convex = np.append(area_convex, ac)
    return snr, npk, area, area_convex


def read_valleys(filin, smooth):
    snr = []
    npk = []
    area = []
    area_convex = []
    for i in range(-1, 4):
        filinpk = filin + "valleys_SNR" + str(smooth) + "_" + str(i + 1) + ".txt"
        idh, a, ac = np.loadtxt(filinpk, unpack=True, usecols=[0, 1, 10], skiprows=1)
        a = a[idh > 0]
        ac = ac[idh > 0]
        snr = np.append(snr, i + 1)
        npk = np.append(npk, np.size(a))
        area = np.append(area, a)
        area_convex = np.append(area_convex, ac)
        if i < 3:
            filinpk = filin + "valleys_SNR" + str(smooth) + "_" + str(i + 1.5) + ".txt"
            idh, a, ac = np.loadtxt(filinpk, unpack=True, usecols=[0, 1, 10], skiprows=1)
            a = a[idh > 0]
            ac = ac[idh > 0]
            snr = np.append(snr, i + 1.5)
            npk = np.append(npk, np.size(a))
            area = np.append(area, a)
            area_convex = np.append(area_convex, ac)
    return snr, npk, area, area_convex


def map_PDF_and_Pl(
    folderout,
    SNR_final,
    kappa_original,
    kappa_final,
    fov_arcmin,
    smooth_filter_set,
    points_PDF,
    points_Pl,
    *,
    compute_power=True,
):
    """Measure one-point PDFs and flat-sky power spectra for square or rectangular maps."""

    SNR_final = np.asarray(SNR_final, dtype=float)
    kappa_original = np.asarray(kappa_original, dtype=float)
    kappa_final = np.asarray(kappa_final, dtype=float)

    if SNR_final.shape != kappa_original.shape or kappa_final.shape != kappa_original.shape:
        raise ValueError("SNR_final, kappa_original and kappa_final must have the same shape")

    # Use the same finite pixels for all one-point distributions
    valid_pixels = np.isfinite(SNR_final) & np.isfinite(kappa_original) & np.isfinite(kappa_final)

    if not np.any(valid_pixels):
        raise ValueError("No common finite pixels are available for PDF estimation")

    plt.figure(figsize=(6, 6))

    # Measure the S/N probability density
    SNR_binning = np.linspace(-10, 30, points_PDF)
    counts_SNR, bins_SNR, _ = plt.hist(
        SNR_final[valid_pixels], bins=SNR_binning, density=True, color="white"
    )
    bins_SNR = 0.5 * (bins_SNR[1:] + bins_SNR[:-1])

    # Measure the original and final convergence probability densities
    plt.ylim(5e-2, 7e1)
    plt.xlim(-1, 1)
    plt.yticks(fontsize=15)
    plt.xticks(fontsize=15)
    plt.yscale("log")
    plt.xlabel(r"$\mathsf{\kappa} \, [10^{-1}]$", fontsize=25)
    plt.ylabel(r"PDF($\mathsf{\kappa}$)", fontsize=25)

    K_binning = np.linspace(-0.1, 1, points_PDF)
    counts_K, bins_K, _ = plt.hist(
        kappa_original[valid_pixels], bins=K_binning, density=True, color="white"
    )
    counts_KK, _, _ = plt.hist(kappa_final[valid_pixels], bins=K_binning, density=True, color="white")
    bins_K = 0.5 * (bins_K[1:] + bins_K[:-1])

    plt.plot(bins_K * 10, counts_K, linestyle="-", color="black", label="Input")
    plt.plot(bins_K * 10, counts_KK, linestyle="-", color="tab:blue", label="GSN + smoothing")
    plt.legend()

    np.savetxt(
        os.path.join(folderout, "PDF.txt"),
        np.c_[bins_K, counts_K, counts_KK, bins_SNR, counts_SNR],
        fmt="%f     %f     %f     %f     %f",
        header="bins_k   counts_K_original   counts_K_final   bins_SNR   counts_SNR",
        comments="",
    )

    if not compute_power:
        return

    # Convert the scalar or rectangular FOV from arcmin to degrees
    fov_values = np.asarray(fov_arcmin, dtype=float)

    if fov_values.ndim == 0:
        field_size_deg = float(fov_values) / 60.0
    else:
        fov_values = fov_values.reshape(-1)

        if fov_values.size != 2:
            raise ValueError("fov_arcmin must be either a scalar or (fov_y_arcmin, fov_x_arcmin)")

        field_size_deg = float(fov_values[0]) / 60.0, float(fov_values[1]) / 60.0

    # The direct FFT estimator requires complete finite maps
    if not np.all(np.isfinite(kappa_original)) or not np.all(np.isfinite(kappa_final)):
        raise ValueError(
            "compute_PS requires complete finite maps; use a dedicated masked-field estimator for masked data"
        )

    l_original, p_original = compute_PS(kappa_original, field_size_deg, points_Pl)
    l_final, p_final = compute_PS(kappa_final, field_size_deg, points_Pl)

    if not np.allclose(l_original, l_final, rtol=0.0, atol=0.0):
        raise RuntimeError("The original and final power spectra were evaluated at different multipoles")

    valid_power_bins = (
        np.isfinite(l_original)
        & np.isfinite(p_original)
        & np.isfinite(p_final)
        & (p_original > 0.0)
        & (p_final > 0.0)
    )

    l = l_original[valid_power_bins]
    p_original = p_original[valid_power_bins]
    p_final = p_final[valid_power_bins]

    gl_final = lcorr(smooth_filter_set) / (2 * np.pi)
    g = np.linspace(1e-6, 1e-4, 3)
    pk_peak = np.full(g.shape, gl_final)

    plt.figure(figsize=(6, 6))
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("$l$", fontsize=25)
    plt.ylabel(r"$l^2 P_{\mathsf{\kappa}}(l)$", fontsize=25)
    plt.xlim(1e2, 1e4)
    plt.ylim(1e-6, 1e-4)
    plt.yticks(fontsize=15)
    plt.xticks(fontsize=15)
    plt.plot(l, p_original * l**2, label="noiseless", color="black")
    plt.plot(l, p_final * l**2, label=f"with shape noise and $\\theta_G={smooth_filter_set}$ arcmin")
    plt.plot(pk_peak, g, color="tab:blue", linestyle=":")
    plt.legend(fontsize=15)

    np.savetxt(
        os.path.join(folderout, "Pl.txt"),
        np.c_[l, p_original, p_final],
        fmt="%f     %e     %e",
        header="l   P(K_original)   P(K_final)",
        comments="",
    )


def prepare_observed_convergence_map(
    kappa_map, survey_mask, sigma_arcmin, pixel_size_arcmin, minimum_smoothing_support=0.99
):
    """
    Prepare an observed flat-sky convergence map without adding artificial Gaussian shape noise.
    Parameters
    ----------
    kappa_map : array-like
        Observed convergence map. The observational noise is assumed to be already present in this map.

    survey_mask : array-like
        Boolean or positive-valued survey mask.

    sigma_arcmin : float
        Requested Gaussian smoothing scale in arcmin.

    pixel_size_arcmin : float
        Pixel size in arcmin.

    minimum_smoothing_support : float, optional
        Minimum valid Gaussian-kernel support required for a smoothed pixel. Default: 0.99.

    Returns
    -------
    kappa_smoothed : numpy.ndarray
        Mask-normalised smoothed convergence map.

    effective_mask : numpy.ndarray
        Final valid mask after the smoothing-support cut.

    support_map : numpy.ndarray
        Fraction of the Gaussian kernel covered by valid pixels.
    """
    kappa_map = np.asarray(kappa_map, dtype=float)
    pixel_values = np.asarray(pixel_size_arcmin, dtype=float)

    # Interpret a scalar as square pixels
    if pixel_values.ndim == 0:
        pixel_size_y_arcmin = float(pixel_values)
        pixel_size_x_arcmin = float(pixel_values)
    else:
        pixel_values = pixel_values.reshape(-1)

        if pixel_values.size != 2:
            raise ValueError(
                "pixel_size_arcmin must be either a scalar or (pixel_size_y_arcmin, pixel_size_x_arcmin)"
            )

        pixel_size_y_arcmin = float(pixel_values[0])
        pixel_size_x_arcmin = float(pixel_values[1])

    if (
        not np.isfinite(pixel_size_y_arcmin)
        or not np.isfinite(pixel_size_x_arcmin)
        or pixel_size_y_arcmin <= 0.0
        or pixel_size_x_arcmin <= 0.0
    ):
        raise ValueError("The pixel dimensions must be finite and positive")

    # Preserve an isotropic angular smoothing kernel
    sigma_pixel_y = sigma_arcmin / pixel_size_y_arcmin
    sigma_pixel_x = sigma_arcmin / pixel_size_x_arcmin
    sigma_pixel = normalise_pixel_sigma((sigma_pixel_y, sigma_pixel_x))

    return masked_gaussian_smooth(kappa_map, sigma_pixel, survey_mask, minimum_smoothing_support)


def connected_regions(
    filin,
    folderout,
    ell_err,
    smooth_filter_set,
    n_gal_set,
    path,
    p_obj,
    i_fil,
    n_seed=1234,
    survey_mask=None,
    use_masked_smoothing=False,
    minimum_smoothing_support=0.99,
):
    """
    Add shape noise, smooth the convergence map, build the S/N map,
    identify connected valley regions at different thresholds, and clean the resulting catalogues.
    Parameters
    ----------
    filin : str
        Path to the input convergence FITS map.

    folderout : str
        Main output directory.

    ell_err : float
        Intrinsic ellipticity dispersion used to generate shape noise.

    smooth_filter_set : float
        Gaussian smoothing scale in arcmin.

    n_gal_set : float
        Source galaxy number density in arcmin^-2.

    path : str
        Directory containing the connected-region catalogues.

    p_obj : str
        Catalogue prefix, normally identifying valleys or peaks.

    i_fil : str
        Map or convergence-field identifier used in output paths.

    n_seed : int, optional
        Random seed used to generate the shape-noise realization.

    survey_mask : array-like of bool, optional
        Boolean survey mask with the same shape as the convergence map.
        True marks valid pixels and False marks excluded pixels.
        If None, all finite pixels are considered valid.

    use_masked_smoothing : bool, optional
        If True, apply a survey-mask-normalised Gaussian convolution. A survey mask must then be provided.
        If False, use the original smoothing procedure adopted for the DUSTGRAIN-pathfinder analysis.
        Default: False.

    minimum_smoothing_support : float, optional
        Minimum fraction of valid Gaussian-kernel support required to retain a pixel when masked smoothing is enabled.
        This parameter is ignored when use_masked_smoothing=False.
        Default: 0.99.

    Returns
    -------
    SNR : numpy.ndarray
        Noisy and smoothed convergence map divided by the expected smoothed shape-noise standard deviation.

    final_kappa : numpy.ndarray
        Noisy and smoothed convergence map.

    kappa : numpy.ndarray
        Original convergence map.

    fov_arcmin : float or tuple
        Scalar field size for a square map or (fov_y_arcmin, fov_x_arcmin).

    npixel : int or tuple
        Scalar map size for a square map or (npixel_y, npixel_x).
    """

    # Add shape noise and smooth the convergence map.
    (
        final_kappa,
        kappa,
        fov_arcmin,
        sigma_noise,
        npixel,
        _zs,
    ) = noise_and_smooth(
        filin=filin,
        sigma_ell=ell_err,
        sigma_arcmin=smooth_filter_set,
        ngal=n_gal_set,
        seed=n_seed,
        survey_mask=survey_mask,
        use_masked_smoothing=use_masked_smoothing,
        minimum_smoothing_support=minimum_smoothing_support,
    )

    # Preserve the original S/N definition used for the DUSTGRAIN-pathfinder analysis.
    SNR = final_kappa / sigma_noise

    # Build a boolean mask combining the optional survey mask with the finite-pixel mask of the S/N map.
    valid_mask = normalise_survey_mask(SNR, survey_mask)

    # Search for valleys at thresholds:
    # Integer and half-integer levels from 0 to 4.
    # Integer and half-integer thresholds are kept separate to preserve exactly the original output-file naming convention.
    for i in range(-1, 4):
        integer_threshold = i + 1

        find_peaks(
            folderout,
            SNR,
            npixel,
            fov_arcmin,
            integer_threshold,
            kappa,
            str(smooth_filter_set),
            i_fil,
            case=-1,
            survey_mask=valid_mask,
        )

        if i < 3:
            half_integer_threshold = i + 1.5

            find_peaks(
                folderout,
                SNR,
                npixel,
                fov_arcmin,
                half_integer_threshold,
                kappa,
                str(smooth_filter_set),
                i_fil,
                case=-1,
                survey_mask=valid_mask,
            )

    # Collect all connected-region catalogues produced for the
    # selected smoothing scale.
    catalogue_pattern = os.path.join(path, p_obj + "_SNR" + str(smooth_filter_set) + "_*.txt")
    filin_cat_list = glob.glob(catalogue_pattern)
    filin_cat_list.sort(key=oursort)

    # Apply the original connected-region cleaning procedure
    # to every threshold catalogue.
    for filin_cat in filin_cat_list:
        voids = 0
        clean(filin_cat, voids)

    # Preserve the original five-element return interface used
    # by Tunnel_void_finder.ipynb.
    return (SNR, final_kappa, kappa, fov_arcmin, npixel)


def connected_regions_from_prepared_map(
    final_kappa,
    smoothed_signal_kappa,
    sigma_noise,
    folderout,
    smooth_filter_set,
    path,
    p_obj,
    i_fil,
    fov_arcmin,
    npixel=None,
    snr_normalisation=None,
    survey_mask=None,
):
    """
    Run the existing connected-region finder on a map that has already received shape noise and smoothing.
    """
    final_kappa = np.asarray(final_kappa, dtype=float)
    smoothed_signal_kappa = np.asarray(smoothed_signal_kappa, dtype=float)

    if final_kappa.ndim != 2 or smoothed_signal_kappa.shape != final_kappa.shape:
        raise ValueError(
            "final_kappa and smoothed_signal_kappa must be two-dimensional maps with the same shape"
        )
    if not np.isfinite(sigma_noise) or sigma_noise <= 0.0:
        raise ValueError("sigma_noise must be finite and strictly positive")

    if snr_normalisation is None:
        snr_normalisation = float(sigma_noise)
    if not np.isfinite(snr_normalisation) or snr_normalisation <= 0.0:
        raise ValueError("snr_normalisation must be finite and strictly positive")

    (
        map_ny,
        map_nx,
        fov_y_arcmin,
        fov_x_arcmin,
        pixel_size_y_arcmin,
        pixel_size_x_arcmin,
        pixel_area_arcmin2,
    ) = normalise_flat_sky_geometry(final_kappa, fov_arcmin, npixel)
    npixel = map_nx if map_nx == map_ny else (map_ny, map_nx)

    os.makedirs(folderout, exist_ok=True)
    os.makedirs(path, exist_ok=True)

    # Noise and smoothing are deliberately not repeated here
    SNR = final_kappa / float(snr_normalisation)
    valid_mask = normalise_survey_mask(SNR, survey_mask)
    SNR = np.where(valid_mask, SNR, np.nan)

    # Reproduce the threshold sequence used by the original connected_regions routine
    for i in range(-1, 4):
        find_peaks(
            folderout,
            SNR,
            npixel,
            fov_arcmin,
            i + 1,
            smoothed_signal_kappa,
            str(smooth_filter_set),
            i_fil,
            case=-1,
            survey_mask=valid_mask,
        )

        if i < 3:
            find_peaks(
                folderout,
                SNR,
                npixel,
                fov_arcmin,
                i + 1.5,
                smoothed_signal_kappa,
                str(smooth_filter_set),
                i_fil,
                case=-1,
                survey_mask=valid_mask,
            )

    # Apply the existing catalogue cleaning step to every threshold catalogue
    catalogue_pattern = os.path.join(path, p_obj + "_SNR" + str(smooth_filter_set) + "_*.txt")
    catalogue_files = glob.glob(catalogue_pattern)
    catalogue_files.sort(key=oursort)

    for catalogue_file in catalogue_files:
        clean(catalogue_file, 0)

    print(
        f"Prepared-map detection used sigma_noise={sigma_noise:.7e} and S/N normalisation={snr_normalisation:.7e}"
    )

    return SNR, final_kappa, smoothed_signal_kappa, fov_arcmin, npixel


def void_minima(path, p_obj, smooth_filter_set, SNR, fov_arcmin, threshold_value=4, stop_th=3):

    txt_files = [
        f
        for f in os.listdir(path)
        if f.startswith(f"{p_obj}_SNR{smooth_filter_set}_") and f.endswith(".txt")
    ]
    txt_files = [file for file in txt_files if f"{smooth_filter_set}_" in file and file.endswith(".txt")]
    txt_files.sort(key=lambda x: float(x.split("_")[-1][:-4]) if f"{smooth_filter_set}_" in x else -1)

    def load_valid_catalogue(filename):
        """
        Load one connected-region catalogue as a two-dimensional array.
        Only rows with a positive label are retained because negative labels identify regions removed by clean(), while label zero represents the placeholder row of an empty catalogue.
        """
        catalogue = np.loadtxt(os.path.join(path, filename), skiprows=1, ndmin=2)
        if catalogue.size == 0:
            return np.empty((0, 16), dtype=float)
        if catalogue.shape[1] != 16:
            raise ValueError(f"Catalogue {filename} must contain 16 columns; found {catalogue.shape[1]}")
        return catalogue[catalogue[:, 0] > 0]

    num_files = len(txt_files)
    file_name = f"{p_obj}_SNR{str(smooth_filter_set)}_{str(threshold_value)}.txt"

    if file_name not in txt_files:
        raise FileNotFoundError(f"Target-threshold catalogue not found: {os.path.join(path, file_name)}")

    target_catalogue = load_valid_catalogue(file_name)

    if target_catalogue.shape[0] == 0:
        print("No voids found at the target threshold")
        snr_map = -np.asarray(SNR, dtype=float)
        return (False, np.array([], dtype=float), np.array([], dtype=float), snr_map)

    else:
        exist = True

        x_max = np.around(target_catalogue[:, 11], decimals=8)
        y_max = np.around(target_catalogue[:, 12], decimals=8)

        n_file_s = 1
        range_file = num_files - n_file_s
        c_m_count = 0

        soglia = (threshold_value - stop_th) * 2

        r_bel = [[] for _ in range(range_file)]
        r_x = [[] for _ in range(range_file)]
        r_y = [[] for _ in range(range_file)]

        unique_xf = []
        unique_yf = []
        unique_rf = []
        found_circles = []
        seen_values = set()

        for i in range(range_file):
            if int(threshold_value - (n_file_s * 0.5) - (i * 0.5)) == (
                threshold_value - (n_file_s * 0.5) - (i * 0.5)
            ):
                _th = str(int(threshold_value - (n_file_s * 0.5) - (i * 0.5)))

            else:
                _th = str(threshold_value - (n_file_s * 0.5) - (i * 0.5))

            if float(_th) < stop_th:
                break
            file_name = f"{p_obj}_SNR{str(smooth_filter_set)}_{_th}.txt"
            catalogue = load_valid_catalogue(file_name)
            # There are no retained connected regions at this threshold
            if catalogue.shape[0] == 0:
                continue

            a = catalogue[:, 1]
            x_m = catalogue[:, 11]
            y_m = catalogue[:, 12]
            raggio = np.sqrt(a / np.pi)

            r_bel = [[] for _ in range(x_max.size)]
            r_x = [[] for _ in range(x_max.size)]
            r_y = [[] for _ in range(x_max.size)]

            for ii in range(x_max.size):
                r_values_max, x_m_values, y_m_values = find_r_bel_rec(
                    x_max, y_max, raggio, x_m, y_m, 0, ii, r_bel, r_x, r_y
                )
                for xd in range(len(r_values_max[ii])):
                    if (x_m_values[ii][xd], y_m_values[ii][xd], r_values_max[ii][xd]) not in seen_values:
                        if i == int(soglia - 1):
                            if (x_m_values[ii][xd], y_m_values[ii][xd]) in zip(unique_xf, unique_yf):
                                unique_circles = zip(unique_xf, unique_yf, unique_rf)
                                current_circle = (
                                    x_m_values[ii][xd],
                                    y_m_values[ii][xd],
                                    r_values_max[ii][xd],
                                )
                                if current_circle in found_circles:
                                    continue

                                for unique_circle in unique_circles:
                                    if (
                                        current_circle[:2] == unique_circle[:2]
                                        and current_circle[2] > unique_circle[2]
                                    ):
                                        found_circles.append(current_circle)
                                        c_m_count += 1
                                        break
                            elif soglia == 1:
                                unique_circles = [
                                    (x_m_values[ii][xd], y_m_values[ii][xd], r_values_max[ii][xd])
                                ]
                                current_circle = (
                                    x_m_values[ii][xd],
                                    y_m_values[ii][xd],
                                    r_values_max[ii][xd],
                                )
                                found_circles.append(current_circle)
                                c_m_count += 1

                        else:
                            unique_xf.append(x_m_values[ii][xd])
                            unique_yf.append(y_m_values[ii][xd])
                            unique_rf.append(r_values_max[ii][xd])
                            seen_values.add(
                                (x_m_values[ii][xd], y_m_values[ii][xd], r_values_max[ii][xd])
                            )

        # No connected region survived across the required threshold sequence
        if len(found_circles) == 0:
            print("No persistent minima found")
            snr_map = -np.asarray(SNR, dtype=float)
            return (False, np.array([], dtype=float), np.array([], dtype=float), snr_map)

        SNR = -SNR
        map = np.copy(SNR)
        snr_map = map
        unique_xf_m, unique_yf_m, unique_rf_m = divide_found_circles(found_circles)
        x_min = []
        y_min = []

        for i in range(len(unique_xf_m)):
            d_m = None
            x_min.append([i])
            y_min.append([i])
            for n in range(x_max.size):
                if x_max.size == 1:
                    distx_f = x_max - unique_xf_m[i]
                    disty_f = y_max - unique_yf_m[i]
                else:
                    distx_f = x_max[n] - unique_xf_m[i]
                    disty_f = y_max[n] - unique_yf_m[i]
                dist_f = np.sqrt(distx_f**2 + disty_f**2)
                if (d_m is None) or (dist_f < d_m):
                    d_m = dist_f
                    if d_m is not None:
                        if x_max.size == 1:
                            x_min = x_max
                            y_min = y_max
                        else:
                            x_min[i] = x_max[n]
                            y_min[i] = y_max[n]

        x_v_arc = np.array(x_min)
        y_v_arc = np.array(y_min)

        return exist, x_v_arc, y_v_arc, snr_map


def void_radii(
    exist,
    folderout,
    snr_map,
    fov_arcmin,
    threshold_value,
    x_v_arc,
    y_v_arc,
    npixel,
    SNR_threshold,
    smooth_filter_set,
    survey_mask=None,
    minimum_edge_coverage=0.75,
    minimum_mask_coverage=0.99,
    save_diagnostics=False,
):

    # Validate the map geometry and calculate the physical pixel dimensions
    snr_map = np.asarray(snr_map, dtype=float)
    (
        map_ny,
        map_nx,
        fov_y_arcmin,
        fov_x_arcmin,
        pixel_size_y_arcmin,
        pixel_size_x_arcmin,
        pixel_area_arcmin2,
    ) = normalise_flat_sky_geometry(snr_map, fov_arcmin, npixel)

    # Use the finest physical pixel scale as the radial search step
    radius_step_arcmin = min(pixel_size_y_arcmin, pixel_size_x_arcmin)

    # Define the physical plotting limits along the two map axes
    ranges_y = 0.5 * fov_y_arcmin
    ranges_x = 0.5 * fov_x_arcmin

    if not np.isfinite(radius_step_arcmin) or radius_step_arcmin <= 0.0:
        raise ValueError("radius_step_arcmin must be finite and positive")

    if exist:
        x_v_arc = np.asarray(x_v_arc, dtype=float).reshape(-1)
        y_v_arc = np.asarray(y_v_arc, dtype=float).reshape(-1)

        if x_v_arc.size != y_v_arc.size:
            raise ValueError("x_v_arc and y_v_arc must contain the same number of centres")
        if x_v_arc.size == 0:
            raise ValueError("exist is True but no void centres were provided")

        # Diagnostic arrays: one entry for each original candidate centre.
        n_candidates = x_v_arc.size
        candidate_id = np.arange(n_candidates, dtype=int)

        x_v_arc_input = x_v_arc.copy()
        y_v_arc_input = y_v_arc.copy()

        measured_radius = np.full(n_candidates, np.nan, dtype=float)
        minimum_coverage_seen = np.full(n_candidates, np.nan, dtype=float)
        coverage_at_crossing = np.full(n_candidates, np.nan, dtype=float)
        margin_coverage_values = np.full(n_candidates, np.nan, dtype=float)
        maximum_radius_tested = np.full(n_candidates, np.nan, dtype=float)
        status = np.full(n_candidates, "not_processed", dtype="<U40")
        passed_minimum_radius = np.zeros(n_candidates, dtype=bool)
        removed_by_overlap = np.zeros(n_candidates, dtype=bool)
        kept_final = np.zeros(n_candidates, dtype=bool)

        if not 0.0 < minimum_edge_coverage <= 1.0:
            raise ValueError("minimum_edge_coverage must satisfy 0 < minimum_edge_coverage <= 1")
        if not 0.0 < minimum_mask_coverage <= 1.0:
            raise ValueError("minimum_mask_coverage must satisfy 0 < minimum_mask_coverage <= 1")

        finite_snr_mask = np.isfinite(snr_map)

        if survey_mask is None:
            raw_survey_mask = None
            radius_valid_mask = finite_snr_mask
            required_coverage = minimum_edge_coverage

        else:
            survey_mask = np.asarray(survey_mask)
            if survey_mask.shape != snr_map.shape:
                raise ValueError("survey_mask and snr_map must have exactly the same shape")
            if survey_mask.dtype == np.bool_:
                raw_survey_mask = survey_mask.copy()
            else:
                raw_survey_mask = np.isfinite(survey_mask) & (survey_mask > 0)

            # A pixel is valid only if it belongs to the survey and has a finite S/N value.
            radius_valid_mask = raw_survey_mask & finite_snr_mask
            required_coverage = minimum_mask_coverage

        # Convert centred physical coordinates to the corresponding map-pixel indices
        x_v_pix = np.rint(x_v_arc / pixel_size_x_arcmin + map_nx * 0.5).astype(np.int32)
        y_v_pix = np.rint(y_v_arc / pixel_size_y_arcmin + map_ny * 0.5).astype(np.int32)

        # Preserve the original half-step radial convention
        circle_distance_threshold = 0.5

        # Define the largest physical search radius allowed by the map dimensions
        max_radius_limit_arcmin = min(
            (map_nx / 2.0 - circle_distance_threshold) * pixel_size_x_arcmin,
            (map_ny / 2.0 - circle_distance_threshold) * pixel_size_y_arcmin,
        )

        # Convert the physical upper limit to the integer radial-step index used by the legacy loop
        max_radius_limit = int(
            np.floor(max_radius_limit_arcmin / radius_step_arcmin - circle_distance_threshold)
        )

        if max_radius_limit < 1:
            raise ValueError("The map is too small for the requested void-radius search")

        voids_output = np.zeros((x_v_pix.size, 4))
        voids_output[:, 0] = x_v_arc
        voids_output[:, 1] = y_v_arc
        voids_output_over = np.zeros((x_v_pix.size, 2))
        x_inter = np.full(x_v_pix.size, np.nan, dtype=float)
        all_radii = []
        all_avg_snr = []

        def circular_aperture_information(center_x, center_y, radius_arcmin, valid_pixel_mask):
            """
            Return the valid part of a physical circular aperture and its coverage fraction.

            Distances are calculated in angular units so that the aperture remains circular
            even when the map pixels have different physical sizes along the two axes.
            """

            # Calculate the required rectangular bounding box in pixel units
            half_size_x = int(np.ceil(radius_arcmin / pixel_size_x_arcmin))
            half_size_y = int(np.ceil(radius_arcmin / pixel_size_y_arcmin))

            # Build the complete rasterised aperture, including coordinates outside the map
            y_full, x_full = np.ogrid[
                center_y - half_size_y : center_y + half_size_y + 1,
                center_x - half_size_x : center_x + half_size_x + 1,
            ]

            # Preserve the original half-pixel aperture-centre convention in physical units
            full_distance_squared = ((x_full - center_x - 0.5) * pixel_size_x_arcmin) ** 2 + (
                (y_full - center_y - 0.5) * pixel_size_y_arcmin
            ) ** 2
            full_circle_mask = full_distance_squared <= radius_arcmin**2
            n_full_circle_pixels = np.count_nonzero(full_circle_mask)

            if n_full_circle_pixels == 0:
                return np.empty((0, 0), dtype=float), np.empty((0, 0), dtype=bool), 0.0

            # Restrict the observed part of the aperture to the actual map dimensions
            edges_x = max(center_x - half_size_x, 0)
            edges_xx = min(center_x + half_size_x + 1, map_nx)
            edges_y = max(center_y - half_size_y, 0)
            edges_yy = min(center_y + half_size_y + 1, map_ny)

            void_pixels = snr_map[edges_y:edges_yy, edges_x:edges_xx]
            local_valid_mask = valid_pixel_mask[edges_y:edges_yy, edges_x:edges_xx]

            # Select pixels belonging to the same physical circular aperture inside the observed map
            y_grid, x_grid = np.ogrid[edges_y:edges_yy, edges_x:edges_xx]
            observed_distance_squared = ((x_grid - center_x - 0.5) * pixel_size_x_arcmin) ** 2 + (
                (y_grid - center_y - 0.5) * pixel_size_y_arcmin
            ) ** 2
            observed_circle_mask = observed_distance_squared <= radius_arcmin**2
            valid_circle_mask = observed_circle_mask & local_valid_mask

            # Calculate coverage relative to the complete rasterised physical circle
            n_valid_circle_pixels = np.count_nonzero(valid_circle_mask)
            coverage = n_valid_circle_pixels / n_full_circle_pixels

            return void_pixels, valid_circle_mask, coverage

        for i in range(x_v_pix.size):
            # Read the x-column and y-row pixel coordinates of the current candidate
            center_x = int(x_v_pix[i])
            center_y = int(y_v_pix[i])
            # Reject candidate centres lying outside the map
            if not (0 <= center_x < map_nx and 0 <= center_y < map_ny):
                status[i] = "center_outside_map"
                continue
            # Reject candidate centres located on invalid or masked pixels
            if not radius_valid_mask[center_y, center_x]:
                status[i] = "invalid_center"
                continue

            max_radius = 1
            avg_snr = 5.0
            radii = []
            avg_snr_values = []
            coverage_values = []
            crossing_found = False
            last_above_found = False
            coverage_failed = False

            while avg_snr >= SNR_threshold and max_radius <= max_radius_limit:
                # Convert the current radial-step index to a physical angular radius
                radius_arcmin = (max_radius + circle_distance_threshold) * radius_step_arcmin

                # Measure coverage and S/N inside the physical circular aperture
                void_pixels, valid_circle_mask, coverage = circular_aperture_information(
                    center_x, center_y, radius_arcmin, radius_valid_mask
                )

                coverage_values.append(coverage)
                maximum_radius_tested[i] = radius_arcmin
                if np.isnan(minimum_coverage_seen[i]):
                    minimum_coverage_seen[i] = coverage
                else:
                    minimum_coverage_seen[i] = min(minimum_coverage_seen[i], coverage)

                # Stop before using an aperture with insufficient valid coverage.
                if coverage < required_coverage:
                    coverage_failed = True
                    if survey_mask is None:
                        status[i] = "edge_coverage_failed"
                    else:
                        status[i] = "mask_coverage_failed"
                    break

                circle_values = void_pixels[valid_circle_mask]

                if circle_values.size == 0:
                    coverage_failed = True
                    status[i] = "empty_aperture"
                    break

                # Compute the mean S/N only inside the valid part of the circular aperture.
                avg_snr = float(np.mean(circle_values))

                max_radius += 1

                voids_output_over[i][0] = radius_arcmin
                voids_output_over[i][1] = avg_snr

                radii.append(radius_arcmin)
                avg_snr_values.append(avg_snr)

                if avg_snr >= SNR_threshold:
                    voids_output[i][2] = radius_arcmin
                    voids_output[i][3] = avg_snr
                    last_above_found = True
                else:
                    crossing_found = True

            # The radius is valid only if the threshold crossing was properly bracketed.
            if crossing_found and last_above_found and not coverage_failed:
                x_inter[i] = np.interp(
                    SNR_threshold,
                    [voids_output_over[i][1], voids_output[i][3]],
                    [voids_output_over[i][0], voids_output[i][2]],
                )

                measured_radius[i] = x_inter[i]
                status[i] = "radius_measured"

                # Interpolate the aperture coverage at the measured crossing radius.
                if len(coverage_values) >= 2:
                    coverage_at_crossing[i] = np.interp(
                        x_inter[i],
                        [voids_output[i][2], voids_output_over[i][0]],
                        [coverage_values[-2], coverage_values[-1]],
                    )
                else:
                    coverage_at_crossing[i] = coverage_values[-1]
            else:
                x_inter[i] = np.nan
                if status[i] == "not_processed":
                    if crossing_found and not last_above_found:
                        status[i] = "crossing_not_bracketed"
                    elif max_radius > max_radius_limit:
                        status[i] = "maximum_radius_no_crossing"
                    else:
                        status[i] = "invalid_crossing"

            # For survey data, require an additional fully valid margin equal to the smoothing scale.
            if survey_mask is not None and np.isfinite(x_inter[i]):
                # Require a fully valid physical margin equal to the smoothing scale
                margin_radius_arcmin = x_inter[i] + smooth_filter_set
                _, _, margin_coverage = circular_aperture_information(
                    center_x, center_y, margin_radius_arcmin, radius_valid_mask
                )
                margin_coverage_values[i] = margin_coverage

                if margin_coverage < 1.0:
                    x_inter[i] = np.nan
                    status[i] = "survey_margin_failed"

            all_radii.append(radii)
            all_avg_snr.append(avg_snr_values)

        # Keep only voids with a radius equal to or larger than the smoothing scale.
        # Record the minimum-radius result independently of later cuts.
        passed_minimum_radius[:] = np.isfinite(measured_radius) & (measured_radius >= smooth_filter_set)
        below_minimum_radius = np.isfinite(x_inter) & (x_inter < smooth_filter_set)
        status[below_minimum_radius] = "below_minimum_radius"

        valid_radius = np.isfinite(x_inter) & (x_inter >= smooth_filter_set)
        status[valid_radius] = "passed_radius_cuts"
        candidate_id_valid = candidate_id[valid_radius]

        n_invalid_radius = np.count_nonzero(~np.isfinite(x_inter))
        n_below_minimum_radius = np.count_nonzero(np.isfinite(x_inter) & (x_inter < smooth_filter_set))

        print("Voids before radius and coverage cuts:", x_inter.size)
        print("Voids rejected by edge/mask coverage or invalid crossing:", n_invalid_radius)
        print("Voids with R_v < smooth_filter_set:", n_below_minimum_radius)

        x_inter = x_inter[valid_radius]
        x_v_arc = np.asarray(x_v_arc, dtype=float).reshape(-1)[valid_radius]
        y_v_arc = np.asarray(y_v_arc, dtype=float).reshape(-1)[valid_radius]

        if x_inter.size == 0:
            x_arc_f = np.array([], dtype=float)
            y_arc_f = np.array([], dtype=float)
            r_arc_f = np.array([], dtype=float)
            n = 0

        else:
            sorted_indices = sorted(range(len(x_inter)), key=lambda k: x_inter[k], reverse=True)

            if len(sorted_indices) == 1:
                x_inter_s = x_inter
                x_v_arc_s = x_v_arc
                y_v_arc_s = y_v_arc
                candidate_id_s = candidate_id_valid
                n = 1
            else:
                x_inter_s = [x_inter[i] for i in sorted_indices]
                x_v_arc_s = [x_v_arc[i] for i in sorted_indices]
                y_v_arc_s = [y_v_arc[i] for i in sorted_indices]
                candidate_id_s = [candidate_id_valid[i] for i in sorted_indices]
                n = len(x_v_arc_s)

            exclude_flags = [False] * n

            for c in range(n):
                if exclude_flags[c]:
                    continue

                for f in range(c + 1, n):
                    if exclude_flags[f]:
                        continue

                    d = np.sqrt(
                        ((x_v_arc_s[c] - x_v_arc_s[f]) ** 2) + ((y_v_arc_s[c] - y_v_arc_s[f]) ** 2)
                    )
                    s = (x_inter_s[c] + x_inter_s[f]) * 0.75
                    r_sup = x_inter_s[c]

                    if d <= s or d <= r_sup:
                        exclude_flags[f] = True

            for j in range(n):
                original_id = int(candidate_id_s[j])

                if exclude_flags[j]:
                    removed_by_overlap[original_id] = True
                    status[original_id] = "overlap_removed"
                else:
                    kept_final[original_id] = True
                    status[original_id] = "kept"

            if n == 1:
                x_arc_f = x_v_arc_s
                y_arc_f = y_v_arc_s
                r_arc_f = x_inter_s
                print("Voids found:", x_v_arc.size)
                print("Voids after cleaning:", x_arc_f.size)

            else:
                x_arc_f = [x_v_arc_s[i] for i in range(n) if not exclude_flags[i]]
                y_arc_f = [y_v_arc_s[i] for i in range(n) if not exclude_flags[i]]
                r_arc_f = [x_inter_s[i] for i in range(n) if not exclude_flags[i]]
                print("Voids found:", len(x_v_arc))
                print("Voids after cleaning:", len(x_arc_f))

                # FINAL PLOT and SAVING

        header = "R.A._center[arcmin]  Dec._center[arcmin]  R_v[arcmin]"
        np.savetxt(
            os.path.join(folderout, "voids_radii.txt"),
            np.c_[x_arc_f, y_arc_f, r_arc_f],
            fmt=" ".join(["%2.5f"] * 3),
            header=header,
            comments="",
        )

        if save_diagnostics:
            diagnostics_path = os.path.join(folderout, "voids_diagnostics.txt")

            diagnostics_header = (
                "candidate_id "
                "x_center_arcmin "
                "y_center_arcmin "
                "measured_radius_arcmin "
                "minimum_coverage_seen "
                "coverage_at_crossing "
                "margin_coverage "
                "maximum_radius_tested_arcmin "
                "status "
                "passed_minimum_radius "
                "removed_by_overlap "
                "kept_final"
            )

            with open(diagnostics_path, "w") as diagnostics_file:
                diagnostics_file.write(
                    f"# smooth_filter_arcmin = {smooth_filter_set}\n"
                    f"# snr_threshold = {SNR_threshold}\n"
                    f"# minimum_edge_coverage = {minimum_edge_coverage}\n"
                    f"# minimum_mask_coverage = {minimum_mask_coverage}\n"
                    f"# required_coverage = {required_coverage}\n"
                    f"# survey_mask_used = {survey_mask is not None}\n"
                    f"# valid_map_fraction = {np.mean(radius_valid_mask)}\n"
                    f"# radius_step_arcmin = {radius_step_arcmin}\n"
                    f"# maximum_radius_limit_arcmin = {max_radius_limit_arcmin}\n"
                )

                diagnostics_file.write(diagnostics_header + "\n")

                for i in range(n_candidates):
                    diagnostics_file.write(
                        f"{candidate_id[i]:d} "
                        f"{x_v_arc_input[i]:.8f} "
                        f"{y_v_arc_input[i]:.8f} "
                        f"{measured_radius[i]:.8f} "
                        f"{minimum_coverage_seen[i]:.8f} "
                        f"{coverage_at_crossing[i]:.8f} "
                        f"{margin_coverage_values[i]:.8f} "
                        f"{maximum_radius_tested[i]:.8f} "
                        f"{status[i]} "
                        f"{int(passed_minimum_radius[i])} "
                        f"{int(removed_by_overlap[i])} "
                        f"{int(kept_final[i])}\n"
                    )

            unique_status, status_counts = np.unique(status, return_counts=True)

            print("")
            print("Diagnostics saved")

    else:
        print("No voids found")

    vmin = -threshold_value
    vmax = threshold_value

    snr_map = -snr_map
    fig, ax = plt.subplots(1, 1, figsize=(16.5, 13.8))
    plt.axis("equal")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=25)
    plt.xlabel(r"$\mathrm{R. A. \;\;[arcmin]}$", fontsize=35)
    plt.ylabel(r"$\mathrm{Dec. \;\;[arcmin]}$", fontsize=35)
    plt.xlim(-ranges_x, ranges_x)
    plt.ylim(-ranges_y, ranges_y)
    plt.imshow(
        snr_map,
        origin="lower",
        extent=(-ranges_x, ranges_x, -ranges_y, ranges_y),
        aspect="equal",
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )
    cb = plt.colorbar(ax=ax, pad=0.02)  # fraction=0.046,
    cb.set_label("SNR", rotation=270, fontsize=35, labelpad=20)
    cb.ax.tick_params(labelsize=25)

    if exist:
        for x, y, r in zip(np.atleast_1d(x_arc_f), np.atleast_1d(y_arc_f), np.atleast_1d(r_arc_f)):
            ax.add_patch(plt.Circle((x, y), r, fill=False, edgecolor="black", linewidth=2.0))
            ax.plot(x, y, marker="x", color="black", markersize=5)


def load_void_catalogue(filename):
    """Load a void catalogue containing x, y and radius columns."""
    with open(filename, "r") as catalogue_file:
        non_empty_lines = [line for line in catalogue_file if line.strip()]

    if len(non_empty_lines) <= 1:
        return np.empty((0, 3), dtype=float)

    catalogue = np.loadtxt(filename, skiprows=1)
    catalogue = np.atleast_2d(catalogue)

    if catalogue.shape[1] < 3:
        raise ValueError("Void catalogue must contain at least three columns: x, y and radius")

    return catalogue[:, :3]


def circular_iou(x_1, y_1, radius_1, x_2, y_2, radius_2):
    """Return the intersection-over-union of two circular void apertures."""
    if radius_1 <= 0.0 or radius_2 <= 0.0:
        return 0.0

    distance = np.hypot(x_1 - x_2, y_1 - y_2)

    if distance >= radius_1 + radius_2:
        return 0.0

    if distance <= abs(radius_1 - radius_2):
        return min(radius_1, radius_2) ** 2 / max(radius_1, radius_2) ** 2

    cosine_1 = (distance**2 + radius_1**2 - radius_2**2) / (2.0 * distance * radius_1)
    cosine_2 = (distance**2 + radius_2**2 - radius_1**2) / (2.0 * distance * radius_2)
    angle_1 = np.arccos(np.clip(cosine_1, -1.0, 1.0))
    angle_2 = np.arccos(np.clip(cosine_2, -1.0, 1.0))

    triangle_term = (
        (-distance + radius_1 + radius_2)
        * (distance + radius_1 - radius_2)
        * (distance - radius_1 + radius_2)
        * (distance + radius_1 + radius_2)
    )

    intersection = radius_1**2 * angle_1 + radius_2**2 * angle_2 - 0.5 * np.sqrt(max(triangle_term, 0.0))
    union = np.pi * (radius_1**2 + radius_2**2) - intersection

    return intersection / union


def compare_void_catalogues(
    reference_file, detected_file, folderout, minimum_iou=0.30, save_results=True
):
    """
    Perform a one-to-one match between reference and detected void catalogues.
    Completeness is measured relative to the reference catalogue.
    Purity is measured relative to the detected catalogue.
    """
    if not 0.0 < minimum_iou <= 1.0:
        raise ValueError("minimum_iou must satisfy 0 < minimum_iou <= 1")

    reference = load_void_catalogue(reference_file)
    detected = load_void_catalogue(detected_file)

    n_reference = len(reference)
    n_detected = len(detected)

    matched_reference = np.array([], dtype=int)
    matched_detected = np.array([], dtype=int)
    matched_iou = np.array([], dtype=float)

    if n_reference > 0 and n_detected > 0:
        iou_matrix = np.zeros((n_reference, n_detected), dtype=float)

        for i in range(n_reference):
            for j in range(n_detected):
                iou_matrix[i, j] = circular_iou(
                    reference[i, 0],
                    reference[i, 1],
                    reference[i, 2],
                    detected[j, 0],
                    detected[j, 1],
                    detected[j, 2],
                )

        cost_matrix = 1.0 - iou_matrix
        cost_matrix[iou_matrix < minimum_iou] = 1.0e6

        reference_indices, detected_indices = linear_sum_assignment(cost_matrix)
        valid_matches = iou_matrix[reference_indices, detected_indices] >= minimum_iou

        matched_reference = reference_indices[valid_matches]
        matched_detected = detected_indices[valid_matches]
        matched_iou = iou_matrix[matched_reference, matched_detected]

    n_matched = len(matched_reference)

    completeness = n_matched / n_reference if n_reference > 0 else np.nan
    purity = n_matched / n_detected if n_detected > 0 else np.nan

    if np.isfinite(completeness) and np.isfinite(purity) and completeness + purity > 0.0:
        f1_score = 2.0 * completeness * purity / (completeness + purity)
    else:
        f1_score = np.nan

    unmatched_reference = np.setdiff1d(np.arange(n_reference), matched_reference)
    unmatched_detected = np.setdiff1d(np.arange(n_detected), matched_detected)

    if n_matched > 0:
        center_separation = np.hypot(
            reference[matched_reference, 0] - detected[matched_detected, 0],
            reference[matched_reference, 1] - detected[matched_detected, 1],
        )

        normalized_center_separation = center_separation / reference[matched_reference, 2]
        radius_ratio = detected[matched_detected, 2] / reference[matched_reference, 2]
        fractional_radius_difference = radius_ratio - 1.0

    else:
        center_separation = np.array([], dtype=float)
        normalized_center_separation = np.array([], dtype=float)
        radius_ratio = np.array([], dtype=float)
        fractional_radius_difference = np.array([], dtype=float)

    results = {
        "n_reference": n_reference,
        "n_detected": n_detected,
        "n_matched": n_matched,
        "n_missed": len(unmatched_reference),
        "n_false_positive": len(unmatched_detected),
        "completeness": completeness,
        "purity": purity,
        "f1_score": f1_score,
        "matched_reference": matched_reference,
        "matched_detected": matched_detected,
        "unmatched_reference": unmatched_reference,
        "unmatched_detected": unmatched_detected,
        "matched_iou": matched_iou,
        "center_separation_arcmin": center_separation,
        "normalized_center_separation": normalized_center_separation,
        "radius_ratio": radius_ratio,
        "fractional_radius_difference": fractional_radius_difference,
    }

    if save_results:
        FilePath(folderout).mkdir(parents=True, exist_ok=True)
        summary_path = FilePath(folderout) / "void_comparison_summary.txt"
        matches_path = FilePath(folderout) / "void_matches.txt"

        with open(summary_path, "w") as summary_file:
            summary_file.write(f"reference_file = {reference_file}\n")
            summary_file.write(f"detected_file = {detected_file}\n")
            summary_file.write(f"minimum_iou = {minimum_iou}\n")
            summary_file.write(f"n_reference = {n_reference}\n")
            summary_file.write(f"n_detected = {n_detected}\n")
            summary_file.write(f"n_matched = {n_matched}\n")
            summary_file.write(f"n_missed = {len(unmatched_reference)}\n")
            summary_file.write(f"n_false_positive = {len(unmatched_detected)}\n")
            summary_file.write(f"completeness = {completeness}\n")
            summary_file.write(f"purity = {purity}\n")
            summary_file.write(f"f1_score = {f1_score}\n")

            if n_matched > 0:
                summary_file.write(f"median_iou = {np.median(matched_iou)}\n")
                summary_file.write(f"median_center_separation_arcmin = {np.median(center_separation)}\n")
                summary_file.write(
                    f"median_normalized_center_separation = {np.median(normalized_center_separation)}\n"
                )
                summary_file.write(f"median_radius_ratio = {np.median(radius_ratio)}\n")
                summary_file.write(
                    f"median_fractional_radius_difference = {np.median(fractional_radius_difference)}\n"
                )

        matches = np.c_[
            matched_reference,
            matched_detected,
            matched_iou,
            center_separation,
            normalized_center_separation,
            reference[matched_reference, 2],
            detected[matched_detected, 2],
            radius_ratio,
            fractional_radius_difference,
        ]

        matches_header = (
            "reference_id detected_id iou center_separation_arcmin "
            "center_separation_over_reference_radius reference_radius_arcmin "
            "detected_radius_arcmin radius_ratio fractional_radius_difference"
        )

        np.savetxt(
            matches_path,
            matches,
            fmt="%d %d %.8f %.8f %.8f %.8f %.8f %.8f %.8f",
            header=matches_header,
            comments="",
        )

    return results


def calculate_max_min_r(data):
    radii = np.asarray(data, dtype=float).reshape(-1)
    radii = radii[np.isfinite(radii) & (radii > 0.0)]
    if radii.size == 0:
        raise ValueError("No valid void radii were provided")
    max_r = int(np.max(radii)) + 1
    min_r = int(np.min(radii))

    return max_r, min_r


def size_function(radii, min_r, max_r, num_bins, log, bar, pltshow):
    """Count tunnels in equal-width bins. The log flag only changes the axes."""
    valid_radii = [r for r in radii if min_r <= r <= max_r]
    hist, bins = np.histogram(valid_radii, bins=num_bins, range=(min_r, max_r))
    centres = (bins[1:] + bins[:-1]) / 2
    errors = np.sqrt(hist)
    if pltshow:
        fig, ax = plt.subplots(figsize=(8, 6))
        if bar:
            ax.bar(centres, hist, width=np.diff(bins), color="#0072B2", alpha=0.7)
        else:
            show = hist > 0 if log else np.ones(len(hist), dtype=bool)
            ax.errorbar(centres[show], hist[show], yerr=errors[show], fmt="o", color="black", capsize=2)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlabel(r"$R_{\mathrm{v}}$ [arcmin]", fontsize=18)
        ax.set_ylabel("Tunnels per bin", fontsize=18)
        ax.tick_params(direction="in", which="both", labelsize=14)
    return centres, hist, errors


def map_vsf(folderout, num_bins, log=True, bar=False, pltshow=True):

    radii = np.genfromtxt(
        os.path.join(folderout, "voids_radii.txt"), usecols=(2), unpack=True, skip_header=1, ndmin=1
    )

    max_r, min_r = calculate_max_min_r(radii)
    bins, vsf, err_vsf = size_function(radii, min_r, max_r, num_bins, log, bar, pltshow)
    bins = np.array(bins)
    vsf = np.array(vsf)
    err_vsf = np.array(err_vsf)

    return max_r, min_r, bins, vsf, err_vsf


def bin_prof(x, y, nbins, ngal, sigmagal, rmin, rmax, cum=0, log=False, pixel_area_arcmin2=None):
    """
    Bin a convergence profile in linear or logarithmic radial shells.
    Parameters
    ----------
    x : array_like
        Radial distance of each pixel from the void centre, in arcmin.
    y : array_like
        Convergence value associated with each pixel.
    nbins : int
        Number of radial bin edges. The number of returned shells is abs(nbins)-1.
        Negative values preserve the legacy behaviour and automatically select logarithmic bins.
    ngal : float
        Source galaxy number density per square arcmin.
    sigmagal : float
        Intrinsic ellipticity dispersion.
    rmin, rmax : float
        Minimum and maximum radial distance, in arcmin.
    cum : {0, 1}, optional
        If 1, also calculate the cumulative enclosed convergence profile.
    log : bool, optional
        If True, use logarithmically spaced radial bins.
    pixel_area_arcmin2 : float or None, optional
        Area of one map pixel in square arcmin. If provided, shape noise is calculated
        using the actual number of valid pixels in each shell.

    Returns
    -------
    When cum == 1:
        r_shell, k_shell, error_k_shell, k_cum_shell, error_k_cum_shell,
        std_k_shell, n_pixel_shell, GSN_shell, GSN_3600_shell

    When cum == 0:
        r_shell, k_shell, error_k_shell, std_k_shell, n_pixel_shell, GSN_shell
    """

    # Convert distances and convergence values to one-dimensional floating-point arrays
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)

    # Require one convergence value for each radial distance
    if x.size != y.size:
        raise ValueError("x and y must contain the same number of elements")

    # Use the absolute value because negative nbins values retain the legacy logarithmic-binning option
    n_edges = abs(int(nbins))

    # At least two edges are required to define one radial shell
    if n_edges < 2:
        raise ValueError("abs(nbins) must be at least 2")

    # Select logarithmic bins either explicitly or through the legacy negative-nbins convention
    use_log_bins = bool(log or nbins < 0)

    # Check that the radial limits are valid
    if not np.isfinite(rmin) or not np.isfinite(rmax) or rmax <= rmin:
        raise ValueError("rmin and rmax must be finite and satisfy rmax > rmin")

    # Logarithmic bins cannot start from zero or a negative radius
    if use_log_bins and rmin <= 0.0:
        raise ValueError("rmin must be positive when logarithmic bins are used")

    # The source galaxy number density must be positive
    if not np.isfinite(ngal) or ngal <= 0.0:
        raise ValueError("ngal must be finite and positive")

    # The intrinsic ellipticity dispersion cannot be negative
    if not np.isfinite(sigmagal) or sigmagal < 0.0:
        raise ValueError("sigmagal must be finite and non-negative")

    # Only the two supported cumulative-profile options are accepted
    if cum not in (0, 1):
        raise ValueError("cum must be either 0 or 1")

    # Check the pixel area only when it is explicitly provided
    if pixel_area_arcmin2 is not None and (
        not np.isfinite(pixel_area_arcmin2) or pixel_area_arcmin2 <= 0.0
    ):
        raise ValueError("pixel_area_arcmin2 must be finite and positive")

    # Select finite pixels used for the differential radial shells
    valid_shell_pixels = np.isfinite(x) & np.isfinite(y) & (x >= rmin) & (x <= rmax)
    r = x[valid_shell_pixels]
    kappa = y[valid_shell_pixels]

    # Select finite pixels used for the cumulative enclosed profile
    valid_cumulative_pixels = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (x <= rmax)
    r_cumulative = x[valid_cumulative_pixels]
    kappa_cumulative = y[valid_cumulative_pixels]

    # Construct logarithmically spaced radial-bin edges
    if use_log_bins:
        bin_edges = np.logspace(np.log10(rmin), np.log10(rmax), n_edges)

    # Construct linearly spaced radial-bin edges
    else:
        bin_edges = np.linspace(rmin, rmax, n_edges)

    # Count the valid pixels contained in each radial shell
    n_pixel_shell, _ = np.histogram(r, bins=bin_edges)

    # Calculate the sum of convergence values in each radial shell
    sum_kappa_shell, _ = np.histogram(r, bins=bin_edges, weights=kappa)

    # Calculate the sum of squared convergence values in each radial shell
    sum_kappa_squared_shell, _ = np.histogram(r, bins=bin_edges, weights=kappa**2)

    # Define the representative radius of each shell as the midpoint between its edges
    if use_log_bins:
        r_shell = np.sqrt(bin_edges[1:] * bin_edges[:-1])
    else:
        r_shell = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    # Initialise the mean convergence profile with NaN for empty shells
    k_shell = np.full(n_pixel_shell.shape, np.nan, dtype=float)

    # Calculate the mean convergence only where at least one valid pixel is available
    np.divide(sum_kappa_shell, n_pixel_shell, out=k_shell, where=n_pixel_shell > 0)

    # Initialise the mean squared convergence with NaN for empty shells
    mean_kappa_squared_shell = np.full(n_pixel_shell.shape, np.nan, dtype=float)

    # Calculate the mean squared convergence in each non-empty shell
    np.divide(
        sum_kappa_squared_shell, n_pixel_shell, out=mean_kappa_squared_shell, where=n_pixel_shell > 0
    )

    # Initialise the convergence variance with NaN for empty shells
    variance_k_shell = np.full(n_pixel_shell.shape, np.nan, dtype=float)

    # Identify shells containing at least one valid pixel
    valid_shells = n_pixel_shell > 0

    # Calculate the convergence variance and protect against small negative round-off values
    variance_k_shell[valid_shells] = np.maximum(
        mean_kappa_squared_shell[valid_shells] - k_shell[valid_shells] ** 2, 0.0
    )

    # Calculate the standard deviation of convergence values in each shell
    std_k_shell = np.sqrt(variance_k_shell)

    # Initialise the standard error of the shell mean with NaN
    error_k_shell = np.full(n_pixel_shell.shape, np.nan, dtype=float)

    # A scatter-based error estimate requires at least two valid pixels
    valid_shell_errors = n_pixel_shell > 1

    # Calculate the standard error of the mean convergence in each shell: This error estimate assumes independent pixels. Since smoothing introduces correlations between neighbouring pixels, it should be interpreted only as an internal diagnostic and not as the final cosmological uncertainty.
    np.divide(std_k_shell, np.sqrt(n_pixel_shell), out=error_k_shell, where=valid_shell_errors)

    # Calculate the complete geometrical area of each radial annulus
    annulus_area_arcmin2 = np.pi * (bin_edges[1:] ** 2 - bin_edges[:-1] ** 2)

    # Preserve the legacy full-annulus shape-noise calculation when no pixel area is supplied
    if pixel_area_arcmin2 is None:
        valid_area_arcmin2 = annulus_area_arcmin2

    # Use the actual observed area when a pixel area is supplied
    else:
        valid_area_arcmin2 = n_pixel_shell * pixel_area_arcmin2

    # Initialise the galaxy shape-noise error with NaN for shells without valid area
    GSN_shell = np.full(n_pixel_shell.shape, np.nan, dtype=float)

    # Identify shells containing a positive observed area
    valid_noise_area = valid_area_arcmin2 > 0.0

    # Calculate the shape-noise error using ngal in galaxies per square arcmin
    GSN_shell[valid_noise_area] = sigmagal / np.sqrt(ngal * valid_area_arcmin2[valid_noise_area])

    # Preserve the additional legacy output containing the equivalent 1/60 rescaling
    GSN_3600_shell = GSN_shell / 60.0

    # Calculate the cumulative enclosed profile only when requested
    if cum == 1:
        # Initialise the cumulative convergence profile with NaN
        k_cum_shell = np.full(r_shell.shape, np.nan, dtype=float)

        # Initialise the cumulative convergence error with NaN: this cumulative error also assumes independent pixels and is only an internal diagnostic.
        error_k_cum_shell = np.full(r_shell.shape, np.nan, dtype=float)

        # Continue only when at least one valid pixel is available
        if r_cumulative.size > 0:
            sort_indices = np.argsort(r_cumulative)
            r_sorted = r_cumulative[sort_indices]
            kappa_sorted = kappa_cumulative[sort_indices]

            # Calculate the cumulative sum of convergence values
            cumulative_kappa = np.cumsum(kappa_sorted)

            # Calculate the cumulative sum of squared convergence values
            cumulative_kappa_squared = np.cumsum(kappa_sorted**2)

            # Count how many pixels lie within each shell-centre radius
            n_pixel_cumulative = np.searchsorted(r_sorted, r_shell, side="right")

            # Identify cumulative apertures containing at least one valid pixel
            valid_cumulative = n_pixel_cumulative > 0

            # Convert cumulative pixel counts to the corresponding final array indices
            cumulative_indices = n_pixel_cumulative[valid_cumulative] - 1

            # Extract the cumulative convergence sums at each shell-centre radius
            cumulative_sum = cumulative_kappa[cumulative_indices]

            # Extract the cumulative squared-convergence sums at each shell-centre radius
            cumulative_sum_squared = cumulative_kappa_squared[cumulative_indices]

            # Extract the cumulative number of pixels at each shell-centre radius
            cumulative_count = n_pixel_cumulative[valid_cumulative]

            # Calculate the mean convergence enclosed within each shell-centre radius
            k_cum_shell[valid_cumulative] = cumulative_sum / cumulative_count

            # Calculate the cumulative convergence variance and protect against round-off errors
            variance_k_cum = np.maximum(
                cumulative_sum_squared / cumulative_count - k_cum_shell[valid_cumulative] ** 2, 0.0
            )

            # A scatter-based cumulative error requires at least two valid pixels
            valid_cumulative_errors = cumulative_count > 1

            # Find the positions of cumulative apertures with a valid error estimate
            cumulative_error_positions = np.where(valid_cumulative)[0][valid_cumulative_errors]

            # Calculate the standard error of the cumulative enclosed convergence
            error_k_cum_shell[cumulative_error_positions] = np.sqrt(
                variance_k_cum[valid_cumulative_errors] / cumulative_count[valid_cumulative_errors]
            )

        # Return both the differential and cumulative profiles
        return (
            r_shell,
            k_shell,
            error_k_shell,
            k_cum_shell,
            error_k_cum_shell,
            std_k_shell,
            n_pixel_shell,
            GSN_shell,
            GSN_3600_shell,
        )
    # Return only the differential radial profile
    return r_shell, k_shell, error_k_shell, std_k_shell, n_pixel_shell, GSN_shell


def shells_profile(
    folderout,
    i_fil,
    smooth_filter_set,
    folder_names,
    kappa_final,
    equibins,
    fov_arcmin,
    npixel,
    n_gal_set,
    ell_err,
    nbins,
    fradius,
    graph=True,
    survey_mask=None,
):
    """
    Measure differential and cumulative convergence profiles around tunnel voids.
    fov_arcmin can be either a scalar for a square angular field or (fov_y_arcmin, fov_x_arcmin) for a rectangular angular field.
    npixel can be either a scalar for a square map or (npixel_y, npixel_x) for a rectangular map.
    Partial shells are retained out to fradius / 2 in units of R_v (5 by default in run_map).
    Their geometrical coverage and observed shape noise are saved as diagnostics.
    """

    # Validate the radial-profile configuration
    if not isinstance(nbins, (int, np.integer)) or nbins < 1:
        raise ValueError("nbins must be a positive integer")
    if not np.isfinite(fradius) or fradius <= 0.0:
        raise ValueError("fradius must be finite and positive")

    # Validate the void-radius bins and the associated output folders
    equibins = np.asarray(equibins, dtype=float).reshape(-1)
    if equibins.size < 2:
        raise ValueError("equibins must contain at least two radius edges")
    if np.any(~np.isfinite(equibins)) or np.any(np.diff(equibins) <= 0.0):
        raise ValueError("equibins must contain finite and strictly increasing values")
    if len(folder_names) != equibins.size - 1:
        raise ValueError("folder_names must contain one folder for each radius interval")

    # Load the final void catalogue and handle an empty catalogue safely
    catalogue = load_void_catalogue(os.path.join(folderout, "voids_radii.txt"))
    valid_catalogue = np.all(np.isfinite(catalogue), axis=1) & (catalogue[:, 2] > 0.0)
    catalogue = catalogue[valid_catalogue]

    if len(catalogue) == 0:
        print("No voids available for profile extraction")
        return np.array([], dtype=float), nbins, fradius

    # Sort the void catalogue by increasing radius as in the original pipeline
    sort_indices = np.argsort(catalogue[:, 2], kind="stable")
    x_v_arc = catalogue[sort_indices, 0]
    y_v_arc = catalogue[sort_indices, 1]
    r_v_arc = catalogue[sort_indices, 2]
    npeaks = len(catalogue)

    # Convert the convergence map to a two-dimensional floating-point array
    kappa_final = np.asarray(kappa_final, dtype=float)
    if kappa_final.ndim != 2:
        raise ValueError("kappa_final must be a two-dimensional map")

    map_ny, map_nx = kappa_final.shape

    # Validate the declared map dimensions while preserving the legacy scalar interface
    if np.isscalar(npixel):
        expected_shape = (int(npixel), int(npixel))
    else:
        npixel_values = np.asarray(npixel, dtype=int).reshape(-1)
        if npixel_values.size != 2:
            raise ValueError("npixel must be either a scalar or (npixel_y, npixel_x)")
        expected_shape = (int(npixel_values[0]), int(npixel_values[1]))

    if expected_shape != kappa_final.shape:
        raise ValueError("npixel is not consistent with kappa_final.shape")

    # Interpret a scalar FOV as a square field and a pair as (FOV_y, FOV_x)
    fov_values = np.asarray(fov_arcmin, dtype=float)

    if fov_values.ndim == 0:
        fov_y_arcmin = float(fov_values)
        fov_x_arcmin = float(fov_values)
    else:
        fov_values = fov_values.reshape(-1)
        if fov_values.size != 2:
            raise ValueError("fov_arcmin must be either a scalar or (fov_y_arcmin, fov_x_arcmin)")
        fov_y_arcmin = float(fov_values[0])
        fov_x_arcmin = float(fov_values[1])

    if (
        not np.isfinite(fov_x_arcmin)
        or not np.isfinite(fov_y_arcmin)
        or fov_x_arcmin <= 0.0
        or fov_y_arcmin <= 0.0
    ):
        raise ValueError("The angular field dimensions must be finite and positive")

    # Calculate the angular dimensions and area of one map pixel
    pixel_size_x_arcmin = fov_x_arcmin / map_nx
    pixel_size_y_arcmin = fov_y_arcmin / map_ny
    pixel_area_arcmin2 = pixel_size_x_arcmin * pixel_size_y_arcmin

    # Combine the optional survey mask with the finite-pixel mask of the convergence map
    valid_map_mask = normalise_survey_mask(kappa_final, survey_mask)

    # Remove old profiles so that files from previous runs cannot contaminate the new stack
    profile_folders = []

    for folder_name in folder_names:
        profile_folder = os.path.join(folderout, folder_name)
        os.makedirs(profile_folder, exist_ok=True)
        profile_folders.append(profile_folder)

        for old_profile in glob.glob(os.path.join(profile_folder, "void_*.txt")):
            os.remove(old_profile)

    # Initialise the output variables for the case in which no profile is generated
    r_out = np.array([], dtype=float)
    profile_counter = 0

    # Initialise the optional plot of all individual tangential-shear profiles
    if graph:
        plt.figure(figsize=(18, 14))
        plt.xlim(0, fradius * 0.5)
        plt.axhline(0, color="0.65", ls="--", lw=1)
        plt.xticks(np.arange(0, fradius * 0.5 + 1, step=1))
        plt.xlabel("$r_p/R_v$", fontsize=45)
        plt.ylabel(r"$\gamma_t(r_p) \, [10^{-3}]$", fontsize=45)
        plt.yticks(fontsize=35)
        plt.xticks(fontsize=35)

    # Loop over the void-radius intervals
    for i in range(len(equibins) - 1):
        min_radius = equibins[i]
        max_radius = equibins[i + 1]

        # Loop over all voids in the catalogue
        for j in range(npeaks):
            radius = r_v_arc[j]

            # Include the upper boundary only in the final radius interval
            if i == len(equibins) - 2:
                selected_radius = min_radius <= radius <= max_radius
            else:
                selected_radius = min_radius <= radius < max_radius

            if not selected_radius:
                continue

            profile_radius_arcmin = 0.5 * fradius * radius
            center = x_v_arc[j], y_v_arc[j]
            print("void", j + 1, ":", center, "radius:", radius, "arcmin")

            # Convert centred angular coordinates to integer pixel coordinates, preserving the legacy convention
            x_center = int(np.rint(x_v_arc[j] / pixel_size_x_arcmin + map_nx * 0.5))
            y_center = int(np.rint(y_v_arc[j] / pixel_size_y_arcmin + map_ny * 0.5))

            # Reject only catalogued centres that lie outside the convergence map
            if x_center < 0 or x_center >= map_nx or y_center < 0 or y_center >= map_ny:
                print("Skipping void", j + 1, "because its centre lies outside the map")
                continue

            # Convert the physical profile radius into the required cutout size along each axis
            profile_radius_x_pix = int(np.ceil(profile_radius_arcmin / pixel_size_x_arcmin))
            profile_radius_y_pix = int(np.ceil(profile_radius_arcmin / pixel_size_y_arcmin))

            # Restrict the requested cutout to the actual map dimensions
            dx1 = max(x_center - profile_radius_x_pix, 0)
            dx2 = min(x_center + profile_radius_x_pix + 1, map_nx)
            dy1 = max(y_center - profile_radius_y_pix, 0)
            dy2 = min(y_center + profile_radius_y_pix + 1, map_ny)

            if dx2 <= dx1 or dy2 <= dy1:
                print("Skipping void", j + 1, "because its profile cutout is empty")
                continue

            # Extract the convergence and survey-mask cutouts
            map_cutout = np.asarray(kappa_final[dy1:dy2, dx1:dx2], dtype=float).copy()
            mask_cutout = valid_map_mask[dy1:dy2, dx1:dx2]
            map_cutout[~mask_cutout] = np.nan

            # Calculate physical distances only inside the local cutout
            y_pixels, x_pixels = np.indices(map_cutout.shape, dtype=float)
            x_pixels += dx1
            y_pixels += dy1
            distance_cutout = np.hypot(
                (x_pixels - x_center) * pixel_size_x_arcmin, (y_pixels - y_center) * pixel_size_y_arcmin
            )

            # Flatten the local convergence and distance maps for radial binning
            map_values = map_cutout.reshape(-1)
            distance_values = distance_cutout.reshape(-1)

            # Measure the profiles using the legacy theoretical-annulus shape-noise definition
            (
                r_shell,
                k_shell,
                k_errors,
                k_cum_shell,
                k_cum_errors,
                std_k_shell,
                N_pixel_shell,
                GSN_shell,
                GSN_3600_shell,
            ) = bin_prof(
                distance_values,
                map_values,
                nbins + 1,
                n_gal_set,
                ell_err,
                0.0,
                profile_radius_arcmin,
                cum=1,
            )

            # Reconstruct the linear radial edges used by bin_prof
            profile_edges = np.linspace(0.0, profile_radius_arcmin, nbins + 1)

            # Count all geometrically available map pixels before applying the mask
            N_observed_pixel_shell, _ = np.histogram(distance_values, bins=profile_edges)

            if np.any(N_pixel_shell > N_observed_pixel_shell):
                raise RuntimeError(
                    "The number of valid pixels exceeds the number of geometrically available pixels"
                )

            # Calculate the theoretical and actually observed shell areas
            theoretical_shell_area_arcmin2 = np.pi * (profile_edges[1:] ** 2 - profile_edges[:-1] ** 2)
            observed_shell_area_arcmin2 = N_pixel_shell * pixel_area_arcmin2

            # Calculate the fraction of each theoretical shell covered by valid map pixels
            shell_coverage = np.zeros(theoretical_shell_area_arcmin2.shape, dtype=float)
            np.divide(
                observed_shell_area_arcmin2,
                theoretical_shell_area_arcmin2,
                out=shell_coverage,
                where=theoretical_shell_area_arcmin2 > 0.0,
            )
            shell_coverage = np.clip(shell_coverage, 0.0, 1.0)

            # Calculate the cumulative valid-pixel coverage at each enclosed-profile radius
            valid_distance_mask = (
                np.isfinite(map_values)
                & np.isfinite(distance_values)
                & (distance_values <= profile_radius_arcmin)
            )
            valid_distances_sorted = np.sort(distance_values[valid_distance_mask])
            N_valid_pixel_cumulative = np.searchsorted(valid_distances_sorted, r_shell, side="right")
            theoretical_cumulative_area_arcmin2 = np.pi * r_shell**2
            observed_cumulative_area_arcmin2 = N_valid_pixel_cumulative * pixel_area_arcmin2

            cumulative_coverage = np.zeros(r_shell.shape, dtype=float)
            np.divide(
                observed_cumulative_area_arcmin2,
                theoretical_cumulative_area_arcmin2,
                out=cumulative_coverage,
                where=theoretical_cumulative_area_arcmin2 > 0.0,
            )
            cumulative_coverage = np.clip(cumulative_coverage, 0.0, 1.0)

            # Calculate shape noise from the actually observed shell area as an additional diagnostic
            GSN_observed_shell = np.full(N_pixel_shell.shape, np.nan, dtype=float)
            valid_observed_area = observed_shell_area_arcmin2 > 0.0
            GSN_observed_shell[valid_observed_area] = ell_err / np.sqrt(
                n_gal_set * observed_shell_area_arcmin2[valid_observed_area]
            )

            # Determine whether each shell is fully contained in the map and contains no masked pixels
            distance_to_edge_arcmin = min(
                (x_center + 0.5) * pixel_size_x_arcmin,
                (map_nx - x_center - 0.5) * pixel_size_x_arcmin,
                (y_center + 0.5) * pixel_size_y_arcmin,
                (map_ny - y_center - 0.5) * pixel_size_y_arcmin,
            )
            geometrically_complete_shell = profile_edges[1:] <= distance_to_edge_arcmin + 1.0e-12
            mask_complete_shell = N_pixel_shell == N_observed_pixel_shell
            complete_shell = geometrically_complete_shell & mask_complete_shell

            # Convert the physical radial coordinates to units of the void radius
            r_out = r_shell / radius

            # Calculate the azimuthally averaged tangential shear
            gamma_t = k_cum_shell - k_shell

            # Calculate an approximate diagnostic error while neglecting covariance between enclosed and differential convergence
            gamma_t_errors = np.sqrt(k_cum_errors**2 + k_errors**2)

            # Preserve the original first eight output columns and append the new coverage diagnostics
            filename = os.path.join(profile_folders[i], "void_" + str(j) + ".txt")
            header = (
                "r_shell/R_v K_ENCLOSED_shell K_shell ERROR_K_ENCLOSED ERROR_K_shell STD_K_shell "
                "GSN_shell ERROR_gamma_t_Kmeasure_shell N_VALID_PIXEL_shell N_OBSERVED_PIXEL_shell "
                "COVERAGE_shell COVERAGE_ENCLOSED OBSERVED_AREA_arcmin2 GSN_OBSERVED_shell COMPLETE_shell"
            )

            output_data = np.c_[
                r_out,
                k_cum_shell,
                k_shell,
                k_cum_errors,
                k_errors,
                std_k_shell,
                GSN_shell,
                gamma_t_errors,
                N_pixel_shell,
                N_observed_pixel_shell,
                shell_coverage,
                cumulative_coverage,
                observed_shell_area_arcmin2,
                GSN_observed_shell,
                complete_shell.astype(int),
            ]

            output_format = [
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%d",
                "%d",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%2.7f",
                "%d",
            ]

            # Save the individual profile and its geometrical diagnostics
            with open(filename, "w") as f:
                f.write(f"R_v = {r_v_arc[j]:.7f} arcmin\n")
                np.savetxt(f, output_data, header=header, fmt=output_format, comments="")

            profile_counter += 1

            # Plot only finite tangential-shear measurements
            if graph:
                valid_plot = np.isfinite(r_out) & np.isfinite(gamma_t)
                plt.plot(
                    r_out[valid_plot], gamma_t[valid_plot] * 1e3, color="gray", linewidth=0.5, alpha=0.5
                )

    # Report the case in which no catalogue entry generated a profile
    if profile_counter == 0:
        print("No profiles were generated")

    return r_out, nbins, fradius


def validate_radial_grid(r_out, nbins):
    """
    Validate the common dimensionless radial grid returned by shells_profile.
    """
    rp = np.asarray(r_out, dtype=float).reshape(-1)

    if rp.size != nbins:
        raise ValueError(f"r_out must contain exactly {nbins} radial bins; found {rp.size}")
    if not np.all(np.isfinite(rp)):
        raise ValueError("r_out contains non-finite radial coordinates")

    return rp


def validate_void_radius_bins(dirs, bin_edges=None):
    """
    Validate the physical void-radius bin edges associated with the profile directories.
    """
    if bin_edges is None:
        bin_edges = np.array([1.0, 3.79, 4.85, 15.0], dtype=float)
    else:
        bin_edges = np.asarray(bin_edges, dtype=float).reshape(-1)

    if bin_edges.size != len(dirs) + 1:
        raise ValueError("bin_edges must contain one more element than dirs")
    if np.any(~np.isfinite(bin_edges)) or np.any(np.diff(bin_edges) <= 0.0):
        raise ValueError("bin_edges must be finite and strictly increasing")

    return bin_edges


def list_void_profile_files(folder):
    """
    Return only individual void-profile files, sorted by their integer catalogue index.
    """
    file_list = glob.glob(os.path.join(folder, "void_*.txt"))
    file_pattern = re.compile(r"^void_(\d+)\.txt$")
    valid_files = []

    for filename in file_list:
        match = file_pattern.match(os.path.basename(filename))
        if match is not None:
            valid_files.append((int(match.group(1)), filename))

    return [filename for _, filename in sorted(valid_files)]


def load_void_profile(filename, rp, nbins):
    """
    Load and validate one individual void profile.
    The first column must reproduce the common r/R_v grid returned by shells_profile.
    """
    profile_data = np.genfromtxt(filename, usecols=(0, 1, 2, 6, 7), skip_header=2, ndmin=2)

    if profile_data.shape != (nbins, 5):
        raise ValueError(f"Profile {filename} has shape {profile_data.shape}; expected ({nbins}, 5)")

    profile_radius = profile_data[:, 0]
    kappa = profile_data[:, 1]
    kappa_shell = profile_data[:, 2]
    GSN_shell = profile_data[:, 3]
    shear_error_shell = profile_data[:, 4]

    # Individual profile files are saved with seven decimal places
    if not np.allclose(profile_radius, rp, rtol=0.0, atol=1.0e-7):
        raise ValueError(f"Profile {filename} uses an r/R_v grid inconsistent with r_out")

    return kappa - kappa_shell, GSN_shell, shear_error_shell


def require_complete_profile_matrix(values, name, nbins):
    """
    Validate a profile matrix in strict paper-reproduction mode.
    Every profile must contain one finite value in every radial bin.
    """
    values = np.asarray(values, dtype=float)

    if values.size == 0:
        raise ValueError(f"{name} is empty")

    values = np.atleast_2d(values)

    if values.shape[1] != nbins:
        raise ValueError(f"{name} must contain {nbins} radial bins; found {values.shape[1]}")

    valid_per_bin = np.sum(np.isfinite(values), axis=0)

    if np.any(valid_per_bin != values.shape[0]):
        incomplete_bins = np.flatnonzero(valid_per_bin != values.shape[0])
        raise ValueError(
            f"{name} contains incomplete profiles. Number of profiles: {values.shape[0]}; valid profiles per bin: {valid_per_bin.tolist()}; incomplete bin indices: {incomplete_bins.tolist()}"
        )

    return values


def inverse_variance_stack(values, errors):
    """
    Calculate a bin-wise inverse-variance weighted mean.
    Non-finite values, non-finite errors and non-positive errors are excluded only from the corresponding radial bin.
    """
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)

    if values.ndim != 2 or errors.ndim != 2:
        raise ValueError("values and errors must be two-dimensional arrays")
    if values.shape != errors.shape:
        raise ValueError("values and errors must have exactly the same shape")

    valid = np.isfinite(values) & np.isfinite(errors) & (errors > 0.0)
    weights = np.zeros(errors.shape, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        np.divide(1.0, errors**2, out=weights, where=valid)

    weight_sum = np.sum(weights, axis=0)
    weighted_sum = np.sum(np.where(valid, values * weights, 0.0), axis=0)
    weighted_mean = np.full(values.shape[1], np.nan, dtype=float)
    weighted_error = np.full(values.shape[1], np.nan, dtype=float)

    np.divide(weighted_sum, weight_sum, out=weighted_mean, where=weight_sum > 0.0)
    np.divide(1.0, np.sqrt(weight_sum), out=weighted_error, where=weight_sum > 0.0)

    return weighted_mean, weighted_error


def round_up_decimal(arr, n):
    factor = 10**n
    return np.sign(arr) * (np.ceil(np.abs(arr) * factor) / factor)


def create_custom_diverging_colormap_centered():
    from matplotlib.colors import LinearSegmentedColormap

    colors = [
        (0.0, "blue"),  # -100
        (0.25, "lightblue"),  # -50
        (0.5, "white"),  # 0
        (0.75, "lightcoral"),  # +50
        (1.0, "darkred"),  # +100
    ]
    return LinearSegmentedColormap.from_list("custom_div_cmap", colors)


def create_custom_diverging_colormap():
    from matplotlib.colors import LinearSegmentedColormap

    # Custom diverging colormap from blue to white to deep red
    colors = [
        (0.0, "lightblue"),  # -0.2e-5
        (0.2, "white"),
        (0.4, "lightcoral"),  # 0.0 (centro visivo)
        (0.6, "indianred"),
        (0.8, "firebrick"),
        (1.0, "darkred"),  # 1.0e-5
    ]
    return LinearSegmentedColormap.from_list("custom_div_cmap", colors)


def process_shear_map(folderout, l_c, dirs, color, r_out, nbins, fradius, plot, bin_edges=None):
    """
    Stack the individual tunnel-void shear profiles of one map.

    Each profile must have finite values in every radial bin.
    """

    # Validate the common radial grid and the physical void-radius bins
    rp = validate_radial_grid(r_out, nbins)
    bin_edges = validate_void_radius_bins(dirs, bin_edges)

    if plot and len(color) < len(dirs):
        raise ValueError("color must contain at least one entry for each profile directory")

    if plot:
        plt.figure(figsize=(14, 14))
        plt.xlim(0, fradius * 0.5)
        plt.xticks(np.arange(0, fradius * 0.5 + 1, step=1))
        plt.axhline(0, color="0.65", ls="--", lw=1)
        plt.xlabel("$r_p/R_v$", fontsize=35)
        plt.ylabel(r"$\gamma_t(r_p) \, [10^{-3}]$", fontsize=35)
        plt.yticks(fontsize=25)
        plt.xticks(fontsize=25)

    shear_map_list = []
    shear_errors_map_list = []
    GSN_errors_map_list = []

    for ii, directory_name in enumerate(dirs):
        shear_dir_list = []
        min_radius = bin_edges[ii]
        max_radius = bin_edges[ii + 1]
        labelbin = "$R_v$ in [" + str(min_radius) + "-" + str(max_radius) + "] arcmin"
        folderon = os.path.join(folderout, directory_name)

        # Read only files named void_<integer>.txt
        file_list = list_void_profile_files(folderon)

        if len(file_list) == 0:
            print(f"No individual void profiles found in {folderon}")
            continue

        for filename in file_list:
            shear, GSN_shell, shear_error_shell = load_void_profile(filename, rp, nbins)
            shear_map_list.append(shear)
            shear_dir_list.append(shear)
            GSN_errors_map_list.append(GSN_shell)
            shear_errors_map_list.append(shear_error_shell)

        # Do not silently ignore missing radial bins
        shear_dir = require_complete_profile_matrix(
            shear_dir_list, f"Shear profiles in void-radius bin {ii + 1}", nbins
        )
        dir_map_mean_shear = np.mean(shear_dir, axis=0)
        dir_map_std_shear = np.std(shear_dir, axis=0)

        # At least two profiles are required for covariance, jackknife and bootstrap errors
        if shear_dir.shape[0] >= 2:
            dir_shear_error_cov, dir_shear_error_jack, dir_shear_error_boot, _, _ = calculate_stat_error(
                shear_dir, nbins, shear_dir.shape[0]
            )
        else:
            print(
                f"Only one profile is available in {folderon}; directory-level statistical errors are set to NaN"
            )
            dir_shear_error_cov = np.full(nbins, np.nan)
            dir_shear_error_jack = np.full(nbins, np.nan)
            dir_shear_error_boot = np.full(nbins, np.nan)

        dir_shear_error_cov = round_up_decimal(dir_shear_error_cov, 7)
        dir_shear_error_jack = round_up_decimal(dir_shear_error_jack, 7)
        dir_shear_error_boot = round_up_decimal(dir_shear_error_boot, 7)
        dir_map_mean_shear = round_up_decimal(dir_map_mean_shear, 7)
        dir_map_std_shear = round_up_decimal(dir_map_std_shear, 7)

        if plot:
            plt.errorbar(
                rp,
                dir_map_mean_shear * 1e3,
                dir_shear_error_jack * 1e3 if shear_dir.shape[0] >= 2 else None,
                label=labelbin,
                linestyle="-",
                color=color[ii],
            )

    if len(shear_map_list) == 0:
        raise ValueError("No individual shear profiles were found in any profile directory")

    # Build and validate the complete profile and error matrices
    shear_map = require_complete_profile_matrix(shear_map_list, "Full-sample shear profiles", nbins)
    GSN_errors_map = require_complete_profile_matrix(
        GSN_errors_map_list, "Full-sample GSN errors", nbins
    )
    shear_errors_map = require_complete_profile_matrix(
        shear_errors_map_list, "Full-sample measurement errors", nbins
    )

    if shear_map.shape != GSN_errors_map.shape or shear_map.shape != shear_errors_map.shape:
        raise ValueError("Shear profiles and error matrices must have exactly the same shape")

    np.savetxt(os.path.join(folderout, "map_shear_profiles"), shear_map, fmt="%2.7f")

    n_profiles = shear_map.shape[0]

    # Preserve the original unweighted estimators used for the paper profile
    map_mean_shear = np.mean(shear_map, axis=0)
    map_std_shear = np.std(shear_map, axis=0) / np.sqrt(n_profiles)
    mean_shear_error = np.sqrt(np.sum(shear_errors_map**2, axis=0)) / n_profiles
    mean_GSN_shear_error = np.sqrt(np.sum(GSN_errors_map**2, axis=0)) / n_profiles

    # Weighted profiles remain diagnostic quantities and do not define gt_MEAN
    weighted_mean_shear, weighted_mean_shear_error = inverse_variance_stack(shear_map, shear_errors_map)
    weighted_GSN_mean_shear, weighted_GSN_mean_shear_error = inverse_variance_stack(
        shear_map, GSN_errors_map
    )

    # Preserve the original estimators when at least two profiles are available.
    if n_profiles >= 2:
        map_shear_error_cov, map_shear_error_jack, map_shear_error_boot, _, _ = calculate_stat_error(
            shear_map, nbins, 100
        )
    else:
        print(
            "Only one profile is available; map-level covariance, jackknife and bootstrap errors are set to NaN"
        )
        map_shear_error_cov = np.full(nbins, np.nan)
        map_shear_error_jack = np.full(nbins, np.nan)
        map_shear_error_boot = np.full(nbins, np.nan)

    map_shear_error_cov = round_up_decimal(map_shear_error_cov, 7)
    map_shear_error_jack = round_up_decimal(map_shear_error_jack, 7)
    map_shear_error_boot = round_up_decimal(map_shear_error_boot, 7)
    map_mean_shear = round_up_decimal(map_mean_shear, 7)
    map_std_shear = round_up_decimal(map_std_shear, 7)
    mean_shear_error = round_up_decimal(mean_shear_error, 7)
    mean_GSN_shear_error = round_up_decimal(mean_GSN_shear_error, 7)
    weighted_mean_shear = round_up_decimal(weighted_mean_shear, 7)
    weighted_mean_shear_error = round_up_decimal(weighted_mean_shear_error, 7)
    weighted_GSN_mean_shear = round_up_decimal(weighted_GSN_mean_shear, 7)
    weighted_GSN_mean_shear_error = round_up_decimal(weighted_GSN_mean_shear_error, 7)

    # Preserve the original output columns and numerical precision
    map_filename = os.path.join(folderout, f"map_{l_c}_mean_shear.dat")
    header = "r/R_v  gt_MEAN  ERROR_COVMAT  ERROR_JACKKNIFE  ERROR_BOOTSTRAP  ESM_Kmeasure  ESM_GSN  gt_WEIGHTED_Kmeasure  ERROR_gt_WEIGHTED_Kmeasure  gt_WEIGHTED_GSN  ERROR_gt_WEIGHTED_GSN"
    output_data = np.column_stack(
        (
            rp,
            map_mean_shear,
            map_shear_error_cov,
            map_shear_error_jack,
            map_shear_error_boot,
            mean_shear_error,
            mean_GSN_shear_error,
            weighted_mean_shear,
            weighted_mean_shear_error,
            weighted_GSN_mean_shear,
            weighted_GSN_mean_shear_error,
        )
    )
    np.savetxt(map_filename, output_data, fmt=" ".join(["%2.7f"] * 11), header=header, comments="")

    if plot:
        plt.errorbar(
            rp,
            map_mean_shear * 1e3,
            map_shear_error_cov * 1e3 if n_profiles >= 2 else None,
            label="All voids of the map",
            linestyle="--",
            color="k",
        )
        plt.legend(fontsize=22)

    if n_profiles >= 2:
        calculate_covariance_matrix(shear_map, plot)
    elif plot:
        # Keep the two diagnostic exports explicit without inventing single-profile covariance.
        for name in ["Covariance", "Correlation"]:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(
                0.5,
                0.5,
                "Not estimable: only one void profile.\nAt least two profiles are required.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(name)
            ax.set_axis_off()


def calculate_covariance_matrix(profiles, plot=False):
    from matplotlib.colors import Normalize

    profiles = np.asarray(profiles, dtype=float)

    if profiles.ndim != 2 or profiles.shape[0] == 0 or profiles.shape[1] == 0:
        raise ValueError(
            f"[calculate_covariance_matrix] Invalid profile matrix: shape = {profiles.shape}"
        )
    if profiles.shape[0] < 2:
        raise ValueError(
            f"[calculate_covariance_matrix] At least two profiles are required; received {profiles.shape[0]}"
        )
    if not np.all(np.isfinite(profiles)):
        raise ValueError("[calculate_covariance_matrix] Profiles contain NaN or infinite values")

    covariance_matrix = np.cov(profiles, rowvar=False)
    # Extract the diagonal values
    diagonal_values = np.diag(covariance_matrix)
    # Compute the square root of the diagonal values
    sqrt_diagonal_values = np.sqrt(diagonal_values)
    # Zero sample variance makes correlation undefined; preserve those entries as NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        corr_mat = np.corrcoef(profiles, rowvar=False)

    if plot:
        vmin, vmax = -0.2e-5, 0.9e-5
        # Define custom normalization so that 0.0 falls exactly in the middle color (white)
        norm = Normalize(vmin=vmin, vmax=vmax)

        fig, ax = plt.subplots(figsize=(12, 12))
        cmap = create_custom_diverging_colormap()
        im = ax.imshow(covariance_matrix, origin="upper", cmap=cmap, norm=norm)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.15)

        ticks = np.arange(-0.2e-5, 1e-5, 0.2e-5)
        cbar = plt.colorbar(im, cax=cax, ticks=ticks)
        cbar.ax.tick_params(labelsize=25)
        cbar.ax.yaxis.offsetText.set_fontsize(20)
        cbar.ax.yaxis.offsetText.set_x(1.65)
        cbar.ax.get_yaxis().labelpad = 20
        cbar.ax.set_ylabel("Covariance", size=30, rotation=270)

        ax.tick_params(which="both", direction="in", labelsize=25)
        plt.tight_layout()
        plt.draw_if_interactive()

        # Plot Correlation factor matrix
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))

        im = plt.imshow(corr_mat, origin="upper")

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.15)

        cbar = plt.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=15)

        cbar.ax.get_yaxis().labelpad = 15
        cbar.ax.set_ylabel("Correlation factor", size=22, rotation=270)

        ax.get_xaxis().set_tick_params(which="both", direction="in", labelsize=15)
        ax.get_yaxis().set_tick_params(which="both", direction="in", labelsize=15)

    return covariance_matrix, diagonal_values, sqrt_diagonal_values, corr_mat


def ensure_positive_definite(matrix, eps_tolerance=1e-10, enforce_eps=1e-8, verbose=True):
    """
    Makes a symmetric matrix positive definite with a dynamic boost in case of residual negative eigenvalues.
    Parameters:
        matrix (np.ndarray): NxN symmetric matrix
        eps_tolerance (float): threshold to treat an eigenvalue as numerically zero/negative
        enforce_eps (float): minimum threshold to force very small or negative eigenvalues
        verbose (bool): if True, prints diagnostic information

    Returns
    -------
    corrected_matrix : numpy.ndarray
        Matrix that is positive definite within the requested numerical tolerance. The function always returns exactly one two-dimensional NumPy array.
    """

    matrix = np.array(matrix, dtype=np.float64, copy=True)
    eigvals, eigvecs = np.linalg.eigh(matrix)
    min_eig = np.min(eigvals)

    if min_eig >= enforce_eps:
        if verbose:
            print("The matrix is already positive definite and sufficiently regular.")
        return matrix
    if verbose:
        print(f"Minimum eigenvalue: {min_eig:.2e}. Regularisation needed.")

    # Initial eigenvalue correction
    corrected_eigvals = np.clip(eigvals, enforce_eps, None)
    corrected_matrix = eigvecs @ np.diag(corrected_eigvals) @ eigvecs.T

    final_min = np.min(np.linalg.eigvalsh(corrected_matrix))
    if final_min < -eps_tolerance:
        if verbose:
            print(
                f"After correction, the minimum eigenvalue is still negative: {final_min:.2e}. Applying dynamic boost."
            )
        # Stronger and adaptive boost
        boost = abs(final_min) * 10 + enforce_eps
        corrected_matrix += boost * np.eye(matrix.shape[0])
        final_min = np.min(np.linalg.eigvalsh(corrected_matrix))

        if final_min > 0:
            if verbose:
                print(f"Boost applied: +{boost:.2e} → new min λ = {final_min:.2e}")
        else:
            if verbose:
                print(
                    f"Boost applied: +{boost:.2e}, but the matrix is still NOT positive definite. Min λ = {final_min:.2e}"
                )

    return corrected_matrix


def calculate_stat_error(profiles__, nbins, n, plot_cov=False):

    # Converts the list into an array to simplify operations
    # Strict validation preserves the paper estimator while rejecting incomplete data
    profiles__ = require_complete_profile_matrix(
        profiles__, "Profiles used for statistical errors", nbins
    )
    num_profiles = profiles__.shape[0]

    if num_profiles < 2:
        raise ValueError("At least two profiles are required to estimate statistical errors")
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer greater than or equal to 2")

    # Forward plot_cov instead of silently ignoring it
    covariance_matrix, diagonal_values, sqrt_diagonal_values, corr_mat = calculate_covariance_matrix(
        profiles__, plot=plot_cov
    )

    if not np.all(np.isfinite(covariance_matrix)):
        raise ValueError("The covariance matrix contains non-finite values")

    # Constant radial bins have valid zero covariance but undefined correlation.
    zero_variance = diagonal_values == 0.0
    undefined_correlation = zero_variance[:, None] | zero_variance[None, :]
    if np.any(~np.isfinite(corr_mat) & ~undefined_correlation):
        raise ValueError(
            "The correlation matrix contains non-finite values outside zero-variance radial bins"
        )
    if np.any(zero_variance):
        print(
            f"Zero sample variance in radial bins {(np.flatnonzero(zero_variance) + 1).tolist()}; undefined correlations are retained as NaN"
        )

    # --- Initial cleaning ---
    covariance_matrix = np.nan_to_num(covariance_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Correlation filter ---
    correlation_threshold = 0.2
    for i in range(nbins):
        for j in range(nbins):
            if i != j and abs(corr_mat[i, j]) < correlation_threshold:
                covariance_matrix[i, j] = 0.0

    # --- Regularisation for numerical stability ---
    reg_epsilon = 1e-5 * np.mean(np.diag(covariance_matrix))
    covariance_matrix += reg_epsilon * np.eye(nbins)

    # --- Forces positive definiteness on the covariance matrix ---
    eigvals, eigvecs = np.linalg.eigh(covariance_matrix)
    eigvals_clipped = np.clip(eigvals, a_min=1e-10, a_max=None)
    covariance_matrix = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

    # --- Final error calculation (optional) ---
    final_cov_error = sqrt_diagonal_values / np.sqrt(num_profiles)

    # --- Matrix inversion ---
    inverse_cov_mat = np.linalg.inv(covariance_matrix)

    if num_profiles > (nbins + 2):
        # --- Correction with Hartlap factor ---
        hartlap_factor = (num_profiles - nbins - 2) / (num_profiles - 1)
        if hartlap_factor > 0:
            inverse_cov_mat_hartlap = inverse_cov_mat * hartlap_factor
        else:
            print("Hartlap factor negative or zero. Using the uncorrected matrix.")
            inverse_cov_mat_hartlap = inverse_cov_mat.copy()

        # --- Post-inversion cleanup ---
        inverse_cov_mat_hartlap = np.nan_to_num(inverse_cov_mat_hartlap, nan=0.0, posinf=0.0, neginf=0.0)

        # --- Numerical outlier filter (> 3σ off-diagonali) ---
        off_diag_values = inverse_cov_mat_hartlap[~np.eye(nbins, dtype=bool)]
        std_off = np.std(off_diag_values)

        for i in range(nbins):
            for j in range(nbins):
                if i != j and abs(inverse_cov_mat_hartlap[i, j]) > 3 * std_off:
                    inverse_cov_mat_hartlap[i, j] = 0.0

        # --- Forces positive definiteness of the final matrix ---
        inverse_cov_mat_hartlap = ensure_positive_definite(
            inverse_cov_mat_hartlap, eps_tolerance=1e-10, enforce_eps=1e-8, verbose=True
        )

        # --- Error extraction ---

        cov_mat_hartlap = np.linalg.inv(inverse_cov_mat_hartlap)
        diag_cov_mat_hartlap = np.diag(cov_mat_hartlap)
        final_cov_error_hartlap = np.sqrt(diag_cov_mat_hartlap) / np.sqrt(num_profiles)
    else:
        print(
            f"[WARNING] Hartlap correction requires num_profiles > nbins + 2 ({num_profiles} <= {nbins + 2}): skipping Hartlap correction."
        )
        inverse_cov_mat_hartlap = inverse_cov_mat.copy()

        final_cov_error_hartlap = np.full(nbins, np.nan)

    jackknife_means = []
    total_mean = np.mean(profiles__, axis=0)  # Global mean profile

    # Exclude each individual profile one at a time
    for i in range(num_profiles):
        profiles_saved = np.delete(profiles__, i, axis=0)  # Exclude the current profile
        jackknife_mean = np.mean(profiles_saved, axis=0)  # Computes the mean of the remaining profiles
        jackknife_means.append(jackknife_mean)

    # Convert to array and compute the jackknife variance
    jackknife_means = np.array(jackknife_means)
    jackknife_variance = ((num_profiles - 1) / num_profiles) * np.sum(
        (jackknife_means - total_mean) ** 2, axis=0
    )
    jackknife_error = np.sqrt(jackknife_variance)  ###

    bootstrap_means = []

    # Applies the bootstrap: generates samples with replacement
    for i in range(n):
        # Creates a bootstrap sample with replacement
        bootstrap_sample = profiles__[np.random.randint(0, num_profiles, size=num_profiles)]

        # Computes the mean over the profiles in the bootstrap sample
        bootstrap_mean = np.mean(bootstrap_sample, axis=0)
        bootstrap_means.append(bootstrap_mean)

    # Converts to array for ease of computation
    bootstrap_means = np.array(bootstrap_means)

    # Computes the variance of the bootstrap means
    bootstrap_variance = np.var(bootstrap_means, axis=0, ddof=1)

    # Computes the error (standard deviation) from the bootstrap
    bootstrap_error = np.sqrt(bootstrap_variance)  ###

    return (
        final_cov_error,
        jackknife_error,
        bootstrap_error,
        final_cov_error_hartlap,
        inverse_cov_mat_hartlap,
    )


def export_shear_diagnostics(folderout, lightcone_id, folder_names, r_out, nbins):
    """Export raw profile covariance and coverage; do not alter any estimator."""
    directory = FilePath(folderout)
    rp = validate_radial_grid(r_out, nbins)
    all_shear, all_coverage = [], []
    for bin_index, folder_name in enumerate(folder_names, 1):
        profiles = []
        for filename in list_void_profile_files(directory / folder_name):
            shear, _, _ = load_void_profile(filename, rp, nbins)
            profiles.append(shear)
            all_coverage.append(np.loadtxt(filename, skiprows=2)[:, [10, 11, 14]])
        if not profiles:
            continue
        profiles = np.asarray(profiles)
        all_shear.extend(profiles)
        error = (
            np.std(profiles, axis=0, ddof=1) / np.sqrt(len(profiles))
            if len(profiles) > 1
            else np.full(nbins, np.nan)
        )
        np.savetxt(
            directory / folder_name / "stack_mean_shear.txt",
            np.column_stack((rp, np.mean(profiles, axis=0), error)),
            header=f"N_profiles={len(profiles)}; r_over_Rv mean_shear standard_error_from_raw_profile_covariance",
        )
    if len(all_shear) < 2:
        return
    covariance, _, _, correlation = calculate_covariance_matrix(np.asarray(all_shear), plot=False)
    lc = str(lightcone_id).zfill(2)
    np.savetxt(
        directory / f"cov_mat_{lc}.txt",
        covariance,
        header="Raw sample covariance of individual profiles; not the covariance across independent light cones",
    )
    np.savetxt(
        directory / f"corr_mat_{lc}.txt",
        correlation,
        header="Raw correlation matrix of individual profiles",
    )
    np.savetxt(
        directory / f"cov_mean_{lc}.txt",
        covariance / len(all_shear),
        header="Raw individual-profile covariance divided by N_profiles; no independence validation or regularisation",
    )
    coverage = np.asarray(all_coverage)
    np.savetxt(
        directory / f"profile_coverage_{lc}.txt",
        np.column_stack(
            (
                rp,
                np.mean(coverage[:, :, 0], axis=0),
                np.min(coverage[:, :, 0], axis=0),
                np.mean(coverage[:, :, 1], axis=0),
                np.sum(coverage[:, :, 2], axis=0),
            )
        ),
        header="r_over_Rv mean_shell_coverage min_shell_coverage mean_enclosed_coverage N_complete_shells",
    )


def bootstrap_seed_from_noise_seed(noise_seed):
    """Keep resampling reproducible in a namespace separate from shape noise."""
    return int(np.random.SeedSequence([int(noise_seed), 0x425354]).generate_state(1, dtype=np.uint32)[0])


@contextmanager
def bootstrap_random_state(seed):
    """Seed the existing bootstrap temporarily without changing its estimator."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(state)


# Public single-map workflow. The low-level functions above remain independently usable.
@dataclass(frozen=True)
class FinderConfig:
    """One set of single-map analysis settings. All angles are in arcmin."""

    n_seed: int = 1234
    noise_seed_strategy: str = "direct"
    n_gal: float = 30.0
    sigma_ell: float = 0.3
    smooth_arcmin: float = 2.5
    threshold_value: int = 4
    stop_th: int = 3
    SNR_threshold: float = 2.5
    minimum_edge_coverage: float = 0.75
    minimum_mask_coverage: float = 0.99
    minimum_smoothing_support: float = 0.99
    radius_bin_edges: tuple[float, ...] = (1.0, 3.79, 4.85, 15.0)
    profile_shells: int = 32
    profile_max_radius: float = 5.0
    vsf_num_bins: int = 40
    save_pdfs: bool = True

    def __post_init__(self):
        if self.noise_seed_strategy not in ("direct", "derived"):
            raise ValueError("Choose 'direct' or 'derived' for noise_seed_strategy.")
        if type(self.n_seed) is not int or not 0 <= self.n_seed < 2**32:
            raise ValueError("n_seed must be an unsigned 32-bit integer.")
        if (
            type(self.threshold_value) is not int
            or type(self.stop_th) is not int
            or not 0 <= self.stop_th < self.threshold_value <= 4
        ):
            raise ValueError("Use integer valley levels with 0 <= stop_th < threshold_value <= 4.")
        if self.profile_shells < 2:
            raise ValueError("At least two radial bins are needed for a covariance matrix.")
        if type(self.vsf_num_bins) is not int or self.vsf_num_bins < 2:
            raise ValueError("vsf_num_bins must be an integer >= 2.")
        for value in (self.n_gal, self.sigma_ell, self.smooth_arcmin, self.SNR_threshold):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    "Density, dispersion, smoothing and crossing threshold must be positive."
                )
        if self.SNR_threshold > self.threshold_value:
            raise ValueError("The crossing threshold cannot exceed the starting valley level.")
        for value in (
            self.minimum_edge_coverage,
            self.minimum_mask_coverage,
            self.minimum_smoothing_support,
        ):
            if not 0 < value <= 1:
                raise ValueError("Coverage and support must be in (0, 1].")
        edges = np.asarray(self.radius_bin_edges, dtype=float)
        if (
            edges.ndim != 1
            or edges.size < 2
            or not np.all(np.isfinite(edges))
            or edges[0] <= 0
            or np.any(np.diff(edges) <= 0)
        ):
            raise ValueError("Specify strictly increasing, positive radius edges.")
        object.__setattr__(self, "radius_bin_edges", tuple(map(float, edges)))
        validate_radial_profile_configuration(
            self.profile_shells, self.profile_max_radius, print_summary=False
        )


def effective_seed(config, lightcone, source_index):
    """Return a direct seed or the child for a fixed source slot in a lightcone."""
    if type(source_index) is not int or source_index < 0:
        raise ValueError("source_index must be a non-negative integer.")
    if config.noise_seed_strategy == "direct":
        return config.n_seed
    # The spawn key is independent of file discovery and the order of batch jobs.
    child = np.random.SeedSequence([config.n_seed, int(lightcone)], spawn_key=(source_index,))
    return int(child.generate_state(1, dtype=np.uint32)[0])


def _checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inventory(folder):
    return {
        str(p.relative_to(folder)): _checksum(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "run_config.json" and not p.name.startswith(".")
    }


def _destination(root, config, cosmo, lc, zs):
    c = config
    policy = "direct" if c.noise_seed_strategy == "direct" else "cosmo_paired__lc_independent"
    return (
        FilePath(root)
        / "single_finder"
        / f"ngal_{c.n_gal:g}_ellerr_{c.sigma_ell:g}"
        / f"seed_{c.n_seed}"
        / policy
        / "natural_signal"
        / f"smooth_{c.smooth_arcmin:g}"
        / f"SNR_threshold_{c.SNR_threshold:g}"
        / f"{c.profile_shells}shell_{c.profile_max_radius:g}Rv"
        / cosmo
        / lc
        / f"source_{zs:.2f}"
    )


@contextmanager
def _figures(directory, lc, enabled, *names):
    previous = set(plt.get_fignums())
    try:
        yield
        numbers = sorted(set(plt.get_fignums()) - previous)
        if enabled:
            for num, stem in zip(numbers, names, strict=True):
                name = f"map_{lc}_mean_shear" if stem == "mean" else f"{stem}_{lc}"
                plt.figure(num).savefig(
                    directory / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None}
                )
    finally:
        for num in set(plt.get_fignums()) - previous:
            plt.close(num)


def _measure(path, directory, lc, map_id, cfg, seed, mask):
    """Run the numerical stages in a fresh directory and return the sample sizes."""
    valley = directory / f"valleys_{map_id}k"
    valley.mkdir()
    scale = cfg.smooth_arcmin
    sn, final, raw, fov, shape = connected_regions(
        str(path),
        str(directory),
        cfg.sigma_ell,
        scale,
        cfg.n_gal,
        str(valley) + os.sep,
        "valleys",
        map_id,
        seed,
        survey_mask=mask,
        use_masked_smoothing=mask is not None,
        minimum_smoothing_support=cfg.minimum_smoothing_support,
    )
    if not np.any(np.isfinite(sn)):
        raise ValueError(
            "No usable pixels after smoothing. Check field size, mask and minimum_smoothing_support."
        )
    # No pseudo-Cl correction is available for a survey mask.
    plots = ("PDF", "Pl") if mask is None else ("PDF",)
    with _figures(directory, lc, cfg.save_pdfs, *plots):
        map_PDF_and_Pl(directory, sn, raw, final, fov, scale, 512, 256, compute_power=mask is None)
    exists, x, y, depth = void_minima(
        valley, "valleys", scale, sn, fov, cfg.threshold_value, cfg.stop_th
    )
    if exists:
        with _figures(directory, lc, cfg.save_pdfs, "voids_map"):
            void_radii(
                exists,
                directory,
                depth,
                fov,
                cfg.threshold_value,
                x,
                y,
                shape,
                cfg.SNR_threshold,
                scale,
                mask,
                cfg.minimum_edge_coverage,
                cfg.minimum_mask_coverage,
                save_diagnostics=True,
            )
    else:
        np.savetxt(
            directory / "voids_radii.txt", np.empty((0, 3)), header="x_arcmin y_arcmin radius_arcmin"
        )
    catalogue = load_void_catalogue(directory / "voids_radii.txt")
    n_profiles = 0
    if len(catalogue):
        with _figures(directory, lc, cfg.save_pdfs, "void_size_function"):
            hi, lo, r, count, err = map_vsf(
                directory, cfg.vsf_num_bins, log=True, bar=False, pltshow=True
            )
        np.savetxt(
            directory / "VSF.txt",
            np.column_stack((r, count, err)),
            header="radius_arcmin count poisson_error",
        )
        edges, dirs = create_stacks_folders(
            directory,
            lo,
            hi,
            map_id,
            cfg.SNR_threshold,
            len(cfg.radius_bin_edges) - 1,
            bin_edges=cfg.radius_bin_edges,
        )
        with _figures(directory, lc, cfg.save_pdfs, "void_shear_profiles"):
            rp, nbins, extension = shells_profile(
                directory,
                map_id,
                scale,
                dirs,
                final,
                edges,
                fov,
                shape,
                cfg.n_gal,
                cfg.sigma_ell,
                cfg.profile_shells,
                2 * cfg.profile_max_radius,
                graph=cfg.save_pdfs,
                survey_mask=mask,
            )
        n_profiles = sum(len(list_void_profile_files(directory / d)) for d in dirs)
        if n_profiles:
            colours = ["#0072B2", "#009E73", "#D55E00", "#882255", "#AA4499"] * (1 + len(dirs) // 5)
            with (
                bootstrap_random_state(bootstrap_seed_from_noise_seed(seed)),
                _figures(directory, lc, cfg.save_pdfs, "mean", "cov_mat", "corr_mat"),
            ):
                process_shear_map(
                    directory, lc, dirs, colours, rp, nbins, extension, cfg.save_pdfs, bin_edges=edges
                )
            export_shear_diagnostics(directory, lc, dirs, rp, nbins)
    table_dir = directory / "txt_map"
    table_dir.mkdir()
    for file in directory.iterdir():
        if file.is_file() and (file.suffix in (".txt", ".dat") or file.name == "map_shear_profiles"):
            file.rename(table_dir / file.name)
    return {"candidates": len(x), "tunnels": len(catalogue), "profiles": n_profiles}


def run_map(
    filin,
    output_root="outputs",
    *,
    cosmology="LCDM",
    lightcone="00",
    map_id="2",
    source_index=None,
    config=FinderConfig(),
    survey_mask=None,
):
    """Measure one raw convergence FITS and return its verified output directory.

    The bundled map uses the direct seed. Pass a boolean survey mask to activate
    mask-normalised smoothing. To change settings that share a path, choose a
    fresh output_root. Existing results are never overwritten.
    """
    path = FilePath(filin)
    root = FilePath(output_root)
    lc = str(lightcone).zfill(2)
    map_id = str(map_id)
    if (
        not re.fullmatch(r"[0-9]+", lc)
        or not re.fullmatch(r"[0-9]+", map_id)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", cosmology)
    ):
        raise ValueError("Use numeric lightcone and map IDs and a simple cosmology name.")
    lc = f"{int(lc):02d}"
    if source_index is None:
        source_index = {"1": 0, "2": 1, "4": 2}.get(map_id)
        if source_index is None:
            raise ValueError("Set source_index for a custom map ID.")
    seed = effective_seed(config, lc, source_index)
    raw, zs, shape, pixel_scale, fov = read_map(path, print_summary=False)
    if not np.isfinite(zs) or zs < 0 or not np.all(np.isfinite(fov)) or np.any(np.asarray(fov) <= 0):
        raise ValueError("FITS redshift and field size must be finite and physically valid.")
    mask = None
    if survey_mask is not None:
        mask = normalise_survey_mask(raw, survey_mask)
        if not mask.any():
            raise ValueError("The survey mask leaves no valid pixels.")
    elif not np.isfinite(raw).all():
        raise ValueError("Pass a survey_mask for maps with missing pixels.")
    del raw
    target = _destination(root, config, cosmology, lc, zs)
    params = {
        **asdict(config),
        "version": __version__,
        "finder_sha256": _checksum(FilePath(__file__)),
        "input_file": path.name,
        "input_sha256": _checksum(path),
        "cosmology": cosmology,
        "lightcone": lc,
        "map_id": map_id,
        "source_index": source_index,
        "source_redshift": zs,
        "fov_arcmin": fov,
        "npixel": shape,
        "pixel_scale_arcmin": pixel_scale,
        "noise_seed": seed,
        "bootstrap_seed": bootstrap_seed_from_noise_seed(seed),
        "survey_mask_sha256": None if mask is None else hashlib.sha256(mask.tobytes()).hexdigest(),
    }
    params = json.loads(json.dumps(params, allow_nan=False))
    if target.exists():
        record = target / "run_config.json"
        saved = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        if (
            saved.get("parameters") != params
            or not saved.get("files")
            or saved["files"] != _inventory(target)
        ):
            raise FileExistsError(
                f"Different settings or incomplete output in {target}. Use a new output_root."
            )
        counts = saved["counts"]
        status = "verified"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            folder = FilePath(temp) / "result"
            folder.mkdir()
            with (
                plt.ioff(),
                plt.rc_context({"text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif"}),
                redirect_stdout(io.StringIO()),
            ):
                counts = _measure(path, folder, lc, map_id, config, seed, mask)
            if _checksum(path) != params["input_sha256"]:
                raise RuntimeError("The input file changed during measurement.")
            from importlib.metadata import version

            packages = ("numpy", "scipy", "scikit-image", "matplotlib", "astropy")
            record = {
                "parameters": params,
                "counts": counts,
                "files": _inventory(folder),
                "environment": {pkg: version(pkg) for pkg in packages},
            }
            (folder / "run_config.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            folder.rename(target)
        status = "completed"
    log = root / "_manifests" / "single_finder"
    log.mkdir(parents=True, exist_ok=True)
    with (log / "runs.jsonl").open("a", encoding="utf-8") as stream:
        from datetime import datetime, timezone

        stream.write(
            json.dumps(
                {
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "path": str(target.relative_to(root)),
                    "noise_seed": seed,
                    **counts,
                }
            )
            + "\n"
        )
    print(
        f"{cosmology} LC{lc} zs={zs:.2f} | {status} | seed={seed} | "
        f"{counts['candidates']} candidates, {counts['tunnels']} tunnels, {counts['profiles']} profiles"
    )
    return target


def run_batch(
    data_root,
    output_root="outputs",
    *,
    cosmologies=("LCDM",),
    lightcones=("00",),
    map_ids=("2",),
    config=FinderConfig(noise_seed_strategy="derived"),
):
    """Measure an explicit grid of independent maps, reusing only verified results."""
    from itertools import product

    jobs = list(product(cosmologies, lightcones, map_ids))
    if not jobs:
        raise ValueError("Select at least one map.")
    if config.noise_seed_strategy != "derived":
        raise ValueError("Use derived seeds for batches or run_map for a direct seed.")
    results = []
    for cosmo, lc, mid in jobs:
        path = FilePath(data_root) / cosmo / f"{int(lc):02d}" / f"{mid}_kappaBApp.fits"
        results.append(
            run_map(path, output_root, cosmology=cosmo, lightcone=lc, map_id=mid, config=config)
        )
    return results
