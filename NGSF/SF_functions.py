import os
import numpy as np
from pathlib import Path

from scipy import interpolate
import extinction
from extinction import apply
from astropy import table
from astropy.io import ascii

import NGSF
from NGSF.get_metadata import Metadata
from NGSF.error_routines import savitzky_golay, linear_error
from NGSF.fitting import fit_templates
from NGSF.params import Parameters, data
from NGSF.Header_Binnings import bin_spectrum_bank, mask_lines_bank, kill_header

ngsf_path = next(
    Path(p) for p in NGSF.__path__
    if (Path(p) / "bank").is_dir()
)

np.seterr(divide="ignore", invalid="ignore")


parameters = Parameters(data)


def remove_telluric(spectrum):

    lam = spectrum[:, 0]
    flux = spectrum[:, 1]

    telluric = (lam >= 7594) & (lam <= 7680)
    flux_no_tell = np.where(telluric | (flux == -10000), np.nan, flux)

    return np.array([lam, flux_no_tell]).T


def Alam(lamin, A_v=1, R_v=3.1):

    """
    Add extinction with R_v = 3.1 and A_v = 1, A_v = 1 in order
    to find the constant of proportionality for
    the extinction law.
    """

    lamin = np.array(lamin, dtype=float)
    redreturn = apply(extinction.ccm89(lamin, A_v, R_v), np.ones(len(lamin)))

    return redreturn


def error_obj(kind, lam, object_to_fit):

    """
    This function gives an er    # if plot==1:

    #    for i in range(0,n):

    #        plotting(int_obj,result[:][i], lam , original, i, save=save, show=show)ror based on user input. The error can be obtained by either a Savitzky-Golay filter,

    a linear error approximation or it can come with the file itself.


    parameters
    ----------

    It takes a "kind" of error (linear, SG or included), a lambda range and an object whose error we want to obtain

    returns
    -------

    Error.

    """

    object_spec = np.loadtxt(object_to_fit)
    object_spec[:, 1] = object_spec[:, 1] / np.nanmedian(object_spec[:, 1])

    if kind == "included" and len(object_spec[1, :]) > 2:

        error = object_spec[:, 2]

        object_err_interp = interpolate.interp1d(
            object_spec[:, 0], error, bounds_error=False, fill_value="nan"
        )

        sigma = object_err_interp(lam)

    if kind == "linear":

        error = linear_error(object_spec)

        object_err_interp = interpolate.interp1d(
            error[:, 0], error[:, 1], bounds_error=False, fill_value="nan"
        )

        sigma = object_err_interp(lam)

    if kind == "sg":

        error = savitzky_golay(object_spec)

        object_err_interp = interpolate.interp1d(
            error[:, 0], error[:, 1], bounds_error=False, fill_value="nan"
        )

        sigma = object_err_interp(lam)

    return sigma


def mask_gal_lines(Data, z_obj):

    return mask_lines_bank(Data, z_obj)


def results_table(best, spectrum_name, sn_names, gal_names):

    """
    Converts the output of fit_templates into an astropy table with the names
    of the best fit templates, the proportionality constants, redshift, A_v,
    phase, flux fractions and chi2 values.
    """

    supernovae = [sn_names[i] for i in best["i_sn"]]
    galaxies = [os.path.basename(str(gal_names[i])) for i in best["i_gal"]]

    columns = [
        ("SPECTRUM", [spectrum_name] * len(supernovae), "S200"),
        ("GALAXY", galaxies, "S200"),
        ("SN", supernovae, "S200"),
        ("CONST_SN", best["b"], "f"),
        ("CONST_GAL", best["d"], "f"),
        ("Z", best["z"], "f"),
        ("A_v", best["extcon"], "f"),
        ("Phase", [name[name.rfind(":") + 1 : -1] for name in supernovae], "S200"),
        ("Band", [name[-1] for name in supernovae], "S200"),
        ("Frac(SN)", best["sn_frac"], "f"),
        ("Frac(gal)", best["gal_frac"], "f"),
        ("CHI2/dof", best["chi2_dof"], "f"),
        ("CHI2/dof2", best["chi2_dof2"], "f"),
    ]

    return table.Table(
        [values for _, values, _ in columns],
        names=[name for name, _, _ in columns],
        dtype=[dtype for _, _, dtype in columns],
    )


def all_parameter_space(
    int_obj,
    redshift,
    extconstant,
    templates_sn_trunc,
    templates_gal_trunc,
    lam,
    resolution,
    iterations,
    **kwargs
):

    """

    This function runs the core fit of superfit (see fitting.py) over two user given arrays, one for redshift and one for

    the extinction constant, it then sorts all the chi2 values obtained and plots the curve that corresponds

    to the smallest one. This is not the recommended method to use, since it takes the longest time, it is

    rather a method to check results if there are any doubts with the two recommended methods.



    Parameters
    ----------

    Truncated SN and HG template libraries, extinction array and redshift array, lambda axis and **kwargs for the object path.



    Returns
    -------

    Astropy table with the best fit parameters: Host Galaxy and Supernova proportionality

    constants, redshift, extinction law constant and chi2 value, plots are optional.

    In this version for the fit the same SN can appear with two different redshifts (since it is a brute-force

    method in which we go over the whole parameter space we don't want to eliminate any results).





    For plotting: in order not to plot every single result the user can choose how many to plot, default

    set to the first three.


    """

    import time

    # Reading the metadata is slow, so reuse it if already available
    metadata = kwargs.get("metadata") or Metadata()

    print("NGSF started")
    start = time.time()

    save = kwargs["save"]

    templates_sn_trunc_dict = {}
    templates_gal_trunc_dict = {}
    alam_dict = {}

    all_bank_files = [str(x) for x in metadata.dictionary_all_trunc_objects.values()]

    if resolution == 10 or resolution == 30:

        for i in range(0, len(all_bank_files)):
            a = all_bank_files[i]

            full_name = a[a.find("sne") :]
            one_sn = str(ngsf_path) + "/bank/binnings/" + str(resolution) + "A/" + str(full_name)

            if parameters.mask_galaxy_lines == 1:
                one_sn = np.loadtxt(one_sn)
                one_sn = mask_lines_bank(one_sn)
            else:
                one_sn = np.loadtxt(one_sn)

            idx = all_bank_files[i].rfind("/") + 1
            filename = all_bank_files[i][idx:]

            short_name = str(metadata.shorhand_dict[filename])

            templates_sn_trunc_dict[short_name] = one_sn
            alam_dict[short_name] = Alam(one_sn[:, 0])

    elif parameters.resolution != 30 or parameters.resolution != 10:

        for i in range(0, len(all_bank_files)):

            if parameters.mask_galaxy_lines == 1:

                one_sn = kill_header(all_bank_files[i])
                one_sn = mask_lines_bank(one_sn)
                one_sn = bin_spectrum_bank(one_sn, resolution)

            elif parameters.mask_galaxy_lines == 0:
                one_sn = kill_header(all_bank_files[i])
                one_sn = bin_spectrum_bank(one_sn, resolution)

            idx = all_bank_files[i].rfind("/") + 1
            filename = all_bank_files[i][idx:]

            short_name = str(metadata.shorhand_dict[filename])

            templates_sn_trunc_dict[short_name] = one_sn
            alam_dict[short_name] = Alam(one_sn[:, 0])

    for i in range(0, len(templates_gal_trunc)):

        one_gal = np.loadtxt(templates_gal_trunc[i])
        one_gal = bin_spectrum_bank(one_gal, resolution)
        templates_gal_trunc_dict[templates_gal_trunc[i]] = one_gal

    sn_names = list(templates_sn_trunc_dict.keys())

    print("\n========== DEBUG ==========")

    print("Resolution:", resolution)

    print("Metadata SN templates:",
          len(metadata.dictionary_all_trunc_objects))

    print("All bank files:", len(all_bank_files))

    print("Loaded SN templates:",
          len(templates_sn_trunc_dict))

    print("Loaded galaxy templates:",
          len(templates_gal_trunc_dict))

    print("SN names:", len(sn_names))

    print("Galaxy names:", len(templates_gal_trunc))

    print("===========================\n")
    
    best = fit_templates(
        int_obj,
        error_obj(kwargs["kind"], lam, kwargs["original"]),
        lam,
        redshift,
        extconstant,
        [templates_sn_trunc_dict[name] for name in sn_names],
        [alam_dict[name] for name in sn_names],
        [templates_gal_trunc_dict[name] for name in templates_gal_trunc],
        iterations,
        kwargs["minimum_overlap"],
    )

    result = results_table(
        best, os.path.basename(kwargs["original"]), sn_names, templates_gal_trunc
    )

    result.sort("CHI2/dof2")

    result = table.unique(result, keys="SN", keep="first")

    result.sort("CHI2/dof2")

    ascii.write(result, save + ".csv", format="csv", fast_writer=False, overwrite=True)

    end = time.time()
    print("Runtime: {0: .2f}s ".format(end - start))

    return
