"""
Numerical kernel of the NGSF template fit.

For every (redshift, A_v) the model ``b * SN + d * galaxy`` is fitted to the
object for all the galaxy/supernova pairs. The straightforward implementation
broadcasts arrays of shape (n_gal, n_sn, n_lam), which is very slow. Here the
same quantities are obtained as follows:

1. The sums over wavelength needed for b, d and chi2 are written as matrix
   products between (n_gal, n_lam) and (n_sn, n_lam) arrays. Missing values
   (NaNs) are handled with zero-filled arrays and masks.
2. Everything that does not depend on A_v (galaxy templates, interpolation
   indices and weights, overlaps...) is computed once per redshift.
3. Expanding the square in chi2 is subject to round-off errors. Therefore, the
   expanded chi2 is only used to pre-select the pairs that can be among the
   best ones, given a conservative error bound, and their chi2 is then
   evaluated directly from the residuals.
"""

import numpy as np

np.seterr(divide="ignore", invalid="ignore")

# Conservative relative error for the expanded chi2 (double precision sums over
# a few thousand elements are accurate to ~1e-13 or better)
_REL_ERROR = 1e-11

# Maximum memory (bytes) used to store the extinguished templates
_MAX_CACHE = 5e8

# Templates per block, so that the arrays (block, n_lam) fit in the CPU cache
_BLOCK = 32

# Pairs per chunk when evaluating residuals, limits the memory usage
_CHUNK = 2000


class TemplateSet:
    """Set of templates with different wavelength grids, stored contiguously.

    Parameters
    ----------
    spectra : list of arrays with shape (n, 2)
        Rest-frame wavelength (increasing) and flux of each template.
    """

    def __init__(self, spectra):
        sizes = [len(spec) for spec in spectra]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.wave = np.concatenate([spec[:, 0] for spec in spectra])
        flux = np.concatenate([spec[:, 1] for spec in spectra])
        self.finite = np.isfinite(flux)
        self.flux = np.where(self.finite, flux, 0.0)

    def __len__(self):
        return len(self.offsets) - 1

    def grid(self, z, lam):
        """Linear interpolation of the redshifted templates onto ``lam``.

        Returns
        -------
        left : index of the pixel to the left of each wavelength
        weight : interpolation weight of the pixel to the right
        mask : 1 where the template is defined, 0 otherwise
        """
        shape = (len(self), len(lam))
        left = np.empty(shape, dtype=np.intp)
        weight = np.empty(shape)
        mask = np.empty(shape)

        wave = self.wave * (1 + z)
        for i, (start, end) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            x = wave[start:end]
            j = np.searchsorted(x, lam, side="right") - 1
            np.clip(j, 0, len(x) - 2, out=j)
            x0 = x[j]
            weight[i] = (lam - x0) / (x[j + 1] - x0)
            mask[i] = (lam >= x[0]) & (lam <= x[-1])
            left[i] = j + start

        if not self.finite.all():
            mask *= self.finite[left] & self.finite[left + 1]
        weight *= mask

        return left, weight, mask


def _interpolate(flux, left, weight, mask):
    """Evaluates the templates, with zeros where they are not defined."""
    values = flux[left]
    result = flux[left + 1]
    result -= values
    result *= weight
    values *= mask
    result += values

    return result


def _direct_chi2(obj, weight, sn_flux, sn_mask, gal, gal_mask, b, d, i_gal, i_sn):
    """Evaluates chi2 from the residuals for the given galaxy/SN pairs."""
    chi2 = np.empty(len(i_gal))
    for start in range(0, len(i_gal), _CHUNK):
        chunk = slice(start, start + _CHUNK)
        g, s = i_gal[chunk], i_sn[chunk]
        model = b[g, s][:, np.newaxis] * sn_flux(s) + d[g, s][:, np.newaxis] * gal[g]
        valid = (gal_mask[g] > 0) & (sn_mask[s] > 0) & (weight > 0)
        chi2[chunk] = np.sum(
            np.where(valid, (obj - model) ** 2 * weight, 0.0), axis=1
        )

    return chi2


def fit_templates(
    int_obj,
    sigma,
    lam,
    redshift,
    extconstant,
    sn_spectra,
    sn_alam,
    gal_spectra,
    iterations,
    minimum_overlap,
    lam_extinction,
):
    """Finds the best galaxy/SN pairs for each redshift and A_v.

    Parameters
    ----------
    int_obj, sigma : flux and error of the object at ``lam`` (NaN if missing)
    lam : observed wavelength
    redshift, extconstant : arrays of redshift and A_v values to explore
    sn_spectra, gal_spectra : lists of templates with shape (n, 2)
    sn_alam : list with the extinction law at the wavelengths of each SN template
    iterations : number of best pairs to keep for each (redshift, A_v)
    minimum_overlap : minimum fraction of ``lam`` covered by object and templates
    lam_extinction : extinction law at ``lam``, used for the flux fractions

    Returns
    -------
    Dictionary of 1D arrays, ordered by redshift, A_v and chi2/dof2.
    """
    int_obj = np.asarray(int_obj, dtype=float)
    n_lam = len(lam)
    n_sn = len(sn_spectra)

    sn_set = TemplateSet(sn_spectra)
    gal_set = TemplateSet(gal_spectra)
    alam = np.concatenate(sn_alam)

    obj_valid = np.isfinite(int_obj)
    obj = np.where(obj_valid, int_obj, 0.0)

    # inverse variance, zero where there is no data
    obj_mask = (obj_valid & ~np.isnan(sigma)).astype(float)
    w = np.where(obj_mask > 0, 1 / np.asarray(sigma, dtype=float) ** 2, 0.0)
    # the expansion of chi2 cannot be used with infinite weights
    expand = np.isfinite(w).all()
    w_fast = w if expand else obj_mask

    def extinguish(extcon):
        return sn_set.flux * 10 ** (-0.4 * extcon * alam)

    extinguished = None
    if len(extconstant) * sn_set.flux.nbytes <= _MAX_CACHE:
        extinguished = [extinguish(extcon) for extcon in extconstant]

    names = ("i_gal", "i_sn", "b", "d", "z", "extcon")
    names += ("sn_frac", "gal_frac", "chi2_dof", "chi2_dof2")
    results = {name: [] for name in names}

    for z in redshift:

        # Quantities that do not depend on the extinction
        left, weight, gal_mask = gal_set.grid(z, lam)
        gal = _interpolate(gal_set.flux, left, weight, gal_mask)
        gal /= 1 + z
        left, weight, sn_mask = sn_set.grid(z, lam)

        sum_gg = np.sum(gal**2, axis=1)[:, np.newaxis]
        sum_go = (gal @ obj)[:, np.newaxis]
        times_all = (gal_mask * obj_mask) @ sn_mask.T
        w_oo = (gal_mask * (w_fast * obj**2)) @ sn_mask.T
        w_gg = (gal**2 * w_fast) @ sn_mask.T
        w_go = (gal * (w_fast * obj)) @ sn_mask.T

        # Factors multiplying the SN templates and their squares, stacked to
        # obtain all the sums over wavelength with a single matrix product
        linear = np.vstack(
            [obj, gal, gal_mask * (w_fast * obj), gal * w_fast]
        )
        quadratic = np.vstack([np.ones(n_lam), gal_mask * w_fast])
        sum_linear = np.empty((len(linear), n_sn))
        sum_quadratic = np.empty((len(quadratic), n_sn))

        for k, extcon in enumerate(extconstant):

            flux = extinguish(extcon) if extinguished is None else extinguished[k]
            flux = flux / (1 + z)

            for start in range(0, n_sn, _BLOCK):
                block = slice(start, start + _BLOCK)
                sn = _interpolate(flux, left[block], weight[block], sn_mask[block])
                sum_linear[:, block] = linear @ sn.T
                sn *= sn
                sum_quadratic[:, block] = quadratic @ sn.T

            sum_so = sum_linear[0]
            sum_gs, w_so, w_gs = np.split(sum_linear[1:], 3)
            sum_ss = sum_quadratic[0]
            w_ss = sum_quadratic[1:]

            # Solution of the linear least squares problem
            c = 1 / (sum_ss * sum_gg - sum_gs**2)
            b = c * (sum_gg * sum_so - sum_gs * sum_go)
            d = c * (sum_ss * sum_go - sum_gs * sum_so)
            b[b < 0] = np.nan
            d[d < 0] = np.nan

            no_model = np.isnan(b) | np.isnan(d)
            times = np.where(no_model, 0, times_all)
            accepted = times / n_lam > minimum_overlap

            # Expanded chi2 and bound of its round-off error
            squares = w_oo + b**2 * w_ss + d**2 * w_gg
            cross = -2 * b * w_so - 2 * d * w_go + 2 * b * d * w_gs
            chi2 = np.where(accepted, squares + cross, np.inf)

            dof = times - 2
            n_accepted = np.count_nonzero(accepted)
            if expand and n_accepted > iterations:
                # cross terms are never larger than twice the squares
                error = np.where(accepted, 3 * _REL_ERROR * squares, 0.0)
                upper = (chi2 + error) / dof**2
                limit = np.partition(upper, iterations - 1, axis=None)[iterations - 1]
                candidates = accepted & ((chi2 - error) / dof**2 <= limit)
            else:
                candidates = accepted

            def sn_flux(i):
                return _interpolate(flux, left[i], weight[i], sn_mask[i])

            i_gal, i_sn = np.nonzero(candidates)
            chi2[i_gal, i_sn] = _direct_chi2(
                obj, w, sn_flux, sn_mask, gal, gal_mask, b, d, i_gal, i_sn
            )

            chi2_dof2 = chi2 / dof**2
            chi2_dof2[chi2_dof2 == 0] = 1e10
            chi2_dof = chi2 / dof
            chi2_dof[chi2_dof == 0] = 1e10

            if n_accepted >= iterations:
                order = np.argsort(chi2_dof2[i_gal, i_sn])[:iterations]
                i_gal, i_sn = i_gal[order], i_sn[order]
            else:
                # not enough good pairs: completed with pairs with infinite chi2
                order = np.argsort(chi2_dof2, axis=None)[:iterations]
                i_gal, i_sn = np.unravel_index(order, chi2_dof2.shape)

            best = (i_gal, i_sn)
            factor = 10 ** (-0.4 * extcon * lam_extinction)
            sn_mean = (sn_flux(i_sn) @ factor) / np.sum(sn_mask[i_sn], axis=1)
            gal_mean = np.sum(gal[i_gal], axis=1) / np.sum(gal_mask[i_gal], axis=1)
            sn_cont = b[best] * sn_mean
            gal_cont = d[best] * gal_mean
            total = sn_cont + gal_cont

            results["i_gal"].append(i_gal)
            results["i_sn"].append(i_sn)
            results["b"].append(b[best])
            results["d"].append(d[best])
            results["z"].append(np.full(len(i_gal), z))
            results["extcon"].append(np.full(len(i_gal), extcon))
            results["sn_frac"].append(sn_cont / total)
            results["gal_frac"].append(gal_cont / total)
            results["chi2_dof"].append(chi2_dof[best])
            results["chi2_dof2"].append(chi2_dof2[best])

    return {name: np.concatenate(values) for name, values in results.items()}
