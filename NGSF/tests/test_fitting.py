"""Compares the optimised kernel with a direct, NaN-based, evaluation of the
original equations, using synthetic templates (the template bank is not needed).
"""
import numpy as np
import pytest

from NGSF.fitting import fit_templates

ITERATIONS = 10


def direct_fit(obj, sigma, lam, z, extcon, sn_spectra, sn_alam, gal_spectra, overlap):
    def interp(wave, flux):
        return np.interp(lam, wave * (1 + z), flux / (1 + z), left=np.nan, right=np.nan)

    sn = np.array(
        [
            interp(s[:, 0], s[:, 1] * 10 ** (-0.4 * extcon * a))
            for s, a in zip(sn_spectra, sn_alam)
        ]
    )[np.newaxis]
    gal = np.array([interp(g[:, 0], g[:, 1]) for g in gal_spectra])[:, np.newaxis]

    ss, gg, gs = np.nansum(sn**2, 2), np.nansum(gal**2, 2), np.nansum(gal * sn, 2)
    so, go = np.nansum(sn * obj, 2), np.nansum(gal * obj, 2)
    c = 1 / (ss * gg - gs**2)
    b = c * (gg * so - gs * go)
    d = c * (ss * go - gs * so)
    b[b < 0] = np.nan
    d[d < 0] = np.nan

    resid = ((obj - (b[..., None] * sn + d[..., None] * gal)) / sigma) ** 2
    times = len(lam) - np.isnan(resid).sum(axis=2)
    chi2 = np.nansum(resid, 2)
    chi2[~(times / len(lam) > overlap)] = np.inf

    # mean flux of each (extinguished) component
    sn_cont = b * np.nanmean(sn, 2)
    gal_cont = d * np.nanmean(gal, 2)
    sn_frac = sn_cont / (sn_cont + gal_cont)

    return b, d, chi2 / (times - 2), chi2 / (times - 2) ** 2, sn_frac


def make_data(seed, zero_noise=False):
    rng = np.random.default_rng(seed)

    def template(step):
        wave = np.arange(rng.uniform(1500, 3500), rng.uniform(8000, 11000), step)
        flux = 1.5 + sum(
            rng.uniform(0, 0.5) * np.sin(wave / rng.uniform(100, 900)) for _ in range(4)
        )
        return np.array([wave, flux]).T

    sn_spectra = [template(rng.uniform(5, 15)) for _ in range(80)]
    gal_spectra = [template(10) for _ in range(6)]
    sn_spectra[3][50, 1] = np.nan  # missing data must not propagate
    sn_alam = [3000 / s[:, 0] for s in sn_spectra]

    lam = np.linspace(3500, 9000, 500)
    obj = 0.7 * np.interp(lam, sn_spectra[0][:, 0] * 1.05, sn_spectra[0][:, 1])
    obj += 0.4 * np.interp(lam, gal_spectra[0][:, 0] * 1.05, gal_spectra[0][:, 1])
    obj += rng.normal(0, 0.05, len(lam))
    obj[:20] = np.nan
    obj[300:310] = np.nan
    sigma = rng.uniform(0.03, 0.08, len(lam))
    sigma[-20:] = np.nan
    if zero_noise:
        # value given by error_routines.savitzky_golay to pixels with no noise
        sigma[100:105] = 1e-50

    return obj, sigma, lam, sn_spectra, sn_alam, gal_spectra


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("overlap", [0.5, 0.7, 0.9])
@pytest.mark.parametrize("zero_noise", [False, True])
def test_same_as_direct_evaluation(seed, overlap, zero_noise):
    obj, sigma, lam, sn, alam, gal = make_data(seed, zero_noise)
    redshift = np.array([0.0, 0.05, 0.4])
    extconstant = np.array([-1.0, 0.0, 1.5])

    with np.errstate(all="ignore"):
        best = fit_templates(
            obj, sigma, lam, redshift, extconstant,
            sn, alam, gal, ITERATIONS, overlap,
        )

        start = 0
        for z in redshift:
            for extcon in extconstant:
                rows = slice(start, start + ITERATIONS)
                start += ITERATIONS
                b, d, dof, dof2, sn_frac = direct_fit(
                    obj, sigma, lam, z, extcon, sn, alam, gal, overlap
                )
                assert (best["z"][rows] == z).all()
                assert (best["extcon"][rows] == extcon).all()

                expected = np.sort(dof2, axis=None)[:ITERATIONS]
                np.testing.assert_allclose(best["chi2_dof2"][rows], expected, rtol=1e-9)

                pairs = best["i_gal"][rows], best["i_sn"][rows]
                names = ("b", "d", "chi2_dof", "chi2_dof2", "sn_frac", "gal_frac")
                values = (b, d, dof, dof2, sn_frac, 1 - sn_frac)
                for name, value in zip(names, values):
                    np.testing.assert_allclose(best[name][rows], value[pairs], rtol=1e-8)

    assert start == len(best["z"])
