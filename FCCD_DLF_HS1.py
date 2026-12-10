#!/usr/bin/env python3
"""Collimated HS1 FCCD/DLF analysis. Run with the NERSC pixi environment.
Source energy: original calibrated HIT, no extra polynomial.
Background: dedicated energy calibration, NO QC for nominal subtraction.
Only A/E categories may use QC, explicitly configured separately.
GDML/LH5 simulation products are temporary, as in the HS6 job script.
"""
import argparse
import builtins
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import awkward as ak
import lh5
import yaml
import dbetto
from scipy.special import erfc
from scipy.stats import chi2 as chi2_dist
from scipy.optimize import curve_fit, brentq
from scipy.interpolate import CubicSpline
from pygama.math import binned_fitting as pgb
from pygama.math import distributions as pgf
from reboost.math import functions

VERSION='v1.2.1'
CAMPAIGN='c1'
MEASURE='am_HS1_top_dlt'
ROOT=Path('/global/cfs/cdirs/m2676/users/ritaferi/HADES_DATA')
PROD=Path('/global/cfs/cdirs/m2676/data/teststands/hades/prodenv/ref')/VERSION/'generated'
BINS=np.linspace(-70,3000,30701)
FCCD_GRID=np.linspace(0,2,50)
DLF_GRID=np.round(np.linspace(0,1,21),10)
ACTIVITY=4.3e6
SP_WINDOW=(35.,40.)
SP_SIDE=None  # Direct source-background in 35--40; NO SP sideband.
CALIBRATION_REFERENCE_MM=1.0  # Reproduces original numerical exp[-(b6-b1)].
SOURCE_QC=True
AOE_APPLY_QC=True  # ONLY A/E PASS/FAIL and corresponding A/E map population.
AOE_FIELD=None  # None: discover classifier/corrected A/E among HIT fields.
AOE_ENERGY_EDGES=np.linspace(20,125,421)
AOE_Y_BINS=240
N_SIM_BY_PEAK={name:50_000_000 for name in (
 'gamma_59p9keV','gamma_99keV','gamma_103keV','gamma_123p1keV',
 'gamma_125p3keV','gamma_208p1keV','gamma_335p4keV','gamma_662p4keV')}
PEAK_ENERGIES_KEV={'gamma_59p9keV':59.5,'gamma_99keV':99.,'gamma_103keV':103.,
 'gamma_123p1keV':123.1,'gamma_125p3keV':125.3,'gamma_208p1keV':208.1,
 'gamma_335p4keV':335.4,'gamma_662p4keV':662.4}
BR={'gamma_59p9keV':.3592,'gamma_99keV':2.03e-4,'gamma_103keV':1.95e-4,
 'gamma_123p1keV':1.e-5,'gamma_125p3keV':4.08e-5,'gamma_208p1keV':7.91e-6,
 'gamma_335p4keV':4.96e-6,'gamma_662p4keV':3.64e-6}
THETA_MAX_DEG_BY_PEAK={name:90. for name in BR}
THETA_MAX_DEG_BY_PEAK['gamma_59p9keV']=5.
TABLE_SYSTEMATICS={'Gamma line probability':1.81,'Geant4':2.,'Source thickness':.01,
 'Source material':.01,'Cryostat thickness':.37,'Wrap thickness':.03,'Wrap material':.01}
# Retained from notebook as an adopted assumption on SP/N60, not re-evaluated.
DLF_DIRECT_SYSTEMATICS_PERCENT=dict(TABLE_SYSTEMATICS)
SIMULATION_FILES={}
AUDIT=[]


def fit_am_peak(
    counts,
    bins,
    region="60",
    sample="data",
    variance=None,
    fit_range=None,
    detector=None,
    plot=True,
    log_scale=True,
):
    """
    Tutte le sigma sono parametri liberi.
    extract_sigma(E) viene usata soltanto per i valori iniziali.

    60 keV:
        Gaussiana + coda sinistra + step + fondo.
        Gaussiana, coda e step condividono la sigma libera.

    100 keV, data:
        Tre gaussiane (99, 101, 103 keV), ciascuna con sigma libera,
        + due step di uguale altezza + fondo.

    100 keV, MC:
        Due gaussiane (99, 103 keV), ciascuna con sigma libera,
        + un solo step a 103 keV + fondo.

    Continuo:
        B = fondo a destra, in counts/keV.
        S = incremento relativo, adimensionale.
        Altezza di ogni step = B*S.

    Per MC pesato:
        variance = somma dei pesi² per bin.

    Non viene sottratto alcun background.
    """

    region = str(region)
    sample = str(sample).lower()

    if region not in ("60", "100"):
        raise ValueError("region deve essere '60' oppure '100'.")

    if sample not in ("data", "mc"):
        raise ValueError("sample deve essere 'data' oppure 'MC'.")

    counts = np.asarray(counts, dtype=float)
    bins = np.asarray(bins, dtype=float)

    if (
        counts.ndim != 1
        or bins.ndim != 1
        or counts.size == 0
        or bins.size != counts.size + 1
    ):
        raise ValueError("Dimensioni dell'istogramma non valide.")

    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Servono conteggi finiti e non negativi.")

    if not np.isfinite(bins).all() or np.any(np.diff(bins) <= 0):
        raise ValueError("Bordi dei bin non validi.")

    # ========================================================
    # VARIANCE
    # ========================================================

    if variance is None:
        if sample == "mc":
            raise ValueError(
                "Per MC specifica variance: counts per MC non "
                "pesato, oppure somma dei pesi² per MC pesato."
            )

        variance = counts.copy()

    variance = np.asarray(variance, dtype=float)

    if variance.shape != counts.shape:
        raise ValueError(
            f"Shape diverse: counts={counts.shape}, "
            f"variance={variance.shape}."
        )

    if not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError("Varianze non finite o negative.")

    invalid = (counts > 0) & (variance == 0)

    if np.any(invalid):
        raise ValueError(
            f"{np.count_nonzero(invalid)} bin hanno conteggi "
            "positivi ma varianza zero."
        )

    # ========================================================
    # FIT WINDOW
    # ========================================================

    if fit_range is None:
        fit_range = (
            (57.0, 62.0)
            if region == "60"
            else (96.0, 106.0)
        )

    xmin, xmax = fit_range

    if not np.isfinite([xmin, xmax]).all() or xmin >= xmax:
        raise ValueError("Finestra di fit non valida.")

    selected = np.flatnonzero(
        (bins[:-1] >= xmin - 1e-9)
        & (bins[1:] <= xmax + 1e-9)
    )

    if selected.size == 0:
        raise ValueError("Nessun bin nella finestra di fit.")

    first = selected[0]
    last = selected[-1] + 1

    edges = bins[first:last + 1]
    y = counts[first:last]
    var = variance[first:last]

    widths = np.diff(edges)

    if not np.allclose(widths, widths[0]):
        raise ValueError("Servono bin uniformi.")

    width = builtins.float(widths[0])
    centers = (edges[:-1] + edges[1:]) / 2

    background_guess = builtins.float(
        np.maximum(np.percentile(y / width, 10), 1e-3)
    )

    # ========================================================
    # HELPERS
    # ========================================================

    def initial_sigma(energy):
        # Solo valore iniziale: sigma sarà libera nel fit.
        sigma = builtins.float(extract_sigma(energy))

        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(
                f"Sigma iniziale non valida a {energy:g} keV: "
                f"{sigma}"
            )

        return sigma

    def area_guess(mu, sigma):
        index = np.argmin(np.abs(centers - mu))

        height = np.maximum(
            y[index] / width - background_guess,
            1.0,
        )

        return height * np.sqrt(2 * np.pi) * sigma

    def step_density(x, mu, sigma, background, relative_step):
        """
        Componente dello step in counts/keV.

        A sinistra tende a B*S.
        A destra tende a zero.
        """
        return (
            background
            * relative_step
            * 0.5
            * erfc((x - mu) / (np.sqrt(2) * sigma))
        )

    # ========================================================
    # 60 keV — DATA AND MC
    # ========================================================

    if region == "60":
        sigma60 = initial_sigma(59.5)

        names = [
            "N60", "mu60", "sigma60",
            "N60_tail", "tau60",
            "B60", "S60",
        ]

        area = area_guess(59.5, sigma60)

        p0 = [
            area, 59.5, sigma60,
            area * 0.1, 2.0,
            background_guess, 0.5,
        ]

        limits = [
            (0, None), (58.8, 60.3), (1e-6, None),
            (1, None), (0.1, 10),
            (0, None), (0, None),
        ]

        def density(x, p):
            x = np.asarray(x, dtype=float)

            n, mu, sigma, nt, tau, bg, step = p

            out = {
                "gaussian_60": (
                    n * pgf.gaussian.get_pdf(x, mu, sigma)
                ),
                "tail": (
                    nt * pgf.exgauss.get_pdf(
                        x, mu, sigma, tau
                    )
                ),
                "step_60": step_density(
                    x, mu, sigma, bg, step
                ),
                "background": np.full_like(x, bg),
            }

            out["total"] = builtins.sum(out.values())
            return out

        def model(
            x,
            N60, mu60, sigma60,
            N60_tail, tau60,
            B60, S60,
        ):
            return width * density(
                x,
                (
                    N60, mu60, sigma60,
                    N60_tail, tau60,
                    B60, S60,
                ),
            )["total"]

        area_indices = {"60": 0}
        sigma_indices = {"60": 2}
        sigma_energies = {"60": 59.5}

    # ========================================================
    # 100 keV — DATA
    # ========================================================

    elif sample == "data":
        small_mu = 100.5 if detector == "V08682A" else 101.0

        sigma99 = initial_sigma(99.0)
        sigma101 = initial_sigma(small_mu)
        sigma103 = initial_sigma(103.0)

        names = [
            "N99", "mu99", "sigma99",
            "N103", "mu103", "sigma103",
            "N101", "mu101", "sigma101",
            "B100", "S100",
        ]

        p0 = [
            area_guess(99.0, sigma99), 99.0, sigma99,
            area_guess(103.0, sigma103), 103.0, sigma103,
            area_guess(small_mu, sigma101) * 0.1,
            small_mu, sigma101,
            background_guess, 0.5,
        ]

        limits = [
            (0, None), (98.5, 99.5), (1e-6, None),
            (0, None), (102.5, 103.5), (1e-6, None),
            (0, None), (100.0, 101.6), (1e-6, None),
            (0, None), (0, None),
        ]

        def density(x, p):
            x = np.asarray(x, dtype=float)

            (
                n99, m99, s99,
                n103, m103, s103,
                n101, m101, s101,
                bg, step,
            ) = p

            out = {
                "gaussian_99": (
                    n99 * pgf.gaussian.get_pdf(x, m99, s99)
                ),
                "gaussian_103": (
                    n103 * pgf.gaussian.get_pdf(x, m103, s103)
                ),
                "gaussian_101": (
                    n101 * pgf.gaussian.get_pdf(x, m101, s101)
                ),
                "step_99": step_density(
                    x, m99, s99, bg, step
                ),
                "step_103": step_density(
                    x, m103, s103, bg, step
                ),
                "background": np.full_like(x, bg),
            }

            out["total"] = builtins.sum(out.values())
            return out

        def model(
            x,
            N99, mu99, sigma99,
            N103, mu103, sigma103,
            N101, mu101, sigma101,
            B100, S100,
        ):
            return width * density(
                x,
                (
                    N99, mu99, sigma99,
                    N103, mu103, sigma103,
                    N101, mu101, sigma101,
                    B100, S100,
                ),
            )["total"]

        area_indices = {"99": 0, "103": 3, "101": 6}
        sigma_indices = {"99": 2, "103": 5, "101": 8}

        sigma_energies = {
            "99": 99.0,
            "103": 103.0,
            "101": small_mu,
        }

    # ========================================================
    # 100 keV — MC
    # ========================================================

    else:
        sigma99 = initial_sigma(99.0)
        sigma103 = initial_sigma(103.0)

        names = [
            "N99", "mu99", "sigma99",
            "N103", "mu103", "sigma103",
            "B100", "S100",
        ]

        p0 = [
            area_guess(99.0, sigma99), 99.0, sigma99,
            area_guess(103.0, sigma103), 103.0, sigma103,
            background_guess, 0.5,
        ]

        limits = [
            (0, None), (98.5, 99.5), (1e-6, None),
            (0, None), (102.5, 103.5), (1e-6, None),
            (0, None), (0, None),
        ]

        def density(x, p):
            x = np.asarray(x, dtype=float)

            (
                n99, m99, s99,
                n103, m103, s103,
                bg, step,
            ) = p

            out = {
                "gaussian_99": (
                    n99 * pgf.gaussian.get_pdf(x, m99, s99)
                ),
                "gaussian_103": (
                    n103 * pgf.gaussian.get_pdf(x, m103, s103)
                ),
                "step_103": step_density(
                    x, m103, s103, bg, step
                ),
                "background": np.full_like(x, bg),
            }

            out["total"] = builtins.sum(out.values())
            return out

        def model(
            x,
            N99, mu99, sigma99,
            N103, mu103, sigma103,
            B100, S100,
        ):
            return width * density(
                x,
                (
                    N99, mu99, sigma99,
                    N103, mu103, sigma103,
                    B100, S100,
                ),
            )["total"]

        area_indices = {"99": 0, "103": 3}
        sigma_indices = {"99": 2, "103": 5}
        sigma_energies = {"99": 99.0, "103": 103.0}

    # ========================================================
    # FIT WITH PYGAMA
    # ========================================================

    used = var > 0
    n_parameters = len(p0)

    if np.count_nonzero(used) <= n_parameters:
        raise ValueError("Troppi pochi bin con varianza positiva.")

    coefficients, fit_errors, cov = pgb.fit_binned(
        func=model,
        hist=y,
        bins=edges,
        var=var,
        guess=np.asarray(p0, dtype=float),
        cost_func="Least Squares",
        extended=True,
        bounds=dict(zip(names, limits)),
    )

    parameters = np.asarray(list(coefficients), dtype=float)
    errors = np.asarray(list(fit_errors), dtype=float)

    covariance = (
        np.asarray(cov, dtype=float)
        if cov is not None
        else np.full((n_parameters, n_parameters), np.nan)
    )

    covariance = validate_covariance(covariance, n_parameters)
    errors = np.sqrt(np.diag(covariance))
    expected = model(centers, *parameters)

    if (
        not np.isfinite(parameters).all()
        or not np.isfinite(expected).all()
        or np.any(expected < 0)
    ):
        raise RuntimeError("Risultato del fit non valido.")

    residuals = np.full_like(y, np.nan)

    residuals[used] = (
        (y[used] - expected[used]) / np.sqrt(var[used])
    )

    chi_square = builtins.float(
        np.sum(residuals[used] ** 2)
    )

    ndof = int(np.count_nonzero(used) - n_parameters)
    #p_value = 

    p_value = (
        builtins.float(chi2_dist.sf(chi_square, ndof))
        if ndof > 0
        else np.nan
    )

    active_mask = np.zeros(n_parameters, dtype=int)

    for index, (lower, upper) in enumerate(limits):
        if lower is not None and np.isclose(
            parameters[index],
            lower,
            atol=1e-7,
            rtol=1e-5,
        ):
            active_mask[index] = -1

        if upper is not None and np.isclose(
            parameters[index],
            upper,
            atol=1e-7,
            rtol=1e-5,
        ):
            active_mask[index] = 1

    # ========================================================
    # BACKGROUND LEVELS AND PROPAGATED ERRORS
    # ========================================================

    background_name = "B60" if region == "60" else "B100"
    step_name = "S60" if region == "60" else "S100"

    index_b = names.index(background_name)
    index_s = names.index(step_name)

    b_value = parameters[index_b]
    s_value = parameters[index_s]

    def derived_error(gradient):
        if not np.isfinite(covariance).all():
            return None

        variance_value = builtins.float(
            gradient @ covariance @ gradient
        )

        if variance_value < 0:
            return None

        return builtins.float(np.sqrt(variance_value))

    gradient_step = np.zeros(n_parameters)
    gradient_step[index_b] = s_value
    gradient_step[index_s] = b_value

    gradient_right = np.zeros(n_parameters)
    gradient_right[index_b] = 1.0

    number_of_steps = (
        2 if region == "100" and sample == "data" else 1
    )

    gradient_left = np.zeros(n_parameters)
    gradient_left[index_b] = 1.0 + number_of_steps * s_value
    gradient_left[index_s] = number_of_steps * b_value

    background_levels = {
        "right": {
            "value": b_value,
            "error": derived_error(gradient_right),
        },
        "step_height": {
            "value": b_value * s_value,
            "error": derived_error(gradient_step),
        },
        "left": {
            "value": b_value * (1.0 + number_of_steps * s_value),
            "error": derived_error(gradient_left),
        },
    }

    if number_of_steps == 2:
        gradient_middle = np.zeros(n_parameters)
        gradient_middle[index_b] = 1.0 + s_value
        gradient_middle[index_s] = b_value

        background_levels["between_peaks"] = {
            "value": b_value * (1.0 + s_value),
            "error": derived_error(gradient_middle),
        }

    # ========================================================
    # RESULT DICTIONARY
    # ========================================================

    result = {
        "region": region,
        "sample": sample,
        "parameter_names": names,
        "parameter_order": names,
        "parameters": parameters,
        "errors": errors,
        "covariance": covariance,

        "area_indices": area_indices,

        "areas": {
            label: {
                "value": parameters[index],
                "error": errors[index],
            }
            for label, index in area_indices.items()
        },

        "fixed_sigmas": {},
        "sigma_indices": sigma_indices,

        "sigmas": {
            label: {
                "value": parameters[index],
                "error": errors[index],
                "fixed": False,
            }
            for label, index in sigma_indices.items()
        },

        "sigma_reference_energies_keV": sigma_energies,

        "fwhm_peaks": {
            label: {
                "value": 2.354820045 * parameters[index],
                "error": 2.354820045 * errors[index],
                "fixed": False,
            }
            for label, index in sigma_indices.items()
        },

        "background_levels": background_levels,
        "background_units": "counts/keV",
        "step_parameter_definition": (
            "S is dimensionless; step height = B*S"
        ),

        "edges": edges,
        "counts": y,
        "variance": var,

        "components": {
            key: value * width
            for key, value in density(centers, parameters).items()
        },

        "residuals": residuals,
        "chi_square": chi_square,
        "ndof": ndof,
        "reduced_chi_square": chi_square / ndof,
        "p_value": p_value,
        "at_bounds": bool(np.any(active_mask)),
        "active_mask": active_mask,
        "figure": None,
    }

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(f"\n{sample.upper()} — regione {region} keV")

    for name, value, error in zip(names, parameters, errors):
        print(f"{name:12s} = {value:.6g} ± {error:.3g}")

    print("\nLivelli asintotici del continuo:")

    for name, item in background_levels.items():
        value = item["value"]
        error = item["error"]

        if error is None:
            print(f"{name:15s} = {value:.6g} counts/keV")
        else:
            print(
                f"{name:15s} = "
                f"{value:.6g} ± {error:.3g} counts/keV"
            )

    print(f"\nChi² / ndof = {chi_square:.2f} / {ndof}")
    print(f"Chi² ridotto = {chi_square / ndof:.3f}")
    print(f"p-value = {p_value:.4g}")

    if result["at_bounds"]:
        print("Attenzione: almeno un parametro è al limite.")

    # ========================================================
    # OPTIONAL PLOT
    # ========================================================

    if plot:
        fig, (ax, ax_res) = plt.subplots(
            2,
            1,
            figsize=(6, 3.5),
            sharex=True,
            height_ratios=[3, 1],
            layout="constrained",
            dpi=200,
        )

        x = np.linspace(edges[0], edges[-1], 4000)
        smooth = density(x, parameters)

        ax.stairs(
            y,
            edges,
            color="navy",
            linewidth=0.8,
            label=sample.upper(),
            zorder=3,
        )

        styles = {
            "total": ("Total fit", "darkorange", "-"),
            "gaussian_60": (
                "Gaussian 59.5 keV", "crimson", "--"
            ),
            "gaussian_99": (
                "Gaussian 99 keV", "crimson", "--"
            ),
            "gaussian_101": (
                "Gaussian 101 keV", "purple", "--"
            ),
            "gaussian_103": (
                "Gaussian 103 keV", "green", "--"
            ),
            "tail": ("Left tail", "green", "--"),
            "step_60": (
                "Step contribution", "deepskyblue", ":"
            ),
            "step_99": (
                "Step contribution at 99 keV", "deepskyblue", ":"
            ),
            "step_103": (
                "Step contribution at 103 keV", "brown", ":"
            ),
            "background": (
                "Right background B", "gray", "--"
            ),
        }

        for key in ["total"] + [key for key in smooth if key != "total"]:

            label, color, linestyle = styles[key]
            component = smooth[key]

            if region == "100":
                if key == "step_103":
                    # Step completo: dal fondo B al livello intermedio.
                    component = (
                        smooth["background"]
                        + smooth["step_103"]
                    )
                    label = "Step at 103 keV + background"

                elif key == "step_99":
                    # Secondo salto: dal livello intermedio al fondo a sinistra.
                    component = (
                        smooth["background"]
                        + smooth["step_103"]
                        + smooth["step_99"]
                    )
                    label = "Step at 99 keV + underlying continuum"

            curve = component * width

            if log_scale:
                curve = np.where(curve > 0, curve, np.nan)

            ax.plot(
                x,
                curve,
                color=color,
                linestyle=linestyle,
                linewidth=1.2 if key.startswith("step_") else 0.9,
                label=label,
            )

        continuum = smooth["background"].copy()

        for key, component in smooth.items():
            if key.startswith("step_"):
                continuum += component

        continuum_curve = continuum * width

        if log_scale:
            continuum_curve = np.where(
                continuum_curve > 0,
                continuum_curve,
                np.nan,
            )

        ax.plot(
            x,
            continuum_curve,
            color="black",
            linewidth=1.0,
            linestyle="-.",
            label="Continuum B + step(s)",
        )

        if log_scale:
            ax.set_yscale("log")
            positive = y[y > 0]

            if positive.size:
                ymax = np.maximum(
                    y.max(),
                    np.max(smooth["total"]) * width,
                )

                ax.set_ylim(positive.min() * 0.3, ymax * 3)

        text_lines = [
            rf"$N_{{{label}}}={parameters[index]:.4g}"
            rf"\pm{errors[index]:.2g}$"
            for label, index in area_indices.items()
        ]

        text_lines += [
            rf"$\sigma_{{{label}}}={parameters[index]:.4f}"
            rf"\pm{errors[index]:.4f}$ keV"
            for label, index in sigma_indices.items()
        ]

        text_lines += [
            rf"$\chi^2/\nu={chi_square:.1f}/{ndof}$",
            rf"$p={p_value:.3g}$",
        ]

        ax.text(
            0.98,
            0.97,
            "\n".join(text_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=5.5,
            color="navy",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )

        ax.set_title(
            f"{detector or ''} — "
            f"{sample.upper()} — {region} keV",
            fontsize=8,
        )

        ax.set_ylabel(f"Counts / {width:g} keV", fontsize=7)
        ax.legend(frameon=False, fontsize=5, loc="upper left")

        ax_res.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=0.7,
        )

        ax_res.plot(
            centers[used],
            residuals[used],
            ".",
            color="navy",
            markersize=3,
        )

        ax_res.set_ylabel("Fit\nresidual", fontsize=6)
        ax_res.set_xlabel("Energy (keV)", fontsize=7)
        ax_res.set_xlim(edges[0], edges[-1])

        for axis in (ax, ax_res):
            axis.tick_params(labelsize=6)

        result["figure"] = fig
        plt.show()

    return result


def plot_am_total_fits(
    result_60,
    result_100,
    detector=None,
    log_scale=True,
):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4),
        dpi=200,
        layout="constrained",
    )

    for ax, result, title in [
        (axes[0], result_60, "60 keV"),
        (axes[1], result_100, "99–103 keV"),
    ]:
        edges = np.asarray(result["edges"])
        centers = (edges[:-1] + edges[1:]) / 2
        counts = np.asarray(result["counts"])
        total = np.asarray(result["components"]["total"])
        width = np.diff(edges)[0]

        ax.stairs(
            counts,
            edges,
            color="navy",
            linewidth=0.9,
            label=result.get("sample", "data").upper(),
        )

        ax.plot(
            centers,
            np.where(total > 0, total, np.nan)
            if log_scale else total,
            color="darkorange",
            linewidth=1.4,
            label="Total fit",
        )

        if log_scale:
            ax.set_yscale("log")

            positive = np.concatenate([
                counts[counts > 0],
                total[total > 0],
            ])

            if positive.size:
                ax.set_ylim(
                    positive.min() * 0.5,
                    positive.max() * 2,
                )

        ax.set_xlim(edges[0], edges[-1])
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel(f"Counts / {width:g} keV")
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.15)

    if detector:
        fig.suptitle(detector, fontsize=11)

    plt.show()

    return fig, axes


def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k,v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [clean_json(v) for v in value]
    if isinstance(value, (np.bool_, bool)): return bool(value)
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, Path): return str(value)
    return value


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    value = clean_json(value)
    if path.name in ('experimental_parameters.json', 'FCCD_DLF_results.json'):
        for field in ('alpha', 'data_live_time_s', 'background_live_time_s',
                      'qc', 'calibration_file', 'resolution_file'):
            value.pop(field, None)
    if path.name == 'FCCD_DLF_results.json':
        def errors_only(item):
            if isinstance(item, dict):
                is_interval = 'available' in item and 'minus' in item and 'plus' in item
                if is_interval:
                    return {'error_minus': item['minus'], 'error_plus': item['plus']}
                removed = {'method', 'fixed_FCCD_mm', 'missing_components',
                           'uncertainty_method', 'limitations'}
                return {k: errors_only(v) for k, v in item.items() if k not in removed}
            if isinstance(item, list): return [errors_only(v) for v in item]
            return item
        value = errors_only(value)
        if 'value' in value.get('FCCD', {}):
            value['FCCD']['value_mm'] = value['FCCD'].pop('value')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def save_plot(fig, path):
    fig.canvas.draw()
    fig.savefig(Path(path).with_suffix('.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def integral(counts, variance, windows, sidebands):
    bc = (BINS[:-1]+BINS[1:])/2
    signal = np.zeros(bc.size,dtype=bool); side = signal.copy()
    for lo,hi in windows: signal |= (bc>=lo)&(bc<hi)
    for lo,hi in sidebands: side |= (bc>=lo)&(bc<hi)
    if not signal.any() or not side.any() or np.any(signal & side):
        raise ValueError('Empty or overlapping counting windows.')
    w = np.diff(BINS); scale = w[signal].sum()/w[side].sum()
    return {'value': float(counts[signal].sum()-scale*counts[side].sum()),
        'error': float(np.sqrt(variance[signal].sum()+scale**2*variance[side].sum())),
        'window_counts': float(counts[signal].sum()), 'sideband_counts': float(counts[side].sum()),
        'sideband_scale': float(scale),
        'selected_energy_range': [BINS[:-1][signal][0],BINS[1:][signal][-1]]}


def divide(numerator,denominator):
    n,d = numerator['value'],denominator['value']
    if not np.isfinite([n,d,numerator['error'],denominator['error']]).all() or d<=0:
        raise ValueError('Invalid observable or nonpositive denominator.')
    return {'value':n/d, 'error':float(np.sqrt((numerator['error']/d)**2 + (n*denominator['error']/d**2)**2))}


def evaluate_aoe_diagnostic(nominal_ratio, fail_counts, fail_variance,
                            pass_counts, pass_variance):
    """Record the A/E comparison without assigning it to the DLF uncertainty."""
    diagnostic = {
        'included_in_DLF_uncertainty': False,
        'prescription': 'Full observed shift, symmetrized; diagnostic only pending A/E validation',
        'status': 'unavailable',
        'shift': None,
        'relative_shift_percent': None,
        'with_AoE': None,
        'error': None,
    }
    try:
        selected = counting(fail_counts, fail_variance, pass_counts, pass_variance)
        shift = float(selected['SP_N60_counting']['value'] - nominal_ratio)
        if not np.isfinite(shift):
            raise ValueError('Nonfinite A/E ratio shift.')
        diagnostic.update(status='ok', shift=shift, with_AoE=selected)
        if np.isfinite(nominal_ratio) and nominal_ratio != 0:
            diagnostic['relative_shift_percent'] = 100 * abs(shift) / abs(nominal_ratio)
        print(f"A/E diagnostic only (excluded from DLF errors): "
              f"shift={shift:+.6g}, percent={diagnostic['relative_shift_percent']}", flush=True)
    except (ValueError, FloatingPointError, KeyError) as exc:
        diagnostic['error'] = f'{type(exc).__name__}: {exc}'
        print(f"A/E diagnostic unavailable; nominal analysis continues: {exc}", flush=True)
    return diagnostic


def peak_observable(a,b):
    i,j = b['area_indices']['99'],b['area_indices']['103']
    cov = np.asarray(b['covariance'])
    v = float(cov[i,i]+cov[j,j]+2*cov[i,j])
    v60 = float(a['covariance'][a['area_indices']['60'],a['area_indices']['60']])
    if min(v,v60)<0 or not np.isfinite([v,v60]).all(): raise ValueError('Invalid peak covariance.')
    n = {'value':float(a['areas']['60']['value']),'error':float(np.sqrt(v60))}
    d = {'value':float(b['areas']['99']['value']+b['areas']['103']['value']), 'error':float(np.sqrt(v))}
    return {'N60_fit':n,'N99_plus_N103_fit':d,'OAm_fit':divide(n,d),
            'cov_N99_N103':float(cov[i,j])}


def unique_root(curve,level,domain):
    grid=np.linspace(domain[0],domain[1],5001)
    values=np.asarray(curve(grid))-level
    roots=list(grid[np.isclose(values,0,rtol=0,atol=1e-13)])
    for i in np.flatnonzero(values[:-1]*values[1:]<0):
        roots.append(brentq(lambda z:float(curve(z)-level),grid[i],grid[i+1]))
    roots=np.unique(np.round(roots,10))
    if roots.size!=1: raise ValueError(f'Expected one in-range intersection at {level:g}, found {roots}.')
    return float(roots[0])


def estimate(curve, domain, target, data_error, mc_error, corr_minus, corr_plus,
             unc_minus=lambda z:0.,unc_plus=lambda z:0.):
    best=unique_root(curve,target,domain)
    # Infer direction from central curve; reject nonmonotone response.
    grid=np.linspace(*domain,2001);diff=np.diff(curve(grid))
    tol=max(np.ptp(curve(grid)),1e-30)*1e-8
    if np.all(diff>=-tol) and np.any(diff>tol): increasing=True
    elif np.all(diff<=tol) and np.any(diff<-tol): increasing=False
    else: raise ValueError('Nonmonotone MC curve: a unique uncertainty interval cannot be assigned.')
    def interval(kind, use_data):
        def error(z,side):
            stat=mc_error(z) if kind in ('uncorrelated','total','mc_stat') else 0.
            corr=(corr_minus(z) if side=='minus' else corr_plus(z)) if kind in ('correlated','total') else 0.
            unc=(unc_minus(z) if side=='minus' else unc_plus(z)) if kind in ('uncorrelated','total') else 0.
            return np.sqrt(stat**2+corr**2+unc**2)
        lower=lambda z:curve(z)-error(z,'minus')
        upper=lambda z:curve(z)+error(z,'plus')
        e=data_error if use_data else 0.
        try:
            if increasing:
                low=unique_root(upper,target-e,domain);high=unique_root(lower,target+e,domain)
            else:
                low=unique_root(lower,target+e,domain);high=unique_root(upper,target-e,domain)
            if not low<=best<=high: raise ValueError('Bounds do not enclose central solution.')
            return {'available':True,'low':low,'high':high,'minus':best-low,'plus':high-best}
        except ValueError as exc:
            return {'available':False,'minus':None,'plus':None,'reason':str(exc)}
    return {'value':best,'correlated':interval('correlated',False),
        'uncorrelated':interval('uncorrelated',True),'total':interval('total',True),
        'data_stat':interval('data',True),'mc_stat':interval('mc_stat',False)}


def response_plot(x,y,uy,curve,estimate_result,target,data_error,mc_error,
                  corr_minus,corr_plus,path,xlabel,run=None,unc_minus=None,unc_plus=None):
    """Full range and intersection zoom in the original notebook style."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    x=np.asarray(x);y=np.asarray(y);uy=np.asarray(uy)
    detector=Path(path).parent.parent.name
    measure=MEASURE;run_key=run or ''
    x_curve=np.linspace(x.min(),x.max(),5000)
    y_curve=np.asarray(curve(x_curve))
    mc_stat=np.asarray(mc_error(x_curve))
    extra_minus=0. if unc_minus is None else unc_minus(x_curve)
    extra_plus=0. if unc_plus is None else unc_plus(x_curve)
    total_lower=y_curve-np.sqrt(mc_stat**2+corr_minus(x_curve)**2+extra_minus**2)
    total_upper=y_curve+np.sqrt(mc_stat**2+corr_plus(x_curve)**2+extra_plus**2)
    mc_lower=y_curve-mc_stat;mc_upper=y_curve+mc_stat
    decreasing=bool(curve(x.min())>curve(x.max()))
    low_level=target if xlabel.startswith("FCCD") else (target+data_error if decreasing else target-data_error)
    high_level=target if xlabel.startswith("FCCD") else (target-data_error if decreasing else target+data_error)
    data_interval=dict(estimate_result['data_stat'],low_level=low_level,high_level=high_level)
    uncorr_interval=dict(estimate_result['uncorrelated'],low_level=low_level,high_level=high_level)
    corr_interval=dict(estimate_result['correlated'])
    total_interval=dict(estimate_result['total'],low_level=low_level,high_level=high_level)
    ratio_exp=o_am241_FCCD=ratio_exp_sp=target
    err_ratio_exp=err_o_am241_FCCD=err_ratio_exp_sp=data_error
    if xlabel.startswith('FCCD'):
        fccd_best=estimate_result['value']
        inside_range=bool(x.min()<=fccd_best<=x.max())
        a=estimate_result['I1']['value'];ua=estimate_result['I1']['stat_error']
        b=estimate_result['mu1']['value'];ub=estimate_result['mu1']['stat_error']
        chi_square=estimate_result['chi_square'];ndof=estimate_result['ndof']
        correlated_systematics=estimate_result.get('systematics_percent',{})
        navy = "#17365D"
        blue = "#3478B8"
        light_blue = "#83C5E8"
        gray = "#707780"
        orange = "#D97732"
        pink = "#C76BB7"

        has_systematics = bool(correlated_systematics)

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 4.8),
            dpi=200,
            layout="constrained",
        )

        values_for_limits = np.concatenate([
            y - uy,
            y + uy,
            total_lower,
            total_upper,
            [ratio_exp - err_ratio_exp, ratio_exp + err_ratio_exp],
        ])

        span = np.ptp(values_for_limits)
        padding = max(0.05 * span, 1.0)

        full_ylim = (
            values_for_limits.min() - padding,
            values_for_limits.max() + padding,
        )


        # ============================================================
        # LEFT — FULL RANGE
        # ============================================================

        ax = axes[0]
        bottom = full_ylim[0]

        if has_systematics:
            ax.fill_between(
                x_curve,
                total_lower,
                total_upper,
                color=orange,
                alpha=0.18,
                linewidth=0,
                label=r"MC statistics + systematics ($1\sigma$)",
            )

        ax.fill_between(
            x_curve,
            mc_lower,
            mc_upper,
            color=light_blue,
            alpha=0.45,
            linewidth=0,
            label=r"MC statistics ($1\sigma$)",
        )

        ax.plot(
            x_curve,
            y_curve,
            color=navy,
            linewidth=1.5,
            label=r"$a\,e^{-b\,x}$",
        )

        ax.errorbar(
            x,
            y,
            yerr=uy,
            fmt="o",
            color=blue,
            ecolor=blue,
            markersize=2.5,
            capsize=1,
            elinewidth=0.7,
            label="MC",
        )

        ax.axhline(
            ratio_exp,
            color=gray,
            linewidth=1,
            label=f"Data: {ratio_exp:.2f} ± {err_ratio_exp:.2f}",
        )

        for level in (
            ratio_exp - err_ratio_exp,
            ratio_exp + err_ratio_exp,
        ):
            ax.axhline(
                level,
                color=gray,
                linestyle="--",
                linewidth=0.7,
            )

        for interval, color, linestyle, label in [
            (uncorr_interval, blue, ":", "Uncorrelated limits"),
            (total_interval, orange, "--", "Total limits"),
        ]:
            if not interval["available"]:
                continue

            for i, (position, level) in enumerate([
                (interval["low"], ratio_exp + err_ratio_exp),
                (interval["high"], ratio_exp - err_ratio_exp),
            ]):
                ax.vlines(
                    position,
                    bottom,
                    level,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1,
                    label=label if i == 0 else None,
                )

        if inside_range:
            ax.vlines(
                fccd_best,
                bottom,
                ratio_exp,
                color=navy,
                linewidth=0.8,
            )
            ax.scatter(
                fccd_best,
                ratio_exp,
                s=25,
                color=orange,
                edgecolor="white",
                linewidth=0.5,
                zorder=6,
            )

        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(*full_ylim)

        text = (
            rf"$a={a:.2f}\pm{ua:.2f}$"
            "\n"
            rf"$b={b:.4f}\pm{ub:.4f}\ \mathrm{{mm}}^{{-1}}$"
            "\n"
        )

        if total_interval["available"]:
            text += (
                rf"$\mathrm{{FCCD}}={fccd_best:.3f}"
                rf"^{{+{total_interval['plus']:.4f}}}"
                rf"_{{-{total_interval['minus']:.4f}}}\ \mathrm{{mm}}$"
            )
        else:
            text += rf"$\mathrm{{FCCD}}={fccd_best:.3f}\ \mathrm{{mm}}$"

        text += (
            "\n"
            rf"$\chi^2/\mathrm{{dof}}={chi_square:.2f}/{ndof}$"
        )

        ax.text(
            0.97,
            0.97,
            text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.9,
            ),
        )

        ax.legend(
            frameon=False,
            fontsize=6.5,
            loc="lower left",
        )

        # ============================================================
        # RIGHT — INTERSECTION ZOOM
        # ============================================================

        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        ax = axes[1]

        zoom_xlim = (fccd_best - 0.1, fccd_best + 0.1)
        zoom_ylim = (ratio_exp - 5, ratio_exp + 5)
        bottom = zoom_ylim[0]

        # Total MC band: MC statistics + adopted systematics.
        ax.fill_between(
            x_curve, total_lower, total_upper,
            color=gray, alpha=0.16, linewidth=0, zorder=1,
        )

        for boundary in (total_lower, total_upper):
            ax.plot(
                x_curve, boundary,
                color=gray, linestyle="--", linewidth=0.9,
                zorder=2,
            )

        # MC statistical band.
        ax.fill_between(
            x_curve, mc_lower, mc_upper,
            color=light_blue, alpha=0.60, linewidth=0, zorder=3,
        )

        ax.plot(
            x_curve, y_curve,
            color=navy, linewidth=1.5, zorder=4,
        )

        visible_mc = (x >= zoom_xlim[0]) & (x <= zoom_xlim[1])

        ax.errorbar(
            x[visible_mc], y[visible_mc],
            yerr=uy[visible_mc],
            fmt="D", color=blue, ecolor=blue,
            markersize=3.5, capsize=2, elinewidth=0.8,
            zorder=5,
        )

        # Experimental ratio and statistical limits.
        ax.axhline(
            ratio_exp,
            color=orange, linewidth=1.3, zorder=4,
        )

        for level in (
            ratio_exp + err_ratio_exp,
            ratio_exp - err_ratio_exp,
        ):
            ax.axhline(
                level,
                color=orange, linestyle=":", linewidth=0.9,
                alpha=0.85, zorder=3,
            )

        # FCCD limits: stop at the corresponding intersections.
        for interval, color, linestyle in [
            (data_interval, pink, "--"),
            (uncorr_interval, blue, ":"),
            (total_interval, gray, "--"),
        ]:
            if not interval["available"]:
                continue

            for position, level in [
                (interval["low"], ratio_exp + err_ratio_exp),
                (interval["high"], ratio_exp - err_ratio_exp),
            ]:
                ax.vlines(
                    position, bottom, level,
                    color=color, linestyle=linestyle,
                    linewidth=1.1, zorder=5,
                )

        if inside_range:
            ax.vlines(
                fccd_best, bottom, ratio_exp,
                color=orange, linestyle="--",
                linewidth=1.1, zorder=5,
            )
            ax.scatter(
                fccd_best, ratio_exp,
                s=32, color=orange,
                edgecolor="white", linewidth=0.6,
                zorder=7,
            )

        ax.set_xlim(*zoom_xlim)
        ax.set_ylim(*zoom_ylim)

        # Compact legend: only curves and bands.
        handles = [
            Line2D(
                [], [], color=navy, linewidth=1.5,
                label="MC fit",
            ),
            Line2D(
                [], [], color=orange, linewidth=1.3,
                label=r"Data (dotted: $\pm1\sigma$)",
            ),
            Patch(
                facecolor=light_blue, alpha=0.60,
                edgecolor="none", label="MC statistics",
            ),
            Patch(
                facecolor=gray, alpha=0.16,
                edgecolor=gray, linestyle="--",
                label="MC statistics + systematics",
            ),
        ]

        ax.legend(
            handles=handles,
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.92,
            fontsize=7,
            handlelength=1.8,
            labelspacing=0.4,
        )

        # Numerical results; uncertainty colors match the vertical lines.
        result_rows = [
            (
                rf"$\mathrm{{FCCD}}={fccd_best:.4f}\ \mathrm{{mm}}$",
                navy,
            ),
            (
                rf"$R_\mathrm{{data}}={ratio_exp:.3f}\pm{err_ratio_exp:.3f}$",
                orange,
            ),
        ]
        fccd_best_saved = float(fccd_best)
        fccd_total_interval = total_interval.copy()

        print("FCCD:", fccd_best_saved)
        print("Intervallo FCCD:", fccd_total_interval)
        for label, interval, color in [
            ("Data stat.", data_interval, pink),
            ("Data + MC stat.", uncorr_interval, blue),
            ("Correlated syst.", corr_interval, gray),
            ("Total", total_interval, navy),
        ]:
            if interval["available"]:
                value = (
                    rf"$^{{+{1000 * interval['plus']:.1f}}}"
                    rf"_{{-{1000 * interval['minus']:.1f}}}"
                    rf"\ \mu\mathrm{{m}}$"
                )
            else:
                value = "outside MC range"

            result_rows.append((f"{label}:  {value}", color))


        # Place the results at the bottom left of the zoom.
        for i, (label, color) in enumerate(result_rows):
            ax.text(
                0.03,
                0.035 + 0.057 * (len(result_rows) - 1 - i),
                label,
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.5,
                color=color,
                zorder=10,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.90,
                    pad=2,
                ),
            )


        for ax in axes:
            ax.set_xlabel("FCCD (mm)")
            ax.set_ylabel(r"$N_{59.5}/(N_{99}+N_{103})$")
            ax.tick_params(labelsize=8)
            ax.ticklabel_format(
                axis="x",
                style="plain",
                useOffset=False,
            )
            ax.grid(alpha=0.15)
            ax.set_axisbelow(True)

    
        fig.suptitle(
            f"{detector} — {measure} — {run_key}",
            fontsize=11,
        )

    else:
        dlf_best=estimate_result['value']
        fccd_value_mm=estimate_result['fixed_FCCD_mm']
        zoom_half_width_dlf=.1;zoom_half_height=None
        mc_curve=curve
        mc_stat_error=mc_error
        def band_error(z,kind):
            if kind=='mc_stat':return mc_error(z)
            if kind=='total':
                down=0. if unc_minus is None else unc_minus(z)
                up=0. if unc_plus is None else unc_plus(z)
                return np.maximum(np.sqrt(mc_error(z)**2+corr_minus(z)**2+down**2),
                                  np.sqrt(mc_error(z)**2+corr_plus(z)**2+up**2))
            raise ValueError(kind)
        navy = "#17365D"
        blue = "#3478B8"
        light_blue = "#83C5E8"
        gray = "#707780"
        orange = "#D97732"
        pink = "#C76BB7"

        values_for_limits = np.concatenate([
            y - uy,
            y + uy,
            total_lower,
            total_upper,
            [ratio_exp_sp - err_ratio_exp_sp, ratio_exp_sp + err_ratio_exp_sp],
        ])

        span = np.ptp(values_for_limits)
        padding = (
            0.07 * span
            if span > 0
            else 0.1 * abs(ratio_exp_sp) + 1e-6
        )

        full_ylim = (
            values_for_limits.min() - padding,
            values_for_limits.max() + padding,
        )

        zoom_xlim = (
            builtins.max(x.min(), dlf_best - zoom_half_width_dlf),
            builtins.min(x.max(), dlf_best + zoom_half_width_dlf),
        )

        if zoom_half_height is None:
            # Include zoom boundaries even if the zoom is very narrow.
            zoom_grid = np.unique(np.concatenate([
                x_curve[
                    (x_curve >= zoom_xlim[0])
                    & (x_curve <= zoom_xlim[1])
                ],
                np.asarray(zoom_xlim),
            ]))

            zoom_center = mc_curve(zoom_grid)
            zoom_error = band_error(zoom_grid, "total")

            zoom_values = np.concatenate([
                zoom_center - zoom_error,
                zoom_center + zoom_error,
                [ratio_exp_sp - err_ratio_exp_sp, ratio_exp_sp + err_ratio_exp_sp],
            ])

            zoom_span = np.ptp(zoom_values)
            zoom_padding = (
                0.1 * zoom_span
                if zoom_span > 0
                else 0.01 * abs(ratio_exp_sp) + 1e-6
            )

            zoom_ylim = (
                zoom_values.min() - zoom_padding,
                zoom_values.max() + zoom_padding,
            )

        else:
            zoom_ylim = (
                ratio_exp_sp - zoom_half_height,
                ratio_exp_sp + zoom_half_height,
            )


        # ============================================================
        # PLOT — FULL RANGE AND INTERSECTION ZOOM
        # ============================================================

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 4.8),
            dpi=200,
            layout="constrained",
        )


        def draw_panel(ax, xlimits, ylimits):
            ax.fill_between(
                x_curve, total_lower, total_upper,
                color=gray,
                alpha=0.18,
                linewidth=0,
            )

            for boundary in (total_lower, total_upper):
                ax.plot(
                    x_curve,
                    boundary,
                    color=gray,
                    linestyle="--",
                    linewidth=0.8,
                )

            ax.fill_between(
                x_curve, mc_lower, mc_upper,
                color=light_blue,
                alpha=0.55,
                linewidth=0,
            )

            ax.plot(
                x_curve,
                y_curve,
                color=navy,
                linewidth=1.4,
            )

            ax.errorbar(
                x, y,
                yerr=uy,
                fmt="o",
                color=blue,
                ecolor=blue,
                markersize=3,
                capsize=2,
                elinewidth=0.8,
            )

            ax.axhline(
                ratio_exp_sp,
                color=orange,
                linewidth=1.1,
            )

            for level in (
                ratio_exp_sp - err_ratio_exp_sp,
                ratio_exp_sp + err_ratio_exp_sp,
            ):
                ax.axhline(
                    level,
                    color=orange,
                    linestyle=":",
                    linewidth=0.9,
                )

            # Lines stop at the corresponding intersections.
            for interval, color, style in [
                (data_interval, pink, "--"),
                (uncorr_interval, blue, ":"),
                (total_interval, gray, "--"),
            ]:
                if not interval["available"]:
                    continue

                for position, level in [
                    (interval["low"], interval["low_level"]),
                    (interval["high"], interval["high_level"]),
                ]:
                    ax.vlines(
                        position,
                        ylimits[0],
                        level,
                        color=color,
                        linestyle=style,
                        linewidth=1,
                    )

            ax.vlines(
                dlf_best,
                ylimits[0],
                ratio_exp_sp,
                color=orange,
                linestyle="--",
                linewidth=1,
            )

            ax.scatter(
                dlf_best,
                ratio_exp_sp,
                color=orange,
                edgecolor="white",
                linewidth=0.5,
                s=35,
                zorder=6,
            )

            ax.set(
                xlim=xlimits,
                ylim=ylimits,
                xlabel="DLF",
                ylabel=r"$N_{\mathrm{SP,net}}/N_{60}$",
            )

            ax.grid(alpha=0.15)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)


        draw_panel(axes[0], (x.min(), x.max()), full_ylim)
        draw_panel(axes[1], zoom_xlim, zoom_ylim)

        axes[0].set_title("Full range", fontsize=10)
        axes[1].set_title("Intersection zoom", fontsize=10)

        axes[0].legend(
            handles=[
                Line2D([], [], color=navy, label="Cubic spline"),
                Line2D(
                    [], [],
                    marker="o",
                    linestyle="none",
                    color=blue,
                    label="MC",
                ),
                Line2D(
                    [], [],
                    color=orange,
                    label=r"Data and $\pm1\sigma$",
                ),
                Patch(
                    facecolor=light_blue,
                    alpha=0.55,
                    label="MC statistics",
                ),
                Patch(
                    facecolor=gray,
                    alpha=0.18,
                    label="MC statistics + adopted systematics",
                ),
            ],
            frameon=False,
            fontsize=7,
            loc="best",
        )

        rows = [(f"DLF = {dlf_best:.4f}", navy)]

        for label, interval, color in [
            ("Data stat.", data_interval, pink),
            ("Data + MC envelope", uncorr_interval, blue),
            ("Correlated syst.", corr_interval, gray),
            ("Total envelope", total_interval, navy),
        ]:
            if interval["available"]:
                text = (
                    f"{label}: "
                    f"−{interval['minus']:.4f} / +{interval['plus']:.4f}"
                )
            else:
                text = f"{label}: outside MC range"

            rows.append((text, color))

        for index, (text, color) in enumerate(rows):
            axes[1].text(
                0.03,
                0.04 + 0.06 * (len(rows) - 1 - index),
                text,
                transform=axes[1].transAxes,
                color=color,
                fontsize=7.5,
                va="bottom",
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.9,
                    pad=2,
                ),
                zorder=10,
            )

        fig.suptitle(
            f"{detector} — {measure} — {run_key}\n"
            f"FCCD = {fccd_value_mm:.3f} mm",
            fontsize=11,
        )


    save_plot(fig,path)


def validate_covariance(covariance,n):
    cov=np.asarray(covariance,dtype=float)
    if cov.shape!=(n,n) or not np.isfinite(cov).all() or np.any(np.diag(cov)<0):
        raise ValueError('Missing/nonfinite/negative fit covariance.')
    if not np.allclose(cov,cov.T,atol=1e-10,rtol=1e-7):raise ValueError('Asymmetric covariance.')
    sd=np.sqrt(np.diag(cov));den=np.outer(sd,sd)
    corr=np.divide(cov,den,out=np.zeros_like(cov),where=den>0)
    if np.any((den==0)&(np.abs(cov)>1e-14)) or np.linalg.eigvalsh(corr).min() < -1e-7:
        raise ValueError('Invalid peak covariance.')
    return cov


def select_runs(db,detector,run_key,background_run=None):
    conf=db.hardware.configuration[detector][CAMPAIGN]
    def available(measure):
        try:runs=conf[measure]
        except (KeyError,FileNotFoundError):
            if measure=='bkg':return []
            raise
        found=[]
        for run in sorted(runs):
            if not re.fullmatch(r'run\d+',run):continue
            tag=f'r{int(run[3:]):03d}'
            files=sorted((PROD/'tier/hit'/detector/CAMPAIGN/measure).glob(
                f'char_data-{detector}-{measure}-{tag}-*-tier_hit.lh5'))
            if not files:continue
            meta=runs[run];live=float(meta['run_live_time_in_s'])
            card=meta['daq_settings']['flashcam']['card_interface']
            if not card or not np.isfinite(live) or live<=0:raise ValueError(f'Invalid card/live time: {run}')
            found.append((run,card,live,files))
        return found
    matches=[m for m in available(MEASURE) if m[0]==run_key]
    if len(matches)!=1:raise FileNotFoundError(f'{detector}/{MEASURE}/{run_key}: no HIT files or ambiguous run.')
    source=matches[0]
    for bkg in available('bkg'):
        if background_run is not None and bkg[0]!=background_run:continue
        if bkg[1]==source[1]:return source,bkg
    if background_run is not None:raise ValueError(f'Requested background {background_run} absent/incompatible.')
    return source,None


def load_resolution(out,detector):
    paths=sorted((PROD/'par/hit'/detector/CAMPAIGN/'am_HS1_lat_dlt').glob('*.yaml'))
    if not paths:raise FileNotFoundError(f'{detector}: no HS1 lateral resolution YAML.')
    raw=yaml.safe_load(paths[0].read_text())
    pars=raw['results']['ecal']['cuspEmax_ctc_cal']['eres_quadratic']['parameters']
    pars={k:float(pars[k]) for k in ('a','b','c')}
    resolution={'parameters':pars,'source':str(paths[0]),'selection':'First sorted HS1 lateral YAML, as in notebook',
                'model':'FWHM=sqrt(a+b*E+c*E^2); sigma=FWHM/2.355'}
    write_json(out/'energy_resolution.json',resolution)
    def sigma(energy):
        energy=np.asarray(energy,dtype=float)
        v=pars['a']+pars['b']*energy+pars['c']*energy**2
        if not np.isfinite(v).all() or np.any(v<=0):raise ValueError('Invalid energy resolution.')
        return np.sqrt(v)/2.355
    return sigma,resolution


def valid_flag(hit,name,shape):
    flag=np.asarray(hit[name].nda)
    if flag.shape!=shape or not np.isin(flag,[0,1]).all():raise ValueError(f'Invalid/misaligned {name}')
    return flag.astype(bool)


def file_signature(files):
    return [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in files]






def counting(counts, variance, pass_counts=None, pass_variance=None):
    bc=(BINS[:-1]+BINS[1:])/2
    selected=(bc>=35)&(bc<40)
    sp={'value':float(np.sum(counts[selected])), 'error':float(np.sqrt(np.sum(variance[selected])))}
    sigma=float(extract_sigma(59.5));lo,hi=59.5-3.5*sigma,59.5+3.5*sigma
    if lo<57.5 or hi>61.5:raise ValueError('N60 window overlaps sidebands.')
    n60=integral(counts if pass_counts is None else pass_counts,
        variance if pass_variance is None else pass_variance,[(lo,hi)],[(56.5,57.5),(61.5,62.5)])
    return {'SP_net':sp,'N60_counting':n60,'SP_N60_counting':divide(sp,n60),
            'SP_window_keV':[35,40],'SP_sideband_keV':None,'N60_nominal_window_keV':[lo,hi]}


def histograms(files, coefficients, cache, background=False):
    # Background nominal population = ALL finite energies. No QC.
    output=np.zeros((3,len(BINS)-1),dtype=np.int64)
    map_counts=None;map_edges=None;field=None;aoe_available=True
    for number,filename in enumerate(files,1):
        print(f"{'Background' if background else 'Data'} {number}/{len(files)}: {Path(filename).name}",flush=True)
        hit=lh5.read('hit',filename)
        if isinstance(hit,tuple):hit=hit[0]
        energy=np.asarray(hit[BACKGROUND_INPUT_FIELD if background else 'cuspEmax_ctc_cal'].nda,dtype=float)
        if background:energy=np.polynomial.polynomial.polyval(energy,coefficients)
        finite=np.isfinite(energy)
        nominal=finite.copy()
        if not background and SOURCE_QC:
            nominal &= ~valid_flag(hit,'is_discharge',energy.shape)&valid_flag(hit,'is_valid_cal',energy.shape)
        output[0]+=np.histogram(energy[nominal],BINS)[0]
        try:
            passed=valid_flag(hit,'AoE_Low_Cut',energy.shape)
            base=finite.copy()
            if AOE_APPLY_QC:
                base &= ~valid_flag(hit,'is_discharge',energy.shape)&valid_flag(hit,'is_valid_cal',energy.shape)
            output[1]+=np.histogram(energy[base&passed],BINS)[0]
            output[2]+=np.histogram(energy[base&~passed],BINS)[0]
            if field is None:
                candidates=[AOE_FIELD] if AOE_FIELD else ['AoE_Classifier','AoE_classifier','AoE_Corrected','AoE_corrected','AoE','A_over_E']
                field=next((key for key in candidates if key in hit),None)
                if field is None and 'A_max' in hit and 'cuspEmax_ctc' in hit:field='A_max/cuspEmax_ctc'
            if field:
                if field=='A_max/cuspEmax_ctc':
                    den=np.asarray(hit['cuspEmax_ctc'].nda,dtype=float)
                    ae=np.divide(np.asarray(hit['A_max'].nda,dtype=float),den,out=np.full_like(den,np.nan),where=den!=0)
                else:ae=np.asarray(hit[field].nda,dtype=float)
                if ae.shape!=energy.shape:raise ValueError('A/E field shape mismatch.')
                selected=base&np.isfinite(ae)&(energy>=20)&(energy<125)
                if map_edges is None and selected.any():
                    low,high=np.percentile(ae[selected],[.1,99.9]);pad=max((high-low)*.08,1e-8)
                    map_edges=np.linspace(low-pad,high+pad,AOE_Y_BINS+1)
                    map_counts=np.zeros((len(AOE_ENERGY_EDGES)-1,AOE_Y_BINS),dtype=np.int64)
                if map_edges is not None:
                    map_counts+=np.histogram2d(energy[selected],ae[selected],bins=(AOE_ENERGY_EDGES,map_edges))[0].astype(np.int64)
        except (KeyError,FileNotFoundError) as exc:
            aoe_available=False
            AUDIT.append(f'A/E unavailable in {filename}: {exc}')
        del hit
    if not aoe_available:output[1:]=0
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,bins=BINS,counts=output[0],aoe_pass=output[1],aoe_fail=output[2],
                        input_files=np.asarray(files,dtype=str),nominal_QC=not background and SOURCE_QC,
                        AOE_QC=AOE_APPLY_QC,aoe_available=aoe_available)
    if map_counts is not None:
        np.savez_compressed(cache.with_name(cache.stem+'_AoE_2D.npz'),counts=map_counts,
                            energy_edges=AOE_ENERGY_EDGES,aoe_edges=map_edges,field=field)
    return output,{'counts':map_counts,'edges':map_edges,'field':field,'available':aoe_available}


def aoe_plots(hist,diagnostic,plots,prefix):
    fig,ax=plt.subplots(figsize=(7,4),dpi=200,layout='constrained')
    ax.stairs(hist[0],BINS,color='grey',fill=True,alpha=.5,linewidth=.7,label='Nominal spectrum')
    if diagnostic['available']:
        ax.stairs(hist[1],BINS,color='navy',linewidth=.8,label='A/E PASS (QC)')
        ax.stairs(hist[2],BINS,color='deepskyblue',linewidth=.8,label='A/E FAIL (QC)')
    ax.set(xlim=(20,125),yscale='log',ylim=(.5,None),xlabel='Energy (keV)',ylabel='Counts / 0.1 keV')
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15)
    save_plot(fig,plots/f'{prefix}_AoE_PASS_FAIL')
    h=diagnostic['counts']
    if h is not None and h.max()>0:
        fig,ax=plt.subplots(figsize=(7,4),dpi=200,layout='constrained')
        mesh=ax.pcolormesh(AOE_ENERGY_EDGES,diagnostic['edges'],np.ma.masked_less(h.T,1),
                           norm=LogNorm(vmin=1,vmax=max(2,h.max())),cmap='viridis',rasterized=True)
        ax.set(xlabel='Energy (keV)',ylabel=diagnostic['field'],xlim=(20,125))
        fig.colorbar(mesh,ax=ax,label='Events / bin')
        save_plot(fig,plots/f'{prefix}_AoE_energy_2D')


def fit_pair(counts,variance,detector):
    results=[]
    try:
        for region in ('60','100'):
            results.append(fit_am_peak(counts=counts,bins=BINS,region=region,
                sample='data' if variance is None else 'mc',variance=variance,
                detector=detector,plot=True))
        return tuple(results)
    except Exception:
        for result in results:
            if result.get('figure') is not None:plt.close(result['figure'])
        raise


def fit_plots(results,folder,prefix):
    # Save the original notebook's individual component/residual figures.
    for r in results:
        fig=r.get('figure')
        if fig is not None:save_plot(fig,folder/f'{prefix}_fit_{r["region"]}_components')
    # The original combined plot function is retained verbatim.
    with plt.ioff():fig,axes=plot_am_total_fits(*results,detector=prefix,log_scale=True)
    save_plot(fig,folder/f'{prefix}_fits_complete')


def interval_from_error(value,error,domain):
    low,high=value-error,value+error
    return {'available':bool(domain[0]<=low<=high<=domain[1]),'low':low,'high':high,
            'minus':error,'plus':error}


def load_hs6_reference(detector):
    reference=ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/'am_HS6_top_dlt'/detector
    hs6=json.loads((reference/'FCCD_DLF_results.json').read_text())['FCCD']
    exp6=json.loads((reference/'experimental_parameters.json').read_text())['OAm_fit']
    values=np.asarray([hs6['I6']['value'],hs6['mu6']['value'],exp6['value'],exp6['error']],dtype=float)
    if not np.isfinite(values).all() or min(values[0],values[2])<=0 or values[3]<0:
        raise ValueError('Invalid HS6 reference values/errors.')
    if 'I6_mu6_stat_covariance' not in hs6:raise ValueError('HS6 joint I6/mu6 covariance missing.')
    validate_covariance(hs6['I6_mu6_stat_covariance'],2)
    return reference,hs6,exp6


def calibrate_hs1(x,y,uy,observable,detector):
    reference,hs6,exp6=load_hs6_reference(detector)
    a6=float(hs6['I6']['value']);b6=float(hs6['mu6']['value']);r6=float(exp6['value'])
    r1=float(observable['value']);ur1=float(observable['error']);ur6=float(exp6['error'])
    model=lambda z,a,b:a*np.exp(-b*np.asarray(z))
    slope,intercept=np.polyfit(x,np.log(y),1)
    pars,cov=curve_fit(model,x,y,sigma=uy,absolute_sigma=True,p0=[np.exp(intercept),max(-slope,.001)],
                       bounds=([0,0],[np.inf,np.inf]),maxfev=50000)
    cov=validate_covariance(cov,2);a1,b1=pars
    c6=hs6.get('I6_mu6_stat_covariance')
    if c6 is None:raise ValueError('HS6 I6_mu6_stat_covariance missing: cannot propagate a6/b6 covariance.')
    c6=validate_covariance(c6,2)
    if min(r1,r6,a6,a1,b1)<=0:raise ValueError('Nonpositive calibration input.')
    L=CALIBRATION_REFERENCE_MM
    f=r1*a6/r6*np.exp(-(b6-b1)*L);a0=a1/f
    best=(np.log(a6/r6)-(b6-b1)*L)/b1
    C=np.zeros((6,6));C[0,0]=ur1**2;C[1,1]=ur6**2;C[2:4,2:4]=cov;C[4:6,4:6]=c6
    if not np.isfinite(C).all():raise ValueError('Nonfinite HS1/HS6 statistical covariance.')
    S=np.zeros((6,6));S[4,4]=float(hs6['I6'].get('syst_error',0))**2
    ub6=float(hs6['mu6'].get('syst_error',0))
    if ub6:
        scov=hs6.get('I6_mu6_syst_covariance')
        if scov is None:raise ValueError('Nonzero HS6 mu6 systematic requires its joint systematic covariance.')
        S[4:6,4:6]=validate_covariance(scov,2)
    gf=f*np.array([1/r1,-1/r6,0,L,1/a6,-L])
    ga0=a0*np.array([-1/r1,1/r6,1/a1,-L,-1/a6,L])
    gx=np.array([0,-1/(r6*b1),0,-(best-L)/b1,1/(a6*b1),-L/b1])
    error=lambda g,c:float(np.sqrt(max(0,g@c@g)))
    domain=(float(x.min()),float(x.max()))
    if not domain[0]<=best<=domain[1]:raise ValueError('Calibrated FCCD lies outside the MC scan. Expand FCCD_GRID.')
    us,uc=error(gx,C),error(gx,S)
    dataC=np.zeros_like(C);dataC[:2,:2]=C[:2,:2]
    result={'value':float(best),'uncorrelated':interval_from_error(best,us,domain),
            'correlated':interval_from_error(best,uc,domain),
            'total':interval_from_error(best,float(np.hypot(us,uc)),domain),
            'data_stat':interval_from_error(best,error(gx,dataC),domain),
            'I1':{'value':f,'stat_error':error(gf,C),'syst_error':error(gf,S)},
            'mu1':{'value':b1,'stat_error':float(np.sqrt(cov[1,1])),'units':'mm^-1'},
            'calibration':{'f':f,'f_stat_error':error(gf,C),'f_syst_error':error(gf,S),
                           'a0':a0,'a0_stat_error':error(ga0,C),'a0_syst_error':error(ga0,S),
                           'reference_length_mm':L,'formula':'f=R1*I6/R6*exp[-(mu6-b1)*L]; a0=a1/f'},
            'raw_MC_fit':{'a':a1,'b':b1,'covariance':cov},
            'HS6_reference':{'directory':str(reference),'R6':exp6,'I6':hs6['I6'],'mu6':hs6['mu6']},
            'chi_square':float(np.sum(((y-model(x,*pars))/uy)**2)),'ndof':len(x)-2,
            'systematics_percent':hs6.get('systematics_percent',{}),
            'error_propagation':'Joint first-order propagation, including shared R1 and a1 cancellations.'}
    # Calibrated y=a1*exp(-b1*x)/a0=f*exp(-b1*x).
    curve=lambda z:f*np.exp(-b1*np.asarray(z))
    def band(z,c):
        z=np.asarray(z,dtype=float)
        g=np.stack(np.broadcast_arrays(1/r1,-1/r6,0.,L-z,1/a6,-L),axis=-1)
        return curve(z)*np.sqrt(np.maximum(np.einsum('...i,ij,...j->...',g,c,g),0))
    mcC=C.copy();mcC[:2,:2]=0
    result['mc_stat']=interval_from_error(best,error(gx,mcC),domain)
    result['fit_covariance_stat_error']=error(gx,mcC)
    result['calibration']['f_total_error']=float(np.hypot(error(gf,C),error(gf,S)))
    result['calibration']['a0_total_error']=float(np.hypot(error(ga0,C),error(ga0,S)))
    return result,curve,lambda z:band(z,mcC),lambda z:band(z,S),a0


def generate_temporary_simulations(db, detector, run, temporary_directory):
    """REMAGE needs on-disk LH5. All geometry/output sidecars stay temporary."""
    import pygeomhades.core
    from pygeomtools import write_pygeom
    from remage import remage_run
    os.environ['HADES_METADATA']=str(ROOT/'hades-metadata')
    work = Path(temporary_directory)
    for name in BR:
        n=N_SIM_BY_PEAK[name]
        if not np.isfinite(n) or n<=0 or n!=int(n):
            raise ValueError(f'{name}: invalid primary count.')
        theta=THETA_MAX_DEG_BY_PEAK[name]
        if not np.isfinite(theta) or not 0<theta<=180:
            raise ValueError(f'{name}: invalid angular aperture.')
    # Use the same pixi executable directory as the running Python process.
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
    if shutil.which('remage-cpp') is None:
        raise RuntimeError('remage-cpp missing from the active environment. Run with pixi.')
    configuration=deepcopy(db.hardware.configuration[detector][CAMPAIGN][MEASURE][run])
    gdml_file=work/f'{detector}_{MEASURE}_{run}.gdml'
    previous=Path.cwd()
    try:
        os.chdir(work)
        reg=pygeomhades.core.construct(configuration)
        write_pygeom(reg,str(gdml_file))
        for name,energy in PEAK_ENERGIES_KEV.items():
            theta=float(THETA_MAX_DEG_BY_PEAK[name])
            output_file=work/f'{detector}_{MEASURE}_{run}_{name}.lh5'
            macro=[
                '/RMG/Manager/Logging/LogLevel summary',
                '/RMG/Processes/HadronicPhysics Shielding',
                f'/RMG/Geometry/RegisterDetector Germanium {detector} 1',
                '/RMG/Output/NtupleUseVolumeName true',
                '/RMG/Output/NtuplePerDetector false',
                '/run/initialize',
                '/RMG/Generator/Confine Volume',
                "/RMG/Generator/Confinement/Physical/AddVolume source_active",
                '/RMG/Generator/Select GPS',
                '/gps/particle gamma','/gps/number 1','/gps/ene/type Mono',
                f'/gps/ene/mono {energy:g} keV',
                '/gps/ang/type iso','/gps/ang/mintheta 0 deg',
                f'/gps/ang/maxtheta {theta:g} deg',
                '/gps/ang/minphi 0 deg','/gps/ang/maxphi 360 deg',
                f'/run/beamOn {int(N_SIM_BY_PEAK[name])}',
            ]
            print(f'Generate {detector}/{name}: {N_SIM_BY_PEAK[name]:,} primaries, theta={theta:g} deg (temporary LH5)',flush=True)
            remage_run(macros=macro,gdml_files=str(gdml_file),output=str(output_file),overwrite_output=True)
            if not output_file.is_file():raise RuntimeError(f'No LH5 output for {name}')
            SIMULATION_FILES[name]=output_file
    finally:
        os.chdir(previous)


def simulate_spectra(detector, run, pairs, live, sigma, cache):
    """Read one MC file at a time; same Gaussian draws across all parameter pairs."""
    files = [SIMULATION_FILES[name] for name in BR]
    for file in files:
        if not file.is_file(): raise FileNotFoundError(file)
    counts=np.zeros((len(pairs),len(BINS)-1)); variance=np.zeros_like(counts)
    generation={}
    for (name,br),file in zip(BR.items(),files):
        obj=lh5.read('number_of_simulated_events',str(file))
        if isinstance(obj,tuple):obj=obj[0]
        n=int(obj.value)
        if n<=0:raise ValueError(f'Invalid simulated event count: {file}')
        theta=float(THETA_MAX_DEG_BY_PEAK[name]); weight=ACTIVITY*live*br*(1-np.cos(np.deg2rad(theta)))/2/n
        generation[name]={'temporary_file_name':file.name,'N_sim':n,'theta_max_deg':theta,
                          'angle_source':'generated in this execution', 'requested_primaries':N_SIM_BY_PEAK[name],'weight':weight}
        print(f'MC {name}: {n:,} primaries, {len(pairs)} parameter pairs',flush=True)
        data=lh5.read_as('stp/germanium',str(file),'ak')
        distance=data.dist_to_surf*1000.
        deposited=ak.to_numpy(ak.sum(data.edep,axis=-1))
        # Reset per line so adding/reordering pairs does not change smearing.
        random=np.random.default_rng(123+list(BR).index(name)).standard_normal(deposited.size)
        for index,(fccd,dlf) in enumerate(pairs):
            if fccd==0: collected=deposited
            else:
                active=functions.piecewise_linear_activeness(distance,fccd_in_mm=float(fccd),dlf=float(dlf))
                collected=ak.to_numpy(ak.sum(data.edep*active,axis=-1));del active
            valid=np.isfinite(deposited)&(deposited>0)&np.isfinite(collected)&(collected>0)
            energy=collected[valid]
            hist=np.histogram(energy+sigma(energy)*random[valid],bins=BINS)[0]
            counts[index]+=hist*weight;variance[index]+=hist*weight**2
        del data,distance,deposited,random
    return counts,variance,generation


def _run_analysis(detector, temporary_directory, run_key, calibration_path):
    global extract_sigma, BACKGROUND_INPUT_FIELD
    out=ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/MEASURE/detector
    out.mkdir(parents=True,exist_ok=True)
    plots=out/'plots';plots.mkdir(exist_ok=True)
    cache=out/'cache';cache.mkdir(exist_ok=True)
    status={'status':'running','detector':detector,'version':VERSION,'campaign':CAMPAIGN,'measure':MEASURE}
    write_json(out/'status.json',status)
    write_json(out/'analysis_settings.json', {
        'activity_Bq':ACTIVITY,'branching_ratios':BR,'theta_max_deg_by_peak':THETA_MAX_DEG_BY_PEAK,
        'N_sim_by_peak':N_SIM_BY_PEAK,'simulation_storage':'temporary only; removed at exit',
        'FCCD_grid_mm':FCCD_GRID,'DLF_grid':DLF_GRID,'FCCD_scan_fixed_DLF':1.,
        'SP_window_keV':SP_WINDOW,'SP_sideband_keV':SP_SIDE,
        'N60_counting_sigma_multiplier':3.5,'MC_seed':123,'source_extra_energy_calibration':False,'background_nominal_QC':False,
        'AoE_population_QC':AOE_APPLY_QC,'calibration_reference_length_mm':CALIBRATION_REFERENCE_MM,
        'systematics_percent':TABLE_SYSTEMATICS,
        'AoE_included_in_DLF_uncertainty':False})
    try:
        db=dbetto.TextDB(str(ROOT/'hades-metadata'))
        measurement,background=select_runs(db,detector,run_key)
        run,card,live,files=measurement
        background_available = background is not None
        if background_available:
            br,_,blive,bfiles=background
            alpha=live/blive
        else:
            br=blive=alpha=None
            bfiles=[]
        extract_sigma,res=load_resolution(out,detector)
        coefficients=None
        if background_available:
            if calibration_path is None:
                calibration_path=find_background_calibration(out,detector,br)
            coefficients,BACKGROUND_INPUT_FIELD,cal=load_saved_background_calibration(calibration_path,detector,br,out)
        provenance={'detector':detector,'run':run,'background_run':br,'background_available':background_available,'card':card,'alpha':alpha,
            'data_live_time_s':live,'background_live_time_s':blive,
            'qc':'Source QC; background nominal WITHOUT QC; A/E categories use configured QC',
            'calibration_file':str(out/'calibration.json'),'resolution_file':str(out/'energy_resolution.json')}
        # Only background receives the additional saved polynomial calibration.
        data,ae_data=histograms(files,None,cache/f'data_{run}.npz')
        aoe_plots(data,ae_data,plots,'experimental')
        if background_available:
            bkg,ae_bkg=histograms(bfiles,coefficients,cache/f'background_{br}.npz',background=True)
            aoe_plots(bkg,ae_bkg,plots,'background')
            fig,ax=plt.subplots(figsize=(7,4),dpi=200,layout='constrained')
            ax.stairs(data[0],BINS,color='grey',fill=True,alpha=.5,label='data')
            ax.stairs(alpha*bkg[0],BINS,color='navy',label='bkg')
            ax.set(xlim=(20,85),yscale='log',xlabel='Energy (keV)',ylabel='Counts / 0.1 keV')
            ax.legend(frameon=False,fontsize=8)
            save_plot(fig,plots/'experimental_background_spectrum')
            net=[d-alpha*b for d,b in zip(data,bkg)]
            variances=[d+alpha**2*b for d,b in zip(data,bkg)]
        # Photopic fits on the source spectrum, continuum modeled in the fit, as in notebook.
        r60,r100=fit_pair(data[0],None,detector)
        fits=peak_observable(r60,r100)
        write_json(out/'experimental_peak_fit_parameters.json', {
            region: {key:r.get(key) for key in ('parameter_names','parameters','errors',
                'covariance','area_indices','sigmas','chi_square','ndof','p_value','at_bounds','active_mask')}
            for region,r in [('60',r60),('100',r100)]})
        fit_plots((r60,r100),plots,'experimental')
        if background_available:
            nominal=counting(net[0],variances[0])
            R=nominal['SP_N60_counting']['value'];uR=nominal['SP_N60_counting']['error']
            aoe_diagnostic=evaluate_aoe_diagnostic(R,net[2],variances[2],net[1],variances[1])
            with_aoe=aoe_diagnostic['with_AoE']
            aoe_shift=aoe_diagnostic['shift']
            exp={**provenance,**fits,**nominal,'with_AoE':with_aoe,
                'AoE_shift':aoe_shift,'AoE_relative_shift_percent':aoe_diagnostic['relative_shift_percent'],
                'AoE_diagnostic':aoe_diagnostic,
                'photopic_fit_selection':'QC source spectrum; external background not subtracted; fitted continuum removed',
                'counting_selection':'QC source minus alpha*background WITHOUT QC',
                'uncertainty_assumptions':'Poisson independent windows, exact live times and fixed calibration/resolution'}
        else:
            no_background_reason = (
                'No background run with matching card_interface and available files '
                f'for {detector}/{CAMPAIGN}. FCCD fitted on the QC source spectrum; '
                'background-subtracted counting and DLF not evaluated.'
            )
            exp={**provenance,**fits,
                'SP_net':None,'N60_counting':None,'SP_N60_counting':None,
                'with_AoE':None,'AoE_shift':None,'AoE_relative_shift_percent':None,
                'AoE_diagnostic':{
                    'included_in_DLF_uncertainty':False,
                    'status':'unavailable','reason':no_background_reason},
                'photopic_fit_selection':'QC source spectrum; fitted continuum removed',
                'counting_status':'unavailable','counting_reason':no_background_reason}
        write_json(out/'experimental_parameters.json',exp)
        load_hs6_reference(detector)  # Fail before REMAGE if detector calibration is missing.
        generate_temporary_simulations(db, detector, run, temporary_directory)
        # FCCD scan, DLF=1.
        pairs=[(float(f),1.) for f in FCCD_GRID]
        mc,vmc,generation=simulate_spectra(detector,run,pairs,live,extract_sigma,cache/'fccd_scan.npz')
        rows=[];fit_warnings=[]
        for i,f in enumerate(FCCD_GRID):
            try:
                p60,p100=fit_pair(mc[i],vmc[i],detector)
                obs=peak_observable(p60,p100)
                if p60.get('at_bounds') or p100.get('at_bounds'):
                    fit_warnings.append({'FCCD_mm':f,'message':'Peak fit at bounds; inspect components.'})
                fit_plots((p60,p100),plots,f'MC_FCCD_{i:03d}_{f:.4f}')
                row={'FCCD_mm':f,**obs['OAm_fit'],'N60':obs['N60_fit'],'N99_plus_N103':obs['N99_plus_N103_fit']}
                rows.append(row)
            except (ValueError,RuntimeError) as exc:
                fit_warnings.append({'FCCD_mm':f,'error':str(exc)})
                plt.close('all')
        write_json(out/'mc_fccd_points.json',rows)
        valid=[r for r in rows if np.isfinite([r['value'],r['error']]).all() and r['value']>0 and r['error']>0]
        if len(valid)<3:raise ValueError('Fewer than three valid FCCD peak ratios.')
        x=np.array([r['FCCD_mm'] for r in valid]);y=np.array([r['value'] for r in valid]);uy=np.array([r['error'] for r in valid])
        fccd,curve,mc_error,corr_error,a0=calibrate_hs1(x,y,uy,fits['OAm_fit'],detector)
        response_plot(x,y/a0,uy/abs(a0),curve,fccd,fits['OAm_fit']['value'],fits['OAm_fit']['error'],mc_error,corr_error,corr_error,plots/'FCCD_fit','FCCD (mm)',run=run)
        rel=np.sqrt(sum(v*v for v in DLF_DIRECT_SYSTEMATICS_PERCENT.values()))/100
        result={**provenance,'FCCD':fccd,'DLF':{'status':'pending'},'generation':generation,'fit_warnings':fit_warnings}
        if not background_available:
            result['DLF']={
                'status':'unavailable','value':None,'reason':no_background_reason,
                'correlated':{'available':False,'minus':None,'plus':None},
                'uncorrelated':{'available':False,'minus':None,'plus':None},
                'total':{'available':False,'minus':None,'plus':None}}
            write_json(out/'FCCD_DLF_results.json',result)
            write_json(out/'fit_warnings.json',fit_warnings)
            status.update(status='completed_fccd_only',run=run,background_run=None,
                          output=str(out),reason=no_background_reason)
            print(f'Completed FCCD only: {out}\nFCCD={fccd["value"]:.6g} mm; '
                  'DLF unavailable: no compatible background.',flush=True)
            return
        write_json(out/'FCCD_DLF_results.json',result)
        # Rebuild DLF response at FCCD_best and its separate corr/uncorr endpoints.
        f0=fccd['value'];depths=[f0];depth_index={}
        missing=[]
        for kind in ('correlated','uncorrelated'):
            iv=fccd[kind]
            if iv['available']:
                for side in ('low','high'):
                    depths.append(iv[side]);depth_index[(kind,side)]=len(depths)-1
            else:missing.append('Fixed FCCD '+kind)
        pairs=[(float(f),float(d)) for f in depths for d in DLF_GRID]
        mc,vmc,_=simulate_spectra(detector,run,pairs,live,extract_sigma,cache/'dlf_scan.npz')
        values=np.empty((len(depths),len(DLF_GRID)));errors=np.empty_like(values)
        for i in range(len(depths)):
            for j in range(len(DLF_GRID)):
                r=counting(mc[i*len(DLF_GRID)+j],vmc[i*len(DLF_GRID)+j])['SP_N60_counting']
                values[i,j]=r['value'];errors[i,j]=r['error']
        splines=[CubicSpline(DLF_GRID,v,bc_type='natural',extrapolate=False) for v in values]
        c=splines[0];domain=(0.,1.);best=unique_root(c,R,domain)
        if np.any(c(np.linspace(0,1,2001))<=0):raise ValueError('Nonpositive interpolated DLF observable.')
        def fixed_fccd_error(z,kind,side):
            if 'Fixed FCCD '+kind in missing:return np.zeros_like(np.asarray(z,dtype=float))
            variants=np.array([c(z),splines[depth_index[(kind,'low')]](z),splines[depth_index[(kind,'high')]](z)])
            return c(z)-variants.min(axis=0) if side=='minus' else variants.max(axis=0)-c(z)
        # A/E comparison is saved as a diagnostic only; excluded from all bands.
        stat=lambda z:c(z)*np.interp(z,DLF_GRID,errors[0]/values[0])
        corr_minus=lambda z:np.hypot(rel*c(z),fixed_fccd_error(z,'correlated','minus'))
        corr_plus=lambda z:np.hypot(rel*c(z),fixed_fccd_error(z,'correlated','plus'))
        unc_minus=lambda z:fixed_fccd_error(z,'uncorrelated','minus')
        unc_plus=lambda z:fixed_fccd_error(z,'uncorrelated','plus')
        dlf=estimate(c,domain,R,uR,stat,corr_minus,corr_plus,unc_minus,unc_plus)
        dlf['method']='Natural cubic interpolation of MC counting SP/N60; no extrapolation'
        dlf['fixed_FCCD_mm']=f0
        dlf['systematics']={'correlated':TABLE_SYSTEMATICS,
            'Fixed FCCD':{'method':'Recomputed MC responses at separate correlated/uncorrelated FCCD endpoints',
                'depths_mm':depths,'classification':'Inherited from FCCD components'}}
        dlf['diagnostics']={'A/E selection':aoe_diagnostic}
        dlf['missing_components']=missing
        if missing:
            dlf['partial_total']=dlf['total']
            dlf['total']={'available':False,'minus':None,'plus':None,'reason':'Missing propagated FCCD components: '+', '.join(missing)}
        dlf['MC_points']={'DLF':DLF_GRID,'ratio':values[0],'error':errors[0]}
        dlf['FCCDs_varied_mm']=depths
        response_plot(DLF_GRID,values[0],errors[0],c,dlf,R,uR,stat,corr_minus,corr_plus,
                      plots/'DLF_fit','DLF',run=run,unc_minus=unc_minus,unc_plus=unc_plus)
        result['DLF']=dlf
        result['uncertainty_method']='Band intersections as in notebook; envelopes are not automatically joint 68% confidence intervals.'
        result['limitations']=[
            'MC scan points reuse the same events. Their full cross-point covariance is not propagated; exponential parameter covariance uses diagonal MC errors.',
            'Pointwise MC statistical bands interpolate relative node errors, as in notebook.',
            'Setup percentages adopted from reference; transfer to SP/N60 is an assumption, not re-evaluated.',
            'Fixed-FCCD and direct DLF systematic components are combined in quadrature; shared nuisance correlations and same-data cross-observable correlations are not modeled.',
            'A/E shift is recorded for diagnostics only and excluded from DLF uncertainties pending cut validation.',
            'Calibration, energy resolution and live times treated as fixed; no additional uncertainty assigned.',
            'MC generated during this run using the configured per-line primary counts and angular apertures.',
            'Additional saved calibration applies only to background; background nominal has no QC.',
        ]+AUDIT
        write_json(out/'FCCD_DLF_results.json',result)
        write_json(out/'fit_warnings.json',fit_warnings)
        write_json(out/'uncertainty_notes.json',result.get('limitations',[]))
        status.update(status='completed',run=run,background_run=br,output=str(out))
        print(f'Completed: {out}\nFCCD={fccd["value"]:.6g} mm, DLF={dlf["value"]:.6g}',flush=True)
    except Exception as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:write_json(out/'status.json',status)


def load_saved_background_calibration(path,detector,run,out):
    path=Path(path)
    raw=json.loads(path.read_text()) if path.suffix.lower()=='.json' else yaml.safe_load(path.read_text())
    if not isinstance(raw,dict):raise ValueError('Calibration must be a mapping of coefficients and input_field.')
    # Explicit polynomial convention: E_cal=c0+c1*E_input+c2*E_input**2.
    if 'coefficients' in raw:coeff=raw['coefficients']
    elif all(k in raw for k in ('a0','a1','a2')):coeff=[raw[k] for k in ('a0','a1','a2')]
    else:raise ValueError('Saved calibration must contain coefficients=[c0,c1,c2] or a0,a1,a2. An energy .npy alone cannot calibrate A/E-aligned events.')
    coeff=np.asarray(coeff,dtype=float)
    if coeff.shape!=(3,) or not np.isfinite(coeff).all():raise ValueError('Invalid quadratic coefficients.')
    for key,value in [('detector',detector),('run',run)]:
        if key in raw and raw[key]!=value:raise ValueError(f'Background calibration {key} mismatch.')
    input_field=raw.get('input_field',raw.get('energy_field'))
    if input_field is None:raise ValueError('Specify input_field or energy_field in saved calibration.')
    input_field=str(input_field).removeprefix('hit/')
    record={**raw,'target':'background','detector':detector,'run':run,'source':str(path.resolve()),
            'coefficients':coeff,'input_field':input_field,'nominal_background_QC':False}
    write_json(out/'calibration.json',record)
    return coeff,input_field,record


def run_analysis(detector,run_key='run0003',calibration_path=None):
    SIMULATION_FILES.clear()
    AUDIT.clear()
    try:
        with tempfile.TemporaryDirectory(prefix=f'HS1_{detector}_') as temporary_directory:
            _run_analysis(detector,temporary_directory,run_key,calibration_path)
    finally:SIMULATION_FILES.clear()



def find_background_calibration(out,detector,run):
    cached=out/'calibration.json'
    if cached.is_file():return cached
    candidates=[]
    for folder in ('background_calibration_single_file','background_calibration_HS6','background_calibration'):
        location=ROOT/folder/VERSION/CAMPAIGN/detector/run
        candidates.extend(sorted(location.glob('*calibration*.json')))
    if len(candidates)==1:return candidates[0]
    raise FileNotFoundError('Saved background calibration not uniquely identified. '
        'Use --background-calibration /absolute/path/to/the_saved_calibration.json. '
        f'Candidates: {[str(p) for p in candidates]}. No fit is re-run.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='HS1 analysis; background only uses an additional saved energy calibration.')
    parser.add_argument('detector',nargs='?')
    parser.add_argument('-d','--detector',dest='detector_flag')
    parser.add_argument('--run',default='run0003')
    parser.add_argument('--background-calibration',type=Path,help='Saved JSON/YAML coefficient file; never applied to source data.')
    args=parser.parse_args();detector=args.detector_flag or args.detector
    if not detector or not re.fullmatch(r'[A-Za-z0-9]+',detector):parser.error('Provide a valid detector ID.')
    if not re.fullmatch(r'run[0-9]+',args.run):parser.error('Invalid run.')
    run_analysis(detector,args.run,args.background_calibration)
