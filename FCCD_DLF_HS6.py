#!/usr/bin/env python3
"""HS6 analysis with fresh REMAGE generation and temporary GDML/LH5 outputs.
Run: pixi run python analyze_HS6.py V07298B
"""
import argparse
import os
import sys
import shutil
import tempfile
from copy import deepcopy
import builtins
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from remage import remage_run
import pygeomhades.core
from pygeomtools import write_pygeom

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
        Tre gaussiane (53, 57, 59.5 keV) + coda sinistra a 59.5 keV
        + un solo step a 59.5 keV + fondo.
        Gaussiana, coda e step condividono la sigma libera.

    100 keV, data:
        Tre gaussiane (99, 101, 103 keV), ciascuna con sigma libera,
        + due step di uguale altezza + fondo.

    100 keV, MC:
        Due gaussiane (99, 103 keV), ciascuna con sigma libera,
        + un solo step a 99 keV + fondo lineare (B100, L100).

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
    '''
    centers = (bins[:-1] + bins[1:]) / 2
    mask_check = centers <= 61
    
    if (
        not np.isfinite(counts[mask_check]).all()
        or np.any(counts[mask_check] < 0)
    ):
        raise ValueError(
            "Servono conteggi finiti e non negativi fino a 125 keV."
        )'''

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
            (52.0, 62)
            if region == "60"
            else (97, 105)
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
        sigma57 = initial_sigma(57.0)
        sigma53 = initial_sigma(53.5)

        # Mantiene gli indici dei parametri originali; aggiunge i nuovi picchi.
        names = [
            "N60", "mu60", "sigma60",
            "N60_tail", "tau60", "B60", "S60",
            "N57", "mu57", "sigma57",
            "N53", "mu53", "sigma53",
        ]

        area = area_guess(59.5, sigma60)
        p0 = [
            area, 59.5, sigma60,
            area * 0.1, 1.0, background_guess, 0.5,
            area_guess(57.0, sigma57), 57.0, sigma57,
            area_guess(53.0, sigma53), 53.0, sigma53,
        ]

        limits = [
            (0, None), (58.8, 60.3), (1e-6, None),
            (0, None), (0.02, 10), (0, None), (0, None),
            (0, None), (56.5, 57.5), (1e-6, None),
            (0, None), (52.5, 56.0), (1e-6, None),
        ]

        def density(x, p):
            x = np.asarray(x, dtype=float)
            (
                n, mu, sigma, nt, tau, bg, step,
                n57, m57, s57, n53, m53, s53,
            ) = p

            out = {
                "gaussian_60": n * pgf.gaussian.get_pdf(x, mu, sigma),
                "gaussian_57": n57 * pgf.gaussian.get_pdf(x, m57, s57),
                "gaussian_53": n53 * pgf.gaussian.get_pdf(x, m53, s53),
                "tail": nt * pgf.exgauss.get_pdf(x, mu, sigma, tau),
                "step_60": step_density(x, mu, sigma, bg, step),
                "background": np.full_like(x, bg),
            }
            out["total"] = builtins.sum(out.values())
            return out

        def model(
            x,
            N60, mu60, sigma60,
            N60_tail, tau60, B60, S60,
            N57, mu57, sigma57,
            N53, mu53, sigma53,
        ):
            return width * density(
                x,
                (
                    N60, mu60, sigma60,
                    N60_tail, tau60, B60, S60,
                    N57, mu57, sigma57,
                    N53, mu53, sigma53,
                ),
            )["total"]

        area_indices = {"60": 0, "57": 7, "53": 10}
        sigma_indices = {"60": 2, "57": 9, "53": 12}
        sigma_energies = {"60": 59.5, "57": 57.0, "53": 53.0}


    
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
            (0, None), (98.0, 99.5), (1e-6, None),
            (0, None), (102.0, 104.5), (1e-6, None),
            (0, None), (99.5, 102.0), (1e-6, None),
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
            "B100", "S100", "L100",
        ]

        p0 = [
            area_guess(99.0, sigma99), 99.0, sigma99,
            area_guess(103.0, sigma103), 103.0, sigma103,
            18.0, 0.05, 240.0,  # B100, S100, L100
        ]

        limits = [
            (0, None), (98, 100), (1e-6, None),
            (0, None), (102, 104), (1e-6, None),
            (0, None), (0, None), (0, None),
        ]

        def density(x, p):
            x = np.asarray(x, dtype=float)

            (
                n99, m99, s99,
                n103, m103, s103,
                bg, step, left_bg,
            ) = p

            out = {
                "gaussian_99": (
                    n99 * pgf.gaussian.get_pdf(x, m99, s99)
                ),
                "gaussian_103": (
                    n103 * pgf.gaussian.get_pdf(x, m103, s103)
                ),
                "step_99": step_density(
                    x, m99, s99, bg, step
                ),
                # Fondo lineare: L100 al bordo sinistro, B100 al destro.
                # Entrambi non negativi: retta non negativa nella ROI.
                "background": (
                    left_bg * (edges[-1] - x) / (edges[-1] - edges[0])
                    + bg * (x - edges[0]) / (edges[-1] - edges[0])
                ),
            }

            out["total"] = builtins.sum(out.values())
            return out

        def model(
            x,
            N99, mu99, sigma99,
            N103, mu103, sigma103,
            B100, S100, L100,
        ):
            return width * density(
                x,
                (
                    N99, mu99, sigma99,
                    N103, mu103, sigma103,
                    B100, S100, L100,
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

    if region == "100" and sample == "mc":
        index_l = names.index("L100")
        left_value = parameters[index_l]
        span = edges[-1] - edges[0]

        # Livelli della sola retta ai bordi della finestra.
        g_left = np.zeros(n_parameters)
        g_left[index_l] = 1.0
        background_levels = {
            "linear_right_edge": {
                "value": b_value,
                "error": derived_error(gradient_right),
            },
            "linear_left_edge": {
                "value": left_value,
                "error": derived_error(g_left),
            },
            "step_height": {
                "value": b_value * s_value,
                "error": derived_error(gradient_step),
            },
        }
        slope_gradient = (gradient_right - g_left) / span
        linear_background = {
            "left_energy_keV": edges[0],
            "right_energy_keV": edges[-1],
            "slope": (b_value - left_value) / span,
            "slope_error": derived_error(slope_gradient),
            "slope_units": "counts/keV^2",
        }
    else:
        linear_background = None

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
        "linear_background": linear_background,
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
        #"p_value": p_value,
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
    #print(f"p-value = {p_value:.4g}")

    if result["at_bounds"]:
        for name, value, (lower, upper), status in zip(
            names, parameters, limits, active_mask
        ):
            if status == 0:
                continue
    
            side, bound = ("inferiore", lower) if status < 0 else ("superiore", upper)
    
            print(
                f"Vicino al limite {side}: {name} = {value:.10g} "
                f"(limite {bound:.10g}, distanza {abs(value - bound):.3g})"
            )

        for i, status in enumerate(active_mask):
            if status == 0:
                continue
        
            lower, upper = limits[i]
            side, bound = ("inferiore", lower) if status < 0 else ("superiore", upper)
        
            print(
                f"Attenzione: {names[i]} = {parameters[i]:.10g} "
                f"vicino al limite {side} ({bound:g}); "
                f"distanza = {abs(parameters[i] - bound):.3g}"
            )

    # ========================================================
    # OPTIONAL PLOT
    # Mantiene il plot originale di ciascuna regione.
    if region == "60":
        if plot:
            fig, (ax, ax_res) = plt.subplots(
                2,
                1,
                figsize=(4, 4),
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
                "gaussian_57": ("Gaussian 57 keV", "purple", "--"),
                "gaussian_53": ("Gaussian 53 keV", "teal", "--"),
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

            for key in ["total"] + [
                key for key in smooth if key != "total"
            ]:
                label, color, linestyle = styles[key]
                curve = smooth[key] * width

                if log_scale:
                    curve = np.where(curve > 0, curve, np.nan)

                ax.plot(
                    x,
                    curve,
                    color=color,
                    linestyle=linestyle,
                    linewidth=0.9,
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

                    ax.set_ylim(10, ymax * 3)
        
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

    else:
        if plot:
            fig, (ax, ax_res) = plt.subplots(
                2,
                1,
                figsize=(8, 4),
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

            if region == "100" and sample == "mc":
                styles["background"] = ("Linear background", "gray", "--")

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
                            + smooth.get("step_103", 0.0)
                            + smooth["step_99"]
                        )
                        label = (
                            "Step at 99 keV + linear background"
                            if sample == "mc"
                            else "Step at 99 keV + underlying continuum"
                        )
        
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
            '''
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
            )'''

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

# ----------------------- runtime and workflow -----------------------
VERSION = 'v1.2.1'
CAMPAIGN = 'c1'
MEASURE = 'am_HS6_top_dlt'
ROOT = Path('/global/cfs/cdirs/m2676/users/ritaferi/HADES_DATA')
PROD = Path('/global/cfs/cdirs/m2676/data/teststands/hades/prodenv/ref') / VERSION / 'generated'
BR = {'gamma_59p9keV': .3592, 'gamma_99keV': 2.03e-4,
      'gamma_103keV': 1.95e-4, 'gamma_123p1keV': 1e-5,
      'gamma_125p3keV': 4.08e-5, 'gamma_208p1keV': 7.91e-6,
      'gamma_335p4keV': 4.96e-6, 'gamma_662p4keV': 3.64e-6}
# User-adjustable generation statistics per line (number of primary gammas).
N_SIM_BY_PEAK = {
    'gamma_59p9keV': 50_000_000,
    'gamma_99keV': 50_000_000,
    'gamma_103keV': 50_000_000,
    'gamma_123p1keV': 10_000_000,
    'gamma_125p3keV': 10_000_000,
    'gamma_208p1keV': 10_000_000,
    'gamma_335p4keV': 10_000_000,
    'gamma_662p4keV': 10_000_000,
}
PEAK_ENERGIES_KEV = {
    'gamma_59p9keV':59.5, 'gamma_99keV':99.0, 'gamma_103keV':103.0,
    'gamma_123p1keV':123.1, 'gamma_125p3keV':125.3,
    'gamma_208p1keV':208.1, 'gamma_335p4keV':335.4, 'gamma_662p4keV':662.4,
}
THETA_MAX_DEG_BY_PEAK = {name:90.0 for name in BR}
SIMULATION_FILES = {}


TABLE_SYSTEMATICS = {'Gamma line probability': 1.81, 'Geant4': 2.,
    'Source thickness': .01, 'Source material': .01,
    'Cryostat thickness': .37, 'Wrap thickness': .03, 'Wrap material': .01}
BINS = np.linspace(-70, 3000, 30701)
FCCD_GRID = np.linspace(0, 2, 50)
DLF_GRID = np.linspace(0, 1, 21)
ACTIVITY = 396e3
SP_WINDOW = (35., 40.)
SP_SIDE = (77., 82.)
SP_FALLBACK_SCALE = 0.732
AUDIT = []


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


def pair_runs(db, detector):
    """Prefer the first same-card pair; use the SP sideband fallback otherwise."""
    config = db.hardware.configuration[detector][CAMPAIGN]
    def available(measure):
        found = []
        try:
            runs = config[measure]
        except (KeyError, FileNotFoundError):
            if measure != 'bkg':
                raise
            print(f'{detector}: no background metadata for {CAMPAIGN}.', flush=True)
            return found
        for run in sorted(runs):
            if not (run.startswith('run') and run[3:].isdigit()):
                continue
            meta = runs[run]
            tag = f'r{int(run[3:]):03d}'
            files = sorted((PROD/'tier/hit'/detector/CAMPAIGN/measure).glob(
                f'char_data-{detector}-{measure}-{tag}-*-tier_hit.lh5'))
            if files:
                live = float(meta['run_live_time_in_s'])
                if not np.isfinite(live) or live <= 0:
                    raise ValueError(f'Invalid live time: {run}')
                found.append((run, meta['daq_settings']['flashcam']['card_interface'], live, files))
        return found
    measurements = available(MEASURE)
    if not measurements:
        raise ValueError(f'{detector}: no measurement run with available files.')
    backgrounds = available('bkg')
    for measurement in measurements:
        for background in backgrounds:
            if measurement[1] and measurement[1] == background[1]:
                return measurement, background
    print(f'{detector}: no same-card background with available files; '
          f'using {measurements[0][0]} and the {SP_FALLBACK_SCALE:g} sideband fallback for DLF.', flush=True)
    return measurements[0], None


def prepare_parameters(out, detector, run):
    """Load calibration; read resolution exactly as in the original HS6 notebook."""
    cal_path, res_path = out/'calibration.json', out/'energy_resolution.json'
    if not cal_path.is_file():
        source = ROOT/'HS6_calibration'/VERSION/CAMPAIGN/'HS6_calibration_parameters.json'
        raw = json.loads(source.read_text())[detector][MEASURE][run]
        write_json(cal_path, {'coefficients': [raw['a0'], raw['a1'], raw['a2']],
            'source': str(source), 'run': run, 'input_field': 'cuspEmax_ctc_cal'})
    cal = json.loads(cal_path.read_text())
    if cal.get('run', run) != run: raise ValueError('Saved calibration belongs to a different run.')
    coefficients = np.asarray(cal['coefficients'], dtype=float)
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
        raise ValueError('Invalid quadratic calibration coefficients.')
    # Match notebook cell 26: first HS1 lateral YAML in sorted order.
    # The JSON records this selection; it must never override the YAML source.
    folder = PROD/'par/hit'/detector/CAMPAIGN/'am_HS1_lat_dlt'
    files_par = sorted(folder.glob('*.yaml'))
    if not files_par:
        raise FileNotFoundError(f'No resolution metadata found: {folder}/*.yaml')
    source = files_par[0]
    raw = yaml.safe_load(source.read_text())
    pars = raw['results']['ecal']['cuspEmax_ctc_cal']['eres_quadratic']['parameters']
    pars = {key: float(pars[key]) for key in ('a', 'b', 'c')}
    resolution = {
        'model': 'FWHM=sqrt(a+b*E+c*E^2)',
        'parameters': pars,
        'source': str(source),
        'selection': 'First sorted am_HS1_lat_dlt YAML, as in the original notebook',
        'legacy_HS1_fallback': False,
    }
    write_json(res_path, resolution)
    print(f'Energy resolution (notebook source): {source}', flush=True)
    print(f'Resolution parameters: {pars}', flush=True)
    AUDIT.append('Energy resolution taken from HS1 lateral metadata, as in notebook; transfer to HS6 is an assumption.')
    p = resolution['parameters']
    def sigma(energy):
        energy = np.asarray(energy, dtype=float)
        variance = p['a'] + p['b']*energy + p['c']*energy**2
        if np.any(~np.isfinite(variance)) or np.any(variance <= 0):
            raise ValueError('Nonpositive energy-resolution expression.')
        return np.sqrt(variance)/2.355
    return coefficients, sigma, cal, resolution


def histograms(files, coefficients, cache):
    """Read each data file once; all categories use identical QC and calibration."""
    signature = json.dumps({'files': [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in files],
        'coefficients': None if coefficients is None else list(coefficients),
        'qc': '~is_discharge & is_valid_cal', 'aoe': 'AoE_Low_Cut', 'schema': 1}, sort_keys=True)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as c:
            if c['signature'].item() == signature and np.array_equal(c['bins'], BINS):
                return tuple(c[k].copy() for k in ('all','pass','fail'))
    counts = np.zeros((3,len(BINS)-1), dtype=np.int64)
    for index, file in enumerate(files):
        print(f'Read HIT {index+1}/{len(files)}: {file.name}', flush=True)
        hit = lh5.read('hit', str(file))
        energy = np.asarray(hit['cuspEmax_ctc_cal'].nda, dtype=float)
        flags = [np.asarray(hit[k].nda) for k in ('is_discharge','is_valid_cal','AoE_Low_Cut')]
        if any(f.shape != energy.shape or not np.isin(f,[0,1]).all() for f in flags):
            raise ValueError(f'Invalid or misaligned event flags: {file}')
        discharge, valid, passed = [f.astype(bool) for f in flags]
        if coefficients is not None: energy = np.polynomial.polynomial.polyval(energy, coefficients)
        qc = np.isfinite(energy) & ~discharge & valid
        for i, mask in enumerate((qc, qc & passed, qc & ~passed)):
            counts[i] += np.histogram(energy[mask], bins=BINS)[0]
    np.savez_compressed(cache, bins=BINS, signature=signature,
                        **dict(zip(('all','pass','fail'), counts)))
    return tuple(counts)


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


def window_integral(counts, variance, window):
    """Integrate counts and variances in one half-open energy window."""
    centers = (BINS[:-1] + BINS[1:]) / 2
    lo, hi = window
    selected = (centers >= lo) & (centers < hi)
    if not selected.any():
        raise ValueError(f'Empty counting window: {window}')
    return {
        'value': float(np.sum(counts[selected])),
        'error': float(np.sqrt(np.sum(variance[selected]))),
        'window_counts': float(np.sum(counts[selected])),
        'selected_energy_range': [float(BINS[:-1][selected][0]),
                                  float(BINS[1:][selected][-1])],
    }


def counting(counts, variance, pass_counts=None, pass_variance=None,
             sp_fallback=False, sp_fallback_scale=SP_FALLBACK_SCALE,
             sp_method=None):
    sigma = float(extract_sigma(59.5)); lo,hi = 59.5-3.5*sigma,59.5+3.5*sigma
    if lo < 57.5 or hi > 61.5: raise ValueError('N60 counting window overlaps sidebands.')
    # MC and data with a compatible background use only the 35--40 keV
    # numerator. Data without a compatible background use the specified
    # 0.732-scaled 77--82 keV sideband fallback.
    sp = window_integral(counts, variance, SP_WINDOW)
    if sp_fallback:
        side = window_integral(counts, variance, SP_SIDE)
        sp = {
            'value': float(sp['value'] - sp_fallback_scale * side['value']),
            'error': float(np.sqrt(sp['error']**2 +
                                   sp_fallback_scale**2 * side['error']**2)),
            'window_counts': sp['window_counts'],
            'sideband_counts': side['window_counts'],
            'sideband_scale': float(sp_fallback_scale),
            'selected_energy_range': sp['selected_energy_range'],
        }
    n60 = integral(counts if pass_counts is None else pass_counts,
        variance if pass_variance is None else pass_variance,[(lo,hi)],[(56.5,57.5),(61.5,62.5)])
    ratio = divide(sp,n60)
    if sp_method is None:
        sp_method = ('sample_35_40_minus_0.732_times_sample_77_82'
                     if sp_fallback else '35_40_only')
    return {'SP_net': sp,'N60_counting': n60,'SP_N60_counting':ratio,
        'SP_observable_method':sp_method,
        'SP_window_keV':SP_WINDOW,
        'SP_sideband_keV':SP_SIDE if sp_fallback else None,
        'N60_nominal_window_keV':(lo,hi),'N60_sidebands_keV':[(56.5,57.5),(61.5,62.5)]}


def divide(numerator,denominator):
    n,d = numerator['value'],denominator['value']
    if not np.isfinite([n,d,numerator['error'],denominator['error']]).all() or d<=0:
        raise ValueError('Invalid observable or nonpositive denominator.')
    return {'value':n/d, 'error':float(np.sqrt((numerator['error']/d)**2 + (n*denominator['error']/d**2)**2))}


def evaluate_aoe_diagnostic(nominal_ratio, fail_counts, fail_variance,
                            pass_counts, pass_variance, n60_fit,
                            sp_fallback=False):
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
        selected = dlf_observable(
            fail_counts, fail_variance, n60_fit, pass_counts, pass_variance,
            sp_fallback=sp_fallback)
        shift = float(selected['SP_N60_fit']['value'] - nominal_ratio)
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


def fit_pair(counts, variance, detector):
    # Model parameterization and bounds preserved from the notebook.
    a = fit_am_peak(counts,BINS,region='60',sample='data' if variance is None else 'mc',
        variance=variance,detector=detector,plot=False)
    b = fit_am_peak(counts,BINS,region='100',sample='data' if variance is None else 'mc',
        variance=variance,detector=detector,plot=False)
    return a,b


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


def fit_n60(a):
    """Return the fitted 59.5 keV Gaussian area and its covariance error."""
    idx = a['area_indices']['60']
    variance = float(np.asarray(a['covariance'])[idx, idx])
    if not np.isfinite(variance) or variance < 0:
        raise ValueError('Invalid N60 fit covariance.')
    result = {'value': float(a['areas']['60']['value']),
              'error': float(np.sqrt(variance)),
              'definition': '59.5 keV Gaussian peak area from fit'}
    if not np.isfinite(result['value']) or result['value'] <= 0:
        raise ValueError('N60 fit area must be finite and positive.')
    return result


def dlf_observable(counts, variance, n60_fit, pass_counts=None,
                   pass_variance=None, sp_fallback=False,
                   sp_fallback_scale=SP_FALLBACK_SCALE, sp_method=None):
    """DLF observable: agreed SP numerator divided by fitted N60."""
    sp_result = counting(counts, variance, pass_counts, pass_variance,
                         sp_fallback=sp_fallback,
                         sp_fallback_scale=sp_fallback_scale,
                         sp_method=sp_method)
    sp = sp_result['SP_net']
    ratio = divide(sp, n60_fit)
    return {'SP_net': sp, 'N60_fit': n60_fit, 'SP_N60_fit': ratio,
            'SP_observable_method': sp_result['SP_observable_method'],
            'N60_method': n60_fit.get('definition', 'fit area'),
            'SP_window_keV': sp_result['SP_window_keV'],
            'SP_sideband_keV': sp_result['SP_sideband_keV']}


def fit_plots(results, folder, prefix):
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,r in zip(axes,results):
        e=np.asarray(r['edges']); bc=(e[:-1]+e[1:])/2
        ax.stairs(r['counts'],e,color='navy',label='Spectrum')
        ax.plot(bc,r['components']['total'],color='darkorange',label='Total fit')
        ax.set(xlabel='Energy (keV)',ylabel='Counts/bin',yscale='log',title=r['region']+' keV')
        if r['region']=='100': ax.set_ylim(10,4e4)
        elif str(r.get('sample','')).lower()=='data': ax.set_ylim(10,2e6)
        ax.legend(fontsize=8);ax.grid(alpha=.2)
        single,(top,bottom)=plt.subplots(2,1,figsize=(7,5),sharex=True,
            gridspec_kw={'height_ratios':[3,1]},layout='constrained')
        top.stairs(r['counts'],e,color='navy',label='Spectrum')
        for name,values in r['components'].items():
            top.plot(bc,np.where(np.asarray(values)>0,values,np.nan),
                lw=1.5 if name=='total' else .8,ls='-' if name=='total' else '--',label=name)
        top.set(yscale='log',ylabel='Counts/bin',title=prefix+' — '+r['region']+' keV')
        if r['region']=='100': top.set_ylim(10,1e4)
        elif str(r.get('sample','')).lower()=='data': top.set_ylim(100,2e6)
        top.legend(fontsize=7,ncol=2);top.grid(alpha=.15)
        bottom.axhline(0,color='gray',lw=.8)
        bottom.plot(bc,r['residuals'],'.',ms=2)
        bottom.set(xlabel='Energy (keV)',ylabel='Residual')
        save_plot(single,folder/f'{prefix}_fit_{r["region"]}_components')
    save_plot(fig,folder/f'{prefix}_fits_complete')


def generate_temporary_simulations(db, detector, run, temporary_directory):
    """REMAGE needs on-disk LH5. All geometry/output sidecars stay temporary."""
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
    low_level=target+data_error if decreasing else target-data_error
    high_level=target-data_error if decreasing else target+data_error
    data_interval=dict(estimate_result['data_stat'],low_level=low_level,high_level=high_level)
    uncorr_interval=dict(estimate_result['uncorrelated'],low_level=low_level,high_level=high_level)
    corr_interval=dict(estimate_result['correlated'])
    total_interval=dict(estimate_result['total'],low_level=low_level,high_level=high_level)
    ratio_exp=o_am241_FCCD=ratio_exp_sp=target
    err_ratio_exp=err_o_am241_FCCD=err_ratio_exp_sp=data_error
    if xlabel.startswith('FCCD'):
        fccd_best=estimate_result['value']
        inside_range=bool(x.min()<=fccd_best<=x.max())
        a=estimate_result['I6']['value'];ua=estimate_result['I6']['stat_error']
        b=estimate_result['mu6']['value'];ub=estimate_result['mu6']['stat_error']
        chi_square=estimate_result['chi_square'];ndof=estimate_result['ndof']
        correlated_systematics=TABLE_SYSTEMATICS
        # ============================================================
        # PLOT
        # ============================================================
        # ============================================================
        # PLOT
        # ============================================================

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
            o_am241_FCCD,
            color=gray,
            linewidth=1,
            label=f"Data: {o_am241_FCCD:.2f} ± {err_o_am241_FCCD:.2f}",
        )

        for level in (
            o_am241_FCCD - err_o_am241_FCCD,
            o_am241_FCCD + err_o_am241_FCCD,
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
                (interval["low"], o_am241_FCCD + err_o_am241_FCCD),
                (interval["high"], o_am241_FCCD - err_o_am241_FCCD),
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
                o_am241_FCCD,
                color=navy,
                linewidth=0.8,
            )
            ax.scatter(
                fccd_best,
                o_am241_FCCD,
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
        zoom_ylim = (o_am241_FCCD - 10, o_am241_FCCD + 5)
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
            o_am241_FCCD,
            color=orange, linewidth=1.3, zorder=4,
        )

        for level in (
            o_am241_FCCD + err_o_am241_FCCD,
            o_am241_FCCD - err_o_am241_FCCD,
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
                (interval["low"], o_am241_FCCD + err_o_am241_FCCD),
                (interval["high"], o_am241_FCCD - err_o_am241_FCCD),
            ]:
                ax.vlines(
                    position, bottom, level,
                    color=color, linestyle=linestyle,
                    linewidth=1.1, zorder=5,
                )

        if inside_range:
            ax.vlines(
                fccd_best, bottom, o_am241_FCCD,
                color=orange, linestyle="--",
                linewidth=1.1, zorder=5,
            )
            ax.scatter(
                fccd_best, o_am241_FCCD,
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
                rf"$R_\mathrm{{data}}={o_am241_FCCD:.3f}\pm{err_o_am241_FCCD:.3f}$",
                orange,
            ),
        ]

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

        save_plot(fig, path)

    else:
        dlf_best=estimate_result['value']
        fccd_value_mm=estimate_result['fixed_FCCD_mm']
        zoom_half_width_dlf=0.1
        zoom_half_height=None
        mc_curve=curve
        mc_stat_error=mc_error
        def band_error(z,kind):
            stat=mc_error(z)
            if kind=='mc_stat': return stat
            if kind=='total':
                down=0. if unc_minus is None else unc_minus(z)
                up=0. if unc_plus is None else unc_plus(z)
                return np.maximum(np.sqrt(stat**2+corr_minus(z)**2+down**2),
                                  np.sqrt(stat**2+corr_plus(z)**2+up**2))
            raise ValueError(kind)
        # ============================================================
        # PLOT LIMITS
        # ============================================================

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

        save_plot(fig, path)

def _run_analysis(detector, temporary_directory):
    global extract_sigma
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
        'SP_fallback_scale':SP_FALLBACK_SCALE,
        'SP_data_with_background':'sample minus scaled compatible background in 35-40 keV',
        'SP_data_without_background':'sample 35-40 keV minus 0.732 times sample 77-82 keV',
        'SP_MC':'MC counts in 35-40 keV only',
        'N60_fit_definition':'59.5 keV Gaussian area; fitted continuum and tail components are modeled separately','MC_seed':123,
        'systematics_percent':TABLE_SYSTEMATICS,
        'AoE_included_in_DLF_uncertainty':False})
    try:
        db=dbetto.TextDB(str(ROOT/'hades-metadata'))
        measurement,background=pair_runs(db,detector)
        run,card,live,files=measurement
        background_available = background is not None
        if background_available:
            br,_,blive,bfiles=background
            alpha=live/blive
        else:
            br=blive=alpha=None
            bfiles=[]
        coefficients,extract_sigma,cal,res=prepare_parameters(out,detector,run)
        provenance={'detector':detector,'run':run,'background_run':br,'background_available':background_available,'card':card,'alpha':alpha,
            'data_live_time_s':live,'background_live_time_s':blive,
            'qc':'~is_discharge & is_valid_cal; applied to source and to background when available',
            'calibration_file':str(out/'calibration.json'),'resolution_file':str(out/'energy_resolution.json')}
        # Background uses original calibrated HIT field, as requested in the notebook.
        data=histograms(files,coefficients,cache/f'data_{run}.npz')
        if background_available:
            # histograms() returns raw background counts. Normalize once here
            # to the sample live time; all later subtractions use counts_bkg
            # directly, without applying alpha again.
            bkg_raw=histograms(bfiles,None,cache/f'background_{br}.npz')
            counts_bkg=[alpha*b for b in bkg_raw]
            variance_bkg=[alpha**2*b for b in bkg_raw]
            net=[d-b for d,b in zip(data,counts_bkg)]
            variances=[d+vb for d,vb in zip(data,variance_bkg)]
            count_spectra=net
            count_variances=variances
            sp_fallback=False
            counting_selection='QC source minus alpha*QC background in the same 35-40 keV window'
        else:
            # This fallback applies to every detector without a compatible
            # same-card background, including V07298B.
            count_spectra=data
            count_variances=data
            sp_fallback=True
            counting_selection=(
                'QC source: counts(35-40 keV) - 0.732*counts(77-82 keV)'
            )
        # Photopic fits on the source spectrum, continuum modeled in the fit, as in notebook.
        r60,r100=fit_pair(data[0],None,detector)
        fits=peak_observable(r60,r100)
        write_json(out/'experimental_peak_fit_parameters.json', {
            region: {key:r.get(key) for key in ('parameter_names','parameters','errors',
                'covariance','area_indices','sigmas','chi_square','ndof','p_value','at_bounds','active_mask')}
            for region,r in [('60',r60),('100',r100)]})
        fit_plots((r60,r100),plots,'experimental')
        n60_fit = fit_n60(r60)
        nominal=dlf_observable(count_spectra[0],count_variances[0],n60_fit,
                         sp_fallback=sp_fallback,
                         sp_method=('sample_minus_compatible_background_35_40'
                                    if background_available else
                                    'sample_35_40_minus_0.732_times_sample_77_82'))
        R=nominal['SP_N60_fit']['value'];uR=nominal['SP_N60_fit']['error']
        aoe_diagnostic=evaluate_aoe_diagnostic(
            R,count_spectra[2],count_variances[2],
            count_spectra[1],count_variances[1],n60_fit,
            sp_fallback=sp_fallback)
        with_aoe=aoe_diagnostic['with_AoE']
        aoe_shift=aoe_diagnostic['shift']
        exp={**provenance,**fits,**nominal,'with_AoE':with_aoe,
            'AoE_shift':aoe_shift,'AoE_relative_shift_percent':aoe_diagnostic['relative_shift_percent'],
            'AoE_diagnostic':aoe_diagnostic,
            'photopic_fit_selection':'QC source spectrum; external background not subtracted; fitted continuum removed',
            'counting_selection':counting_selection,
            'uncertainty_assumptions':'Poisson independent windows, exact live times and fixed calibration/resolution'}
        write_json(out/'experimental_parameters.json',exp)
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
        write_json(out/'mc_fccd_points.json',rows)
        valid=[r for r in rows if np.isfinite([r['value'],r['error']]).all() and r['value']>0 and r['error']>0]
        if len(valid)<3:raise ValueError('Fewer than three valid FCCD peak ratios.')
        x=np.array([r['FCCD_mm'] for r in valid]);y=np.array([r['value'] for r in valid]);uy=np.array([r['error'] for r in valid])
        exponential=lambda z,a,b:a*np.exp(-b*np.asarray(z))
        slope,intercept=np.polyfit(x,np.log(y),1)
        pars,cov=curve_fit(exponential,x,y,sigma=uy,absolute_sigma=True,
            p0=[np.exp(intercept),max(-slope,1e-3)],bounds=([0,0],[np.inf,np.inf]),maxfev=50000)
        a,b=pars
        if b<=0:raise ValueError('Nonpositive exponential attenuation parameter.')
        curve=lambda z:exponential(z,a,b)
        mc_error=lambda z:curve(z)*np.interp(z,x,uy/y)
        rel=np.sqrt(sum(v*v for v in TABLE_SYSTEMATICS.values()))/100
        corr_error=lambda z:rel*curve(z)
        fccd=estimate(curve,(min(x),max(x)),fits['OAm_fit']['value'],fits['OAm_fit']['error'],mc_error,corr_error,corr_error)
        gradient=np.array([1/(a*b),-fccd['value']/b])
        fccd['fit_covariance_stat_error']=float(np.sqrt(max(0,gradient@cov@gradient)))
        fccd['systematics_percent']=TABLE_SYSTEMATICS
        fccd['I6']={'value':a,'stat_error':np.sqrt(cov[0,0]),'syst_error':a*rel}
        fccd['mu6']={'value':b,'stat_error':np.sqrt(cov[1,1]),'syst_error':0.,'units':'mm^-1',
            'systematic_assumption':'Only uniform observable normalization variations modeled; shape systematics not evaluated.'}
        fccd['I6_mu6_stat_covariance']=cov
        fccd['chi_square']=float(np.sum(((y-curve(x))/uy)**2));fccd['ndof']=len(x)-2
        response_plot(x,y,uy,curve,fccd,fits['OAm_fit']['value'],fits['OAm_fit']['error'],mc_error,corr_error,corr_error,plots/'FCCD_fit','FCCD (mm)',run=run)
        result={**provenance,'FCCD':fccd,'DLF':{'status':'pending'},'generation':generation,'fit_warnings':fit_warnings}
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
                k=i*len(DLF_GRID)+j
                mc_n60_fit = fit_am_peak(mc[k],BINS,region='60',sample='mc',
                    variance=vmc[k],detector=detector,plot=False)
                n60_fit = fit_n60(mc_n60_fit)
                r=dlf_observable(mc[k],vmc[k],n60_fit,
                    sp_fallback=False, sp_method='MC_35_40_only')['SP_N60_fit']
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
        dlf['method']='Natural cubic interpolation of MC Nsp(35-40 keV)/fitted N60 Gaussian area; no MC sideband subtraction; no extrapolation'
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
            'Background uses its original HIT energy calibration; no second background recalibration applied.',
        ]+AUDIT
        write_json(out/'FCCD_DLF_results.json',result)
        write_json(out/'fit_warnings.json',fit_warnings)
        status.update(status='completed',run=run,background_run=br,output=str(out))
        print(f'Completed: {out}\nFCCD={fccd["value"]:.6g} mm, DLF={dlf["value"]:.6g}',flush=True)
    except Exception as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:write_json(out/'status.json',status)


DEFAULT_PREFLIGHT_DETECTORS = [
    'V03421A', 'V03422A', 'V06643A', 'V06659A', 'V07298B',
    'V07302A', 'V07302B', 'V07647B', 'V10437B', 'V10447B',
    'V11924A', 'V11925A', 'V11947B', 'V13044A', 'V13049A',
    'V14618A', 'V14654A', 'V14673A',
]


def preflight_all_detectors(detectors=None):
    """Check experimental DLF observables for all detectors without MC jobs."""
    global extract_sigma
    detectors = list(detectors or DEFAULT_PREFLIGHT_DETECTORS)
    db = dbetto.TextDB(str(ROOT/'hades-metadata'))
    rows = []

    for index, detector in enumerate(detectors, 1):
        print(f'\n[PRECHECK {index}/{len(detectors)}] {detector}', flush=True)
        try:
            measurement, background = pair_runs(db, detector)
            run, card, live, files = measurement
            out = ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/MEASURE/detector
            out.mkdir(parents=True, exist_ok=True)
            cache = out/'cache'
            cache.mkdir(exist_ok=True)

            coefficients, extract_sigma, _, _ = prepare_parameters(out, detector, run)
            data = histograms(files, coefficients, cache/f'preflight_data_{run}.npz')

            if background is not None:
                background_run, _, background_live, background_files = background
                alpha = live/background_live
                # Normalize raw background counts once to the sample live time.
                bkg_raw = histograms(
                    background_files, None,
                    cache/f'preflight_background_{background_run}.npz')
                counts_bkg = [alpha*b for b in bkg_raw]
                variance_bkg = [alpha**2*b for b in bkg_raw]
                counts = [d-b for d,b in zip(data,counts_bkg)]
                variances = [d+vb for d,vb in zip(data,variance_bkg)]
                sp_fallback = False
                method = 'sample - scaled compatible background, both 35-40 keV'
            else:
                background_run = None
                background_live = None
                alpha = None
                counts = data
                variances = data
                sp_fallback = True
                method = 'sample 35-40 - 0.732 * sample 77-82 keV'

            n60_fit_result = fit_am_peak(data[0], BINS, region='60',
                sample='data', detector=detector, plot=False)
            n60_fit = fit_n60(n60_fit_result)
            observable = dlf_observable(
                counts[0], variances[0], n60_fit, sp_fallback=sp_fallback,
                sp_method=method)
            sp = observable['SP_net']
            n60 = observable['N60_fit']
            ratio = observable['SP_N60_fit']
            row = {
                'detector': detector, 'status': 'ok', 'run': run,
                'card_interface': card, 'background_run': background_run,
                'background_live_time_s': background_live,
                'sample_live_time_s': live, 'background_scale_alpha': alpha,
                'SP_method': method,
                'SP_35_40_sample_counts': sp.get('window_counts'),
                'SP_77_82_sample_counts_for_fallback': sp.get('sideband_counts'),
                'SP_fallback_scale': SP_FALLBACK_SCALE if sp_fallback else None,
                'Nsp': sp['value'], 'Nsp_error': sp['error'],
                'N60': n60['value'], 'N60_error': n60['error'],
                'Nsp_over_N60_fit': ratio['value'],
                'Nsp_over_N60_fit_error': ratio['error'],
                'N60_definition': n60_fit['definition'],
            }
            print(
                f"  method={method}; Nsp={row['Nsp']:.6g} +/- "
                f"{row['Nsp_error']:.3g}; N60={row['N60']:.6g}; "
                f"Nsp/N60_fit={row['Nsp_over_N60_fit']:.6g}", flush=True)
        except Exception as exc:
            row = {
                'detector': detector, 'status': 'error',
                'error': f'{type(exc).__name__}: {exc}',
            }
            print(f"  ERROR: {row['error']}", flush=True)
        rows.append(row)

    report = ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/MEASURE/'preflight_DLF_observable.json'
    write_json(report, {'SP_window_keV': SP_WINDOW,
                        'fallback_sideband_keV': SP_SIDE,
                        'fallback_scale': SP_FALLBACK_SCALE,
                        'MC_SP_definition': '35-40 keV only',
                        'detectors': rows})
    print(f'\nPreflight report saved: {report}', flush=True)
    return rows


def run_analysis(detector):
    # TMPDIR is normally job-local when set by the batch environment.
    # The GDML and LH5 files remain available for both FCCD and DLF scans.
    # They are removed even if Python raises an exception.
    SIMULATION_FILES.clear()
    try:
        with tempfile.TemporaryDirectory(prefix=f'HS6_{detector}_') as temporary_directory:
            _run_analysis(detector, temporary_directory)
    finally:
        SIMULATION_FILES.clear()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='HS6 FCCD/DLF analysis. Only detector is configurable.')
    parser.add_argument('detector',nargs='?',help='Detector ID, e.g. V07298B')
    parser.add_argument('--preflight',action='store_true',
                        help='Check experimental DLF observable for all configured detectors; no MC is generated.')
    args=parser.parse_args()
    if args.preflight:
        preflight_all_detectors()
    elif args.detector and re.fullmatch(r'[A-Za-z0-9]+',args.detector):
        run_analysis(args.detector)
    else:
        parser.error('Provide a detector ID or use --preflight.')
