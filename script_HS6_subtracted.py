"""Per-run Am fits and O60 = N60 / (N99 + N103).
Run on NERSC: pixi run python O60_HS6_run0001_SP_binomial.py
N60 is the Gaussian area only; the fitted left tail is saved separately.
Modern pygama least-squares fits use QC-selected unweighted counts.
Adaptation of legacy model; NOT an exact reproduction of legacy gauss_cdf.
Gaussian and low-tail PDFs come from pygama.math.distributions.
Areas are total Gaussian counts, not peak heights.
Least Squares evaluates models at bin centers and excludes empty bins.
Independent Gaussian sigmas and shared step height in 95–107 keV.
Bounds/initial values are adapted to the area parametrization.
"""
from pathlib import Path
import builtins
import csv
import argparse
import lh5
import json
import yaml
import re
import dbetto
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pygama.math import binned_fitting as pgb
from pygama.math import distributions as pgf
from scipy.stats import chi2
from scipy.optimize import least_squares
from scipy.special import erf, erfc, xlogy
from scipy.stats import exponnorm

version = "v1.2.1"
campaign = "c1"
measure = "am_HS6_top_dlt"
metadata_path = "/global/cfs/cdirs/m2676/users/ritaferi/HADES_DATA/hades-metadata"
base_dir = Path(metadata_path).parent
# None: discover every detector with data or cached spectra.
#detectors = None
detectors = [
    "V03421A",
    "V03422A",
    "V06643A",
    "V06659A",
    "V07298B",
    "V07302A",
    "V07302B",
    "V07647B",
    "V10437B",
    "V10447B",
    "V11924A",
    "V11925A",
    "V13044A",
    "V13049A",
    "V14618A",
    "V14654A",
    "V14673A",
]



fit_range60 = (52.0, 62.0)
fit_range100 = (97.0, 105.0)
emin, emax, bin_width_keV = -70, 3000, 0.1
histogram_bins = np.linspace(emin, emax, round((emax - emin) / bin_width_keV) + 1)
force_rebuild = False
dpi = 300
output_dir = base_dir / "O60_experimental_pygama_bkg_subtracted" / version / campaign / measure
hit_root = (Path("/global/cfs/cdirs/m2676/data/teststands/hades/prodenv/ref")
            / version / "generated/tier/hit")
names60 = ["N60", "mu60", "sigma60", "N60_tail", "tau60", "B60", "S60"]
QC_SELECTION = "~is_discharge & is_valid_cal"
names100 = ["N99", "mu99", "sigma99", "N103", "mu103", "sigma103",
            "N101", "mu101", "sigma101", "B100", "S100"]

calibration_dir = base_dir / "HS6_calibration" / version / campaign


default_calibration_json = calibration_dir / "HS6_calibration_parameters.json"
calibration = None
spectrum_dir = base_dir / "raw_energy_spectrum" / version / campaign


def load_or_build_spectrum_cal(path, files, bins, *, force_rebuild=False,
                               apply_qc=True, coefficients=None,
                               energy_field="cuspEmax_ctc_cal"):
    path = Path(path)
    files = sorted({Path(f).resolve() for f in files})
    bins = np.asarray(bins, dtype=float)
    if not files:
        raise FileNotFoundError(f"No HIT files for {path}")
    if (bins.ndim != 1 or bins.size < 2 or not np.isfinite(bins).all()
            or np.any(np.diff(bins) <= 0)):
        raise ValueError("Invalid histogram edges")
    if coefficients is not None:
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
            raise ValueError(f"Invalid calibration coefficients for {path}")

    qc_selection = QC_SELECTION if apply_qc else "No QC applied"
    input_files = []
    for f in files:
        stat = f.stat()
        input_files.append(dict(path=str(f), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    manifest = json.dumps(dict(
        energy_field=energy_field,
        coefficients=None if coefficients is None else coefficients.tolist(),
        qc_selection=qc_selection, input_files=input_files,
    ), sort_keys=True)
    shape = (bins.size - 1,)

    if path.is_file() and not force_rebuild:
        try:
            with np.load(path, allow_pickle=False) as cached:
                raw, clean = cached["counts"], cached["counts_clean"]
                if (cached["manifest"].item() == manifest
                        and np.array_equal(cached["bins"], bins)
                        and raw.shape == clean.shape == shape
                        and np.isfinite(raw).all() and np.isfinite(clean).all()
                        and np.all(clean >= 0) and np.all(clean <= raw)
                        and (apply_qc or np.array_equal(raw, clean))):
                    return raw, clean
        except (OSError, KeyError, ValueError) as exc:
            print(f"Rebuilding {path}: {exc}", flush=True)

    raw = np.zeros(shape, dtype=np.int64)
    clean = np.zeros_like(raw)
    total_events = selected_events = 0
    for f in files:
        hit = lh5.read("hit", str(f))
        energy_input = np.asarray(hit[energy_field].nda, dtype=float)
        if energy_input.ndim != 1:
            raise ValueError(f"Invalid energy array: {f}")
        with np.errstate(invalid="ignore", over="ignore"):
            energy = (energy_input if coefficients is None else
                      coefficients[0] + energy_input * coefficients[1]
                      + energy_input**2 * coefficients[2])
        finite = np.isfinite(energy_input) & np.isfinite(energy)
        qc = finite
        if apply_qc:
            discharge = np.asarray(hit["is_discharge"].nda)
            valid_cal = np.asarray(hit["is_valid_cal"].nda)
            if discharge.shape != energy.shape or valid_cal.shape != energy.shape:
                raise ValueError(f"Incompatible energy/QC shapes: {f}")
            if not np.isin(discharge, [0, 1]).all():
                raise ValueError(f"Invalid is_discharge: {f}")
            if not np.isin(valid_cal, [0, 1]).all():
                raise ValueError(f"Invalid is_valid_cal: {f}")
            qc = finite & (discharge == 0) & (valid_cal == 1)
        partial = np.histogram(energy[finite], bins=bins)[0]
        raw += partial
        clean += np.histogram(energy[qc], bins=bins)[0] if apply_qc else partial
        total_events += energy.size
        selected_events += int(qc.sum())
        del hit

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, counts=raw, counts_clean=clean, bins=bins,
                        qc_selection=qc_selection, qc_applied=apply_qc,
                        total_events=total_events, selected_events=selected_events,
                        manifest=manifest)
    return raw, clean


def find_hit_files(detector, measurement, run):
    tag = f"r{int(run[3:]):03d}"
    folder = hit_root / detector / campaign / measurement
    return sorted(folder.glob(f"char_data-{detector}-{measurement}-{tag}-*-tier_hit.lh5"))


def load_histogram(detector, run):
    cal = calibration[detector][measure][run]
    coefficients = (cal["a0"], cal["a1"], cal["a2"])
    path = spectrum_dir / detector / f"{detector}_{measure}_{run}_recalibrated_spectrum.npz"
    _, clean = load_or_build_spectrum_cal(
        path, find_hit_files(detector, measure, run), histogram_bins,
        force_rebuild=force_rebuild, apply_qc=True, coefficients=coefficients,
    )
    return clean.astype(float), histogram_bins.copy()


def load_background(detector, background_run_tag):
    match = re.fullmatch(r"(?:run|r)([0-9]+)", str(background_run_tag))
    if match is None:
        raise ValueError(f"Invalid background run: {background_run_tag}")
    run = f"run{int(match[1]):04d}"
    path = spectrum_dir / detector / f"{detector}_bkg_{run}_original_noQC_spectrum.npz"
    return load_or_build_spectrum_cal(
        path, find_hit_files(detector, "bkg", run), histogram_bins,
        force_rebuild=force_rebuild, apply_qc=False, coefficients=None,
    )


def load_background_subtracted(detector, run, db, bins, source):
    configuration = db.hardware.configuration[detector][campaign]
    source_meta = configuration[measure]["run0001"]
    source_card = str(source_meta["daq_settings"]["flashcam"]["card_interface"]).strip().casefold()
    t_source = float(source_meta["run_live_time_in_s"])
    candidates, diagnostics = [], []
    for tag, metadata in configuration["bkg"].items():
        if not re.fullmatch(r"(?:run|r)\d+", str(tag)):
            continue
        key = f"run{int(re.search(r'\d+', str(tag))[0]):04d}"
        try:
            card = str(metadata["daq_settings"]["flashcam"]["card_interface"]).strip().casefold()
            live = float(metadata["run_live_time_in_s"])
        except (KeyError, TypeError, ValueError) as exc:
            diagnostics.append(f"{key}: invalid metadata: {exc}")
            continue
        if card != source_card:
            continue
        files = find_hit_files(detector, "bkg", key)
        if not files:
            diagnostics.append(f"{key}: matching card {card}, but no HIT files")
            continue
        if not np.isfinite(live) or live <= 0:
            diagnostics.append(f"{key}: invalid live time")
            continue
        candidates.append((live, key))
    if not candidates:
        raise FileNotFoundError(f"No HIT background for {detector} with card {source_card!r}. "
                                + " | ".join(diagnostics))
    t_background, key = sorted(candidates, key=lambda item: (-item[0], item[1]))[0]
    if not np.isfinite(t_source) or t_source <= 0:
        raise ValueError("Invalid source live time")
    raw, _ = load_background(detector, key)
    raw = np.asarray(raw, float)
    if raw.shape != source.shape or not np.array_equal(bins, histogram_bins):
        raise ValueError("Source/background binning mismatch")
    alpha = t_source/t_background
    net = source-alpha*raw
    variance = source+alpha**2*raw
    info = dict(detector=detector, run=key, source_run="run0001",
                interface_card=source_card, alpha=alpha,
                source_live_time_s=t_source, background_live_time_s=t_background,
                background_qc_applied=False, background_additional_calibration=False,
                energy_field="cuspEmax_ctc_cal", compatible_runs=[v[1] for v in candidates],
                selection="same card as source run0001; longest available live time",
                uncertainty="Independent Poisson inputs; exact live times and calibrations",
                note="Source QC minus no-QC background; QC acceptance differences not corrected")
    print(f"{detector}: source run0001 card={source_card}; background {key}; alpha={alpha:.8g}", flush=True)
    return net, variance, raw, info


def signed_fit_binned(func, hist, bins, var, guess, bounds, **kwargs):
    """Fit signed subtracted bins with absolute propagated variances."""
    centers = (np.asarray(bins[:-1])+bins[1:])/2
    hist, var = np.asarray(hist, float), np.asarray(var, float)
    used = var > 0
    if used.sum() <= len(guess):
        raise ValueError("Too few bins with positive propagated variance")
    limits = list(bounds.values())
    lower = [-np.inf if lo is None else lo for lo, hi in limits]
    upper = [np.inf if hi is None else hi for lo, hi in limits]
    fit = least_squares(lambda p: (hist[used]-func(centers[used], *p))/np.sqrt(var[used]),
                        guess, bounds=(lower, upper), x_scale="jac", max_nfev=50000)
    if not fit.success:
        raise RuntimeError(fit.message)
    _, singular, vt = np.linalg.svd(fit.jac, full_matrices=False)
    tolerance = np.finfo(float).eps*max(fit.jac.shape)*singular[0]
    if np.count_nonzero(singular > tolerance) == len(guess):
        cov = (vt.T/singular**2) @ vt
        errors = np.sqrt(np.diag(cov))
    else:
        cov = np.full((len(guess), len(guess)), np.nan)
        errors = np.full(len(guess), np.nan)
    return fit.x, errors, cov


def checked_variance(counts, variance):
    value = np.asarray(variance, float)
    if value.shape != counts.shape or not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError("Invalid propagated bin variance")
    return value

def build_parameters_ratios_dictionary(all_results):
    """Separate dictionary for background-subtracted fits and observables."""
    output = {}
    for detector, runs in all_results.items():
        output[detector] = {}
        for run, record in runs.items():
            dlf = record.get("DLF") or {}
            counting = record.get("counting_method") or {}
            output[detector][run] = {
                "measurement": record.get("measurement"),
                "version": record.get("version"),
                "campaign": record.get("campaign"),
                "status": record.get("status"),
                "qc_selection": record.get("qc_selection"),
                "background_subtraction": record.get("background_subtraction"),
                "fit_60": record.get("fit_60"),
                "fit_100": record.get("fit_100"),
                "ratio": record.get("ratio"),
                "ratio_counting": record.get("ratio_counting"),
                "counting_method": counting,
                "DLF": {
                    "SP_net": dlf.get("SP_net"),
                    "N60_net": dlf.get("N60_net"),
                    "N60_fit": dlf.get("N60_fit"),
                    "ratio": dlf.get("ratio"),
                    "ratio_fit": dlf.get("ratio_fit"),
                    "windows": dlf.get("windows"),
                    "background_scale": dlf.get("background_scale"),
                    "uncertainty_method": dlf.get("uncertainty_method"),
                },
                "errors": record.get("errors", []),
            }
    return json_safe(output)

def gaussian_bin_counts(edges, area, mu, sigma):
    z = (edges - mu) / (np.sqrt(2) * sigma)
    return area * 0.5 * np.diff(erf(z))


def left_tail_bin_counts(edges, area, mu, sigma, tau):
    cdf = exponnorm.sf(
        mu - edges,
        tau / sigma,
        loc=0,
        scale=sigma,
    )

    return area * np.maximum(np.diff(cdf), 0)

def plot_all_detector_spectra(db):
    spectra = {}

    selected_detectors = (
        detectors if detectors is not None
        else discover_detectors()
    )

    for detector in sorted(selected_detectors):
        total_counts = None
        common_bins = None

        for run in discover_runs(detector, db):
            try:
                source_counts, bins = load_histogram(detector, run)
                counts, bin_variance, bkg_counts, bkg_info = load_background_subtracted(
                    detector, run, db, bins, source_counts)

            except (FileNotFoundError, KeyError, ValueError) as exc:
                print(f"SKIP {detector}/{run}: {exc}", flush=True)
                continue

            if total_counts is None:
                total_counts = np.asarray(counts, dtype=float).copy()
                common_bins = np.asarray(bins, dtype=float).copy()
            else:
                if (
                    bins.shape != common_bins.shape
                    or not np.allclose(
                        bins, common_bins, rtol=0, atol=1e-8
                    )
                ):
                    raise ValueError(
                        f"Binning diverso per {detector}/{run}"
                    )

                total_counts += counts

        if total_counts is not None:
            spectra[detector] = (total_counts, common_bins)

    if not spectra:
        print("Nessuno spettro disponibile.", flush=True)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    colors = plt.cm.turbo(
        np.linspace(0.05, 0.95, len(spectra))
    )

    # ========================================================
    # ALL DETECTORS — FULL SPECTRA
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(12, 4),
        dpi=dpi,
        layout="constrained",
    )

    for (detector, (counts, bins)), color in zip(
        spectra.items(), colors
    ):
        ax.stairs(
            counts,
            bins,
            color=color,
            linewidth=0.8,
            label=detector,
        )

    ax.set_xlim(histogram_bins[0], histogram_bins[-1])
    ax.set_yscale("symlog", linthresh=1)
    # Keep negative net bins visible on the signed logarithmic scale.
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel(
        f"Counts / {histogram_bins[1] - histogram_bins[0]:g} keV"
    )
    ax.set_title(f"{measure} — all detectors — QC")
    ax.grid(alpha=0.15)

    ax.legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper right",
    )

    fig.savefig(output_dir / "all_detectors_spectra.png", dpi=dpi)
    fig.savefig(output_dir / "all_detectors_spectra.pdf")
    plt.close(fig)

    # ========================================================
    # TWO ZOOMS — LINEAR SCALE
    # ========================================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4),
        dpi=dpi,
        layout="constrained",
    )

    for ax, limits in zip(axes, [(58, 62), (97, 105)]):
        ymax = 0.0

        for (detector, (counts, bins)), color in zip(
            spectra.items(), colors
        ):
            ax.stairs(
                counts,
                bins,
                color=color,
                linewidth=0.9,
                label=detector,
            )

            centers = (bins[:-1] + bins[1:]) / 2
            mask = (
                (centers >= limits[0])
                & (centers <= limits[1])
            )

            if mask.any():
                ymax = max(ymax, float(counts[mask].max()))

        ax.set_xlim(*limits)
        ax.set_ylim(0, 1.1 * ymax if ymax > 0 else 1)
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel(
            f"Counts / {histogram_bins[1] - histogram_bins[0]:g} keV"
        )
        ax.set_title(f"{limits[0]}–{limits[1]} keV")
        ax.grid(alpha=0.15)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=6,
        fontsize=7,
        frameon=False,
    )

    fig.suptitle(f"{measure} — all detectors — QC", fontsize=10)

    fig.savefig(output_dir / "all_detectors_zoom.png", dpi=dpi)
    fig.savefig(output_dir / "all_detectors_zoom.pdf")
    plt.close(fig)

    # Scarto del massimo del picco a 59.5 keV, per detector.
    nominal_keV = 59.5
    peak_low, peak_high = 58.0, 62.0

    detector_labels = []
    shifts_pct = []
    point_colors = []

    for (detector_name, (counts, bins)), color in zip(
        spectra.items(), colors
    ):
        centers = (bins[:-1] + bins[1:]) / 2
        candidates = np.flatnonzero(
            (centers >= peak_low)
            & (centers <= peak_high)
            & np.isfinite(counts)
            & (counts > 0)
        )

        if candidates.size == 0:
            print(f"{detector_name}: nessun conteggio tra 58 e 62 keV.")
            continue

        peak_bin = candidates[np.argmax(counts[candidates])]
        peak_keV = centers[peak_bin]

        detector_labels.append(detector_name)
        shifts_pct.append(100 * (peak_keV - nominal_keV) / nominal_keV)
        point_colors.append(color)

    if detector_labels:
        x = np.arange(len(detector_labels))
        fig, ax = plt.subplots(
            figsize=(max(8, 0.45 * len(detector_labels)), 4),
            dpi=dpi,
            layout="constrained",
        )

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
        ax.scatter(x, shifts_pct, c=point_colors, s=35, zorder=3)
        ax.set_ylabel("Shift rispetto a 59.5 keV (%)")

        ax.set_xticks(x)
        ax.set_xticklabels(detector_labels, rotation=45, ha="right")
        ax.set_xlabel("Detector")
        ax.set_ylabel(r"$E_{\max} - 59.5\ \mathrm{keV}$ (keV)")
        ax.set_title(f"{measure} — massimo del picco a 59.5 keV — QC")
        ax.grid(axis="y", alpha=0.2)

        for ext in ("png", "pdf"):
            path = output_dir / f"all_detectors_peak59p5_shift.{ext}"
            fig.savefig(path, dpi=dpi, facecolor="white")
            print(f"Salvato: {path}", flush=True)

        plt.close(fig)

    print(f"Plot degli spettri salvati in: {output_dir}", flush=True)

    
def step_primitive(x, mu, sigma):
    u = (x - mu) / (np.sqrt(2) * sigma)

    return 0.5 * (
        (x - mu) * erfc(u)
        - sigma * np.sqrt(2 / np.pi) * np.exp(-u**2)
    )


# Resolution metadata used ONLY by the counting method.
# This is intentionally the calibration measurement requested by the user,
# even when the source spectrum belongs to am_HS1_top_dlt.
resolution_measure = "am_HS1_lat_dlt"
resolution_energy_parameter = "cuspEmax_ctc_cal"
resolution_cache = {}
counting_nsigma60 = 3.5
counting_nsigma100 = 3.5


def load_counting_resolution(detector):
    if detector in resolution_cache:
        return resolution_cache[detector]
    folder = (Path("/global/cfs/cdirs/m2676/data/teststands/hades/prodenv/ref")
              / version / "generated/par/hit" / detector / campaign / resolution_measure)
    files = sorted(folder.glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"No resolution YAML found: {folder}/*.yaml")
    # Same selection as the supplied notebook: first file in sorted order.
    selected = files[0]
    if len(files) > 1:
        print(f"{detector}: {len(files)} resolution YAMLs; using first sorted file: {selected}", flush=True)
    with selected.open(encoding="utf-8") as stream:
        par = yaml.safe_load(stream)
    try:
        resolution = par["results"]["ecal"][resolution_energy_parameter]["eres_quadratic"]
        pars = resolution["parameters"]
        coefficients = {name: float(pars[name]) for name in ("a", "b", "c")}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid eres_quadratic parameters in {selected}: {exc}") from exc
    if not np.isfinite(list(coefficients.values())).all():
        raise ValueError(f"Non-finite resolution coefficients: {selected}")
    result = dict(file=str(selected), available_files=[str(f) for f in files],
                  file_selection="first file in sorted order", measurement=resolution_measure,
                  energy_parameter=resolution_energy_parameter,
                  parameters=coefficients, fwhm_to_sigma=2.355,
                  expression="sqrt(a + b*E + c*E**2) / 2.355",
                  uncertainty_note="Resolution parameters and window boundaries treated as fixed")
    # Validate all relevant energies before adding the entry to the cache.
    for energy in (59.5, 99.0, 103.0):
        extract_sigma(energy, result)
    resolution_cache[detector] = result
    print(f"{detector}: resolution YAML: {selected}", flush=True)
    return result


def extract_sigma(energy_keV, resolution):
    energy = float(energy_keV)
    a, b, c = (resolution["parameters"][name] for name in ("a", "b", "c"))
    variance_fwhm = a + b*energy + c*energy**2
    if not np.isfinite(variance_fwhm) or variance_fwhm <= 0:
        raise ValueError(f"Invalid FWHM squared at {energy:g} keV: {variance_fwhm}")
    return float(np.sqrt(variance_fwhm)/2.355)


def counting_window(bins, low, high):
    """Select bin centers in [low, high]; use actual selected bin widths."""
    bins = np.asarray(bins, dtype=float)
    if (bins.ndim != 1 or bins.size < 2
            or not np.isfinite(bins).all()
            or np.any(np.diff(bins) <= 0)
            or not np.isfinite([low, high]).all() or low >= high):
        raise ValueError("Invalid counting window or histogram edges")
    centers = (bins[:-1] + bins[1:]) * 0.5
    mask = (centers >= low) & (centers <= high)
    indices = np.flatnonzero(mask)
    if not indices.size or low < bins[0] or high > bins[-1]:
        raise ValueError(f"Window outside histogram or without bins: {low}, {high}")
    return mask, {
        "requested_range_keV": [float(low), float(high)],
        "actual_range_keV": [float(bins[indices[0]]), float(bins[indices[-1]+1])],
        "width_keV": float(np.diff(bins)[mask].sum()),
        "n_bins": int(mask.sum()),
        "bin_selection": "low <= bin center <= high",
    }


def count_region(counts, bins, peaks, sidebands, sigmas, nsigma, variance=None):
    counts, bins = np.asarray(counts, float), np.asarray(bins, float)
    if (counts.ndim != 1 or bins.ndim != 1 or bins.size != counts.size + 1
            or not np.isfinite(counts).all()
            or not np.isfinite(bins).all() or np.any(np.diff(bins) <= 0)
            or not np.isfinite(nsigma) or nsigma <= 0):
        raise ValueError("Invalid counting histogram or sigma")
    variance = checked_variance(counts, variance)
    masks, windows = {}, {}
    for name, interval in sidebands.items():
        masks[name], windows[name] = counting_window(bins, *interval)
    for name, center in peaks.items():
        sigma = float(sigmas[name])
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"Invalid sigma for {name}: {sigma}")
        masks[name], windows[name] = counting_window(
            bins, center-nsigma*sigma, center+nsigma*sigma)
        windows[name]["energy_keV"] = float(center)
        windows[name]["sigma_keV"] = sigma
    # Disjoint windows prevent peak counts being reused as background.
    occupancy = np.sum(list(masks.values()), axis=0)
    if np.any(occupancy > 1):
        raise ValueError("Counting windows overlap: reduce sigma or change windows")
    for name in windows:
        windows[name]["counts"] = float(counts[masks[name]].sum())
    side_mask = masks["left"] | masks["right"]
    side_width = windows["left"]["width_keV"] + windows["right"]["width_keV"]
    side_counts = float(counts[side_mask].sum())
    weights, net = [], {}
    for name in peaks:
        scale = windows[name]["width_keV"] / side_width
        w = masks[name].astype(float) - scale*side_mask
        weights.append(w)
        net[name] = {
            "value": float(w @ counts),
            "error": float(np.sqrt((w*w) @ variance)),
            "gross_counts": windows[name]["counts"],
            "background_counts": float(scale*side_counts),
            "background_scale": float(scale),
        }
    weights = np.asarray(weights)
    covariance = (weights*variance) @ weights.T
    sum_weights = weights.sum(axis=0)
    result = {
        "sigma_keV": {name: float(sigmas[name]) for name in peaks},
        "sigma_source": "detector YAML eres_quadratic",
        "n_sigma": float(nsigma), "windows": windows,
        "background_density_counts_per_keV": side_counts/side_width,
        "peaks": net, "peak_order": list(peaks), "covariance": covariance,
        "sum": {"value": float(sum_weights @ counts),
                "error": float(np.sqrt((sum_weights**2) @ variance))},
        "assumption": "Residual local continuum after independent background subtraction; propagated bin variances; fixed windows",
        "gaussian_acceptance_corrected": False,
    }
    return result


def count_around_local_maxima(counts, bins, nominal, sidebands, resolution, nsigma, variance=None):
    counts = np.asarray(counts, dtype=float)
    bins = np.asarray(bins, dtype=float)
    centers = (bins[:-1] + bins[1:]) / 2
    sigmas = {name: extract_sigma(mu, resolution) for name, mu in nominal.items()}
    peak_centers = {}
    search = {}
    for name, mu in nominal.items():
        sigma = sigmas[name]
        lo, hi = mu - 3.5 * sigma, mu + 3.5 * sigma
        candidates = np.flatnonzero((centers >= lo) & (centers <= hi))
        if not candidates.size or not np.any(counts[candidates] > 0):
            raise ValueError(f"No occupied bin in the search window for {name}: {lo:g}–{hi:g} keV")
        tied = candidates[counts[candidates] == counts[candidates].max()]
        index = tied[np.argmin(np.abs(centers[tied] - mu))]
        peak_centers[name] = float(centers[index])
        search[name] = dict(nominal_keV=mu, search_range_keV=[lo, hi],
                            maximum_bin_center_keV=peak_centers[name],
                            maximum_bin_counts=float(counts[index]))

    result = count_region(counts, bins, peak_centers, sidebands, sigmas, nsigma, variance=variance)
    result["peak_search"] = search
    result["resolution_metadata"] = resolution
    result["assumption"] = (
        "Locally constant continuum; independent Poisson bins; "
        "uncertainties conditional on the selected window centers"
    )
    return result


def counting_method60(counts, bins, resolution, variance=None):
    sigmas = {"N60": extract_sigma(59.5, resolution)}
    result = count_region(counts, bins, {"N60": 59.5},
                          {"left": (56.5, 57.5), "right": (61.5, 62.5)},
                          sigmas, counting_nsigma60, variance=variance)
    result["resolution_metadata"] = resolution
    return result


def counting_method100(counts, bins, resolution, variance=None):
    sigmas = {"N99": extract_sigma(99.0, resolution),
              "N103": extract_sigma(103.0, resolution)}
    result = count_region(counts, bins, {"N99": 99.0, "N103": 103.0},
                          {"left": (94.0, 96.0), "right": (105.0, 107.0)},
                          sigmas, counting_nsigma100, variance=variance)
    result["resolution_metadata"] = resolution
    return result


def counting_ratio(r60, r100):
    n, en = r60["peaks"]["N60"]["value"], r60["peaks"]["N60"]["error"]
    d, ed = r100["sum"]["value"], r100["sum"]["error"]
    result = dict(value=None, error=None, definition="N60 / (N99 + N103)",
                  uncertainty_method="Poisson delta method; shared-sideband covariance included; conditional on selected windows",
                  denominator=d, denominator_error=ed,
                  check_counts=bool(n <= 0 or d <= 0))
    if d > 0:
        result.update(value=float(n/d), error=float(np.sqrt(en**2/d**2+n**2*ed**2/d**4)))
    return result


def plot_counting_regions(counts, bins, counting, detector, run, meta, regions=("60", "100")):
    fig, axes = plt.subplots(1, len(regions), squeeze=False,
                             figsize=(5 * len(regions), 4), dpi=dpi, layout="constrained")
    limits_by_region = {"60": (48, 64), "100": (93, 108)}
    colors = {"left": "lightgreen", "right": "green", "N60": "lightcoral",
              "N99": "lightcoral", "N103": "salmon"}
    labels = {"left": "Left sideband", "right": "Right sideband",
              "N60": "59.5 keV window", "N99": "99 keV window", "N103": "103 keV window"}
    for ax, region in zip(axes[0], regions):
        limits = limits_by_region[region]
        r = counting[region]
        ax.stairs(counts, bins, color="navy", linewidth=.8, label="Calibrated data (QC) − scaled background", zorder=10)
        for name, window in r["windows"].items():
            low, high = window["actual_range_keV"]
            mask = (bins[:-1] >= low-1e-9) & (bins[1:] <= high+1e-9)
            idx = np.flatnonzero(mask)
            if not idx.size:
                continue
            ax.stairs(counts[idx], bins[idx[0]:idx[-1]+2], fill=True,
                      color=colors[name], alpha=.5,
                      label=f"{labels[name]}: {window['counts']:.0f}")
        visible = (bins[:-1] < limits[1]) & (bins[1:] > limits[0])
        positive = counts[visible & (counts > 0)]
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=min(0., float(counts[visible].min())*1.2),
                    top=max(2., positive.max()*5) if positive.size else 10.)
        ax.set_xlim(*limits)
        ax.set_title("59.5 keV" if region == "60" else "99–103 keV")
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel(f"Counts / {bins[1]-bins[0]:g} keV")
        ax.tick_params(labelsize=7)
        ax.legend(frameon=False, fontsize=6, loc="upper left")
        text = "\n".join(f"{name} net = {p['value']:.0f} ± {p['error']:.0f}"
                         for name, p in r["peaks"].items())
        ax.text(.98, .97, text, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    title = f"{detector}/{run} — QC — counting method"
    pos = meta.get("source_position", {})
    if pos:
        title += f"\nr={pos.get('r_in_mm')} mm, z={pos.get('z_in_mm')} mm, φ={pos.get('phi_in_deg')}°"
    ratio = counting["ratio"]
    if ratio["value"] is not None:
        title += f" | N60/(N99+N103)={ratio['value']:.4f}"
        if ratio.get("error") is not None:
            title += f" ± {ratio['error']:.4f}"
    fig.suptitle(title, fontsize=8)
    return fig


def step_density(x, mu, sigma, height, xlo, xhi):
    """Low-energy step S*Phi((mu-x)/sigma), using pygama.step.

    pygama normalizes (1-erf) over the fit range; undo that
    normalization so height retains units counts/keV.
    """
    if height == 0:
        return np.zeros_like(x, dtype=float)
    area = height * float(np.diff(step_primitive(np.array([xlo, xhi]), mu, sigma))[0])
    return area * pgf.step.get_pdf(np.asarray(x, float), xlo, xhi, mu, sigma, -1.0)


def density60(x, p, xlo, xhi):
    n, mu, sigma, nt, tau, background, step, n57, m57, s57, n53, m53, s53 = p
    out = {
        "gaussian": n * pgf.gaussian.get_pdf(x, mu, sigma),
        "gaussian_57": n57 * pgf.gaussian.get_pdf(x, m57, s57),
        "gaussian_53": n53 * pgf.gaussian.get_pdf(x, m53, s53),
        # Positive tau in pygama.exgauss gives the LOW-energy tail.
        "tail": nt * pgf.exgauss.get_pdf(x, mu, sigma, tau),
        "continuum": background + step_density(x, mu, sigma, step, xlo, xhi),
    }
    out["total"] = sum(out.values())
    return out


def density100(x, p, xlo, xhi):
    n99, m99, s99, n103, m103, s103, n101, m101, s101, bg, step = p
    out = {
        "gaussian_99": n99 * pgf.gaussian.get_pdf(x, m99, s99),
        "gaussian_103": n103 * pgf.gaussian.get_pdf(x, m103, s103),
        "gaussian_101": n101 * pgf.gaussian.get_pdf(x, m101, s101),
        "step_99": step_density(x, m99, s99, step, xlo, xhi),
        "step_103": step_density(x, m103, s103, step, xlo, xhi),
        "background": np.full_like(x, bg),
    }
    out["total"] = sum(out.values())
    return out


def fit_region_pygama(counts, bins, region):
    """Modern pygama least squares with Poisson variances at bin centers.

    This is an adaptation of the legacy fit, not a bitwise reproduction.
    Areas N are total Gaussian counts; B and S are counts/keV.
    Empty bins are excluded by pygama's Least Squares implementation.
    """
    counts, bins = np.asarray(counts, float), np.asarray(bins, float)
    if (counts.ndim != 1 or bins.ndim != 1 or bins.size != counts.size+1
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or not np.isfinite(bins).all() or np.any(np.diff(bins) <= 0)):
        raise ValueError("Invalid histogram")
    fit_range = fit_range60 if region == "60" else fit_range100
    idx = np.flatnonzero((bins[:-1] >= fit_range[0]-1e-9) & (bins[1:] <= fit_range[1]+1e-9))
    if not idx.size:
        raise ValueError("No bins in fit range")
    edges = bins[idx[0]:idx[-1]+2]
    y = counts[idx[0]:idx[-1]+1]
    widths = np.diff(edges)
    if not np.allclose(widths, widths[0]):
        raise ValueError("Uniform bins are required for center-evaluated least squares")
    width = float(widths[0])
    xlo, xhi = float(edges[0]), float(edges[-1])
    centers = (edges[:-1]+edges[1:])/2
    background = max(float(np.percentile(y/width, 10)), 1e-3)
    def area_guess(mu, sigma):
        h = max(float(y[np.argmin(abs(centers-mu))]/width-background), 1.)
        return h*np.sqrt(2*np.pi)*sigma
    if region == "60":
        names = names60
        density = density60
        p0 = [area_guess(59.45, .3), 59.5, .3,
              area_guess(59.45, .3)*.1, 1., background, background*.5,
              area_guess(57., .3), 57., .3,
              area_guess(53., .3), 53., .3]
        limits = [(0., None), (58.8, 62), (.02, 1.5),
                  (0., None), (.02, 10.), (0., None), (0., None),
                  (0., None), (56.5, 58.5), (.02, None),
                  (0., None), (51.5, 56.5), (.02, None)]
        def model(x, N60, mu60, sigma60, N60_tail, tau60, B60, S60,
                  N57, mu57, sigma57, N53, mu53, sigma53):
            return width*density60(
                x, (N60, mu60, sigma60, N60_tail, tau60, B60, S60,
                    N57, mu57, sigma57, N53, mu53, sigma53), xlo, xhi)["total"]
        sigma_indices = {"60": 2, "57": 9, "53": 12}
    else:
        names = names100
        density = density100
        #small_mu = 100.5 if current_fit_detector == "V08682A" else 101.
        p0 = [area_guess(99., .5), 99., .5,
              area_guess(103., .5), 103., .5,
              area_guess(small_mu, .5)*.1, small_mu, .5,
              background, background*.5]
        # Bounds keep the three components identifiable. Shared step height.
        limits = [(0., None), (98.5, 99.5), (.02, 1.5),
                  (0., None), (102.5, 103.5), (.02, 1.5),
                  (0., None), (100., 101.6), (.02, 1.5),
                  (0., None), (0., None)]
        def model(x, N99, mu99, sigma99, N103, mu103, sigma103,
                  N101, mu101, sigma101, B100, S100):
            return width*density100(x, (N99, mu99, sigma99, N103, mu103, sigma103,
                                       N101, mu101, sigma101, B100, S100), xlo, xhi)["total"]
        sigma_indices = {"99": 2, "103": 5, "101": 8}
    if np.count_nonzero(y > 0) <= len(p0):
        raise ValueError("Too few nonempty bins for least-squares fit")
    coeff, reported_errors, cov = pgb.fit_binned(
        func=model, hist=y, bins=edges, var=y, guess=np.asarray(p0),
        cost_func="Least Squares", extended=True,
        bounds={name: bound for name, bound in zip(names, limits)},
    )
    p = np.asarray(list(coeff), float)
    errors = np.asarray(list(reported_errors), float)
    if not np.isfinite(p).all() or not np.isfinite(model(centers, *p)).all():
        raise RuntimeError("Non-finite fit parameters or predictions")
    covariance = np.full((len(p), len(p)), np.nan) if cov is None else np.asarray(cov, float)
    expected = model(centers, *p)
    if np.any(expected < 0):
        raise RuntimeError("Negative expected counts")
    used = y > 0
    residuals = np.full(y.shape, np.nan)
    residuals[used] = (y[used]-expected[used])/np.sqrt(y[used])
    chisquare = float(np.sum(residuals[used]**2))
    ndof = int(used.sum()-len(p))
    active = np.zeros(len(p), int)
    for i, (lo, hi) in enumerate(limits):
        if lo is not None and np.isclose(p[i], lo, atol=1e-7, rtol=1e-5): active[i] = -1
        if hi is not None and np.isclose(p[i], hi, atol=1e-7, rtol=1e-5): active[i] = 1
    full_rank = bool(np.isfinite(covariance).all() and np.linalg.matrix_rank(covariance) == len(p))
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise RuntimeError("Pygama returned invalid parameter errors")
    # Continuous plotting; expected counts in the fit use the same midpoint model.
    components = {k: v*width for k, v in density(centers, p, xlo, xhi).items()}
    safe_expected = np.maximum(expected, 1e-12)
    deviance = float(2*np.sum(safe_expected-y+xlogy(y, y/safe_expected)))
    fwhms = {label: dict(value=float(2.35482*p[i]), error=float(2.35482*errors[i]))
             for label, i in sigma_indices.items()}
    first = "60" if region == "60" else "99"
    return dict(parameters=p, errors=errors, covariance=covariance,
                edges=edges, counts=y, components=components,
                residuals=residuals, deviance=deviance, ndof=ndof,
                chi_square=chisquare, p_value=float(chi2.sf(chisquare, ndof)),
                full_rank=full_rank, at_bounds=bool(np.any(active)), active_mask=active,
                nfev=None, message="pygama fit_binned: Least Squares; wrapper does not expose Minuit convergence status",
                fwhm=fwhms[first]["value"], fwhm_error=fwhms[first]["error"],
                fwhm_reference=first, fwhm_peaks=fwhms,
                area_peak=float(p[0]), fit_method="pygama.math.binned_fitting.fit_binned / Least Squares")


current_fit_detector = None


def run_supplied_fit(counts, bins, region, variance=None):
    try:
        resolution = load_counting_resolution(current_fit_detector)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{current_fit_detector}: initial sigma fallback 0.30 keV: {exc}")
        sigma_guess = None
    else:
        sigma_guess = lambda energy: extract_sigma(energy, resolution)
    function = fit_hs6_60_supplied if region == "60" else fit_hs6_100_supplied
    result = function(counts, bins, region=region, sample="data",
                      detector=current_fit_detector, plot=False, sigma_guess=sigma_guess, variance=variance)
    names = names60 if region == "60" else names100
    if result["parameter_names"] != names:
        raise RuntimeError("Unexpected supplied-fit parameter order")
    cov = result["covariance"]
    expected = np.maximum(result["components"]["total"], 1e-12)
    observed = result["counts"]
    reference = "60" if region == "60" else "99"
    result.update(
        full_rank=bool(np.isfinite(cov).all() and np.linalg.matrix_rank(cov) == len(names)),
        deviance=None,
        fwhm=result["fwhm_peaks"][reference]["value"],
        fwhm_error=result["fwhm_peaks"][reference]["error"],
        fwhm_reference=reference, nfev=None,
        message="Supplied pygama fit; Minuit convergence status not exposed",
        fit_method="Supplied HS6 models / signed least squares with absolute propagated variances",
    )
    return result


def fit_am60(counts, bins, variance=None):
    return run_supplied_fit(counts, bins, "60", variance=variance)


def fit_hs6_60_supplied(
    counts,
    bins,
    region="60",
    sample="data",
    variance=None,
    fit_range=None,
    detector=None,
    plot=True,
    log_scale=True,
    sigma_guess=None,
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
        + un solo step a 99 keV + fondo lineare.
        B100 e L100: livelli della retta ai bordi destro e sinistro.
        Altezza dello step = B100*S100; pendenza libera tramite L100.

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

    if not np.isfinite(counts).all():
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
            (52.0, 62.0)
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
        sigma = builtins.float((sigma_guess(energy) if sigma_guess is not None else 0.30))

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
            area * 0.1, 1.0,
            background_guess, 0.5,
        ]

        limits = [
            (0, None), (58.8, 60.3), (1e-6, None),
            (0, None), (0.02, 10),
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

    coefficients, fit_errors, cov = signed_fit_binned(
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
        builtins.float(chi2.sf(chi_square, ndof))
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
        "p_value": p_value,
        "at_bounds": bool(np.any(active_mask)),
        "active_mask": active_mask,
        "figure": None,
    }

    result["evaluate_density"] = lambda values: density(np.asarray(values, float), parameters)

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(f"\n{sample.upper()} — regione {region} keV")

    for name, value, error in zip(names, parameters, errors):
        print(f"{name:12s} = {value:.6g} ± {error:.3g}")

    print("\nLivelli del fondo (counts/keV):")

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

    # ========================================================
    # OPTIONAL PLOT
    # ========================================================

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
            ax.set_yscale("symlog", linthresh=1)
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

def fit_hs6_100_supplied(
    counts,
    bins,
    region="60",
    sample="data",
    variance=None,
    fit_range=None,
    detector=None,
    plot=True,
    log_scale=True,
    sigma_guess=None,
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

    if not np.isfinite(counts).all():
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
            (52.0, 62)
            if region == "60"
            else (97.5, 104.5)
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
        sigma = builtins.float((sigma_guess(energy) if sigma_guess is not None else 0.30))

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
            (0, None), (98.0, 100.0), (1e-6, None),
            (0, None), (102.0, 104.0), (1e-6, None),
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

    coefficients, fit_errors, cov = signed_fit_binned(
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
        builtins.float(chi2.sf(chi_square, ndof))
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

    result["evaluate_density"] = lambda values: density(np.asarray(values, float), parameters)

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
    # ========================================================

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
            ax.set_yscale("symlog", linthresh=1)
            positive = y[y > 0]

            if positive.size:
                ymax = np.maximum(
                    y.max(),
                    np.max(smooth["total"]) * width,
                )

                ax.set_ylim(10, ymax * 3)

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


def fit_am100(counts, bins, variance=None):
    return run_supplied_fit(counts, bins, "100", variance=variance)


def discover_detectors():
    found = set()
    if hit_root.exists():
        found.update(d.name for d in hit_root.iterdir()
                     if d.is_dir() and (d/campaign/measure).is_dir())
    cached = calibration_dir
    if cached.exists():
        found.update(d.name for d in cached.iterdir()
                     if d.is_dir() and any(d.glob(f"run*/*_{measure}_run*_e_cal.npy")))
    return sorted(found) if detectors is None else list(dict.fromkeys(detectors))


def discover_runs(detector, db):
    run = "run0001"
    if run in calibration.get(detector, {}).get(measure, {}):
        return [run]
    return []


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fit_summary(result, names):
    return {
        "parameters": {name: {"value": float(v), "error": float(e)}
                       for name, v, e in zip(names, result["parameters"], result["errors"])},
        "parameter_order": names,
        "fit_method": result["fit_method"],
        "chi_square": result["chi_square"],
        "p_value": result["p_value"],
        "fwhm_reference": result["fwhm_reference"],
        "fwhm_peaks": result["fwhm_peaks"],
        "covariance": result["covariance"],
        "fit_range_keV": [result["edges"][0], result["edges"][-1]],
        **{key: result[key] for key in ["fwhm", "fwhm_error", "deviance", "ndof",
           "full_rank", "at_bounds", "active_mask", "nfev", "message"]},
    }


def save_fit_npz(path, result, names, detector, run):
    np.savez_compressed(path, detector=detector, run=run, qc_applied=True, parameter_names=np.array(names),
                        **{k: result[k] for k in ["parameters", "errors", "covariance",
                          "edges", "counts", "residuals", "active_mask"]},
                        **{f"model_{k}": v for k, v in result["components"].items()})


def plot_two_regions(results, detector, run, meta, ratio):
    fig, axes = plt.subplots(1, len(results), squeeze=False,
                             figsize=(5 * len(results), 4), layout="constrained", dpi=dpi)
    colors = {"total": "darkorange", "gaussian": "crimson", "tail": "green",
              "gaussian_57": "purple", "gaussian_53": "teal",
              "continuum": "gray", "gaussian_99": "crimson", "gaussian_101": "deepskyblue",
              "gaussian_103": "green", "step_99": "purple", "step_103": "brown", "background": "gray"}
    for ax, (region, result) in zip(axes[0], results.items()):
        ax.set_title(f"{region} keV", fontsize=9)
        ax.set_xlabel("Energy (keV)", fontsize=8)
        ax.tick_params(labelsize=7)
        if result is None:
            ax.text(.5, .5, "Fit unavailable: see results.json", ha="center", transform=ax.transAxes)
            continue
        edges = result["edges"]
        widths = np.diff(edges)
        ax.stairs(result["counts"], edges, color="navy", linewidth=.8, label="Calibrated data (QC) − scaled background")
        # Smooth curves evaluated with the SAME midpoint convention as the fit.
        smooth_x = np.linspace(edges[0], edges[-1], 3000)
        smooth = result["evaluate_density"](smooth_x)
        for key, values in result["components"].items():
            curve = smooth[key] * widths[0]
            ax.plot(smooth_x, np.where(curve > 0, curve, np.nan), color=colors.get(key, {"gaussian_60": "crimson", "step_60": "purple"}.get(key, "gray")),
                      linestyle="-" if key == "total" else "--", linewidth=.9,
                      label=key.replace("_", " "))
        ax.set_yscale("symlog", linthresh=1)
        positive = result["counts"][result["counts"] > 0]
        ax.set_ylim(min(0., float(result["counts"].min())*1.2),
                    max(result["counts"].max(), result["components"]["total"].max())*3)
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylabel(f"Counts / {widths[0]:g} keV", fontsize=8)
        indices = [0] if region == "60" else [0, 6, 3]
        labels = ["N60"] if region == "60" else ["N99", "N101", "N103"]
        text = "\n".join(f"{name} = {result['parameters'][i]:.0f} ± {result['errors'][i]:.0f}"
                         for name, i in zip(labels, indices))
        
        for peak, width_info in result["fwhm_peaks"].items():
            text += f"\nFWHM {peak} = {width_info['value']:.3f} ± {width_info['error']:.3f} keV"
        text += f"\nχ²/ndof = {result['chi_square']:.1f}/{result['ndof']}"
        ax.text(.98, .97, text, transform=ax.transAxes, ha="right", va="top", fontsize=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
        ax.legend(fontsize=6, loc="upper left", frameon=False)
    title = f"{detector}/{run} — QC"
    pos = meta.get("source_position", {})
    if pos:
        title += f" | r={pos.get('r_in_mm')} mm, z={pos.get('z_in_mm')} mm, φ={pos.get('phi_in_deg')}°"
    if ratio["value"] is not None:
        error = ratio["error"]
        title += f" | N60/(N99+N103)={ratio['value']:.4f}"
        if error is not None:
            title += f" ± {error:.4f}"
    fig.suptitle(title, fontsize=9)
    return fig


# ============================================================
# SLOW PULSE OBSERVABLE: (35–40 minus scaled 77–82) / N60
# ============================================================

# ============================================================
# DLF signal window: 35–40 keV; background window: 77–82 keV.
# ============================================================

def calculate_odlf(counts, bins, peak60, fit60=None, variance=None):
    counts, bins = np.asarray(counts, float), np.asarray(bins, float)
    if (counts.ndim != 1 or bins.ndim != 1 or bins.size != counts.size+1
            or not np.isfinite(counts).all()
            or not np.isfinite(bins).all() or np.any(np.diff(bins) <= 0)):
        raise ValueError("Invalid histogram for O_DLF")
    variance_bins = checked_variance(counts, variance)
    centers = (bins[:-1]+bins[1:])/2
    widths = np.diff(bins)
    windows = {}
    for name, low, high in [
        ("slow_pulse", 35., 40.), ("background", 77., 82.),
        ("slow_pulse_inner", 35., 40.),
        ("background_alternative", 77., 82.),
    ]:
        mask = (centers >= low) & (centers < high)
        idx = np.flatnonzero(mask)
        if not idx.size or low < bins[0] or high > bins[-1]:
            raise ValueError(f"Window unavailable: {low}–{high} keV")
        number = float(counts[mask].sum())
        windows[name] = dict(
            requested_range_keV=[low, high],
            actual_range_keV=[float(bins[idx[0]]), float(bins[idx[-1]+1])],
            width_keV=float(widths[mask].sum()), counts=number,
            error=float(np.sqrt(variance_bins[mask].sum())),
            variance=float(variance_bins[mask].sum()),
        )
    signal, background = windows["slow_pulse"], windows["background"]
    scale = signal["width_keV"]/background["width_keV"]
    sp = signal["counts"]-scale*background["counts"]
    s, b = signal["counts"], background["counts"]
    total = s + b
    variance = signal["variance"] + scale**2*background["variance"]
    result = dict(
        definition="[N(35–40 keV) − scale*N(77–82 keV)] / N60",
        windows=windows, background_scale=float(scale),
        SP_net=dict(value=float(sp), error=float(np.sqrt(variance))),
        N60_net=None, ratio=dict(value=None, error=None),
        uncertainty_method="Independent Poisson windows; delta method; independent N60; fixed windows",
        check_counts=bool(sp <= 0),
    )
    result["ratio_fit"] = dict(value=None, error=None)
    result["N60_fit"] = dict(value=None, error=None)
    if fit60 is not None:
        parameter_names = fit60.get("parameter_names", fit60.get("parameter_order", names60))
        i = list(parameter_names).index("N60")
        n_fit = float(fit60["parameters"][i])
        covariance = fit60.get("covariance")
        if covariance is not None:
            var_fit = float(np.asarray(covariance)[i, i])
        else:
            error_fit = float(fit60["errors"][i])
            var_fit = error_fit**2 if np.isfinite(error_fit) and error_fit >= 0 else np.nan
        valid_variance = np.isfinite(var_fit) and var_fit >= 0
        result["N60_fit"] = dict(value=n_fit if np.isfinite(n_fit) else None,
                                 error=float(np.sqrt(var_fit)) if valid_variance else None)
        if np.isfinite(n_fit) and n_fit > 0:
            result["ratio_fit"]["value"] = float(sp/n_fit)
            if valid_variance:
                result["ratio_fit"]["error"] = float(np.sqrt(
                    variance/n_fit**2 + sp**2*var_fit/n_fit**4))
    if not peak60 or peak60.get("value") is None:
        return result
    n = float(peak60["value"])
    e = peak60.get("error")
    if not np.isfinite(n):
        return result
    valid_error = e is not None and np.isfinite(float(e)) and float(e) >= 0
    result["N60_net"] = dict(value=n, error=float(e) if valid_error else None)
    result["check_counts"] = bool(sp <= 0 or n <= 0)
    if n > 0:
        result["ratio"]["value"] = float(sp/n)
        if valid_error:
            result["ratio"]["error"] = float(np.sqrt(variance/n**2+sp**2*float(e)**2/n**4))
    return result



def plot_odlf_windows(counts, bins, result, detector, run, meta):
    counts, bins = np.asarray(counts), np.asarray(bins)
    centers = (bins[:-1]+bins[1:])/2
    fig, ax = plt.subplots(figsize=(5, 4), dpi=dpi, layout="constrained")
    ax.stairs(counts, bins, color="gray", fill=True, alpha=.4, linewidth=.8, label="Calibrated data (QC) − scaled background")
    for name, color, alpha in [
        ("background_alternative", "royalblue", .5),
        ("background", "deepskyblue", .5),
        ("slow_pulse", "lightgreen", .5),
        ("slow_pulse_inner", "green", .6),
    ]:
        w = result["windows"][name]
        low, high = w["requested_range_keV"]
        idx = np.flatnonzero((centers >= low) & (centers < high))
        ax.stairs(counts[idx], bins[idx[0]:idx[-1]+2], fill=True,
                  color=color, alpha=alpha,
                  label=f"{low:g}–{high:g} keV: {w['counts']:,.0f} counts")
    ax.stairs(counts, bins, color="gray", linewidth=.6, zorder=10)
    sp, ratio = result["SP_net"], result["ratio"]
    text = f"SP net = {sp['value']:,.0f} ± {sp['error']:,.0f}"
    if ratio["value"] is not None:
        text += f"\nO_DLF = {ratio['value']:.4g}"
        if ratio["error"] is not None:
            text += f" ± {ratio['error']:.2g}"
    fit_ratio = result["ratio_fit"]
    if fit_ratio["value"] is not None:
        text += f"\nSP/N60 (fit) = {fit_ratio['value']:.4g}"
        if fit_ratio["error"] is not None:
            text += f" ± {fit_ratio['error']:.2g}"
    ax.text(.98, .97, text, transform=ax.transAxes, ha="right", va="top", fontsize=7,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    visible = (centers >= 5) & (centers < 150)
    positive = counts[visible & (counts > 0)]
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(5, 150)
    ax.set_ylim(min(0., float(counts[visible].min())*1.2),
                max(2., positive.max()*3) if positive.size else 10.)
    ax.set_xlabel("E (keV)")
    widths = np.diff(bins)
    ax.set_ylabel(f"Counts / {widths[0]:g} keV" if np.allclose(widths, widths[0]) else "Counts / bin")
    title = f"{detector}/{run} — {measure} — QC"
    pos = meta.get("source_position", {})
    if pos:
        title += f"\nr={pos.get('r_in_mm')} mm, z={pos.get('z_in_mm')} mm, φ={pos.get('phi_in_deg')}°"
    ax.set_title(title, fontsize=8)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    return fig


def save_plot_formats(fig, directory, stem):
    try:
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"{stem}.{extension}", dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)


def main():
    global current_fit_detector
    output_dir.mkdir(parents=True, exist_ok=True)
    db = dbetto.TextDB(metadata_path)
    all_results, rows = {}, []
    detector_list = discover_detectors()
    if not detector_list:
        raise RuntimeError("Nessun detector trovato: controllare version e percorsi")
    for detector in detector_list:
        current_fit_detector = detector
        all_results[detector] = {}
        for run in discover_runs(detector, db):
            print(f"\n{detector}/{run}", flush=True)
            directory = output_dir/detector/run
            directory.mkdir(parents=True, exist_ok=True)
            record = dict(detector=detector, run=run, version=version,
                          campaign=campaign, measurement=measure, errors=[],
                          qc_applied=True,
                          qc_selection=QC_SELECTION)
            fits = {"60": None, "100": None}
            counts, bins = None, None
            record["counting_method"] = None
            try:
                meta = db.hardware.configuration[detector][campaign][measure][run]
            except (KeyError, AttributeError, TypeError, FileNotFoundError) as exc:
                meta = {}
                record["errors"].append(f"Metadata unavailable: {exc}")
            record["metadata"] = {
                "source_position": dict(meta.get("source_position", {})),
                "live_time_s": meta.get("run_live_time_in_s"),
                "high_voltage_V": meta.get("high_voltage_in_V"),
            }
            try:
                source_counts, bins = load_histogram(detector, run)
                counts, bin_variance, bkg_counts, bkg_info = load_background_subtracted(
                    detector, run, db, bins, source_counts)
                record["background_subtraction"] = bkg_info
                np.savez_compressed(directory/"background_subtracted_spectrum.npz",
                    bins=bins, counts_source=source_counts, counts_background=bkg_counts,
                    alpha=bkg_info["alpha"], counts=counts, variance=bin_variance,
                    error=np.sqrt(bin_variance))

                for region, fit_function, names in [("60", fit_am60, names60), ("100", fit_am100, names100)]:
                    try:
                        result = fit_function(counts, bins, variance=bin_variance)
                        fits[region] = result
                        record[f"fit_{region}"] = fit_summary(result, names)
                        save_fit_npz(directory/f"fit_{region}.npz", result, names, detector, run)
                    except Exception as exc:
                        record[f"fit_{region}"] = None
                        record["errors"].append(f"Fit {region}: {type(exc).__name__}: {exc}")
            except Exception as exc:
                record["errors"].append(f"Histogram: {type(exc).__name__}: {exc}")
            ratio = dict(value=None, error=None, definition="N60 / (N99 + N103)",
                         uncertainty_method="Delta method; includes Cov(N99,N103); disjoint fit windows")
            if all(v is not None for v in fits.values()):
                r60, r100 = fits["60"], fits["100"]
                n60 = r60["parameters"][0]
                denominator = r100["parameters"][0]+r100["parameters"][3]
                if denominator > 0:
                    ratio["value"] = float(n60/denominator)
                    variance = np.nan
                    cov = r100["covariance"]
                    #var_d = cov[0, 0]+cov[3, 3]+2*cov[0, 3]
                    #variance = r60["covariance"][0, 0]/denominator**2 + n60**2*var_d/denominator**4
                    # Errori sulle aree, restituiti direttamente dai due fit.
                    err60 = float(r60["errors"][0])
                    err99 = float(r100["errors"][0])
                    err103 = float(r100["errors"][3])
                    
                    # I picchi a 99 e 103 keV sono fittati insieme.
                    cov99_103 = float(r100["covariance"][0, 3])
                    var_d = err99**2 + err103**2 + 2.0 * cov99_103
                    
                    if np.isfinite(var_d) and var_d >= 0:
                        variance = (
                            (err60 / denominator)**2
                            + (ratio["value"] / denominator)**2 * var_d
                        )
                    
                        if np.isfinite(variance):
                            ratio["error"] = float(np.sqrt(variance))
                    if np.isfinite(variance) and variance >= 0:
                        ratio["error"] = float(np.sqrt(variance))
                ratio["check_fit"] = any(r["at_bounds"] or not r["full_rank"] for r in fits.values())
            # Counting remains available even if a shape fit failed.
            if counts is not None:
                try:
                    resolution = load_counting_resolution(detector)
                    record["counting_resolution"] = resolution
                    counting = {"60": counting_method60(counts, bins, resolution, variance=bin_variance),
                                "100": counting_method100(counts, bins, resolution, variance=bin_variance)}
                    counting["ratio"] = counting_ratio(counting["60"], counting["100"])
                    record["counting_method"] = counting
                except Exception as exc:
                    record["errors"].append(f"Counting: {type(exc).__name__}: {exc}")
            record["ratio_counting"] = (
                record["counting_method"]["ratio"] if record["counting_method"] else None)
            record["ratio"] = ratio
            record["DLF"] = None
            if counts is not None:
                try:
                    cm = record.get("counting_method") or {}
                    peak60 = ((cm.get("60") or {}).get("peaks") or {}).get("N60")
                    record["DLF"] = calculate_odlf(counts, bins, peak60, fits.get("60"), variance=bin_variance)
                    fig = plot_odlf_windows(counts, bins, record["DLF"], detector, run, meta)
                    try:
                        fig.savefig(directory/"slow_pulse_windows.png", dpi=dpi, facecolor="white")
                        fig.savefig(directory/"slow_pulse_windows.pdf", facecolor="white")
                    finally:
                        plt.close(fig)
                except Exception as exc:
                    record["errors"].append(f"DLF: {type(exc).__name__}: {exc}")
            record["status"] = "ok" if all(v is not None for v in fits.values()) else "incomplete"
            all_results[detector][run] = record
            save_json(directory/"results.json", record)
            row = dict(detector=detector, run=run, status=record["status"], qc_applied=True,
                       N60_over_N99_plus_N103=ratio["value"], ratio_error=ratio["error"])
            for region, names in [("60", names60), ("100", names100)]:
                result = fits[region]
                for i, name in enumerate(names):
                    row[name] = float(result["parameters"][i]) if result is not None else None
                    row[name+"_error"] = float(result["errors"][i]) if result is not None else None
                for key in ["fwhm", "fwhm_error", "deviance", "ndof", "full_rank", "at_bounds"]:
                    row[f"{key}_{region}"] = result[key] if result is not None else None
            cm = record["counting_method"]
            for name, region in (("N60", "60"), ("N99", "100"), ("N103", "100")):
                p = cm[region]["peaks"][name] if cm else {}
                row[name+"_counting"] = p.get("value")
                row[name+"_counting_error"] = p.get("error")
            row["ratio_counting"] = cm["ratio"]["value"] if cm else None
            row["ratio_counting_error"] = cm["ratio"]["error"] if cm else None
            resolution_info = record.get("counting_resolution") or {}
            row["counting_resolution_file"] = resolution_info.get("file")
            for name, region in (("N60", "60"), ("N99", "100"), ("N103", "100")):
                row[name+"_counting_sigma_keV"] = cm[region]["sigma_keV"][name] if cm else None
            dlf = record.get("DLF") or {}
            sp, odlf = dlf.get("SP_net") or {}, dlf.get("ratio") or {}
            row["SP_net"] = sp.get("value")
            row["SP_net_error"] = sp.get("error")
            row["SP_N60_fit"] = (dlf.get("ratio_fit") or {}).get("value")
            row["SP_N60_fit_error"] = (dlf.get("ratio_fit") or {}).get("error")
            row["O_DLF"] = odlf.get("value")
            row["O_DLF_error"] = odlf.get("error")
            row["errors"] = " | ".join(record["errors"])
            rows.append(row)
            for regions in (("60", "100"), ("60",), ("100",)):
                suffix = "_".join(regions)
                if any(fits[region] is not None for region in regions):
                    try:
                        fig = plot_two_regions(
                            {region: fits[region] for region in regions},
                            detector, run, meta, ratio,
                        )
                        save_plot_formats(fig, directory, f"fits_{suffix}")
                    except Exception as exc:
                        record["errors"].append(f"Fit plot {suffix}: {exc}")
                if record["counting_method"] is not None:
                    try:
                        fig = plot_counting_regions(
                            counts, bins, record["counting_method"], detector,
                            run, meta, regions=regions,
                        )
                        save_plot_formats(fig, directory, f"counting_{suffix}")
                    except Exception as exc:
                        record["errors"].append(f"Counting plot {suffix}: {exc}")
            row["errors"] = " | ".join(record["errors"])
            save_json(directory/"results.json", record)
            # Checkpoint after every run.
            save_json(output_dir/"all_results.json", all_results)
            save_json(output_dir/"parameters_ratios_bkg_subtracted.json",
                      build_parameters_ratios_dictionary(all_results))
            with (output_dir/"summary.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"ratio={ratio['value']} ± {ratio['error']} | {record['status']}", flush=True)
            for error in record["errors"]:
                print(error, flush=True)
    print(f"\nResults saved in {output_dir}", flush=True)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-json", type=Path,
                        help="Nested detector / measurement / run dictionary with a0, a1, a2")
    args = parser.parse_args()
    json_path = args.calibration_json or default_calibration_json
    with json_path.open(encoding="utf-8") as stream:
        calibration = json.load(stream)
    print(f"Calibrazione energetica: {json_path}", flush=True)
    missing = [d for d in discover_detectors() if not discover_runs(d, None)]
    if missing:
        print("Calibrazione HS6 run0001 assente; salto: " + ", ".join(missing), flush=True)
    if not any(discover_runs(d, None) for d in discover_detectors()):
        raise RuntimeError("Nessun detector configurato ha la calibrazione HS6 per run0001.")
    main()
    plot_all_detector_spectra(dbetto.TextDB(metadata_path))
