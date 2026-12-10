"""Calibrate the background run in the first same-card HS6 pair per detector.
Use all selected run files for calibration and the final QC-selected spectrum.
All saved filenames include _HS6.
"""
from pathlib import Path
import json
import re

import dbetto
import lh5
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.figure import Figure
from pygama.pargen import energy_cal as pgc
from pygama.math import distributions as pgf


# ============================================================
# CONFIGURATION
# ============================================================

version = "v1.2.1"
campaign = "c1"
measure = "bkg"
measurement_to_match = "am_HS6_top_dlt"
measurement_run_to_match = None  # Or "run0001" to select that measurement run.

metadata_path = (
    "/global/cfs/projectdirs/m2676/users/ritaferi/HADES_DATA/hades-metadata"
)

# Mantengo il campo del tuo esempio.
# Per partire dall'estimatore NON calibrato:
# energy_field = "hit/cuspEmax_ctc"
energy_field = "hit/cuspEmax_ctc_cal"

energy_parameter = energy_field.rsplit("/", 1)[-1]

input_upper_cut = 8000

# Rilegge i file LH5 anche se esiste la cache.
force_rebuild = False

# Mostra tutti i plot oltre a salvarli.
show_plots = True

dpi = 150
detectors = [
    "V03421A", "V03422A", "V06643A", "V06659A", "V07298B",
    "V07302A", "V07302B", "V07647B", "V10437B", "V10447B",
    "V10784A", "V11924A", "V11925A", "V11947B", "V13044A",
    "V13049A", "V14618A", "V14654A", "V14673A",
]

# Tutti i file del background selezionato sono usati per il fit.

base = Path(
    "/global/cfs/cdirs/m2676/data/teststands/hades/"
    f"prodenv/ref/{version}/generated/tier/hit"
)

cache_dir = (
    Path("/global/cfs/projectdirs/m2676/users/ritaferi/HADES_DATA")
    / "energy_cache"
    / version
    / campaign
)

output_dir = (
    Path("/global/cfs/projectdirs/m2676/users/ritaferi/HADES_DATA")
    / "background_calibration_HS6"
    / version
    / campaign
)

output_dir.mkdir(parents=True, exist_ok=True)

# Spettro finale: bin da 1 keV.
bins_cal = np.linspace(0, 3500, 3501)

peak_pars = [
    (238.632, (5, 5), pgf.hpge_peak),
    (351.932, (4, 4), pgf.hpge_peak),
    (583.191, (20, 20), pgf.hpge_peak),
    (609.31, (20, 20), pgf.hpge_peak),
    (727.330, (30, 30), pgf.hpge_peak),
    (911.204, (10, 10), pgf.hpge_peak),
    (1460.8, (30, 30), pgf.gauss_on_step),
    (1764.494, (30, 30), pgf.gauss_on_step),
    (2103.53, (50, 50), pgf.hpge_peak),
    (2204.210, (50, 50), pgf.hpge_peak),
    (2614.50, (60, 60), pgf.hpge_peak),
]
peak_pars_ene = [entry[0] for entry in peak_pars]

# Eventuali stime iniziali specifiche.
# Unità: keV / unità dell'energia di input.
guess_overrides = {
    # ("V03421A", "run0003"): 2614.553 / 6607,
}

db = dbetto.TextDB(metadata_path)

# Verifica che siano stati importati gli oggetti distribuzione.
assert callable(getattr(pgf.hpge_peak, "required_args", None))
assert callable(getattr(pgf.gauss_on_step, "required_args", None))


# ============================================================
# FIRST SAME-CARD MEASUREMENT / BACKGROUND PAIR
# ============================================================

def find_same_card_runs(
    db,
    detector,
    measure="am_HS6_top_dlt",
    version="v1.2.1",
    campaign="c1",
    measurement_run=None,
):
    root = Path(
        "/global/cfs/cdirs/m2676/data/teststands/hades/"
        f"prodenv/ref/{version}/generated/tier/hit/"
        f"{detector}/{campaign}"
    )

    if measurement_run is not None:
        match = re.fullmatch(r"(?:run|r)(\d+)", str(measurement_run))
        if match is None:
            raise ValueError(f"Invalid measurement run: {measurement_run!r}")
        measurement_run = f"run{int(match.group(1)):04d}"

    def get_available_runs(measurement, selected_run=None):
        config = db.hardware.configuration[detector][campaign][measurement]
        available = {}
        for candidate_run in sorted(config.keys()):
            if not (candidate_run.startswith("run") and candidate_run[3:].isdigit()):
                continue
            if selected_run is not None and candidate_run != selected_run:
                continue
            try:
                meta = config[candidate_run]
                card = meta["daq_settings"]["flashcam"]["card_interface"]
                if card is None or card == "":
                    raise ValueError("Empty card_interface.")
                live_time = float(meta["run_live_time_in_s"])
                if not np.isfinite(live_time) or live_time <= 0:
                    raise ValueError("Invalid live time.")
                run_tag = f"r{int(candidate_run[3:]):03d}"
                files = sorted((root / measurement).glob(
                    f"char_data-{detector}-{measurement}-{run_tag}-*-tier_hit.lh5"
                ))
                print(
                    f"{detector}/{measurement}/{candidate_run} | "
                    f"Card: {card} | Files: {len(files)}", flush=True,
                )
                if not files:
                    continue
                available[candidate_run] = {
                    "card_interface": card,
                    "metadata": meta,
                    "files": [str(path) for path in files],
                    "live_time_s": live_time,
                    "run_tag": run_tag,
                }
            except (KeyError, FileNotFoundError, TypeError, ValueError) as exc:
                print(f"Skipping {detector}/{measurement}/{candidate_run}: {exc}", flush=True)
        return available

    measurement_runs = get_available_runs(measure, measurement_run)
    background_runs = get_available_runs("bkg")
    for run_measure, data in measurement_runs.items():
        for run_background, bkg in background_runs.items():
            if data["card_interface"] != bkg["card_interface"]:
                continue
            return {
                "detector": detector,
                "measurement_run": run_measure,
                "background_run": run_background,
                "measurement_run_tag": data["run_tag"],
                "background_run_tag": bkg["run_tag"],
                "card_interface": data["card_interface"],
                "measurement_files": data["files"],
                "background_files": bkg["files"],
                "measurement_metadata": data["metadata"],
                "background_metadata": bkg["metadata"],
                "measurement_live_time_s": data["live_time_s"],
                "background_live_time_s": bkg["live_time_s"],
            }
    raise ValueError(
        f"{detector}: no same-card pair with available files for "
        f"{measure}/{measurement_run or 'first available run'}."
    )


# ============================================================
# OUTPUT HELPERS
# ============================================================

def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(
        f"Cannot serialize {type(value).__name__}"
    )


def save_json(data, path):
    path = Path(path)
    if not path.stem.endswith("_HS6"):
        path = path.with_name(f"{path.stem}_HS6{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            data,
            stream,
            indent=4,
            default=json_default,
            ensure_ascii=False,
        )


def save_figure(fig, path):
    path = Path(path)
    if not path.stem.endswith("_HS6"):
        path = path.with_name(f"{path.stem}_HS6{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"Saved plot: {path}", flush=True)

        if show_plots:
            # Notebook: visualizzazione della figura.
            # Terminale: utilizza il backend matplotlib disponibile.
            try:
                from IPython import get_ipython
                in_notebook = get_ipython() is not None
            except ImportError:
                in_notebook = False

            if in_notebook:
                from IPython.display import display
                display(fig)
            else:
                # La figura può essere già stata chiusa da pygama.
                # Il file PNG è comunque salvato.
                if plt.fignum_exists(fig.number):
                    plt.show()

    finally:
        plt.close(fig)


def save_pygama_plot(method, path, *args, **kwargs):
    figures_before = set(plt.get_fignums())

    try:
        result = method(*args, **kwargs)
        fig = None

        if isinstance(result, Figure):
            fig = result

        elif isinstance(getattr(result, "figure", None), Figure):
            fig = result.figure

        elif isinstance(result, (tuple, list)):
            for item in result:
                if isinstance(item, Figure):
                    fig = item
                    break

                if isinstance(
                    getattr(item, "figure", None),
                    Figure,
                ):
                    fig = item.figure
                    break

        if fig is None:
            new_figures = sorted(
                set(plt.get_fignums()) - figures_before
            )

            if new_figures:
                fig = plt.figure(new_figures[-1])

        if fig is None:
            raise RuntimeError(
                "No accessible figure returned by pygama."
            )

        save_figure(fig, path)

    finally:
        for number in set(plt.get_fignums()) - figures_before:
            plt.close(number)


# ============================================================
# LOAD OR BUILD EVENT-ENERGY CACHE
#
# Salva SOLO le energie finite DOPO QC, prima del taglio <8000.
# ============================================================

def read_qc_energies(filename):
    """Select energies and QC flags from the SAME file."""
    hit = lh5.read("hit", str(filename))
    values = np.asarray(hit[energy_parameter].nda, dtype=float)
    discharge = np.asarray(hit["is_discharge"].nda, dtype=bool)
    positive = np.asarray(
        hit["is_positive_polarity_candidate"].nda, dtype=bool
    )
    if (values.ndim != 1 or discharge.shape != values.shape
            or positive.shape != values.shape):
        raise ValueError(f"Energy/QC flag shapes do not match: {filename}")
    mask = np.isfinite(values) & (~discharge) & positive
    selected = values[mask]
    print(
        f"    QC selected: {selected.size:,}/{values.size:,}",
        flush=True,
    )
    return selected


def load_or_build_energies(detector, run, files):
    folder = cache_dir / detector / energy_parameter / "QC"
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / (
        f"{detector}_{measure}_{run}_input_energies_HS6.npy"
    )

    manifest_path = path.with_suffix(".json")

    manifest = {
        "energy_field": energy_field,
        "qc_selection": "finite energy & ~is_discharge & bool(is_positive_polarity_candidate)",
        "files": [
            {
                "path": str(filename),
                "size": filename.stat().st_size,
                "mtime_ns": filename.stat().st_mtime_ns,
            }
            for filename in files
        ],
    }

    cache_matches = False

    if (
        path.exists()
        and manifest_path.exists()
        and not force_rebuild
    ):
        try:
            with manifest_path.open(
                encoding="utf-8"
            ) as stream:
                cache_matches = json.load(stream) == manifest

        except (OSError, ValueError):
            cache_matches = False

    if cache_matches:
        print(
            f"Loading energy cache: {path}",
            flush=True,
        )

        energies = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if energies.ndim != 1:
            raise ValueError(
                "Cached energies must be 1D."
            )

        return energies

    if not files:
        raise FileNotFoundError(
            "No LH5 files available to build the energy cache."
        )

    arrays = []

    for index, filename in enumerate(files, start=1):
        print(
            f"  Reading file {index}/{len(files)}",
            flush=True,
        )

        values = read_qc_energies(filename)

        if values.size:
            arrays.append(values)

    if not arrays:
        raise ValueError("No finite input energies.")

    energies = np.concatenate(arrays)
    del arrays

    print(
        f"Saving input-energy cache: "
        f"{energies.size:,} events "
        f"({energies.nbytes / 1e6:.1f} MB)",
        flush=True,
    )

    np.save(
        path,
        energies,
        allow_pickle=False,
    )

    save_json(manifest, manifest_path)

    return energies


# ============================================================
# PROCESS ONE DETECTOR / RUN
# ============================================================


def serializable(value):
    """Convert pygama/iminuit result containers to JSON-compatible data."""
    from collections.abc import Mapping
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Mapping):
        return {str(k): serializable(v) for k, v in value.items()}
    if hasattr(value, "to_dict"):
        return serializable(value.to_dict())
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serializable(v) for v in value]
    if callable(getattr(value, "required_args", None)):
        return {"name": getattr(value, "name", type(value).__name__),
                "required_args": list(value.required_args())}
    try:
        return [serializable(v) for v in value]
    except TypeError:
        return str(value)


def save_fit_parameters(peak_parameters, run_dir, stem):
    import csv
    save_json(serializable(peak_parameters), run_dir / f"{stem}_fit_parameters_HS6.json")
    rows = []
    for energy, info in peak_parameters.items():
        pars = info.get("parameters")
        errs = info.get("uncertainties", info.get("errors"))
        if pars is None:
            continue
        if hasattr(pars, "to_dict"):
            named = pars.to_dict()
        elif isinstance(pars, dict):
            named = pars
        else:
            func = info.get("function")
            names = list(func.required_args())
            if len(names) != len(pars):
                names = [f"p{i}" for i in range(len(pars))]
            named = dict(zip(names, pars))
        for i, (name, val) in enumerate(named.items()):
            error = None
            if errs is not None:
                try:
                    error = errs[name]
                except (KeyError, TypeError, IndexError):
                    try:
                        error = errs[i]
                    except (KeyError, TypeError, IndexError):
                        pass
            rows.append({"energy_keV": energy, "parameter": name,
                         "value": val, "uncertainty": error})
            print(f"  {energy} keV | {name}: {val} +/- {error}", flush=True)
    with (run_dir / f"{stem}_fit_parameters_HS6.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["energy_keV", "parameter", "value", "uncertainty"])
        writer.writeheader()
        writer.writerows(rows)


def select_calibration_percentile(energies, lower=2600.0, upper=2650.0):
    """Try 99.9, 99.99, ...; return the first value inside the target range.

    This checks the percentile value in the input energy units; it is not
    a fit or an identification of the 2614.553 keV peak.
    """
    energies = np.asarray(energies, dtype=float)
    energies = energies[np.isfinite(energies)]
    if energies.size == 0:
        raise ValueError("No finite events for percentile selection.")

    attempts = []
    previous_q = None
    for n_nines in range(1, 16):
        q = float(100.0 - 10.0 ** (-n_nines))
        # Stop before floating-point rounding turns the percentile into 100.
        if q >= 100.0 or q == previous_q:
            break
        previous_q = q
        value = float(np.percentile(energies, q))
        label = "99." + "9" * n_nines
        attempts.append({"percentile": q, "value": value})
        print(
            f"Trying percentile {label}: {value:.10g} "
            f"(target {lower:g}–{upper:g})",
            flush=True,
        )
        if lower <= value <= upper:
            return q, value, label, attempts
        # Percentiles can only increase as q increases.
        if value > upper:
            break

    raise ValueError(
        f"No tested percentile has a value in [{lower:g}, {upper:g}]. "
        f"Tried: {attempts}. Increasing q cannot recover a value "
        "already above the upper limit."
    )


def process_run(detector, run, meta, files):
    card_interface = meta["daq_settings"]["flashcam"]["card_interface"]
    run_dir = output_dir / detector / run
    run_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{detector}_{measure}_{run}"

    file_names_bkg = [str(filename) for filename in files]
    calibration_files = file_names_bkg
    if not calibration_files:
        raise FileNotFoundError("No background files for calibration.")
    # QC are applied before fitting, independently in every input file.
    calibration_arrays = [read_qc_energies(f) for f in calibration_files]
    e_uncal = np.concatenate(calibration_arrays)
    del calibration_arrays
    # This upper cut is ONLY for fitting, not the final full-run energies.
    e_uncal = e_uncal[e_uncal < input_upper_cut]
    if e_uncal.size == 0:
        raise ValueError("No calibration events after selection.")
    print(f"Files used for calibration: {len(calibration_files)}/{len(files)}", flush=True)
    print(f"Events used for calibration: {e_uncal.size:,}", flush=True)

    percentile_level, percentile, percentile_label, percentile_attempts = (
        select_calibration_percentile(e_uncal, lower=2600.0, upper=2650.0)
    )

    guess_kev = guess_overrides.get((detector, run), 2614.553 / percentile)

    # --------------------------------------------------------
    # INPUT SPECTRUM
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 3),
        layout="constrained",
    )

    ax.hist(
        e_uncal,
        bins=1000,
        histtype="step",
        linewidth=0.8,
    )

    ax.axvline(
        percentile,
        color="orange",
        linestyle="--",
        linewidth=0.8,
        label=f"{percentile_label} percentile = {percentile:.2f}",
    )

    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)

    ax.set_xlabel(energy_parameter)
    ax.set_ylabel("Counts / bin")

    ax.set_title(
        f"{detector}/{run} — input spectrum (QC)"
    )

    ax.legend(
        frameon=False,
        fontsize=8,
    )

    save_figure(
        fig,
        run_dir / f"{stem}_input_spectrum.png",
    )

    # --------------------------------------------------------
    # PYGAMA CALIBRATION
    # --------------------------------------------------------

    hpgecal = pgc.HPGeCalibration(
        "cuspEmax_ctc",  # Nome dell'oggetto come nella chiamata richiesta.
        peak_pars_ene,
        guess_kev=guess_kev,
        deg=2,
        debug_mode=True,
    )

    print("Getting peaks...", flush=True)

    hpgecal.hpge_get_energy_peaks(
        e_uncal
    )

    print("Fitting peaks...", flush=True)

    hpgecal.hpge_fit_energy_peaks(
        e_uncal,
        peak_pars=peak_pars,
        bin_width_kev=0.1,
    )

    if not hpgecal.results:
        raise RuntimeError(
            "Pygama returned no calibration results."
        )

    latest_result = hpgecal.results[
        list(hpgecal.results)[-1]
    ]

    peak_parameters = latest_result.get(
        "peak_parameters", {}
    )

    if not peak_parameters:
        raise RuntimeError(
            "Pygama returned no fitted peak parameters."
        )

    save_fit_parameters(peak_parameters, run_dir, stem)

    coefficients = np.asarray(
        hpgecal.pars,
        dtype=float,
    )

    if (
        coefficients.shape != (3,)
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError(
            f"Invalid calibration coefficients: {coefficients}"
        )

    print(
        f"Coefficients for {detector}/{run}:\n"
        f"  a0 = {coefficients[0]:.10g}\n"
        f"  a1 = {coefficients[1]:.10g}\n"
        f"  a2 = {coefficients[2]:.10g}",
        flush=True,
    )

    # --------------------------------------------------------
    # APPLY CALIBRATION
    #
    # E_cal = a0 + a1 * E_input + a2 * E_input**2
    # --------------------------------------------------------

    # Applica la calibrazione a TUTTE le energie finite DOPO QC del run.
    # Il taglio <8000 serve solo per il fit, non per questo array.
    total_input = load_or_build_energies(detector, run, files)
    e_cal = np.polynomial.polynomial.polyval(total_input, coefficients)
    total_events = int(e_cal.size)
    del total_input
    print(f"TOTAL calibrated events: {total_events:,}", flush=True)

    if not np.isfinite(e_cal).all():
        raise ValueError(
            "Non-finite calibrated energies."
        )

    counts_cal, _ = np.histogram(
        e_cal,
        bins=bins_cal,
    )

    # --------------------------------------------------------
    # SAVE CALIBRATED ENERGIES AND HISTOGRAM
    # --------------------------------------------------------

    energy_path = run_dir / f"{stem}_e_cal_HS6.npy"

    print(
        f"Saving calibrated energies "
        f"({e_cal.nbytes / 1e6:.1f} MB)...",
        flush=True,
    )

    np.save(
        energy_path,
        e_cal,
        allow_pickle=False,
    )

    print(
        f"Saved energies: {energy_path}",
        flush=True,
    )

    np.savez(
        run_dir / f"{stem}_calibrated_spectrum_HS6.npz",
        counts=counts_cal,
        counts_clean=counts_cal,  # Both keys contain the QC-selected spectrum.
        qc_applied=True,
        bins=bins_cal,
        calibration_coefficients=coefficients,
    )

    save_json(
        {
            "detector": detector,
            "run": run,
            "version": version,
            "campaign": campaign,
            "measurement": measure,
            "card_interface": card_interface,
            "energy_field": energy_field,
            "input_upper_cut": input_upper_cut,
            "calibration_files": calibration_files,
            "calibration_file_count": len(calibration_files),
            "calibration_events": e_uncal.size,
            "total_calibrated_events": total_events,
            "guess_kev": guess_kev,
            "initial_percentile_level": percentile_level,
            "initial_percentile_label": percentile_label,
            "initial_percentile_value": percentile,
            "initial_percentile_attempts": percentile_attempts,
            "degree": 2,
            "coefficient_order": [
                "constant",
                "linear",
                "quadratic",
            ],
            "coefficients": coefficients,
            "peak_parameter_keys": [
                str(key) for key in peak_parameters
            ],
            "run_live_time_in_s": meta.get(
                "run_live_time_in_s"
            ),
            "input_files": [
                str(filename) for filename in files
            ],
            "e_cal_file": str(energy_path),
        },
        run_dir / f"{stem}_calibration.json",
    )

    # --------------------------------------------------------
    # PYGAMA DIAGNOSTIC PLOTS
    # --------------------------------------------------------

    plot_errors = []

    plot_settings = [
        (
            "peak_fits",
            hpgecal.plot_fits,
            {
                "figsize": (12, 8),
                "ncols": 4,
                "nrows": 4,
                "fontsize": 9,
            },
        ),
        (
            "calibration_fit",
            hpgecal.plot_cal_fit_with_errors,
            {
                "erange": (0, 3500),
                "figsize": (8, 6),
            },
        ),
    ]

    for plot_name, method, kwargs in plot_settings:
        try:
            save_pygama_plot(
                method,
                run_dir / f"{stem}_{plot_name}.png",
                e_uncal,
                **kwargs,
            )

        except Exception as exc:
            message = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                f"Plot error ({plot_name}): {message}",
                flush=True,
            )

            plot_errors.append({
                "plot": plot_name,
                "error": message,
            })

    resolution_results = {}
    for resolution_model in (pgc.FWHMLinear, pgc.FWHMQuadratic):
        try:
            hpgecal.get_energy_res_curve(
                resolution_model,
                interp_energy_kev={"Qbb": 2039.0},
            )
            model_name = resolution_model.__name__
            for result_dict in reversed(list(hpgecal.results.values())):
                if model_name in result_dict:
                    resolution_results[model_name] = serializable(result_dict[model_name])
                    break
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"Resolution fit error ({resolution_model.__name__}): {message}", flush=True)
            plot_errors.append({"plot": resolution_model.__name__, "error": message})
    save_json(resolution_results, run_dir / f"{stem}_energy_resolution.json")
    if resolution_results:
        try:
            save_pygama_plot(
                hpgecal.plot_eres_fit,
                run_dir / f"{stem}_energy_resolution.png",
                e_uncal,
                figsize=(8, 6),
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"Resolution plot error: {message}", flush=True)
            plot_errors.append({"plot": "energy_resolution", "error": message})

    save_json(
        plot_errors,
        run_dir / f"{stem}_plot_errors.json",
    )

    # --------------------------------------------------------
    # CALIBRATED SPECTRUM
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 3),
        layout="constrained",
    )

    ax.stairs(
        counts_cal,
        bins_cal,
        color="navy",
        linewidth=0.8,
    )

    for energy, _, _ in peak_pars:
        ax.axvline(
            energy,
            color="orange",
            linestyle="--",
            linewidth=0.5,
        )

    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
    ax.set_xlim(0, 3500)

    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts / 1 keV")

    ax.set_title(
        f"{detector}/{run} — {card_interface} — QC"
    )

    save_figure(
        fig,
        run_dir / f"{stem}_calibrated_spectrum.png",
    )

    return {
        "detector": detector,
        "run": run,
        "counts": counts_cal,
        "coefficients": coefficients,
        "energy_path": str(energy_path),
    }


# ============================================================
# FIRST MATCHING BACKGROUND RUN FOR EACH DETECTOR
# ============================================================

entries = []
errors = []
selected_pairs = []

for detector in detectors:
    print(f"\n{'=' * 70}\nDETECTOR: {detector}", flush=True)
    selected_background_run = None
    try:
        pair = find_same_card_runs(
            db,
            detector=detector,
            measure=measurement_to_match,
            version=version,
            campaign=campaign,
            measurement_run=measurement_run_to_match,
        )
        selected_background_run = pair["background_run"]
        meta = pair["background_metadata"]
        files = [Path(filename) for filename in pair["background_files"]]
        selected_pairs.append({
            "detector": detector,
            "measurement": measurement_to_match,
            "measurement_run": pair["measurement_run"],
            "background_run": selected_background_run,
            "card_interface": pair["card_interface"],
            "measurement_live_time_s": pair["measurement_live_time_s"],
            "background_live_time_s": pair["background_live_time_s"],
            "background_files": pair["background_files"],
        })
        save_json(selected_pairs, output_dir / "selected_pairs_HS6.json")
        print(
            f"\nSelected: {measurement_to_match}/{pair['measurement_run']} "
            f"<-> bkg/{selected_background_run}\n"
            f"Card: {pair['card_interface']} | Background files: {len(files)}",
            flush=True,
        )
        entry = process_run(detector, selected_background_run, meta, files)
        entry["measurement"] = measurement_to_match
        entry["measurement_run"] = pair["measurement_run"]
        entry["card_interface"] = pair["card_interface"]
        entries.append(entry)
        print(f"Completed: {detector}/{selected_background_run}", flush=True)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        print(f"ERROR {detector}/{selected_background_run}: {message}", flush=True)
        errors.append({
            "detector": detector,
            "run": selected_background_run,
            "error": message,
        })
    finally:
        save_json(errors, output_dir / "errors_HS6.json")


# ============================================================
# FINAL OVERLAY
# ============================================================

if entries:
    fig, ax = plt.subplots(
        figsize=(10, 5),
        layout="constrained",
    )

    cmap = plt.get_cmap("tab20")

    colors = {
        detector: cmap(index % 20)
        for index, detector in enumerate(detectors)
    }

    available_runs = sorted({
        entry["run"]
        for entry in entries
    })

    line_styles = ["-", "--", ":", "-."]

    styles = {
        run: line_styles[
            index % len(line_styles)
        ]
        for index, run in enumerate(available_runs)
    }

    for entry in entries:
        ax.stairs(
            entry["counts"],
            bins_cal,
            color=colors[entry["detector"]],
            linestyle=styles[entry["run"]],
            linewidth=0.8,
            alpha=0.85,
            label=(
                f"{entry['detector']} / "
                f"{entry['run']}"
            ),
        )

    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
    ax.set_xlim(0, 3500)

    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts / 1 keV")

    ax.set_title(
        f"Background matched to {measurement_to_match} — {version} — QC"
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        fontsize=6,
        frameon=False,
        labelcolor="linecolor",
    )

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output_dir / "all_backgrounds_calibrated.png",
    )

else:
    print(
        "No background spectra were successfully calibrated.",
        flush=True,
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

save_json(
    [
        {
            "detector": entry["detector"],
            "run": entry["run"],
            "measurement": entry["measurement"],
            "measurement_run": entry["measurement_run"],
            "card_interface": entry["card_interface"],
            "coefficients": entry["coefficients"],
            "energy_path": entry["energy_path"],
        }
        for entry in entries
    ],
    output_dir / "completed_calibrations.json",
)

print(
    f"\n{'=' * 70}\n"
    f"Completed: {len(entries)} detector/run calibrations.\n"
    f"Errors: {len(errors)}\n"
    f"Results: {output_dir}",
    flush=True,
)