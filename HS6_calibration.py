"""Calibrate each HS6 run using its first LH5 files (pygama quadratic calibration)
and save ONE dictionary: {detector: {measurement: {run: {a0, a1, a2}}}}.

E_cal = a0 + a1 * E_input + a2 * E_input**2
Run with: pixi run python HS6_calibration_parameters.py
"""
from pathlib import Path
import json

import dbetto
import lh5
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display on NERSC; pygama debug mode may create figures

from pygama.pargen import energy_cal as pgc
from pygama.math import distributions as pgf


# ============================================================
# CONFIGURATION
# ============================================================

version = "v1.2.1"
campaign = "c1"
measure = "am_HS6_top_dlt"

metadata_path = "/global/u2/r/ritaferi/HADES_DATA/hades-metadata"

# Estimatore di partenza. Per partire dal NON calibrato: "hit/cuspEmax_ctc"
energy_field = "hit/cuspEmax_ctc_cal"
energy_parameter = energy_field.rsplit("/", 1)[-1]

input_upper_cut = 80000          # solo per il fit
calibration_n_files = 40        # None: tutti i file
fit_n_events = 20_000           # None: nessun limite nel fit unbinned

detectors = [
    "V06643A", "V07302A", "V11924A", "V14618A",
]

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
    "V10784A",
    "V11924A",
    "V11925A",
    "V11947B",
    "V13044A",
    "V13049A",
    "V14618A",
    "V14654A",
    "V14673A",]


base = Path(
    "/global/cfs/cdirs/m2676/data/teststands/hades/"
    f"prodenv/ref/{version}/generated/tier/hit"
)

output_file = (
    Path("/global/u2/r/ritaferi/HADES_DATA")
    / "HS6_calibration" / version / campaign
    / "HS6_calibration_parameters.json"
)

peak_pars = [
    (59.5, (5, 5), pgf.hpge_peak),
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
peak_pars_ene = np.array([entry[0] for entry in peak_pars], dtype=float)

# Stime iniziali specifiche (keV / unità dell'energia di input).
guess_overrides = {
    # ("V03421A", "run0003"): 2614.553 / 6607,
}

db = dbetto.TextDB(metadata_path)


# ============================================================
# HELPERS
# ============================================================

def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def read_qc_energies(filename):
    """Legge le energie finite degli eventi validi e senza scariche."""
    hit = lh5.read("hit", str(filename))

    values = np.asarray(hit[energy_parameter].nda, dtype=float)
    discharge = np.asarray(hit["is_discharge"].nda)
    valid_cal = np.asarray(hit["is_valid_cal"].nda)

    if (
        values.ndim != 1
        or discharge.shape != values.shape
        or valid_cal.shape != values.shape
    ):
        raise ValueError(f"Energia e flag QC incompatibili: {filename}")

    for name, flag in (
        ("is_discharge", discharge),
        ("is_valid_cal", valid_cal),
    ):
        if not np.isin(flag, [0, 1]).all():
            raise ValueError(f"{name} contiene valori diversi da 0/1: {filename}")

    mask = np.isfinite(values) & (discharge == 0) & (valid_cal == 1)

    selected = values[mask]
    print(f"    QC selected: {selected.size:,}/{values.size:,}", flush=True)
    return selected


def calibrate_run(detector, run, files):
    """Return {"a0": ..., "a1": ..., "a2": ...} for one run."""
    calibration_files = files[:calibration_n_files]
    if not calibration_files:
        raise FileNotFoundError("No HS6 files for calibration.")

    e_uncal = np.concatenate([read_qc_energies(f) for f in calibration_files])
    e_uncal = e_uncal[e_uncal < input_upper_cut]
    if e_uncal.size == 0:
        raise ValueError("No calibration events after selection.")
    print(f"  Files for calibration: {len(calibration_files)}/{len(files)} | "
          f"events: {e_uncal.size:,}", flush=True)

    percentile = float(np.percentile(e_uncal, 99.999))
    if not np.isfinite(percentile) or percentile <= 0:
        raise ValueError("Invalid 99.999 percentile.")

    default_guess = 1.0 if energy_field.endswith("_cal") else 2614.553 / percentile
    guess_kev = guess_overrides.get((detector, run), default_guess)

    hpgecal = pgc.HPGeCalibration(
        energy_parameter, peak_pars_ene,
        guess_kev=guess_kev, deg=2, debug_mode=True,
    )

    print("  Getting peaks...", flush=True)
    hpgecal.hpge_get_energy_peaks(e_uncal)

    print("  Fitting peaks...", flush=True)
    hpgecal.hpge_fit_energy_peaks(
        e_uncal,
        peak_pars=[row for row in peak_pars
                   if np.any(np.isclose(hpgecal.peaks_kev, row[0], atol=1e-6, rtol=0))],
        bin_width_kev=0.1,
        method="unbinned",
        n_events=fit_n_events,
    )

    if not hpgecal.results:
        raise RuntimeError("Pygama returned no calibration results.")

    coefficients = np.asarray(hpgecal.pars, dtype=float)
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
        raise ValueError(f"Invalid calibration coefficients: {coefficients}")

    return {"a0": float(coefficients[0]),
            "a1": float(coefficients[1]),
            "a2": float(coefficients[2])}


# ============================================================
# MAIN
# ============================================================

calibration = {}   # {detector: {measurement: {run: {a0, a1, a2}}}}
errors = []

for detector in detectors:
    print(f"\n{'=' * 70}\nDETECTOR: {detector}", flush=True)

    try:
        config = db.hardware.configuration[detector][campaign][measure]
    except (KeyError, FileNotFoundError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        print(f"Skipping {detector}: {message}", flush=True)
        errors.append((detector, "", message))
        continue

    runs = sorted(key for key in config if key.startswith("run") and key[3:].isdigit())

    for run in runs:
        try:
            run_tag = f"r{int(run[3:]):03d}"
            folder = base / detector / campaign / measure
            files = sorted(folder.glob(
                f"char_data-{detector}-{measure}-{run_tag}-*-tier_hit.lh5"))
            if not files:
                raise FileNotFoundError(f"No LH5 files in {folder} for {run_tag}.")

            print(f"Processing {detector}/{run} | files={len(files)}", flush=True)
            params = calibrate_run(detector, run, files)

            calibration.setdefault(detector, {}).setdefault(measure, {})[run] = params
            print(f"Completed {detector}/{run}: {params}", flush=True)

            # Checkpoint dopo ogni run: un errore successivo non fa perdere nulla.
            save_json(calibration, output_file)

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"ERROR {detector}/{run}: {message}", flush=True)
            errors.append((detector, run, message))

save_json(calibration, output_file)

n_runs = sum(len(runs) for d in calibration.values() for runs in d.values())
print(f"\n{'=' * 70}\nCalibrated {n_runs} detector/run in {output_file}", flush=True)
for detector, run, message in errors:
    print(f"FAILED {detector}/{run}: {message}", flush=True)