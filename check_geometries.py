import os
import sys
import re
import json
import shutil
import subprocess
import tempfile

from copy import deepcopy
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

base_dir = Path(
    "/global/cfs/cdirs/m2676/users/ritaferi/HADES_DATA"
)

metadata_path = base_dir / "hades-metadata"
summary_path = base_dir / "geometry_overlap_summary.json"

campaign = "c1"
measure = "am_HS1_top_dlt"
run_key = "run0001"

overlap_resolution = 100_000
maximum_errors_per_volume = 10_000

detectors = [
    "V03421A", "V03422A", "V06643A", "V06659A",
    "V07298B", "V07302A", "V07302B", "V07647B",
    "V10437B", "V10447B", "V10784A", "V11924A",
    "V11925A", "V11947B", "V13044A", "V13049A",
    "V14618A", "V14654A", "V14673A",
]


# ============================================================
# ENVIRONMENT AND METADATA
# ============================================================

pixi_bin = Path(sys.executable).parent

os.environ["PATH"] = os.pathsep.join(
    [str(pixi_bin), os.environ.get("PATH", "")]
)

if shutil.which("remage-cpp") is None:
    raise RuntimeError(
        f"remage-cpp not found. Python: {sys.executable}"
    )

import dbetto
import pygeomhades.core

from pyg4ometry import gdml

if not metadata_path.is_dir():
    raise FileNotFoundError(metadata_path)

db = dbetto.TextDB(str(metadata_path))


# ============================================================
# PARSE OVERLAP MESSAGES
# ============================================================

length_to_mm = {
    "nm": 1e-6,
    "um": 1e-3,
    "µm": 1e-3,
    "μm": 1e-3,
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
}

ansi_pattern = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

number_pattern = (
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
)

depth_pattern = re.compile(
    rf"\bby\s+({number_pattern})\s*"
    r"(nm|um|µm|μm|mm|cm|m)\b",
    flags=re.IGNORECASE,
)


def parse_overlaps(text):
    starts = list(re.finditer(
        r"Overlap is detected",
        text,
        flags=re.IGNORECASE,
    ))

    reports = []

    for index, start in enumerate(starts):
        end = (
            starts[index + 1].start()
            if index + 1 < len(starts)
            else len(text)
        )

        block = text[start.start():end]
        block = block.split("G4Exception-END", 1)[0]

        depths = [
            float(match.group(1))
            * length_to_mm[match.group(2).lower()]
            for match in depth_pattern.finditer(block)
        ]

        reports.append({
            "depth_mm": max(depths) if depths else None,
            "message": block.strip()[:2500],
        })

    other_overlap_error = bool(re.search(
        r"overlapping daughter"
        r"|protrud(?:es|ing).*mother"
        r"|entirely outside mother",
        text,
        flags=re.IGNORECASE,
    ))

    return reports, bool(reports) or other_overlap_error


# ============================================================
# RUN REMAGE USING THE CURRENT PYTHON ENVIRONMENT
# ============================================================

# A separate Python process captures native Geant4 output too.
# The wrapper, GDML and macro are not kept permanently.
worker_code = """
import sys
from remage import remage_run

exit_code, info = remage_run(
    macros=sys.argv[1],
    gdml_files=sys.argv[2],
)
sys.exit(exit_code)
"""


# ============================================================
# JSON OUTPUT
# ============================================================

summary = {
    "campaign": campaign,
    "measurement": measure,
    "run": run_key,
    "resolution": overlap_resolution,
    "tolerance_mm": 0.0,
    "maximum_errors_per_volume": maximum_errors_per_volume,
    "max_overlap_definition": (
        "Largest penetration reported by the sampled Geant4 check; "
        "not an exact geometric maximum."
    ),
    "detectors": {},
}


def save_summary():
    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# BUILD AND CHECK EACH GEOMETRY
# ============================================================

end_marker = "HADES_OVERLAP_CHECK_FINISHED"

for detector in detectors:
    print(f"\nChecking {detector}...", flush=True)

    result = {
        "status": "failed",
        "overlap_detected": None,
        "max_overlap_mm": None,
        "largest_overlap_message": None,
        "reported_overlap_messages": 0,
        "error": None,
    }

    stage = "metadata loading"

    try:
        configuration = (
            db.hardware.configuration[detector]
            [campaign][measure]
        )

        config_geom = deepcopy(configuration[run_key])

        with tempfile.TemporaryDirectory(
            prefix=f"hades_overlap_{detector}_"
        ) as temporary_directory:

            temporary_dir = Path(temporary_directory)

            # ------------------------------------------------
            # BUILD GEOMETRY FROM METADATA
            # ------------------------------------------------

            stage = "geometry construction"
            print("  Building geometry from metadata...", flush=True)

            reg = pygeomhades.core.construct(config_geom)

            gdml_file = temporary_dir / "geometry.gdml"

            writer = gdml.Writer()
            writer.addDetector(reg)
            writer.write(str(gdml_file))

            # ------------------------------------------------
            # OVERLAP MACRO — NO EVENTS
            # ------------------------------------------------

            stage = "Geant4 overlap check"

            macro_file = temporary_dir / "check.mac"

            macro = [
                "/RMG/Manager/Logging/LogLevel detail",
                "/run/initialize",
                "/control/verbose 0",
                "/geometry/test/verbosity true",
                f"/geometry/test/resolution {overlap_resolution}",
                "/geometry/test/tolerance 0 mm",
                (
                    "/geometry/test/maximum_errors "
                    f"{maximum_errors_per_volume}"
                ),
                "/geometry/test/recursion_start 0",
                "/geometry/test/recursion_depth -1",
                "/geometry/test/run",
                f"/control/echo {end_marker}",
            ]

            macro_file.write_text(
                "\n".join(macro) + "\n",
                encoding="utf-8",
            )

            print("  Running overlap check...", flush=True)

            with tempfile.TemporaryFile(mode="w+b") as temporary_log:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-c",
                        worker_code,
                        str(macro_file),
                        str(gdml_file),
                    ],
                    cwd=str(temporary_dir),
                    env=os.environ.copy(),
                    stdout=temporary_log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

                temporary_log.seek(0)
                log_text = temporary_log.read().decode(
                    "utf-8",
                    errors="replace",
                )

            log_text = ansi_pattern.sub("", log_text)

            # ------------------------------------------------
            # PARSE RESULTS
            # ------------------------------------------------

            output_lines = [
                line.strip()
                for line in log_text.splitlines()
                if "/control/echo" not in line
            ]

            check_completed = any(
                end_marker in line for line in output_lines
            )

            command_failed = bool(re.search(
                r"COMMAND NOT FOUND"
                r"|illegal application state"
                r"|parameter out of range"
                r"|macro execution.*(?:failed|aborted)"
                r"|fatal exception",
                log_text,
                flags=re.IGNORECASE,
            ))

            reports, overlap_detected = parse_overlaps(log_text)

            result["reported_overlap_messages"] = len(reports)

            reports_with_depth = [
                report
                for report in reports
                if report["depth_mm"] is not None
            ]

            if reports_with_depth:
                largest = max(
                    reports_with_depth,
                    key=lambda report: report["depth_mm"],
                )

                result["max_overlap_mm"] = largest["depth_mm"]
                result["largest_overlap_message"] = largest["message"]

            if overlap_detected:
                result["overlap_detected"] = True

            if (
                process.returncode == 0
                and check_completed
                and not command_failed
            ):
                result["status"] = "checked"
                result["overlap_detected"] = overlap_detected

                if overlap_detected and not reports_with_depth:
                    result["note"] = (
                        "Overlap detected, but penetration depth "
                        "could not be extracted."
                    )

            else:
                result["error"] = (
                    "Check did not complete successfully. "
                    f"Exit code: {process.returncode}"
                )

                result["diagnostic"] = log_text[-6000:]

    except Exception as exc:
        result["error"] = (
            f"{stage}: {type(exc).__name__}: {exc}"
        )

    summary["detectors"][detector] = result
    save_summary()

    if result["status"] == "failed":
        print(f"  FAILED: {result['error']}", flush=True)

        if result.get("diagnostic"):
            print(
                f"  Diagnostic:\n{result['diagnostic']}",
                flush=True,
            )

    if result["overlap_detected"] is True:
        depth = result["max_overlap_mm"]

        if depth is None:
            print("  Overlap detected; depth unavailable.", flush=True)
        else:
            print(
                f"  Maximum reported overlap: {depth:.8g} mm",
                flush=True,
            )

    elif result["status"] == "checked":
        print("  No overlaps reported.", flush=True)


# ============================================================
# SUMMARY
# ============================================================

print("\nSUMMARY")

for detector, result in summary["detectors"].items():
    if result["status"] == "failed":
        print(f"{detector}: FAILED")

    elif result["overlap_detected"]:
        print(
            f"{detector}: OVERLAP — "
            f"max_overlap_mm = {result['max_overlap_mm']}"
        )

    else:
        print(f"{detector}: no overlaps reported")

print(f"\nSaved: {summary_path}")