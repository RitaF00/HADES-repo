#!/usr/bin/env python3
"""Submit one Slurm job per detector. Run on a NERSC login node."""
import subprocess
from pathlib import Path

WORK_DIR = Path('/global/cfs/cdirs/m2676/users/ritaferi/HADES_DATA')
BATCH_SCRIPT = Path(__file__).resolve().with_name('run_HS6.slurm')
DETECTORS = [
    'V03421A']#, 'V03422A', 'V06643A', 'V06659A', 'V07298B',
    #'V07302A', 'V07302B', 'V07647B', 'V10437B', 'V10447B',
    #'V11924A', 'V11925A', 'V11947B', 'V13044A', 'V13049A',
   # 'V14618A', 'V14654A', 'V14673A',
#]


def main():
    if not BATCH_SCRIPT.is_file():
        raise FileNotFoundError(BATCH_SCRIPT)
    if not (WORK_DIR / 'FCCD_DLF_HS6.py').is_file():
        raise FileNotFoundError(WORK_DIR / 'FCCD_DLF_HS6.py')
    logs_dir = WORK_DIR / 'jobs_output'
    logs_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for detector in DETECTORS:
        print(f'Submitting {detector}...', flush=True)
        result = subprocess.run(
            ['sbatch', '--parsable', f'--job-name=HS6_{detector}',
             f'--chdir={WORK_DIR}',
             f'--output={logs_dir}/{detector}_%j.out',
             f'--error={logs_dir}/{detector}_%j.err',
             str(BATCH_SCRIPT), detector],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print(f'  Submitted: {result.stdout.strip()}', flush=True)
        else:
            failed.append(detector)
            print(f'  FAILED: {result.stderr.strip()}', flush=True)
    print(f'\nSubmitted: {len(DETECTORS)-len(failed)}/{len(DETECTORS)}')
    if failed:
        print('Failed detectors: ' + ', '.join(failed))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
