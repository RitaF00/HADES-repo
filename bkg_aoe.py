#!/usr/bin/env python3
"""Data-only HS1/HS6 diagnostic plots. No MC, fits or result JSON writes."""
from pathlib import Path
import argparse
import json
import re
import traceback
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
import lh5
import yaml
import dbetto

ROOT = Path('/global/cfs/cdirs/m2676/users/ritaferi/HADES_DATA')
VERSION = 'v1.2.1'
CAMPAIGN = 'c1'
PROD = Path('/global/cfs/cdirs/m2676/data/teststands/hades/prodenv/ref') / VERSION / 'generated'
MEASURES = ('am_HS1_top_dlt', 'am_HS6_top_dlt')
# None selects a saved analysis run, then HS1 run0003 if present, otherwise first compatible pair.
RUNS = {measure: None for measure in MEASURES}
# Source energy follows the supplied examples: original calibrated HIT for both sources.
ENERGY_FIELD = 'cuspEmax_ctc_cal'
AOE_FIELD = 'AoE_Corrected'
ENERGY_BINS = np.linspace(0, 120, 1201)  # Same binning for all overlaid energy spectra.
MAP_E_BINS = np.linspace(0, 70, 701)
MAP_A_BINS = np.arange(.2, 1.4 + .00022, .00022)
RAW_A_BINS = np.linspace(-5, 10, 301)
# Optional explicit background coefficient files, indexed by (detector, background_run).
BACKGROUND_CALIBRATIONS = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def flag(hit, key, shape):
    value = np.asarray(hit[key].nda)
    if value.shape != shape or not np.isin(value, [0, 1]).all():
        raise ValueError(f'Invalid or misaligned {key}')
    return value.astype(bool)


def available_runs(db, detector, measure):
    try:
        config = db.hardware.configuration[detector][CAMPAIGN][measure]
    except (KeyError, FileNotFoundError, TypeError) as exc:
        print(f'{detector}/{measure}: metadati mancanti ({exc})', flush=True)
        return []
    runs = []
    for run in sorted(config):
        if not re.fullmatch(r'run\d+', run):
            continue
        try:
            meta = config[run]
            card = meta['daq_settings']['flashcam']['card_interface']
            live = float(meta['run_live_time_in_s'])
            if not isinstance(card, str) or not card.strip() or not np.isfinite(live) or live <= 0:
                raise ValueError('card_interface o live time non valido')
            files = sorted((PROD/'tier/hit'/detector/CAMPAIGN/measure).glob(
                f'char_data-{detector}-{measure}-r{int(run[3:]):03d}-*-tier_hit.lh5'))
            if not files:
                print(f'{detector}/{measure}/{run}: nessun file HIT; escluso', flush=True)
                continue
            runs.append(dict(run=run, files=files, live=live, card=card.strip()))
        except (KeyError, FileNotFoundError, TypeError, ValueError, OSError) as exc:
            print(f'{detector}/{measure}/{run}: escluso ({exc})', flush=True)
    return runs


def pair_runs(db, detector, measure):
    sources = available_runs(db, detector, measure)
    backgrounds = available_runs(db, detector, 'bkg')
    preferred = RUNS[measure]
    saved_background = None
    if preferred is None:
        saved = ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/measure/detector/'FCCD_DLF_results.json'
        if saved.is_file():
            record = read_json(saved)
            preferred = record.get('run')
            saved_background = record.get('background_run')
        if preferred is None and measure == MEASURES[0] and any(s['run']=='run0003' for s in sources):
            preferred = 'run0003'
    if preferred is not None:
        sources = [s for s in sources if s['run'] == preferred]
    if not sources:
        raise FileNotFoundError(f'No source HIT files for {measure}, requested run={preferred}')
    for source in sources:
        compatible = [b for b in backgrounds if b['card']==source['card']]
        compatible.sort(key=lambda b: (b['run'] != saved_background, b['run']))
        if compatible:
            selected = compatible[0]
            print(f'{detector}/{measure}/{source["run"]} [card={source["card"]}] '
                  f'<-> bkg/{selected["run"]} [card={selected["card"]}]', flush=True)
            return source, selected
    source = dict(sources[0])
    if backgrounds:
        cards = ', '.join(f'{b["run"]}: {b["card"]}' for b in backgrounds)
        reason = f'Nessun background compatibile con card_interface={source["card"]}. Disponibili: {cards}'
    else:
        reason = 'Background mancante: nessun run con metadati validi e file HIT disponibili'
    source['background_reason'] = reason
    print(f'{detector}/{measure}/{source["run"]}: {reason}. Proseguo senza background.', flush=True)
    return source, None


def sigma60(detector, measure):
    saved = ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/measure/detector/'energy_resolution.json'
    if saved.is_file():
        p = read_json(saved)['parameters']
    else:
        files = sorted((PROD/'par/hit'/detector/CAMPAIGN/'am_HS1_lat_dlt').glob('*.yaml'))
        if not files:
            raise FileNotFoundError('No saved resolution or HS1 lateral resolution YAML')
        record = yaml.safe_load(files[0].read_text())
        p = record['results']['ecal'][ENERGY_FIELD]['eres_quadratic']['parameters']
    variance = float(p['a']) + float(p['b'])*59.5 + float(p['c'])*59.5**2
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError('Invalid resolution at 59.5 keV')
    return np.sqrt(variance)/2.355


def source_spectra(files, sigma):
    spectra = np.zeros((4, len(ENERGY_BINS)-1), dtype=np.int64)
    raw_aoe = np.zeros((2, len(RAW_A_BINS)-1), dtype=np.int64)
    low_e, low_a, low_pass, peak = [], [], [], []
    aoe_error = None
    for index, file in enumerate(files, 1):
        print(f'  Source {index}/{len(files)}: {file.name}', flush=True)
        hit = lh5.read('hit', str(file))
        if isinstance(hit, tuple): hit = hit[0]
        energy = np.asarray(hit[ENERGY_FIELD].nda, dtype=float)
        finite = np.isfinite(energy)
        qc = finite & ~flag(hit, 'is_discharge', energy.shape) & flag(hit, 'is_valid_cal', energy.shape)
        spectra[0] += np.histogram(energy[finite], ENERGY_BINS)[0]
        spectra[1] += np.histogram(energy[qc], ENERGY_BINS)[0]
        try:
            passed = flag(hit, 'AoE_Low_Cut', energy.shape)
            spectra[2] += np.histogram(energy[qc & passed], ENERGY_BINS)[0]
            spectra[3] += np.histogram(energy[qc & ~passed], ENERGY_BINS)[0]
            aoe = np.asarray(hit[AOE_FIELD].nda, dtype=float)
            if aoe.shape != energy.shape: raise ValueError('A/E shape mismatch')
            selected = qc & np.isfinite(aoe)
            raw_aoe[0] += np.histogram(aoe[selected], RAW_A_BINS)[0]
            raw_aoe[1] += np.histogram(aoe[selected & passed], RAW_A_BINS)[0]
            if sigma is not None:
                peak.append(aoe[selected & (energy >= 59.5-3*sigma) & (energy < 59.5+3*sigma)])
            low = selected & (energy >= 0) & (energy <= 70)
            low_e.append(energy[low]); low_a.append(aoe[low]); low_pass.append(passed[low])
        except (KeyError, FileNotFoundError, ValueError) as exc:
            aoe_error = str(exc)
        del hit
    output = dict(spectra=spectra, raw_aoe=raw_aoe, error=aoe_error, map_error=None)
    if aoe_error:
        return output
    try:
        if sigma is None: raise ValueError('Resolution unavailable: cannot define the 59.5-keV reference window')
        values = np.concatenate(peak) if peak else np.empty(0)
        if values.size == 0: raise ValueError('No events in 59.5 +/- 3 sigma reference window')
        reference = float(np.median(values))
        if not np.isfinite(reference) or reference <= 0: raise ValueError('Nonpositive/nonfinite A/E reference')
        print(f'  A/E reference={reference:.8g}; events={values.size:,}', flush=True)
        # Same reference for all QC and PASS events; cut is not redefined.
        full = np.zeros((700, len(MAP_A_BINS)-1), dtype=np.int64)
        accepted = np.zeros_like(full)
        for e, a, passed in zip(low_e, low_a, low_pass):
            a = a/reference
            full += np.histogram2d(e, a, bins=(MAP_E_BINS, MAP_A_BINS))[0].astype(np.int64)
            accepted += np.histogram2d(e[passed], a[passed], bins=(MAP_E_BINS, MAP_A_BINS))[0].astype(np.int64)
        output.update(map_all=full, map_pass=accepted, reference=reference)
    except ValueError as exc:
        output['map_error'] = str(exc)
    return output


def background_calibration(detector, run, measure):
    explicit = BACKGROUND_CALIBRATIONS.get((detector, run))
    candidates = []
    if explicit:
        candidates = [Path(explicit)]
    else:
        saved = ROOT/'FCCD-DLF'/VERSION/CAMPAIGN/measure/detector/'calibration.json'
        if saved.is_file():
            raw = read_json(saved)
            if raw.get('target')=='background' and raw.get('run')==run:
                candidates = [saved]
        if not candidates:
            for name in ('background_calibration_single_file','background_calibration_HS6','background_calibration'):
                candidates.extend(sorted((ROOT/name/VERSION/CAMPAIGN/detector/run).glob('*calibration*.json')))
    if not candidates: raise FileNotFoundError(f'No saved background calibration for {run}')
    # Multiple calibrations must be resolved explicitly rather than choosing an arbitrary one.
    if len(candidates) != 1: raise ValueError(f'Ambiguous background calibration: {candidates}; set BACKGROUND_CALIBRATIONS')
    path = candidates[0]
    raw = read_json(path) if path.suffix=='.json' else yaml.safe_load(path.read_text())
    if raw.get('detector',detector)!=detector or raw.get('run',run)!=run: raise ValueError('Background calibration mismatch')
    coeff = raw.get('coefficients')
    if coeff is None: coeff = [raw[k] for k in ('a0','a1','a2')]
    coeff = np.asarray(coeff,dtype=float)
    field = raw.get('input_field',raw.get('energy_field'))
    if field is None or coeff.shape!=(3,) or not np.isfinite(coeff).all(): raise ValueError('Invalid calibration coefficients/input field')
    print(f'  Background calibration: {path}',flush=True)
    return coeff, str(field).removeprefix('hit/')


def background_spectrum(files, coeff, field):
    counts = np.zeros(len(ENERGY_BINS)-1, dtype=np.int64)
    counts_qc = np.zeros_like(counts)
    for index, file in enumerate(files,1):
        print(f'  Background {index}/{len(files)}: {file.name}',flush=True)
        hit=lh5.read('hit',str(file))
        if isinstance(hit,tuple):hit=hit[0]
        energy=np.polynomial.polynomial.polyval(np.asarray(hit[field].nda,dtype=float),coeff)
        finite = np.isfinite(energy)
        qc = finite & ~flag(hit, 'is_discharge', energy.shape) & flag(hit, 'is_valid_cal', energy.shape)
        counts += np.histogram(energy[finite], ENERGY_BINS)[0]
        counts_qc += np.histogram(energy[qc], ENERGY_BINS)[0]
        del hit
    return counts, counts_qc


def note(ax, text):
    ax.text(.5,.5,text,transform=ax.transAxes,ha='center',va='center',fontsize=8,wrap=True)


def energy_axis(ax):
    ax.set(xlim=(0,120),yscale='log',ylim=(.5,None),xlabel='Energy [keV]',ylabel='Counts / 0.1 keV')
    ax.legend(frameon=False,fontsize=7);ax.grid(alpha=.15)


def plot_detector(db, detector):
    fig_b, ab = plt.subplots(1,2,figsize=(10,4),dpi=200,layout='constrained')
    fig_a, aa = plt.subplots(3,2,figsize=(11,10),dpi=200,layout='constrained')
    bkg_cache = {}
    for column, measure in enumerate(MEASURES):
        label = 'HS1' if column==0 else 'HS6'
        try:
            source, background = pair_runs(db,detector,measure)
            print(f'{detector} {label}: {source["run"]}; bkg={background["run"] if background else "unavailable"}',flush=True)
            try: sigma = sigma60(detector,measure)
            except (KeyError,ValueError,FileNotFoundError) as exc:
                print(f'  Resolution: {exc}',flush=True);sigma=None
            data = source_spectra(source['files'],sigma)
            h=data['spectra'];ax=ab[column]
            ax.stairs(h[0],ENERGY_BINS,color='lightgray',fill=True,label='Before QC')
            ax.stairs(h[1],ENERGY_BINS,color='navy',fill=False,linewidth=.8,label='After QC')
            try:
                if background is None: raise FileNotFoundError(source.get('background_reason', 'Nessun background con la stessa card_interface'))
                coeff,field=background_calibration(detector,background['run'],measure)
                key=(background['run'],field,tuple(coeff))
                if key not in bkg_cache:bkg_cache[key]=background_spectrum(background['files'],coeff,field)
                bkg_raw, bkg_qc = bkg_cache[key]
                alpha=source['live']/background['live']
                ax.stairs(alpha*bkg_raw,ENERGY_BINS,color='brown',fill=True,alpha=.35,linewidth=.7,label=f'Background x {alpha:.4g} (no QC)')
                ax.stairs(alpha * bkg_qc, ENERGY_BINS, color='orange', fill=False,
                          linewidth=1, label=f'Background x {alpha:.4g} (after QC)')
                # Rapporto richiesto: background / sample nella stessa finestra,
                # usando entrambi gli spettri senza QC e il background già
                # normalizzato al live time del sample come nel grafico.
                # Rapporto: conteggi slow-pulse / conteggi background region,
                # calcolato sul solo spettro di background.
                centers = (ENERGY_BINS[:-1] + ENERGY_BINS[1:]) / 2
                
                mask_sp = (centers >= 35.0) & (centers < 40.0)
                
                background_region = (80.0, 85.0) if label == "HS1" else (77.0, 82.0)
                mask_background = (
                    (centers >= background_region[0])
                    & (centers < background_region[1])
                )
                
                background_counts_sp = int(bkg_raw[mask_sp].sum())
                background_counts_region = int(bkg_raw[mask_background].sum())
                
                ratio = (
                    background_counts_sp / background_counts_region
                    if background_counts_region > 0
                    else None
                )
                
                print(
                    f"{detector} {label}: "
                    f"background SP/background region = {ratio}; "
                    f"conteggi {background_counts_sp}/{background_counts_region}",
                    flush=True,
                )
                
                ratio_record = {
                    "detector": detector,
                    "measure": measure,
                    "label": label,
                    "background_run": background["run"],
                    "slow_pulse_region_keV": [35.0, 40.0],
                    "background_region_keV": list(background_region),
                    "background_counts_slow_pulse": background_counts_sp,
                    "background_counts_region": background_counts_region,
                    "ratio_slow_pulse_over_background_region": ratio,
                }
                
                ratio_dir = ROOT / "FCCD-DLF" / "data_bkg_comaprison"
                ratio_dir.mkdir(parents=True, exist_ok=True)
                
                ratio_file = ratio_dir / (
                    f"{detector}_{label}_slowpulse_over_background_region.json"
                )
                ratio_file.write_text(
                    json.dumps(ratio_record, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(f'  Saved ratio: {ratio_file}',flush=True)
            except Exception as exc:
                print(f'  Background unavailable: {exc}',flush=True)
                ax.text(.02,.02,f'Background unavailable: {exc}',transform=ax.transAxes,fontsize=6,va='bottom',wrap=True)
            energy_axis(ax);ax.set_title(f'{label} — {source["run"]} — {source["card"]}',fontsize=9)
            ax=aa[0,column]
            if data['error']:
                for row in range(3):note(aa[row,column],f'{label}: A/E unavailable\n{data["error"]}')
                continue
            ax.stairs(h[1],ENERGY_BINS,color='grey',fill=True,alpha=.4,label='QC')
            ax.stairs(h[2],ENERGY_BINS,color='navy',linewidth=.8,label='QC + A/E PASS')
            ax.stairs(h[3],ENERGY_BINS,color='deepskyblue',linewidth=.8,label='QC + A/E FAIL')
            energy_axis(ax);ax.set_title(f'{label} — {source["run"]}',fontsize=9)
            ax=aa[1,column]
            if data['map_error']:
                note(ax,data['map_error'])
            else:
                vmax=max(2,int(data['map_all'].max()))
                norm=LogNorm(vmin=1,vmax=vmax)
                extent=(MAP_E_BINS[0],MAP_E_BINS[-1],MAP_A_BINS[0],MAP_A_BINS[-1])
                image=ax.imshow(np.ma.masked_less(data['map_all'].T,1),origin='lower',extent=extent,
                    aspect='auto',interpolation='nearest',cmap='viridis',norm=norm)
                ax.imshow(np.ma.masked_less(data['map_pass'].T,1),origin='lower',extent=extent,
                    aspect='auto',interpolation='nearest',cmap='inferno',norm=norm)
                ax.axhline(1,color='black',linestyle='--',linewidth=.8)
                ax.set(xlim=(0,70),ylim=(.2,1.4),xlabel='Energy [keV]',ylabel='A/E normalized @ 59.5 keV')
                fig_a.colorbar(image,ax=ax,pad=.02,fraction=.05,label='Counts / bin')
                ax.legend(handles=[Patch(color=plt.colormaps['viridis'](.5),label='All QC'),
                           Patch(color=plt.colormaps['inferno'](.6),label='A/E PASS')],fontsize=6,frameon=False)
            ax=aa[2,column]
            ax.stairs(data['raw_aoe'][0],RAW_A_BINS,color='grey',fill=True,alpha=.4,label='All QC')
            ax.stairs(data['raw_aoe'][1],RAW_A_BINS,color='navy',linewidth=.8,label='Passing low A/E')
            ax.set(yscale='log',ylim=(.5,None),xlim=(-5,10),xlabel='A/E (AoE_Corrected)',ylabel='Counts')
            ax.legend(frameon=False,fontsize=7);ax.grid(alpha=.15)
        except Exception as exc:
            print(f'{detector}/{label}: {type(exc).__name__}: {exc}',flush=True)
            note(ab[column],f'{label}: {exc}')
            for row in range(3):note(aa[row,column],f'{label}: unavailable')
    fig_b.suptitle(detector);fig_a.suptitle(detector)
    for fig, folder in ((fig_b,'data_bkg_comaprison'),(fig_a,'aoe')):
        destination=ROOT/'FCCD-DLF'/folder
        destination.mkdir(parents=True,exist_ok=True)
        file=destination/f'{detector}.png'
        fig.savefig(file,dpi=200);plt.close(fig)
        print(f'Saved: {file}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-d','--detector',nargs='+',help='Optional subset; default the configured list of 18 detectors')
    args=parser.parse_args()
    metadata=ROOT/'hades-metadata'
    db=dbetto.TextDB(str(metadata))
    detectors = sorted(set(args.detector or [
        'V03421A', 'V03422A', 'V06643A', 'V06659A', 'V07298B',
        'V07302A', 'V07302B', 'V07647B', 'V10437B', 'V10447B',
        'V11924A', 'V11925A', 'V11947B', 'V13044A', 'V13049A',
        'V14618A', 'V14654A', 'V14673A',
    ]))
    if not detectors:raise RuntimeError('No detectors found')
    for index,detector in enumerate(detectors,1):
        print(f'\n[{index}/{len(detectors)}] {detector}',flush=True)
        try:plot_detector(db,detector)
        except Exception:
            traceback.print_exc();plt.close('all')


if __name__=='__main__':main()
