# SPDX-License-Identifier: GPL-3.0-only
"""Course-scale comparison on adapted MintApps simulated collector currents."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
import json, csv, hashlib, platform, time
import numpy as np
import scipy
from scipy.signal import find_peaks, savgol_filter
from sklearn.ensemble import ExtraTreesRegressor
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOISES = [0.0, 0.02, 0.05, 0.10]
STRIDES = [1, 2, 5]
METHODS = ['Successive differences', 'Peak-position linear fit', 'Bias-corrected linear fit', 'ExtraTrees']

def peak_estimates(u, y, prominence=0.06, smooth_v=1.5):
    """Find troughs; apply generalized successive differences and position fit.
    The generalized difference equals the handout's formula when six troughs exist.
    Missing troughs are not manually repaired using the true answer.
    """
    y = np.asarray(y, float)
    if np.ptp(y) < 1e-12:
        return np.nan, np.nan
    du = float(np.median(np.diff(u)))
    win = max(3, int(round(smooth_v/du)) | 1)
    win = min(win, len(y) if len(y)%2 else len(y)-1)
    z = savgol_filter(y, win, min(2,win-1))
    peaks, _ = find_peaks(-z, distance=max(1, int(round(6.0/du))), prominence=prominence*np.ptp(z))
    if len(peaks)<3:
        return np.nan, np.nan
    positions = np.asarray(u)[peaks]
    k = len(peaks)//2
    difference = np.mean((positions[k:]-positions[:-k])/k)
    slope = np.polyfit(np.arange(len(positions)), positions, 1)[0]
    return float(difference), float(slope)

def features(u, y, full_u):
    z = np.interp(full_u, u, y)
    lo, hi = np.quantile(z, [0.05, 0.95])
    return (z-lo)/max(hi-lo,1e-8)

def observed(curve, voltage, stride, noise, rng):
    indices = np.arange(0, len(voltage), stride)
    y = np.asarray(curve['y'])[indices].copy()
    y += rng.normal(0, noise*np.ptp(curve['y']), len(indices))
    return voltage[indices], y

def summarize(rows):
    results=[]
    for stride in STRIDES:
        for noise in NOISES:
            for method in METHODS:
                subset=[r for r in rows if r['stride']==stride and r['noise_fraction']==noise and r['method']==method]
                errors=np.asarray([r['estimate_v']-r['truth_v'] for r in subset],float)
                valid=np.isfinite(errors)
                e=errors[valid]
                results.append(dict(samples=len(np.arange(0,171,stride)),noise_fraction=noise,method=method,n=len(errors),valid_n=int(valid.sum()),failure_rate=float(1-valid.mean()),mae_v=float(np.mean(abs(e))) if len(e) else None,rmse_v=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias_v=float(np.mean(e)) if len(e) else None,p95_abs_error_v=float(np.quantile(abs(e),.95)) if len(e) else None,bad_over_0_5v_or_failed=float(np.mean((~valid)|(np.nan_to_num(abs(errors),nan=np.inf)>0.5)))))
    return results

def write_csv(name, rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def main():
    t=time.time()
    data=json.loads((ROOT/'curves.json').read_text())
    curves=sorted(data['curves'],key=lambda r:r['id'])
    assert len(curves)==144 and len({r['id'] for r in curves})==144
    voltage=np.asarray(data['voltage'])
    assert all(len(c['y'])==171 and np.isfinite(c['y']).all() for c in curves)
    ids=np.random.default_rng(731).permutation(144)
    train_ids, val_ids, test_ids=ids[:86],ids[86:108],ids[108:]
    assert not(set(train_ids)&set(val_ids) or set(train_ids)&set(test_ids) or set(val_ids)&set(test_ids))
    splits={int(i):s for s,group in [('train',train_ids),('validation',val_ids),('test',test_ids)] for i in group}
    write_csv('parameters_and_splits.csv',[dict(curve_id=c['id'],split=splits[c['id']],excitation_v=c['threshold'],retarding_v=c['retarding'],simulation_seed=c['seed']) for c in curves])
    write_csv('base_curves.csv',[dict(curve_id=c['id'],split=splits[c['id']],voltage_v=float(v),collector_fraction=float(y)) for c in curves for v,y in zip(voltage,c['y'])])
    # Select baseline settings using validation curves only, across all conditions.
    best=None
    for prominence in [0.04,0.08,0.12]:
        for smooth_v in [1.5,2.5,3.5]:
            rng=np.random.default_rng(1801)
            losses=[]
            for i in val_ids:
                c=curves[i]
                for stride in STRIDES:
                    for noise in NOISES:
                        u,y=observed(c,voltage,stride,noise,rng)
                        p=peak_estimates(u,y,prominence,smooth_v)[1]
                        losses.append(abs(p-c['threshold']) if np.isfinite(p) else 5.0)
            score=float(np.mean(losses))
            if best is None or score<best[0]:best=(score,prominence,smooth_v)
    _,prominence,smooth_v=best
    print('Validation-selected baseline:',best,flush=True)
    calibration_bias = float(np.median([peak_estimates(voltage, curves[i]['y'], prominence, smooth_v)[1]-curves[i]['threshold'] for i in train_ids]))
    print('Training-only median fit bias:', calibration_bias, flush=True)
    rng=np.random.default_rng(1901)
    X=[];target=[]
    for i in train_ids:
        c=curves[i]
        for stride in STRIDES:
            for noise in NOISES:
                for repeat in range(4):
                    u,y=observed(c,voltage,stride,noise,rng)
                    X.append(features(u,y,voltage));target.append(c['threshold'])
    X=np.asarray(X);target=np.asarray(target)
    # Keep the ML model fixed: no search using test data.
    model=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=0.8,random_state=1902,n_jobs=4)
    model.fit(X,target)
    import joblib
    joblib.dump(model,ROOT/'extratrees.joblib',compress=3)
    rng=np.random.default_rng(2901)
    rows=[];test_x=[];records=[];obs_u=[];obs_y=[]
    for i in test_ids:
        c=curves[i]
        for stride in STRIDES:
            for noise in NOISES:
                for repeat in range(5):
                    u,y=observed(c,voltage,stride,noise,rng)
                    test_x.append(features(u,y,voltage))
                    records.append(dict(curve_id=int(i),stride=stride,samples=len(u),noise_fraction=noise,repeat=repeat,truth_v=c['threshold']))
                    obs_u.append(np.pad(u,(0,171-len(u)),constant_values=np.nan))
                    obs_y.append(np.pad(y,(0,171-len(y)),constant_values=np.nan))
                    diff,fit=peak_estimates(u,y,prominence,smooth_v)
                    for name,value in zip(METHODS[:3],[diff,fit,fit-calibration_bias]):rows.append(dict(**records[-1],method=name,estimate_v=value))
    predictions=model.predict(np.asarray(test_x))
    for rec,pred in zip(records,predictions):rows.append(dict(**rec,method=METHODS[-1],estimate_v=float(pred)))
    np.savez_compressed(ROOT/'observations.npz',train_x=X,train_target_v=target,test_x=np.asarray(test_x),test_truth_v=np.asarray([r['truth_v'] for r in records]),test_curve_id=np.asarray([r['curve_id'] for r in records]),test_voltage=np.asarray(obs_u),test_current=np.asarray(obs_y))
    write_csv('predictions.csv',rows)
    summary=summarize(rows)
    write_csv('results.csv',summary)
    # Paired comparison: restrict to observations where all methods returned a value.
    paired=[]
    for stride in STRIDES:
        for noise in NOISES:
            selected=[r for r in rows if r['stride']==stride and r['noise_fraction']==noise]
            keys={(r['curve_id'],r['repeat']) for r in selected}
            common={k for k in keys if all(any(r['curve_id']==k[0] and r['repeat']==k[1] and r['method']==m and np.isfinite(r['estimate_v']) for r in selected) for m in METHODS)}
            for m in METHODS:
                rs=[r for r in selected if r['method']==m and (r['curve_id'],r['repeat']) in common]
                paired.append(dict(samples=len(np.arange(0,171,stride)),noise_fraction=noise,method=m,paired_n=len(rs),mae_v=float(np.mean([abs(r['estimate_v']-r['truth_v']) for r in rs])) if rs else None))
    write_csv('paired_results.csv',paired)
    plt.rcParams.update({'font.size':10,'figure.dpi':150})
    fig,ax=plt.subplots(figsize=(8,4))
    for i in test_ids[:4]:
        c=curves[i];ax.plot(voltage,c['y'],lw=1,label=f"U0={c['threshold']:.2f} V, Ur={c['retarding']:.2f} V")
    ax.set(xlabel='Accelerating voltage (V)',ylabel='Collector fraction',title='Adapted MintApps simulated curves')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(ROOT/'01_simulated_curves.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for ax,stride in zip(axes,STRIDES):
        for method in METHODS:
            rs=[r for r in summary if r['samples']==len(np.arange(0,171,stride)) and r['method']==method]
            ax.plot([r['noise_fraction']*100 for r in rs],[r['mae_v'] for r in rs],marker='o',label=method)
        ax.set(xlabel='Added noise SD (% of base curve range)',title=f'{len(np.arange(0,171,stride))} samples');ax.grid(alpha=.2)
    axes[0].set_ylabel('Excitation potential MAE (V), valid estimates')
    axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(ROOT/'02_error_comparison.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for ax,stride in zip(axes,STRIDES):
        for method in METHODS:
            rs=[r for r in summary if r['samples']==len(np.arange(0,171,stride)) and r['method']==method]
            ax.plot([r['noise_fraction']*100 for r in rs],[r['bad_over_0_5v_or_failed']*100 for r in rs],marker='o',label=method)
        ax.set(xlabel='Added noise SD (% of base curve range)',title=f'{len(np.arange(0,171,stride))} samples');ax.grid(alpha=.2)
    axes[0].set_ylabel('Error >0.5 V or failed (%)');axes[-1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(ROOT/'03_large_error_rate.png');plt.close(fig)
    manifest=dict(source_url='https://mintapps.org/html/mint-franckhertz.html',retrieved_date='2026-10-31',source_sha256=hashlib.sha256((ROOT/'mintapps_original.html').read_bytes()).hexdigest(),license='GPL-3.0',adaptation='Original Hg single-channel branch with configurable 9-14 eV loss threshold; not a validated full argon model. Original motion/collision rules retained. Headless detection counts replace display smoothing.',base_curves=144,base_points=171,train_curves=86,validation_curves=22,test_curves=36,train_observations=len(X),test_observations=len(records),split_seed=731,noise_definition='Independent Gaussian SD = fraction * peak-to-peak range of full base curve; zero added noise still includes Monte Carlo fluctuations.',baseline=dict(peak_type='troughs',minimum_separation_v=6,training_only_median_bias_v=calibration_bias,prominence_fraction=prominence,smoothing_span_v=smooth_v,selection='9 candidates evaluated on validation curves only'),ml=model.get_params(),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),elapsed_analysis_seconds=time.time()-t)
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,default=str),flush=True)
    for s in [171,35]:
        print('RESULT',json.dumps([r for r in summary if r['samples']==s and r['noise_fraction'] in [0,.1]],ensure_ascii=False),flush=True)

if __name__=='__main__':main()


