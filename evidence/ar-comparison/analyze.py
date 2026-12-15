"""Aggregate locked predictions by independent map, never by voxel count.

This reporting layer consumes the two immutable fits and the locked metrics.
A partial experiment cannot produce a final decision.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from native import ROOT,NATIVE,digest
from native_batch import CHUNK,BATCHES
from rust import RUST,BINARY
from rust_batch import check_lock
import earlier
import metrics as scoring
from metrics import METHODS,PEERS,CANDIDATE
from simulation import TASKS,REGIMES,POSITIONS,laws

PRIMARY=("block40","block28")
WIN=METHODS.index(CANDIDATE)
NAMES=("oracle",)+METHODS+earlier.METHODS


def sha(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def table(path,rows):
    assert rows
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False,
                               default=lambda x:x.tolist())+"\n")


def finite_mean(x,axis):
    ok=np.isfinite(x)
    k=ok.sum(axis=axis)
    return np.divide(np.where(ok,x,0.).sum(axis=axis),k,
                     out=np.full_like(k,np.nan,dtype=float),where=k>0)


def pairs(values):
    """Mean paired difference among commonly available targets in each map."""
    z=values[:,[WIN]]-values
    return finite_mean(z,2),np.isfinite(z).sum(axis=2)


def paired_stats(z,other=None):
    # No silent deletion of individual participants or maps.
    z=z[np.isfinite(z)]
    if other is not None:
        other=other[np.isfinite(other)]
    f=scoring.ci if other is None else scoring.combined
    args=[z] if other is None else [z,other]
    n=sum(map(len,args))
    if min(map(len,args))<2:
        return dict(n=n,estimate=None,lo95=None,hi95=None,lo99=None,hi99=None)
    avg,lo,hi=f(*args)
    _,lo99,hi99=f(*args,alpha=.05/len(PEERS))
    return dict(n=n,estimate=float(avg),lo95=float(lo),hi95=float(hi),lo99=float(lo99),hi99=float(hi99))


def read_maps(root,task,group,count,lock,previous=None,offset=0,dev=False):
    assert count%CHUNK==0 and (not dev or group=="development")
    actual=laws(task)
    truth=np.repeat(actual,len(POSITIONS)*2,axis=0)
    assert truth.shape==(54,TASKS[task][0])
    native_lock=digest(ROOT/"results/native-inputs.json")
    cert=[]
    runs=[]
    records=[]
    for i in range(0,count,CHUNK):
        start=i+100 if dev else i
        part=f"{group}-{task}-{start:04}.npz"
        ext=root/("native-dev" if dev else "provider-maps")/part
        rust=root/("rust-development" if dev else "rust-maps")/part
        with np.load(ext) as f,np.load(rust) as g:
            assert f["lock"].item()==native_lock
            assert g["lock"].item()==lock
            hashes=g["inputs"]
            np.testing.assert_equal(f["inputs"],hashes)
            raw=np.concatenate([f["raw"],g["raw"]],axis=1)
            known,shift,sd=g["known"],g["shift"],g["sd"]
            assert np.isfinite(known).all() and np.all(sd>0) and np.all(known[:,:,1]>0)
            np.testing.assert_allclose(shift[:,1::2],sd[:,1::2]*2.8,rtol=1e-13)
            assert (shift[:,::2]==0.).all()
            headers=json.loads(g["info"].item())
            audit=headers[1:]
            timing=np.column_stack([f["elapsed"]]+[[a["methods"][m]["seconds"] for a in audit] for m in RUST])
            codes=np.array([[a["methods"][m]["diagnostic"] if a["methods"][m]["error"] is None else -1
                             for m in RUST] for a in audit])
            invalid=[(j,m,a["methods"][m]["error"]) for j,a in enumerate(audit) for m in RUST
                     if a["methods"][m]["error"] is not None]
            assert raw.shape==(CHUNK,len(METHODS),54,27) and timing.shape==raw.shape[:2]
            items=[scoring.interval(known)[:,None],scoring.interval(raw)]
            previous_hash=""
            if previous is not None:
                span=slice(offset+i,offset+i+CHUNK)
                np.testing.assert_equal(previous[0][span],hashes)
                items.append(previous[1][span])
                previous_hash=sha(items[-1])
            intervals=np.concatenate(items,axis=1)
            cert.append(dict(task=task,partition=group,start=start,count=CHUNK,
                 inputs=sha256("".join(hashes).encode()).hexdigest(),
                 native=sha(f["raw"]),rust=sha(g["raw"]),known=sha(known),
                 truth=sha(np.stack([shift,sd])),earlier=previous_hash,
                 errors=json.dumps(invalid,separators=(",",":"))))
            runs.append((timing,codes,f["selected"],hashes))
            records.append((intervals,shift,sd))
            if group!="calibration":
                loss=scoring.acf_loss(raw,truth)
                pred=scoring.forecast_loss(raw,truth)
                records[-1]+=(loss,pred)
    return tuple(np.concatenate(a) for a in zip(*records)),tuple(np.concatenate(a) for a in zip(*runs)),cert


def prep(root,task,dev,lock):
    run="development" if dev else "frozen"
    with np.load(root/"prior"/f"{run}-{task}.npz") as z:
        assert z["lock"].item()==("development" if dev else lock)
        assert tuple(z["methods"])==earlier.METHODS
        prior=z["inputs"],z["intervals"]
        receipt=json.loads(z["metadata"].item())
    assert len(prior[0])==(CHUNK if dev else 7000)
    return prior,receipt


def summarize_loss(task,loss,pred):
    result={}
    penalized=np.where(np.isfinite(loss),loss,1.)
    common,support=pairs(loss)
    pred_delta,pred_support=pairs(pred)
    means=dict(acf=finite_mean(loss,2),penalized=penalized.mean(axis=2),paired=common,
               paired_penalty=pairs(penalized)[0],prediction=finite_mean(pred,2),paired_prediction=pred_delta)
    for j,key in enumerate(METHODS):
        result[key]=dict(attempts=loss[:,j].size,missing=int((~np.isfinite(loss[:,j])).sum()),
            prediction_missing=int((~np.isfinite(pred[:,j])).sum()),
            common=int(support[:,j].sum()),common_prediction=int(pred_support[:,j].sum()),
            **{k:paired_stats(a[:,j]) for k,a in means.items()})
    rows=[]
    strata=[("all","all",np.arange(54))]
    for i,regime in enumerate(REGIMES):
        strata.append((regime,"all",np.arange(i*6,i*6+6)))
    for k,name in enumerate(POSITIONS):
        index=np.arange(54).reshape(9,3,2)[:,k]
        strata.append(("all",name,index.ravel()))
        for i,regime in enumerate(REGIMES):
            strata.append((regime,name,index[i]))
    for law,position,cols in strata:
        score=loss[:,:,cols]
        excess=pred[:,:,cols]
        for j,key in enumerate(METHODS):
            outcome=score[:,j]
            extra=excess[:,j]
            ac=paired_stats(finite_mean(outcome,1))
            ad=paired_stats(finite_mean(score[:,WIN]-outcome,1))
            pe=paired_stats(finite_mean(extra,1))
            rows.append(dict(task=task,noise=law,position=position,method=key,
                attempts=outcome.size,missing=int((~np.isfinite(outcome)).sum()),
                mse=ac["estimate"],lo=ac["lo95"],hi=ac["hi95"],candidate_minus_method=ad["estimate"],
                delta_lo=ad["lo95"],delta_hi=ad["hi95"],penalized_mse=np.where(np.isfinite(outcome),outcome,1.).mean(),
                missing_predictions=int((~np.isfinite(extra)).sum()),prediction=pe["estimate"],
                prediction_lo=pe["lo95"],prediction_hi=pe["hi95"]))
    return result,means,rows

def summarize_inference(task,estimates,shift,sd,calibration,methods=NAMES):
    n=len(shift)
    count=estimates.shape[1]
    labels=methods[:count]
    assert len(labels)==count and labels[0]=="oracle"
    arr=estimates.reshape(n,count,9,3,2,2)
    target=shift.reshape(n,1,9,3,2)
    unit=sd.reshape(n,1,9,3,2)
    valid,covered,rejected=scoring.evaluate(arr,target)
    passed,cond,joint,failure=scoring.qualified(valid,covered)
    absolute=np.abs(arr[...,0]-target)/unit
    normalized=np.where(valid,arr[...,1]*2/unit,np.nan)
    accepted=np.where(valid,(arr[...,0]-target)/unit,np.nan)
    widths=finite_mean(normalized,0)
    ratio=widths/widths[[0]]
    relative=finite_mean(np.where(valid,arr[...,1]*2,np.nan),0)
    raw_ratio=relative/relative[[0]]
    oracle_gap=rejected[:,[0]].astype(float)-rejected
    power_ci=scoring.ci(oracle_gap)
    if calibration is not None:
        base=calibration.reshape(len(calibration),count,9,3,2,2)
        cut=scoring.threshold(base)
        calibrated=scoring.adjusted_rejection(arr,cut)
        # Null and alternative each use their own independently sampled target
        # in the same map, but share the null quantile for that law/position.
        matched=calibrated.mean(0)
        calibration_n=(np.isfinite(base[...,0,:]).all(axis=-1)&(base[...,0,1]>0.)).sum(0)
        apply_gate=True
    else:
        matched=np.full_like(widths,np.nan)
        cut=np.full(widths.shape[:-1],np.nan)
        calibration_n=np.zeros_like(cut,dtype=int)
        apply_gate=False
    rows=[]
    summary={}
    for j,key in enumerate(labels):
        gates=passed[j]&passed[0]
        claims=gates.all(axis=-1)
        power_ok=power_ci[j,:,:,1,2]<=scoring.POWER_GAP
        summary[key]=dict(attempts=valid[:,j].size,missing=int((~valid[:,j]).sum()),
            cell_passes=int(claims.sum()) if apply_gate else None,
            coverage_and_power=int((claims&power_ok).sum()) if apply_gate else None,
            endpoints_passed=int(gates.sum()) if apply_gate else None,
            conditional=float(covered[:,j].sum()/valid[:,j].sum()),
            joint=float(covered[:,j].mean()),
            range=[float(np.nanmin(cond[j,...,0])),float(np.nanmax(cond[j,...,0]))],
            width=float(np.nanmean(ratio[j])),power=float(rejected[:,j,...,1].mean()),
            rejection=float(rejected[:,j,...,0].mean()),
            matched_null=float(np.mean(matched[j,...,0])) if apply_gate else None,
            matched_power=float(np.mean(matched[j,...,1])) if apply_gate else None)
        for law,name in enumerate(REGIMES):
            for loc,position in enumerate(POSITIONS):
                idx=(j,law,loc)
                for e in range(2):
                    sel=idx+(e,)
                    sub=(slice(None),)+sel
                    good=valid[sub]
                    gaps=power_ci[sel]
                    m=int(good.sum())
                    rows.append(dict(task=task,noise=name,position=position,method=key,
                         effect=["null","active"][e],attempts=n,delivered=m,
                         covered=int(covered[sub].sum()),rejected=int(rejected[sub].sum()),
                         reject=rejected[sub].mean(),reject_given_fit=rejected[sub].sum()/m if m else None,
                         coverage=cond[sel][0],coverage_lo=cond[sel][1],coverage_hi=cond[sel][2],
                         joint=joint[sel][0],joint_lo=joint[sel][1],joint_hi=joint[sel][2],
                         failure_hi=failure[sel][2],width_ratio=ratio[sel],raw_width_ratio=raw_ratio[sel],
                         mean_width_sd=widths[sel],std_error_empirical=np.nanstd(accepted[sub],ddof=1),
                         mean_abs_error=np.nanmean(absolute[sub][good]) if m else None,
                         oracle_minus_reject=gaps[0],gap_lo=gaps[1],gap_hi=gaps[2],
                         matched_reject=matched[sel] if apply_gate else None,
                         critical_multiplier=cut[idx] if apply_gate else None,
                         calibration_delivered=calibration_n[idx] if apply_gate else None,
                         endpoint_pass=int(passed[sel]) if apply_gate else None,
                         oracle_pass=int(passed[(0,law,loc,e)]) if apply_gate else None,
                         both_effects_pass=int(claims[law,loc]) if apply_gate else None,
                         power_cost_pass=int(power_ok[law,loc]) if apply_gate else None))
    return summary,rows


def archive_maps(folder,task,means,runs):
    timing,codes,selected,hashes=runs
    # One independent replicate per row. Include paired estimates used to
    # construct the intervals, as well as marginal and missing-fit scores.
    columns=["input"]+[k+"_"+m for k in means for m in METHODS]
    with (folder/(task+"-maps.csv.gz")).open("wb") as f:
        with gzip.GzipFile(mode="wb",fileobj=f,mtime=0) as h:
            h.write((",".join(columns)+"\n").encode())
            for i,value in enumerate(np.column_stack(list(means.values()))):
                h.write((hashes[i]+","+",".join("%.12g"%x for x in value)+"\n").encode())
    return dict(method_median_seconds=dict(zip(METHODS,np.median(timing,axis=0))),
                rust_diagnostics_median=dict(zip(RUST,np.median(codes,axis=0))),
                spm_selected_median=dict(zip(NATIVE[2:],np.median(selected,axis=0))))


def summarize(root,output,task,dev=False):
    output.mkdir(parents=True,exist_ok=True)
    lock=digest(BINARY) if dev else check_lock()
    primary=task in PRIMARY
    group="development" if dev else ("qualification" if primary else "transfer")
    count=CHUNK if dev else next(k for g,name,k in BATCHES if (g,name)==(group,task))
    previous=calibration=None
    cert=[]
    offset=0
    extra={}
    if primary:
        previous,receipt=prep(root,task,dev,lock)
        extra=dict(earlier_seed=receipt["seed"],earlier_workers=receipt["workers"])
        if not dev:
            n=next(k for g,name,k in BATCHES if (g,name)==("calibration",task))
            calibration_data,calibration_runs,cert=read_maps(root,task,"calibration",n,lock,previous)
            calibration=calibration_data[0]
            assert len(set(calibration_runs[-1]))==n
            offset=n
    data,runs,records=read_maps(root,task,group,count,lock,previous,offset,dev)
    assert len(set(runs[-1]))==count
    if primary and not dev:
        assert not set(runs[-1]).intersection(calibration_runs[-1])
    estimates,shift,sd,loss,pred=data
    result,means,accuracy=summarize_loss(task,loss,pred)
    inference,cells=summarize_inference(task,estimates,shift,sd,calibration)
    diag=archive_maps(output,task,means,runs)
    summary=dict(task=task,partition=group,maps=count,lock=lock,
                 estimation=result,inference=inference,execution=diag,**extra)
    save_json(output/(task+".json"),summary)
    table(output/(task+"-accuracy.csv"),accuracy)
    table(output/(task+"-intervals.csv"),cells)
    table(output/(task+"-shards.csv"),cert+records)
    print(group,task,result[CANDIDATE]["acf"],inference[CANDIDATE],flush=True)
    return summary,means


def combined(output,dev=False):
    means=[]
    summaries=[]
    for key in PRIMARY:
        a=json.loads((output/(key+".json")).read_text())
        if not dev:
            assert (a["lock"]==check_lock() and a["maps"]==5000 and a["partition"]=="qualification")
        summaries.append(a)
        with gzip.open(output/(key+"-maps.csv.gz"),"rt") as f:
            reader=csv.DictReader(f)
            groups=list(dict.fromkeys(c.rsplit("_",1)[0] for c in reader.fieldnames[1:]))
            rows=list(reader)
            means.append({g:np.array([[float(r[g+"_"+m]) for m in METHODS] for r in rows]) for g in groups})
            assert len(rows)==a["maps"]
    result={}
    for j,m in enumerate(METHODS):
        result[m]={k:paired_stats(means[0][k][:,j],means[1][k][:,j]) for k in groups}
        for k in ("attempts","missing","prediction_missing","common","common_prediction"):
            result[m][k]=sum(a["estimation"][m][k] for a in summaries)
    ok=all(result[m]["paired"]["n"]==10000 and result[m]["paired"]["hi99"]<0 for m in PEERS)
    report=dict(methods=result,meets_simulation_gate=ok if not dev else None)
    save_json(output/"primary.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--task",choices=[*TASKS,"all","combined"],default="all")
    p.add_argument("--development",action="store_true")
    a=p.parse_args()
    if a.task!="combined":
        for name in (TASKS if a.task=="all" else [a.task]):
            if not a.development or name in PRIMARY:
                summarize(a.root,a.output,name,a.development)
    if a.task in ("all","combined"):
        print(combined(a.output,a.development)["meets_simulation_gate"])
