"""Post-lock extensions. These results never enter the confirmatory gate."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze import paired_stats,table,save_json,summarize_inference,finite_mean,PRIMARY
from metrics import METHODS,CANDIDATE,forecast_loss,acf_loss,interval
from native import ROOT,digest
from native_batch import BATCHES,CHUNK
from rust import RUST
from rust_batch import check_lock
from simulation import TASKS,laws,POSITIONS

EXTRAS=tuple(json.loads((ROOT/"results/supplement.json").read_text())["methods"])
assert len(EXTRAS)==3


def intervals_by_cell(task,est,shift,sd,cal):
    # The core function returns a row per endpoint. Supply a common explicit
    # method sequence through the reporting interface.
    return summarize_inference(task,est,shift,sd,cal,("oracle",CANDIDATE)+EXTRAS)


def maps(root,task,lock,pin):
    calibration=None
    rows=[]
    mse=[]
    pred=[]
    intervals=[]
    true=[]
    unit=[]
    for phase,key,count in BATCHES:
        if key!=task:
            continue
        truth=np.repeat(laws(task),6,axis=0)
        for i in range(0,count,CHUNK):
            filename=f"{phase}-{key}-{i:04}.npz"
            with np.load(root/"supplement"/filename) as a,np.load(root/"rust-maps"/filename) as b:
                assert a["lock"].item()==pin and b["lock"].item()==lock
                np.testing.assert_array_equal(a["inputs"],b["inputs"])
                candidate=b["raw"][:,RUST.index(CANDIDATE)]
                joint=np.concatenate([candidate[:,None],a["raw"]],axis=1)
                known=b["known"]
                intervals.append(np.concatenate([interval(known)[:,None],interval(joint)],axis=1))
                if phase!="calibration":
                    true.append(b["shift"])
                    unit.append(b["sd"])
                    mse.append(acf_loss(joint,truth))
                    pred.append(forecast_loss(joint,truth))
        if phase=="calibration":
            calibration=np.concatenate(intervals)
            intervals=[]
    e=np.concatenate(mse)
    p=np.concatenate(pred)
    bands,events=intervals_by_cell(task,np.concatenate(intervals),np.concatenate(true),
                                  np.concatenate(unit),calibration)
    grouped={}
    for metric,scores in [("acf",e),("prediction",p)]:
        grouped[metric]=finite_mean(scores,2)
        grouped["paired_"+metric]=finite_mean(scores[:,[0]]-scores,2)
    grouped["penalized"]=np.where(np.isfinite(e),e,1.).mean(axis=2)
    result={}
    for j,key in enumerate((CANDIDATE,)+EXTRAS):
        result[key]=dict(attempts=e[:,j].size,missing=int((~np.isfinite(e[:,j])).sum()),
                         prediction_missing=int((~np.isfinite(p[:,j])).sum()),
                         **{metric:paired_stats(a[:,j]) for metric,a in grouped.items()})
        for k,position in enumerate(POSITIONS):
            ids=np.arange(54).reshape(9,3,2)[:,k].ravel()
            x=e[:,j][:,ids]
            rows.append(dict(task=task,method=key,position=position,attempts=x.size,
                            missing=(~np.isfinite(x)).sum(),mse=np.nanmean(x),
                            relative_prediction=np.nanmean(p[:,j][:,ids])))
    return dict(estimation=result,inference=bands),events,rows,grouped


def public(root,lock,pin):
    pairs=json.loads((ROOT/"public-pairs.json").read_text())["chosen"]
    values={}
    rows=[]
    for i,pair in enumerate(pairs):
        study=pair["study"]
        key=study+"-"+pair["subject"]
        with np.load(root/"supplement"/(key+".npz")) as a,np.load(root/"real"/("prediction-"+key+".npz")) as b:
            assert a["lock"].item()==pin and b["lock"].item()==lock and a["meta"].item()==b["meta"].item()
            selected=METHODS.index(CANDIDATE)
            score=np.concatenate([b["loss"][[selected]],a["loss"]])
            ci=np.concatenate([b["intervals"][[selected]],a["intervals"]])
        for j,name in enumerate((CANDIDATE,)+EXTRAS):
            ok=np.isfinite(score[j])
            valid=np.isfinite(ci[j]).all(axis=1)&(ci[j,:,1]>0.)
            good=ok&np.isfinite(score[0])
            rows.append(dict(study=study,subject=pair["subject"],method=name,targets=len(ok),
                             predictions=int(ok.sum()),common=int(good.sum()),delivered=int(valid.sum()),
                             loss=np.mean(score[j,ok]),paired=np.mean(score[0,good]-score[j,good]),
                             sham=np.mean(np.abs(ci[j,valid,0])>ci[j,valid,1])))
    for study in sorted({r["study"] for r in rows}):
        values[study]={}
        for name in (CANDIDATE,)+EXTRAS:
            r=[v for v in rows if v["study"]==study and v["method"]==name]
            assert len(r)==27
            values[study][name]=dict(**{k:paired_stats(np.array([z[k] for z in r])) for k in ("loss","paired","sham")},
                                      **{k:sum(z[k] for z in r) for k in ("targets","predictions","common","delivered")})
    return values,rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    lock=check_lock()
    pin=digest(ROOT/"results/supplement.json")
    all_events=[]
    all_positions=[]
    results={}
    paired={}
    for task in TASKS:
        results[task],e,r,g=maps(a.root,task,lock,pin)
        all_events.extend(e)
        all_positions.extend(r)
        if task in PRIMARY:
            paired[task]=g
        print(task,"verified",flush=True)
    results["combined"]={k:{metric:paired_stats(*(paired[task][metric][:,i] for task in PRIMARY))
                              for metric in paired[PRIMARY[0]]}
                         for i,k in enumerate((CANDIDATE,)+EXTRAS)}
    results["public"],participants=public(a.root,lock,pin)
    save_json(out/"supplement-results.json",results)
    table(out/"supplement-intervals.csv",all_events)
    table(out/"supplement-positions.csv",all_positions)
    table(out/"supplement-public.csv",participants)
