"""Aggregate out-of-run prediction and descriptive sham tests by person."""
from collections import defaultdict
from pathlib import Path
import argparse
import json

import numpy as np

from analyze import table,save_json,sha,paired_stats
from native import ROOT,digest
from metrics import METHODS,CANDIDATE,PEERS
import earlier
from rust_batch import check_lock


def subject(folder,lock,pair,i):
    key=pair["study"]+"-"+pair["subject"]
    with np.load(folder/("prediction-"+key+".npz")) as z:
        assert z["lock"].item()==lock and tuple(z["names"])==METHODS
        loss=z["loss"]
        a=z["intervals"]
        meta=json.loads(z["meta"].item())
        diagnostics=json.loads(z["audit"].item())
        output=z["estimates"].item()
    with np.load(folder/("earlier-"+key+".npz")) as z:
        assert z["lock"].item()==lock and tuple(z["names"])==earlier.METHODS
        assert json.loads(z["meta"].item())==meta
        a=np.concatenate([a,z["intervals"]])
        receipt=json.loads(z["audit"].item())
    assert meta["index"]==i and meta["key"]==key and 0<meta["targets"]<=512
    assert receipt["seed"]==[earlier.SEED,100+i]
    assert loss.shape==(len(METHODS),meta["targets"])
    assert a.shape==(len(METHODS)+len(earlier.METHODS),meta["targets"],2)
    records=[]
    win=loss[METHODS.index(CANDIDATE)]
    for j,k in enumerate(METHODS+earlier.METHODS):
        ok=np.isfinite(a[j]).all(axis=1)&(a[j,:,1]>0.)
        sham=ok&(np.abs(a[j,:,0])>a[j,:,1])
        estimate=delta=available=common=None
        if k in METHODS:
            score=loss[j]
            valid=np.isfinite(score)
            available=int(valid.sum())
            both=valid&np.isfinite(win)
            common=int(both.sum())
            if available:
                estimate=score[valid].mean()
            if common:
                delta=(win[both]-score[both]).mean()
        records.append(dict(study=pair["study"],subject=pair["subject"],method=k,
             targets=meta["targets"],predictions=available,mean_loss=estimate,paired=common,
             candidate_minus_method=delta,delivered=int(ok.sum()),rejected=int(sham.sum()),
             sham=sham.sum()/ok.sum() if ok.any() else None))
    diagnostics.update(meta)
    diagnostics.update(loss_hash=sha(loss),interval_hash=sha(a),prediction_hash=output)
    return records,diagnostics


def aggregate(rows):
    methods=defaultdict(list)
    for row in rows:
        methods[row["method"]].append(row)
    answer={}
    for key,obs in methods.items():
        def interval(k):
            return paired_stats(np.array([row[k] for row in obs if row[k] is not None]))
        result=dict(people=len(obs),attempts=sum(r["targets"] for r in obs),
                    delivered=sum(r["delivered"] for r in obs),sham=interval("sham"))
        if key in METHODS:
            result.update(predictions=sum(r["predictions"] for r in obs),
               common=sum(r["paired"] for r in obs),loss=interval("mean_loss"),
               paired=interval("candidate_minus_method"))
        answer[key]=result
    assert len(answer)==len(METHODS)+len(earlier.METHODS)
    ok=all(answer[k]["paired"]["n"]==27 and answer[k]["paired"]["hi99"]<0 for k in PEERS)
    return dict(methods=answer,meets_public_gate=ok)


def summarize(folder,output):
    lock=check_lock()
    pairs=json.loads((ROOT/"public-pairs.json").read_text())["chosen"]
    staging=json.loads((output/"staged.json").read_text())
    assert len(pairs)==54 and len(staging["records"])==54
    assert staging["pairs"]==digest(ROOT/"public-pairs.json")
    assert staging["script"]==digest(ROOT/"public_data.py")
    results,diagnostics=[],[]
    for i,pair in enumerate(pairs):
        rows,info=subject(folder,lock,pair,i)
        receipt=staging["records"][i]
        assert receipt["source"]==pair and receipt["voxels"]==info["support"]
        assert receipt["tr"]==info["tr"]
        if not info["shift"]:
            assert receipt["arrays"]["y0"]==info["train"]
        results.extend(rows)
        # Label the public study/subject identifier explicitly in the export.
        info["pair_id"] = info.pop("key")
        diagnostics.append(info)
    table(output/"public.csv",results)
    save_json(output/"public-execution.json",diagnostics)
    studies=sorted({row["study"] for row in results})
    report={k:aggregate([row for row in results if row["study"]==k]) for k in studies}
    for study in studies:
        assert report[study]["methods"][CANDIDATE]["people"]==27
    save_json(output/"public.json",report)
    print({s:r["meets_public_gate"] for s,r in report.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    summarize(a.folder,a.output)
