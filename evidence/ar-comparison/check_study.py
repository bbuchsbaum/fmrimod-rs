"""Independently verify the study lock, controls, receipts and reported decisions."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from native import ROOT,digest,NATIVE
from rust import REPO,RUST
from native_batch import BATCHES,CHUNK
from simulation import TASKS,REGIMES,POSITIONS,draw,design,laws
from metrics import METHODS,PEERS
from analyze import NAMES,PRIMARY


def read(file):
    return json.loads(file.read_text())


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def design_checks():
    records=ROOT/"results"
    pinned=read(records/"candidate.json")
    native=read(records/"native-inputs.json")
    for file,sha in pinned["source"].items():
        assert digest(REPO/file)==sha,file
    for file,sha in native["source"].items():
        assert digest(ROOT/file)==sha,file
    assert pinned["native"]==digest(records/"native-inputs.json")
    assert tuple(pinned["methods"])==RUST and tuple(native["methods"])==NATIVE
    assert pinned["chunk"]==native["chunk"]==CHUNK
    assert pinned["batches"]==native["batches"]==list(map(list,BATCHES))
    for fixture in ["components","spatial","local_spectrum"]:
        x=read(REPO/"crates/fmri-reg/tests/fixtures"/(fixture+".json"))
        assert x["sha256"]==digest(REPO/x["source"]),fixture
    rust=read(records/"rust-check.json")
    providers=read(records/"native-check.json")
    for checks in [providers,rust]:
        for k,v in checks["sources" if "sources" in checks else "source"].items():
            assert digest(ROOT/k)==v,k
    assert rust["binary"]==pinned["binaries"]["ar_comparison"]
    assert sorted(t["task"] for t in rust["cases"])==sorted(TASKS)
    for row in rust["cases"]:
        assert row["hash"]==draw(row["task"],"verification",43).fingerprint()
        assert set(row["max_error"])==set(RUST) and row["targets"]==54
        assert max(max(v) for v in row["max_error"].values())<1e-8
    for name in TASKS:
        z=providers["checks"][name]
        assert z["input"]==draw(name,"verification",0).fingerprint()
        assert z["afni_max_t"]<2e-4 and z["film_max_t"]<5e-4 and z["known_max_t"]<1e-8
        for mode in ("AR","FAST"):
            assert z[mode+"_max_t"]<1e-4 and z[mode+"_max_acf"]<1e-8
        # A direct check of the known noise in GLS coordinates.
        m=draw(name,"verification",9)
        x=design(name)
        for k,a in enumerate(laws(name)):
            lag=np.abs(np.subtract.outer(np.arange(len(x)),np.arange(len(x))))
            p=np.linalg.solve(a[lag],x)
            w=np.linalg.solve(x.T@p,p.T)[-1]
            np.testing.assert_allclose(w@x,np.eye(x.shape[1])[-1],atol=2e-12)
            assert w@a[lag]@w>0 and len(m.ids)==54
    print("Locked sources, R provenance, independent Rust, native and known-shape checks passed",flush=True)


def confirm_interval(row):
    n=int(row["attempts"])
    k=int(row["covered"])
    a=int(row["delivered"])
    assert 0<=k<=a<=n
    assert 0<=int(row["rejected"])<=a
    np.testing.assert_allclose(k/n,float(row["joint"]),atol=2e-14)
    if a:
        np.testing.assert_allclose(k/a,float(row["coverage"]),atol=2e-14)
    if row["task"] in PRIMARY:
        assert n==5000
        assert int(row["calibration_delivered"])<=2000
        # Direct score-test inversion at the tolerance boundaries.
        def inside(m):
            return (k-.93*m>=1.959963984540054*np.sqrt(m*.93*.07) and
                    .97*m-k>=1.959963984540054*np.sqrt(m*.97*.03))
        failure=(.01*n-(n-a)>=1.959963984540054*np.sqrt(n*.01*.99))
        assert int(row["endpoint_pass"])==int(bool(a) and inside(n) and inside(a) and failure)
    else:
        assert n==1000 and row["endpoint_pass"]==""


def results(out):
    lock=digest(ROOT/"results/candidate.json")
    seen=set()
    for key in TASKS:
        primary=key in PRIMARY
        report=read(out/(key+".json"))
        assert report["lock"]==lock
        assert report["maps"]==(5000 if primary else 1000)
        records=csv_rows(out/(key+"-shards.csv"))
        expected={(s,t,i) for s,t,c in BATCHES if t==key for i in range(0,c,CHUNK)}
        assert len(records)==len(expected)
        assert {(r["partition"],r["task"],int(r["start"])) for r in records}==expected
        for r in records:
            assert len(r["inputs"])==64 and r["inputs"] not in seen
            seen.add(r["inputs"])
            assert int(r["count"])==CHUNK and bool(r["earlier"])==primary
        cells=csv_rows(out/(key+"-intervals.csv"))
        names=NAMES if primary else NAMES[:len(METHODS)+1]
        assert len(cells)==54*len(names)
        assert {(r["method"],r["noise"],r["position"],r["effect"]) for r in cells}=={
            (m,n,p,e) for m in names for n in REGIMES for p in POSITIONS for e in ("null","active")}
        for r in cells:
            confirm_interval(r)
        if primary:
            for k in names:
                subset=[r for r in cells if r["method"]==k]
                assert sum(int(r["both_effects_pass"]) for r in subset)==2*report["inference"][k]["cell_passes"]
                assert sum(int(r["endpoint_pass"])*int(r["oracle_pass"]) for r in subset)==report["inference"][k]["endpoints_passed"]
        acc=csv_rows(out/(key+"-accuracy.csv"))
        assert len(acc)==len(METHODS)*40
        for k in METHODS:
            rows=[r for r in acc if r["method"]==k and r["noise"]!="all" and r["position"]!="all"]
            assert len(rows)==27
            assert sum(int(r["missing"]) for r in rows)==report["estimation"][k]["missing"]
            assert abs(np.mean([float(r["penalized_mse"]) for r in rows])-report["estimation"][k]["penalized"]["estimate"])<1e-10
    assert len(seen)==680
    primary=read(out/"primary.json")
    for k in PEERS:
        samples=[]
        for key in PRIMARY:
            with gzip.open(out/(key+"-maps.csv.gz"),"rt") as f:
                vals=[row for row in csv.DictReader(f)]
            assert len(vals)==5000
            d=np.array([float(row["paired_"+k]) for row in vals])
            assert np.isfinite(d).all()
            samples.append(d)
        reported=primary["methods"][k]["paired"]
        avg=np.mean(samples)
        se=np.sqrt(np.sum(np.var(samples,axis=1,ddof=1))/20000)
        assert abs(avg-reported["estimate"])<1e-10
        ratio=(reported["hi99"]-avg)/se
        assert t.ppf(.995,9998)-1e-7<=ratio<=t.ppf(.995,4999)+1e-7
    assert primary["meets_simulation_gate"]==all(primary["methods"][k]["paired"]["hi99"]<0 for k in PEERS)
    data=csv_rows(out/"public.csv")
    meta=read(out/"public.json")
    assert len(data)==54*(len(NAMES)-1)
    for site,items in meta.items():
        for k in PEERS:
            rows=[r for r in data if r["study"]==site and r["method"]==k]
            assert len(rows)==len({r["subject"] for r in rows})==27
            delta=np.array([float(r["candidate_minus_method"]) for r in rows if r["candidate_minus_method"]])
            ref=items["methods"][k]["paired"]
            assert len(delta)==ref["n"]
            if len(delta)>1:
                assert abs(np.mean(delta)+t.ppf(.995,len(delta)-1)*np.std(delta,ddof=1)/np.sqrt(len(delta))-ref["hi99"])<1e-12
        assert items["meets_public_gate"]==all(items["methods"][k]["paired"]["n"]==27 and
                items["methods"][k]["paired"]["hi99"]<0 for k in PEERS)
    print("All 680 shard records, interval gates, aggregation units and simultaneous decisions verified")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    design_checks()
    if args.results:
        results(args.results)
