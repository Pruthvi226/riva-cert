"""Publish aggregate curves, grouped inference and reproducibility fingerprints."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
from threadpoolctl import threadpool_limits

from multidomain_data import ROOT, SPEC, save_json
from run_final_consolidation import domain_metrics
from scaled_batch_methods import greedy

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("docs/evidence/multidomain")


def table(name, rows):
    if rows:
        with (OUT/name).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def areas(samples, weights, grid):
    values=[]
    for i,w in enumerate(weights):
        units=np.asarray([row[i] for row in samples])
        values.append((w@units.transpose(1,0,2).reshape(len(w[0]),-1)).reshape(len(w),len(grid),4))
    perf=domain_metrics(np.asarray(values))[...,1]
    return np.trapezoid(np.min(perf,axis=0),grid,axis=1)/grid[-1]


def analysis(lanes, cfg):
    all_arms, boot_pairs, curves = [], [], []
    grid=np.asarray(cfg["audit_grid"])
    for lane, runs in sorted(lanes.items()):
        methods=cfg["methods"] if lane=="clean" else cfg["noisy_methods"]
        expected=cfg["seeds"] if lane=="clean" else cfg["seeds"][:3]
        if [p["protocol"]["seed"] for p in runs]!=expected:
            raise ValueError(f"Missing predeclared seeds in {lane}")
        rng=np.random.default_rng(38801)
        counts=[len(stats) for stats in runs[0]["rows"][methods[0]]["statistics"][0]]
        if lane in {"clean","noisy"}:
            domain_names=cfg["domains"]
        else:
            domain_names=list(runs[0]["groups"])
        if len(counts)!=len(domain_names):
            raise ValueError("Outcome domain list does not match grouped statistics")
        weights=[rng.multinomial(n,np.full(n,1/n),size=cfg["bootstrap_draws"])/n for n in counts] if min(counts)>=5 else []
        scores={}
        boot={}
        for method in methods:
            rows=[p["rows"][method] for p in runs]
            totals, by_domain = [], []
            for row in rows:
                g={p["added"]: p["worst_balanced_accuracy"] for p in row["points"]}
                if len(row["statistics"])!=len(grid) or row["points"][-1]["added"]!=cfg["horizon"]:
                    raise ValueError("Missing endpoint or grouped statistics")
                totals.append(float(np.trapezoid([g[b] for b in grid],grid)/grid[-1]))
                domain_ba=domain_metrics([np.array([np.mean(group,axis=0) for group in budget])
                                          for budget in row["statistics"]])[...,1]
                by_domain.append(np.trapezoid(domain_ba,grid,axis=0)/grid[-1])
                curves.extend(dict(lane=lane,method=method,seed=row["seed"],**p) for p in row["points"])
            scores[method]=np.array(totals)
            target=[next((p["cost"] for p in r["points"] if p["worst_balanced_accuracy"] >= cfg["target_ba"]
                          and p["minority_recall"]>=cfg["target_minority_recall"]),None) for r in rows]
            compute=[]
            for seconds in cfg["equal_cpu_seconds"]:
                points=[next(p for p in reversed(r["points"]) if p["algorithm_cpu"]<=seconds) for r in rows]
                compute.append(dict(seconds=seconds,completed=[p["added"] for p in points],
                                    paid_cost=[p["cost"] for p in points],
                                    worst_balanced_accuracy=[p["worst_balanced_accuracy"] for p in points]))
            solves=[j for r in rows for j in r["solve"]]
            all_arms.append(dict(lane=lane,method=method,area=mean(totals),seed_areas=totals,
                                 endpoint=mean(r["points"][-1]["worst_balanced_accuracy"] for r in rows),
                                 minority=mean(r["points"][-1]["minority_recall"] for r in rows),
                                 wall=mean(r["wall"] for r in rows),cpu=mean(r["points"][-1]["algorithm_cpu"] for r in rows),
                                 acquisition_wall=mean(r["acquisition_wall"] for r in rows),refit_wall=mean(r["refit_wall"] for r in rows),
                                 final_cost=rows[0]["points"][-1]["cost"],cost_to_target=target,equal_cpu=compute,
                                 domain_areas=dict(zip(domain_names,np.mean(by_domain,axis=0).tolist(),strict=True)),
                                 certified=sum(v["certified"] for v in solves),solves=len(solves),
                                 maximum_gap=max((v["gap"] for v in solves),default=None)))
            if weights:
                boot[method]=np.mean([areas(r["statistics"],weights,grid) for r in rows],axis=0)
        for method in methods:
            if method=="riva_joint":
                continue
            diff=scores["riva_joint"]-scores[method]
            interval=None
            valid=0
            if boot:
                pairs=boot["riva_joint"]-boot[method]
                pairs=pairs[np.isfinite(pairs)]
                valid=len(pairs)
                family=len(cfg["methods"])-1+4*(len(cfg["noisy_methods"])-1)
                if valid>=.99*cfg["bootstrap_draws"]:
                    interval=np.quantile(pairs,[.025/family,1-.025/family]).tolist()
            boot_pairs.append(dict(lane=lane,comparator=method,mean=float(diff.mean()),seed_differences=diff.tolist(),
                                   interval=interval,valid_draws=valid))
    return all_arms,boot_pairs,curves


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(SPEC.read_bytes())
    fingerprint=sha256(SPEC.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    lanes=defaultdict(list)
    audit={}
    sources={}
    resources={}
    for p in sorted(ROOT.glob("*.json")):
        b=p.read_bytes()
        doc=json.loads(b)
        if "protocol" not in doc:
            if p.stem in {"domainnet-assets","domainnet-metadata","iwildcam-metadata","pathology-metadata"}:
                audit[p.stem]=doc
                sources[p.name]=sha256(b).hexdigest()
            continue
        if not doc.get("complete"):
            continue
        if doc["protocol"]["config"]!=fingerprint:
            raise ValueError(f"Protocol mismatch: {p}")
        sources[p.name]=sha256(b).hexdigest()
        resources[p.stem]={k:doc[k] for k in ("process_cpu","peak_rss_kib","cpu")}
        if doc["rows"] and doc["protocol"]["task"] in {"replay","full_pool"}:
            resources[p.stem]["trajectory_cpu_sum"]=sum(r["points"][-1]["algorithm_cpu"] for r in doc["rows"].values())
        kind=doc["protocol"]["task"]
        if kind=="replay":
            lanes[doc["protocol"]["mode"]].append(doc)
        elif kind=="eer":
            audit[p.stem]={k:v["curve"] for k,v in doc["rows"].items()}
        elif kind=="full_pool":
            audit[p.stem]=[dict(method=m,points=r["points"],wall=r["wall"],solve=r["solve"],
                               acquisition_wall=r["acquisition_wall"],refit_wall=r["refit_wall"])
                           for m,r in doc["rows"].items()]
        else:
            audit[p.stem]=doc[kind if kind!="headroom" else "models"]
    arms,pairs,curves=analysis(lanes,cfg)
    bait_root=Path("runs/scaled")
    bait_raw=(bait_root/"bait_reference.json").read_bytes()
    bait=json.loads(bait_raw)
    with np.load(bait_root/"bait_reference_inputs.npz",allow_pickle=False) as fixtures:
        for case in bait["cases"]:
            i,k=case["case"],case["size"]
            atoms,goal,margin=(fixtures[f"{tag}_{i}"] for tag in ("input","target","initial"))
            precision=np.eye(len(margin))+60/(60+k)*margin
            selected=greedy(precision,goal[None],atoms*np.sqrt(k/(60+k)),k,backward=True)
            case["same_set"]=set(selected)==set(case["official"])
        if not all(c["same_set"] for c in bait["cases"]):
            raise ValueError("Canonical BAIT selector differs from shared CPU port")
    audit["bait_reference"]=bait | dict(run_sha256=sha256(bait_raw).hexdigest())
    table("curves.csv",curves)
    table("paired_effects.csv",pairs)
    table("solver.csv",[dict(audit=k,**r) for k,v in audit.items() if k.startswith("geometry-") for r in v["solver"]])
    save_json(OUT/"report.json",dict(arms=arms,paired=pairs,audits=audit,resources=resources,source_sha256=sources,
                                   protocol_sha256=fingerprint))
    chart,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained",sharex=True)
    label={"clean":"DomainNet clean","noisy":"DomainNet simulated noisy","midog":"MIDOG recorded",
           "cifar":"CIFAR-10N recorded","office":"OfficeHome clean"}
    names={"riva_joint":"RIVA","bait_paper":"BAIT","batch_epig":"Batch EPIG","bemps":"BEMPS",
           "entropy":"Entropy","random":"Random"}
    for ax,lane in zip(axes.flat,sorted(lanes)):
        for method,name in names.items():
            points=[r for r in curves if r["lane"]==lane and r["method"]==method]
            budget=sorted({r["added"] for r in points})
            ax.plot(budget,[mean(r["worst_balanced_accuracy"] for r in points if r["added"]==t) for t in budget],
                    label=name)
        ax.set_title(label[lane])
        ax.legend(fontsize=7)
        low,high=ax.get_ylim()
        if high-low<.025:
            center=(low+high)/2
            ax.set_ylim(center-.0125,center+.0125)
    for ax in list(axes.flat)[len(lanes):]:
        ax.remove()
    chart.supxlabel("Additional paid first votes")
    chart.supylabel("Worst-domain balanced accuracy")
    chart.savefig(OUT/"learning_curves.pdf")
    chart.savefig(OUT/"learning_curves.png",dpi=155)


if __name__=="__main__":
    with threadpool_limits(1):
        main()
