"""Execute the frozen development comparison on deduplicated natural domains."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from balanced_factorial_statistics import Outcome
from benchmark_equal_inventory import catalog_of, rank_audit
from benchmark_information_risk import purchase_scoring
from benchmark_information_quality import solve_backend
from benchmark_original_riva_scaling import archive, mixed_probe, open_state, setup, trajectory
from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_predictive_headroom import calibrate, fit, metrics, normal
from benchmark_published_optimizers import timed_catalog
from information_risk_data import PaidObservations
from multidomain_data import ROOT, SPEC
from riva_cert.acquisition.support_compression import coordinate_support
from riva_cert.prototype import checksum
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from riva_cert.risk.information_alignment import Groups
from scaled_batch_methods import greedy, moments, rank_one, residual


def read_data():
    metadata = json.loads((ROOT/"domainnet-assets.json").read_bytes())
    path = ROOT/"domainnet-verified.npz"
    if checksum(path) != metadata["cache_sha256"]:
        raise ValueError("DomainNet features differ from the verified role manifest")
    with np.load(path, allow_pickle=False) as z:
        return metadata, SimpleNamespace(**{k:z[k] for k in z.files})


def subset(x, data, index):
    return Groups(x[index],data.domains[index],data.ids[index])


def roles(data):
    return tuple(np.flatnonzero(data.roles == role) for role in ("pool","scoring","outcome"))


def pca_data(data, pool, dimensions):
    x = normal(data.features.astype(np.float64))
    if dimensions:
        pca = PCA(n_components=dimensions, svd_solver="randomized", random_state=599)
        pca.fit(x[pool])
        x = normal(pca.transform(x))
    return x


def headroom(data, cfg):
    p,s,o = roles(data)
    sample = np.random.default_rng(cfg["seeds"][0]).permutation(p)[:cfg["opening_votes"]]
    table = []
    for dimensions in (128,256,512,None):
        start = perf_counter()
        x = pca_data(data,p,dimensions)
        scoring,outcome = (subset(x,data,v) for v in (s,o))
        projection = perf_counter()-start
        for name,ids in (("limited",sample),("full",p)):
            for method in ("logistic","logistic_balanced"):
                start = perf_counter()
                model,warnings = fit(x[ids],data.labels[ids],method,1.,cfg["seeds"][0],16)
                threshold,val = calibrate(scoring,data.labels[s],model.predict_proba(x[s])[:,1])
                observed = metrics(outcome,data.labels[o],model.predict_proba(x[o])[:,1],threshold)
                table.append(dict(representation=f"pca{dimensions}" if dimensions else "native", supervision=name,
                                  method=method, labels=len(ids), positives=int(data.labels[ids].sum()),
                                  threshold=threshold, scoring_ba=val, fit_seconds=perf_counter()-start,
                                  projection_seconds=projection, warnings=warnings, **observed))
    return table


def prepare(data,cfg,mode,seed):
    p,s,o = roles(data)
    x = np.c_[pca_data(data,p,128), np.ones(len(data.labels))]
    groups = [subset(x,data,j) for j in (p,s,o)]
    y = data.labels[p].astype(np.int8)
    ref = data.labels[s]
    truth = data.labels[o]
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    rates = np.asarray(replay["error_rates_simulated"])[y] if mode == "noisy" else np.zeros(len(y))
    simulated = np.random.default_rng([95844,seed]).random((len(y),2)) < rates[:,None]
    labels = np.column_stack([y[:,None]^simulated,y])
    prices = (1,replay["repeat_cost"],replay["reference_cost"]) if mode=="noisy" else (1,1,1)

    def open_pool(budget,_seed=0,existing=None):
        oracle = PaidObservations(labels,prices,budget)
        if existing is not None:
            oracle.bought.update(map(tuple,np.argwhere(existing>=0)))
        return oracle

    study = SimpleNamespace(pool=groups[0],scoring=groups[1],outcome=groups[2],mode=mode,
                            open_pool=open_pool,reference_cost=prices[2],available=np.arange(len(y)),
                            score_reference=ref,outcome_reference=truth)
    state,cost,order,g,observed = open_state(study,seed,cfg["opening_votes"],
                                           {"scoring_references":cfg["reference_labels_per_domain"]},replay)
    head = fit_evidence(study.pool.features,state,mode)
    threshold,_ = calibrate(g,observed,expit(g.features@head.coefficients))
    return study,state,cost,order,head,threshold,Outcome(study.outcome,truth)


def geometry(study, state, order, head, cfg, seed):
    x, scoring = study.pool.features, study.scoring
    started = perf_counter()
    precision = information_precision(x,state,head)
    goals = moments(scoring,head,"legacy")
    _, atoms, _ = candidate_information(x,state,head,order,np.full(len(order),VOTE))
    prep = perf_counter()-started
    audit = rank_audit(precision,goals,atoms) if len(goals)>1 else []
    cov = np.linalg.inv(precision)
    before = np.einsum("dij,ji->d",goals,cov)
    reference = (before-rank_one(cov,goals,atoms[:96])).max(axis=1)
    full = greedy(precision,goals,atoms[:96],4)
    test = []
    rng = np.random.default_rng([seed,293])
    domain_groups = {d:rng.permutation(np.unique(scoring.units[scoring.domains==d])) for d in scoring.names}
    sampling = []
    for cap in (16,64,128,256,512):
        sampled = np.flatnonzero(np.logical_or.reduce([(scoring.domains==d)&np.isin(scoring.units,u[:cap])
                                                      for d,u in domain_groups.items()]))
        sampling.append((f"groups-{cap}",sampled))
    if len(scoring.names)>1:
        sampling += [(f"omit-{d}",np.flatnonzero(scoring.domains!=d)) for d in scoring.names]
    sampling += [(f"omit-one-group-{d}",np.flatnonzero((scoring.domains!=d)|(scoring.units!=u[0])))
                 for d,u in domain_groups.items() if len(u)>1]
    for name, ids in sampling:
        g = Groups(scoring.features[ids],scoring.domains[ids],scoring.units[ids])
        chosen = np.searchsorted(scoring.names,g.names)
        target = moments(g,head,"legacy")
        prior = np.einsum("dij,ji->d",target,cov)
        result = (prior-rank_one(cov,target,atoms[:96])).max(axis=1)
        eig = np.linalg.eigvalsh(goals[chosen])
        delta = target-goals[chosen]
        picked = greedy(precision,target,atoms[:96],4)
        test.append(dict(sample=name,rows=len(ids),groups=len(np.unique(g.units)),domains=len(g.names),
                         frobenius=(np.linalg.norm(delta,axis=(1,2))/np.linalg.norm(goals[chosen],axis=(1,2))).tolist(),
                         operator=(np.max(np.abs(np.linalg.eigvalsh(delta)),axis=1)/eig[:,-1]).tolist(),
                         eigen_drift=(np.max(np.abs(np.linalg.eigvalsh(target)-eig),axis=1)/eig[:,-1]).tolist(),
                         retained_coordinate_support=len(coordinate_support(target,contrasts=True)),
                         domain_order=g.names[np.argsort(-prior)].tolist(),
                         rank_rho=float(spearmanr(result,reference).statistic) if np.ptp(result) and np.ptp(reference) else None,
                         top_preserved=bool(result.argmin()==reference.argmin()),
                         same_batch_items=int(len(np.intersect1d(full,picked)))))
    solver = []
    for width in (24,96,512,2048,"full"):
        menu = atoms if width=="full" else atoms[:width]
        for size in ((4,8,16,32) if width in (96,"full") else (4,)):
            names = ("exhaustive","branch","screened_branch","greedy","frank_wolfe") if width==24 else ("greedy","frank_wolfe")
            optimum = None
            for method in names:
                _, row, value = solve_backend(method,precision,goals,menu,size,cfg,prep_wall=prep)
                if method=="exhaustive":
                    optimum=value
                if optimum is not None and row["certified"] and abs(value-optimum)>cfg["tolerance"]:
                    raise ArithmeticError("Tractable optima disagree")
                solver.append(dict(width=width,size=size,candidates=len(menu),method=method,**row))
            if width==24:
                tick=perf_counter()
                combinations=catalog_of(np.ones(len(menu),int),size,size)
                build=perf_counter()-tick
                for method in ("exchange","cached_exchange"):
                    r=timed_catalog(precision,goals,menu,combinations,method,5.)
                    if r["certified"] and abs(r["objective"]-optimum)>cfg["tolerance"]:
                        raise ArithmeticError("Domain exchange optimum disagrees")
                    solver.append(dict(width=width,size=size,candidates=len(menu),method=method,catalog_wall=build,**r))
    return dict(rank=audit,matrix=test,solver=solver,setup_wall=prep)


def run(task,seed,mode):
    settings=SPEC.read_bytes().replace(b"\r\n",b"\n")
    cfg=json.loads(settings)
    begin=process_time()
    path=ROOT/f"{task}-{mode}-{seed}.json"
    existing = {"midog":"midog25","cifar":"cifar10n","office":"officehome"}
    if mode in existing:
        if task=="headroom":
            raise ValueError("Existing cohort headroom is in the archived diagnostic")
        original=json.loads(Path("configs/original_riva_scaling.json").read_bytes())
        replay=json.loads(Path("configs/final_development_replay.json").read_bytes())
        study=setup(existing[mode],"expanded" if mode=="cifar" else "cache",original,replay)
        expected=sha256(repr(study.provenance).encode()).hexdigest()
    else:
        metadata,data=read_data()
        expected=metadata["cache_sha256"]
    proto=dict(config=sha256(settings).hexdigest(),data=expected,seed=seed,mode=mode,task=task)
    result=json.loads(path.read_bytes()) if path.exists() else dict(protocol=proto,rows={})
    if result["protocol"]!=proto:
        raise ValueError("Archive belongs to another protocol")
    if result.get("complete"):
        return
    if task=="headroom":
        result["models"]=headroom(data,cfg)
    else:
        if mode in existing:
            state,cost,order,g,labels=open_state(study,seed,cfg["opening_votes"],
                                               {"scoring_references":cfg["reference_labels_per_domain"]},replay)
            head=fit_evidence(study.pool.features,state,study.mode)
            threshold,_=calibrate(g,labels,expit(g.features@head.coefficients))
            outcome=Outcome(study.outcome,study.outcome_reference)
            result["groups"]={d:len(k) for d,_,_,_,k in outcome.rows}
        else:
            study,state,cost,order,head,threshold,outcome=prepare(data,cfg,mode,seed)
            result["groups"]={d:len(k) for d,_,_,_,k in outcome.rows}
        if task=="geometry":
            result["geometry"]=geometry(study,state,order,head,cfg,seed)
        elif task=="eer":
            from benchmark_equal_candidates import trajectory as singleton

            menus=order[:16*16].reshape(16,16)
            for method in ("riva","bait","eer"):
                result["rows"][method]=singleton(study,seed,menus,method,(state,cost,None),head,threshold)
        elif task=="mixed":
            result["mixed"]=mixed_probe(study,outcome,state,head,order,threshold,cfg,replay,seed)
        else:
            methods=cfg["methods"] if mode=="clean" else cfg["noisy_methods"]
            width=cfg["width"]
            if task=="full_pool":
                methods=["riva_joint","greedy_minimax","bait_paper","batch_epig","bemps","entropy","random"]
                width="full"
                cfg=cfg | dict(horizon=32,audit_grid=[0,8,16,24,32])
            for method in methods:
                if method in result["rows"]:
                    continue
                if process_time()-begin>cfg["max_cpu_seconds_per_seed"]:
                    raise RuntimeError("Frozen CPU time reached")
                result["rows"][method]=trajectory(method,study,seed,state,cost,order,threshold,head,width,cfg,outcome)
                archive(path,result)
                print(mode,seed,method,flush=True)
    archive(path,result | dict(complete=True,process_cpu=process_time()-begin+result.get("process_cpu",0.),
                               peak_rss_kib=peak_rss_kib(),cpu=cpu_model()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("headroom","geometry","replay","eer","mixed","full_pool"))
    p.add_argument("seed",type=int)
    p.add_argument("--mode",choices=("clean","noisy","midog","cifar","office"),default="clean")
    args=p.parse_args()
    if args.task=="mixed" and args.mode!="midog":
        p.error("Mixed purchases are scoped to recorded MIDOG")
    if args.task=="full_pool" and (args.mode!="clean" or args.seed not in (78201,78211)):
        p.error("Full-pool probes use the first two clean DomainNet openings")
    with threadpool_limits(1):
        run(args.task,args.seed,args.mode)
