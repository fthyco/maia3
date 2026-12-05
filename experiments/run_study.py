"""One-command continuation after the current LR pilot. Run from repository root."""
import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from experiments.checkpoint_study import KINDS, SEEDS, SCHEDULE, dump, sha

def choose_lr(root):
    p=root/"pilot"/"completed.json"
    if not p.exists():
        raise SystemExit("Current pilot has not completed; wait for completed.json before running this command.")
    runs=json.loads(p.read_text())
    expected=set(itertools.product(KINDS,(1e-4,3e-4)))
    observed={(r["model"],r["lr"]) for r in runs}
    if len(runs)!=12 or observed!=expected or any(r["seed"]!=42 or r["step"]!=800 for r in runs):
        raise ValueError("unexpected or incomplete LR pilot")
    values={r["lr"]:{x["model"]:x["final_validation"]["nll"] for x in runs if x["lr"]==r["lr"]} for r in runs}
    means={lr:float(np.mean(list(v.values()))) for lr,v in values.items()}
    lr=min(means,key=lambda x:(means[x],x))
    decision={"lr":lr,"rule":"minimum unweighted mean final validation NLL across all six architectures at step 800; tie lower LR",
              "pilot_sha256":sha(p),"mean_nll":{str(k):v for k,v in means.items()},
              "architecture_nll":{str(k):v for k,v in values.items()}}
    path=root/"lr_selection.json"
    if path.exists() and json.loads(path.read_text())!=decision:
        raise ValueError("previous LR decision differs; do not overwrite an existing campaign")
    dump(path,decision)
    print("locked LR",json.dumps(decision),flush=True)
    return lr

def command(*args):
    print("stage", " ".join(args),flush=True)
    subprocess.run([sys.executable,"-u","-m",*args],check=True)

def summary(root):
    out={}
    for name in ("diagnostics","heldout","matches"):
        paths=json.loads((root/(name+"_completed.json")).read_text())
        if name!="matches":
            out[name]=[json.loads(Path(p).read_text()) for p in paths]
    reference=[]
    final={}
    for p in json.loads((root/"matches_completed.json").read_text()):
        x=json.loads(Path(p).read_text())
        games=x["games"]
        item={"left":x["left"],"right":x["right"],"score":x["score"],"unresolved":x["unresolved"],
              "games":len(games),"relative_elo_smoothed":x["relative_elo_smoothed"]}
        for i in (0,1):
            moves=[m for g in games for m in g["moves"] if m["side"]==i]
            losses=[m["engine_cp_loss"] for m in moves if "engine_cp_loss" in m]
            item["side_"+str(i)]={"moves":len(moves),
               "policy_entropy":float(np.mean([m["entropy"] for m in moves])) if moves else None,
               "capture_rate":float(np.mean([m["capture"] for m in moves])) if moves else None,
               "check_rate":float(np.mean([m["check"] for m in moves])) if moves else None,
               "engine_cp_loss_approx":float(np.mean(losses)) if losses else None,
               "engine_positions":len(losses)}
        if x["right"]=="official":
            reference.append(item)
            continue
        a,b=[Path(x[k]).parent.parent.parent.name for k in ("left","right")]
        group=final.setdefault((a,b),{"runs":[],"games":[]})
        group["runs"].append(item)
        group["games"].extend({k:g[k] for k in ("opening","left_white","result","left_score_operational")} for g in games)
    out["reference"]=reference
    out["final_pairs"]=[]
    for (a,b),v in final.items():
        gs=v["games"]
        y=np.array([g["left_score_operational"] for g in gs])
        groups=np.array([np.mean([g["left_score_operational"] for g in gs if g["opening"]==o]) for o in sorted({g["opening"] for g in gs})])
        rng=np.random.default_rng(42)
        draws=groups[rng.integers(0,len(groups),(2000,len(groups)))].mean(1)
        score=float(y.mean())
        sm=(y.sum()+.5)/(len(y)+1)
        wins=sum(g["result"] in ("1-0","0-1") and g["left_score_operational"]==1 for g in gs)
        losses=sum(g["result"] in ("1-0","0-1") and g["left_score_operational"]==0 for g in gs)
        out["final_pairs"].append({"left":a,"right":b,"games":len(gs),"wins":wins,"losses":losses,
            "draws":sum(g["result"]=="1/2-1/2" for g in gs),"unresolved":sum(g["result"]=="*" for g in gs),
            "operational_score":score,"opening_cluster_bootstrap_ci95":np.quantile(draws,[.025,.975]).tolist(),
            "relative_elo_smoothed":400*math.log10(sm/(1-sm)),"seed_runs":v["runs"]})
    out["limitations"]=["fixed openings and three seeds: bootstrap conditional on them, exploratory",
        "unresolved ply-cap games scored 0.5 operationally and separately counted",
        "greedy direct policy; no search; human-move-trained models",
        "probes use position-disjoint validation subset, not independent external test",
        "engine analysis only when Stockfish is installed; approximate fixed-node scores"]
    dump(root/"study_summary.json",out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="results/cah-shared")
    a=p.parse_args()
    root=Path(a.root).resolve()
    lr=choose_lr(root)
    # Keep cache and pilot; never call prepare again.
    # Full raw action representations plus checkpoints and games may require substantial storage.
    counts=np.load(root/"cache"/"val"/"legal_counts.npy",mmap_mode="r")
    ids=np.sort(np.random.default_rng(2026).choice(len(counts),1000,replace=False))
    reps_bytes=int(counts[ids].sum())*256*4*27*(1+2+4*4)
    existing=sum(p.stat().st_size for p in (root/"representations").glob("*/representations.npz"))
    needed=max(0,reps_bytes-existing)+3*1024**3
    if shutil.disk_usage(root).free < needed:
        raise RuntimeError(f"Need about {needed/1024**3:.1f} GiB additional free space for raw representations and outputs")
    command("experiments.checkpoint_study","train","--cache",str(root/"cache"),"--output",str(root/"train"),"--lr",str(lr))
    command("experiments.checkpoint_evaluation","diagnostics","--root",str(root))
    command("experiments.checkpoint_evaluation","test","--root",str(root))
    command("experiments.checkpoint_evaluation","matches","--root",str(root))
    summary(root)
    print("completed",root/"study_summary.json",flush=True)

if __name__=="__main__":
    main()
