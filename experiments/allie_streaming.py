"""S1 streaming shared ALLIE evaluation: 18 final heads on all rows,
162 checkpoints on the pre-existing 8192-row pilot. No feature cache.
Every full row uses one shared FP32 encoder forward. Atomic chunks store
only per-position metrics and metadata, allowing paired game analysis.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import (
    COLS, CKPT_SHA, KINDS, SEEDS, SCHEDULE, cfg, sha, dump, batch,
    make_head, MAIA3Model, resolve_model_spec, resolve_checkpoint_path,
)
from experiments.verify import BaseHead, score
from experiments.checkpoint_evaluation import checkpoint_paths
from experiments.allie_cache import process, train_states, EDGES
from experiments.allie_history import N, PILOT

FIELDS=("nll","accuracy","top3","top5","brier","entropy")
CHUNK=4096
PROTOCOL="S1_streaming_shared_v1"

@torch.inference_mode()
def head_metrics(head,b,a,y):
    logits=score(head,b,a).masked_fill(~a["action_mask"],-torch.inf)
    if not torch.isfinite(logits[a["action_mask"]]).all():
        raise ValueError("nonfinite legal logits")
    probs=logits.softmax(1)
    top=logits.topk(min(5,logits.shape[1]),dim=1).indices
    ok=(top==y[:,None])&a["action_mask"].gather(1,top)
    p=probs.gather(1,y[:,None]).squeeze(1)
    lp=logits.log_softmax(1).masked_fill(~a["action_mask"],0)
    m=torch.stack((F.cross_entropy(logits,y,reduction="none"),ok[:,0],
                   ok[:,:3].any(1),ok.any(1),probs.square().sum(1)-2*p+1,
                   -(probs*lp).sum(1)),dim=1)
    if not torch.isfinite(m).all():
        raise ValueError("nonfinite policy metrics")
    return m.numpy()

def describe(path):
    p=Path(path)
    return {"architecture":p.parent.parent.parent.name,
            "seed":int(p.parent.parent.name.split("-")[1]),
            "step":int(p.stem.split("-")[1]),"path":str(p),"sha256":sha(p)}

def load_heads(records,c,train_manifest_hash):
    heads=[]
    for r in records:
        ck=torch.load(r["path"],weights_only=True,map_location="cpu")
        cc=ck["config"]
        if (cc["architecture"],cc["seed"],ck["step"])!=(r["architecture"],r["seed"],r["step"]):
            raise ValueError("checkpoint identity mismatch")
        if cc["manifest_sha256"]!=train_manifest_hash:
            raise ValueError("checkpoint training manifest mismatch")
        h=make_head(r["architecture"],c)
        h.load_state_dict(ck["head"],strict=True)
        heads.append(h.eval())
    return heads

def validate_chunk(z,start,end,n_full,n_traj):
    n=end-start
    p=PILOT[(PILOT>=start)&(PILOT<end)]
    if not np.array_equal(z["row_index"],np.arange(start,end)) or not np.array_equal(z["pilot_index"],p):
        raise ValueError("chunk row identity mismatch")
    if z["full"].shape!=(n,n_full,len(FIELDS)) or z["trajectory"].shape!=(len(p),n_traj,len(FIELDS)):
        raise ValueError("chunk shape mismatch")
    if z["wdl"].shape!=(n,2) or z["elo"].shape!=(n,2):
        raise ValueError("chunk WDL/Elo shape mismatch")
    for k in ("game","exact","weight","state_overlap","placement_overlap"):
        if z[k].shape!=(n,):
            raise ValueError("chunk metadata shape mismatch: "+k)
    if not np.isfinite(z["full"]).all() or not np.isfinite(z["trajectory"]).all():
        raise ValueError("nonfinite stored metrics")

def reduce_metrics(m,w):
    w=np.asarray(w,np.float64)
    total=float(w.sum())
    if total<=0:
        return None
    # m: [positions, models, metrics]. Avoid a large float64 copy of the whole tensor.
    v=np.empty(m.shape[1:],np.float64)
    for i in range(m.shape[1]):
        v[i]=w @ m[:,i,:]
    return {"rows":int(np.count_nonzero(w)),"weight_sum":total,
            "effective_sample_size":total**2/float(w@w),
            "models":[dict(zip(FIELDS,row),perplexity=float(np.exp(row[0]))) for row in (v/total).tolist()]}

def skill_metrics(m,elo,exact,weight):
    k=len(EDGES)+1
    own=np.searchsorted(EDGES,elo[:,0],side="right")
    opp=np.searchsorted(EDGES,elo[:,1],side="right")
    def grouped(ids,size,w):
        den=np.bincount(ids,weights=w,minlength=size)
        counts=np.bincount(ids,weights=(w>0).astype(float),minlength=size).astype(int)
        sums=np.empty((size,m.shape[1],len(FIELDS)),np.float64)
        for i in range(m.shape[1]):
            for j in range(len(FIELDS)):
                sums[:,i,j]=np.bincount(ids,weights=w*m[:,i,j],minlength=size)
        return [{"bin":i,"rows":int(counts[i]),"weight_sum":float(den[i]),
                 "models":[dict(zip(FIELDS,r),perplexity=float(np.exp(r[0])))
                           for r in (sums[i]/den[i]).tolist()]} for i in range(size) if den[i]>0]
    return {"edges":EDGES,"self_original":grouped(own,k,exact),
            "self_matched":grouped(own,k,exact*weight),
            "opponent_original":grouped(opp,k,exact),
            "joint_original":grouped(own*k+opp,k*k,exact),
            "joint_matched":grouped(own*k+opp,k*k,exact*weight)}

def paired_bootstrap(m,game,exact,weight,records,reps=1000):
    # Compare CAH against each control using paired same-seed differences.
    # Resample whole games; interval is conditional on the three trained seeds.
    ix=np.flatnonzero(exact)
    games,g=np.unique(game[ix],return_inverse=True)
    if len(games)<2 or games.min()<0:
        raise ValueError("missing game IDs in exact subset")
    lookup={(r["architecture"],r["seed"]):i for i,r in enumerate(records) if i}
    controls=[k for k in KINDS if k!="CAH"]
    pairs=[(k,[(lookup["CAH",s],lookup[k,s]) for s in SEEDS]) for k in controls]
    results={}
    for name,w0 in (("exact",np.ones(len(ix))),("matched_exact",weight[ix])):
        w=np.asarray(w0,np.float64)
        den=np.bincount(g,weights=w,minlength=len(games))
        nums=[]
        per_seed=[]
        for k,ps in pairs:
            d=np.zeros((len(ix),2),np.float64)
            seed_d=[]
            for a,b in ps:
                delta=m[ix,a,:2].astype(np.float64)-m[ix,b,:2]
                d+=delta/len(ps)
                seed_d.append((w@delta/w.sum()).tolist())
            per_seed.append(seed_d)
            nums.extend(np.bincount(g,weights=w*d[:,j],minlength=len(games)) for j in range(2))
        nums=np.stack(nums,axis=1)
        point=nums.sum(0)/den.sum()
        rng=np.random.default_rng(20261206)
        draws=[]
        for start in range(0,reps,32):
            c=rng.multinomial(len(games),np.full(len(games),1/len(games)),size=min(32,reps-start)).astype(np.float64)
            denom=c@den
            if (denom<=0).any():
                raise ValueError("empty bootstrap replicate")
            draws.append((c@nums)/denom[:,None])
        low,high=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
        results[name]=[{"comparison":"CAH - "+k,"seed_order":list(SEEDS),
            "per_seed_delta_nll_accuracy":per_seed[i],
            "delta_nll":float(point[2*i]),"nll_ci95":[float(low[2*i]),float(high[2*i])],
            "delta_accuracy":float(point[2*i+1]),"accuracy_ci95":[float(low[2*i+1]),float(high[2*i+1])]}
            for i,k in enumerate(controls)]
    return {"games":len(games),"replicates":reps,"intervals":results,
            "limitation":"Paired game-cluster bootstrap, conditional on three seeds and fixed matching weights; nominal intervals, no multiplicity adjustment."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--train",default="results/cah-shared/train")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if args.threads<1 or args.batch_size<1:
        p.error("positive threads/batch-size required")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    train_root=Path(args.train).resolve()
    audit=json.loads((root/"distribution_audit.json").read_text())
    alignment=json.loads((root/"allie_history_alignment.json").read_text())
    pilot=json.loads((root/"reference_exact_pilot.json").read_text())
    source=Path(audit["inputs"]["allie"]["path"])
    train=Path(audit["inputs"]["train"]["path"])
    ap=root/"allie_history_alignment.parquet"
    wp=root/"allie_matching_weights.parquet"
    for path,digest in ((source,audit["inputs"]["allie"]["sha256"]),
                        (train,audit["inputs"]["train"]["sha256"]),
                        (ap,alignment["alignment_sha256"]),(wp,audit["weights_sha256"])):
        if sha(path)!=digest:
            raise ValueError("source checksum mismatch: "+str(path))
    if pilot["alignment_sha256"]!=alignment["alignment_sha256"] or pilot["checkpoint_sha256"]!=CKPT_SHA:
        raise ValueError("pilot provenance mismatch")
    if alignment["config"]["allie_sha256"]!=audit["inputs"]["allie"]["sha256"] or alignment["unmatched_rows"]!=0:
        raise ValueError("alignment provenance/status mismatch")
    al=pq.read_table(ap,columns=["row_index","matches","raw_game_index","oldest_board"])
    wt=pq.read_table(wp,columns=["row_index","weight"])
    ids=np.arange(N)
    if not np.array_equal(al["row_index"].to_numpy(),ids) or not np.array_equal(wt["row_index"].to_numpy(),ids):
        raise ValueError("row order mismatch")
    exact=al["matches"].to_numpy()==1
    game=al["raw_game_index"].to_numpy()
    old=np.frombuffer(b"".join(al["oldest_board"].to_pylist()),np.uint8).reshape(N,64)
    weight=wt["weight"].to_numpy()
    if int(exact.sum())!=alignment["exact_unique_rows"] or not exact[PILOT].all() or not np.isfinite(weight).all() or (weight<0).any():
        raise ValueError("invalid alignment/weights")
    del al,wt,ids
    states,placements=train_states(train)
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA:
        raise ValueError("official checkpoint mismatch")
    c=cfg()
    if c.history!=8:
        raise ValueError("wrong encoder history")
    train_manifest=train_root.parent/"cache"/"manifest.json"
    if json.loads(train_manifest.read_text())["splits"]["train"]["sample_sha256"]!=audit["inputs"]["train"]["sha256"]:
        raise ValueError("audit and training manifest mismatch")
    train_hash=sha(train_manifest)
    records=[describe(x) for x in checkpoint_paths(train_root)]
    if len(records)!=162 or {(r["architecture"],r["seed"],r["step"]) for r in records}!={(k,s,t) for k in KINDS for s in SEEDS for t in SCHEDULE}:
        raise ValueError("incomplete trajectory")
    official={"architecture":"official","seed":None,"step":None,"sha256":CKPT_SHA}
    final_ids=[i for i,r in enumerate(records) if r["step"]==6400]
    full_records=[official]+[records[i] for i in final_ids]
    trajectory_records=[official]+records
    if len(full_records)!=19:
        raise ValueError("incomplete finals")
    config={"protocol":PROTOCOL,"allie_sha256":audit["inputs"]["allie"]["sha256"],
            "alignment_sha256":alignment["alignment_sha256"],"weights_sha256":audit["weights_sha256"],
            "train_manifest_sha256":train_hash,"history":"8 exact where uniquely matched, padded for ambiguous",
            "full_rows":N,"pilot_rows":len(PILOT),"pilot_seed":42,"chunk_size":CHUNK,
            "batch_size":args.batch_size,"threads":args.threads,"torch":str(torch.__version__),
            "fields":list(FIELDS),"full_models":full_records,"trajectory_models":trajectory_records,
            "script_sha256":sha(Path(__file__))}
    out=root/"streaming_s1_v1"
    out.mkdir(exist_ok=True)
    cp=out/"config.json"
    if cp.exists():
        if json.loads(cp.read_text())!=config:
            raise ValueError("run configuration changed; preserve existing outputs")
    else:
        if any(out.iterdir()):
            raise ValueError("unexpected prior output")
        dump(cp,config)
    f=pq.ParquetFile(source)
    if f.metadata.num_rows!=N:
        raise ValueError("ALLIE row count mismatch")
    model=base=heads=None
    full_map={j+1:i+1 for i,j in enumerate(final_ids)}
    start=0
    for rb in f.iter_batches(batch_size=CHUNK,columns=COLS):
        end=start+rb.num_rows
        path=out/f"chunk-{start:07d}-{end:07d}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                validate_chunk(z,start,end,len(full_records),len(trajectory_records))
            start=end
            continue
        if model is None:
            model=MAIA3Model(c).eval()
            raw=torch.load(ck,weights_only=True,map_location="cpu")
            model.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
            base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
            for k in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
                getattr(base,k).load_state_dict(getattr(model,k).state_dict())
            del raw
            heads=load_heads(records,c,train_hash)
        n=end-start
        pids=PILOT[(PILOT>=start)&(PILOT<end)]
        full=np.empty((n,len(full_records),len(FIELDS)),np.float32)
        traj=np.empty((len(pids),len(trajectory_records),len(FIELDS)),np.float32)
        wdl=np.empty((n,2),np.float32)
        elo=np.empty((n,2),np.int32)
        state_overlap=np.zeros(n,bool)
        placement_overlap=np.zeros(n,bool)
        for lo in range(0,n,args.batch_size):
            hi=min(lo+args.batch_size,n)
            rows=rb.slice(lo,hi-lo).to_pylist()
            sl=slice(start+lo,start+hi)
            data=process(model,base,rows,old[sl],exact[sl],parity_gate=(lo==0))
            full[lo:hi,0]=data["official_metrics"][:,:6]
            wdl[lo:hi]=data["official_metrics"][:,6:]
            elo[lo:hi]=np.column_stack((data["self_elo"],data["oppo_elo"]))
            b,a,y=batch(data,np.arange(hi-lo))
            for col,j in enumerate(final_ids,1):
                full[lo:hi,col]=head_metrics(heads[j],b,a,y)
            pp,qq=np.searchsorted(pids,[start+lo,start+hi])
            if qq>pp:
                sel=pids[pp:qq]-(start+lo)
                traj[pp:qq,0]=full[lo+sel,0]
                bb,aa,yy=batch(data,sel)
                for j,h in enumerate(heads,1):
                    if j in full_map:
                        traj[pp:qq,j]=full[lo+sel,full_map[j]]
                    else:
                        traj[pp:qq,j]=head_metrics(h,bb,aa,yy)
            for i,r in enumerate(rows,lo):
                pk=np.asarray(r["piece_ids"][-1],np.uint8).tobytes()
                sk=pk+bytes((int(r["castling"][-1]),int(r["ep_square"][-1])+1))
                state_overlap[i]=sk in states
                placement_overlap[i]=pk in placements
        payload={"row_index":np.arange(start,end),"pilot_index":pids,
                 "full":full,"trajectory":traj,"wdl":wdl,"elo":elo,
                 "game":game[start:end],"exact":exact[start:end],"weight":weight[start:end],
                 "state_overlap":state_overlap,"placement_overlap":placement_overlap}
        validate_chunk(payload,start,end,len(full_records),len(trajectory_records))
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,**payload)
        tmp.replace(path)
        start=end
        print("streaming_allie",start,"/",N,"chunk_official_acc",round(float(full[:,0,1].mean()),6),flush=True)
    if start!=N:
        raise ValueError("incomplete streaming evaluation")
    del model,base,heads
    print("aggregating saved metrics",flush=True)
    arrays={}
    offset=0
    for path in sorted(out.glob("chunk-*.npz")):
        with np.load(path,allow_pickle=False) as z:
            end=offset+len(z["row_index"])
            validate_chunk(z,offset,end,len(full_records),len(trajectory_records))
            for k in z.files:
                arrays.setdefault(k,[]).append(z[k])
            offset=end
    if offset!=N:
        raise ValueError("incomplete aggregate")
    a={k:np.concatenate(v,axis=0) for k,v in arrays.items()}
    del arrays
    if not np.array_equal(a["pilot_index"],PILOT):
        raise ValueError("trajectory sample mismatch")
    m=a["full"]; e=a["exact"].astype(float); w=a["weight"]
    pilot_metrics=reduce_metrics(a["trajectory"],np.ones(len(PILOT)))
    for k in FIELDS:
        if abs(pilot_metrics["models"][0][k]-pilot["metrics"]["exact"][k])>0.001:
            raise ValueError("official pilot reproduction mismatch: "+k)
    variants={"allie_full_mixed_history":np.ones(N),"allie_exact_aligned":e,
              "distribution_matched_full":w,"distribution_matched_exact":w*e,
              "nonoverlap_state_exact":e*(~a["state_overlap"]),
              "nonoverlap_placement_exact":e*(~a["placement_overlap"]),
              "ambiguous_padded_only":1-e}
    summary={k:reduce_metrics(m,v) for k,v in variants.items()}
    print("aggregating skill and paired game intervals",flush=True)
    skill=skill_metrics(m,a["elo"],e,w)
    intervals=paired_bootstrap(m,a["game"],a["exact"],w,full_records)
    report={"config":config,"metrics":summary,"trajectory":pilot_metrics,"skill":skill,
            "paired_game_bootstrap":intervals,
            "official_wdl":{"accuracy":float(a["wdl"][:,0].mean(dtype=np.float64)),
                            "nll":float(a["wdl"][:,1].mean(dtype=np.float64))},
            "published_official_accuracy":0.554,
            "limitations":["Only policy heads differ, encoder and WDL head remain frozen.",
                "Full benchmark includes ambiguous rows with padded history; exact subset reported separately.",
                "Heads trained with padded history, evaluated with exact history where possible.",
                "Trajectory is fixed pilot sample only, not full ALLIE; no test-based checkpoint selection.",
                "No proof of full original training-set disjointness; overlap check concerns our sampled training states.",
                "S2 behavioral/error/causal analysis not performed in this script."]}
    dest=root/"streaming_s1_summary.json"
    dump(dest,report)
    print("completed",dest,"official",summary["allie_full_mixed_history"]["models"][0],flush=True)

if __name__=="__main__":
    main()
