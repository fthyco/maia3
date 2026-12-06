"""S1.0c: full official reference and shared FP32 ALLIE encoder cache.

One encoder pass per position. Unique raw matches use exact eight-board
history; the 150 ambiguous positions use the original padded history.
Report the exact-aligned subset separately from the full mixed-history set.
No training, checkpoint selection, or change to earlier experiment outputs.
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import (
    COLS, CKPT_SHA, cfg, sha, dump, tokens, LUT, MAIA3Model,
    resolve_model_spec, resolve_checkpoint_path,
)
from experiments.verify import BaseHead, score
from experiments.allie_history import N, PILOT

FIELDS=("nll","accuracy","top3","top5","brier","entropy","wdl_accuracy","wdl_nll")
EDGES=[1000,1200,1400,1600,1800,2000,2200,2400,2600]
PROTOCOL="S1_allie_shared_fp32_v1"

def train_states(path):
    states=set()
    placements=set()
    for rb in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=["piece_ids","castling","ep_square"]):
        for r in rb.to_pylist():
            p=np.asarray(r["piece_ids"][-1],dtype=np.uint8).tobytes()
            placements.add(p)
            states.add(p+bytes((int(r["castling"][-1]),int(r["ep_square"][-1])+1)))
    return states,placements

def aggregate(metrics,weights):
    total=float(weights.sum())
    if total<=0:
        return None
    sums=np.asarray(weights,dtype=np.float64) @ metrics
    result=dict(zip(FIELDS,(sums/total).tolist()))
    result.update(rows=int(np.count_nonzero(weights)),weight_sum=total,
                  perplexity=float(np.exp(result["nll"])),
                  effective_sample_size=total**2/float(weights@weights))
    return result

def summarize(a):
    m=a["official_metrics"]
    w=np.asarray(a["weight"],dtype=np.float64)
    exact=np.asarray(a["exact"],dtype=np.float64)
    no_state=(~a["state_overlap"]).astype(np.float64)
    no_placement=(~a["placement_overlap"]).astype(np.float64)
    one=np.ones(N,dtype=np.float64)
    variants={"allie_full_mixed_history":one,"allie_exact_aligned":exact,
              "distribution_matched_full":w,"distribution_matched_exact":w*exact,
              "nonoverlap_state_exact":no_state*exact,
              "nonoverlap_placement_exact":no_placement*exact,
              "ambiguous_padded_only":1-exact}
    result={k:aggregate(m,v) for k,v in variants.items()}
    bins=np.searchsorted(EDGES,a["self_elo"],side="right")
    opp=np.searchsorted(EDGES,a["oppo_elo"],side="right")
    skill=[]
    for i in range(len(EDGES)+1):
        skill.append({"bin":i,"original":aggregate(m,(bins==i)*exact),
                      "matched":aggregate(m,(bins==i)*w*exact)})
    joint=[]
    for i in range(len(EDGES)+1):
        for j in range(len(EDGES)+1):
            mask=(bins==i)&(opp==j)&(exact>0)
            if mask.any():
                joint.append({"self_bin":i,"opponent_bin":j,"metrics":aggregate(m,mask.astype(float))})
    return {"metrics":result,"skill_elo_edges":EDGES,"skill":skill,"joint_skill":joint,
            "pilot_exact":aggregate(m[PILOT],np.ones(len(PILOT))),
            "state_overlap_rows":int(a["state_overlap"].sum()),
            "placement_overlap_rows":int(a["placement_overlap"].sum()),
            "distinct_aligned_games":int(len(np.unique(a["game_index"][a["exact"]])))}

@torch.inference_mode()
def process(model,base,rows,oldest,unique,parity_gate=False):
    n=len(rows)
    x=tokens(rows,"per_board_mover")
    if unique.any():
        codes=torch.from_numpy(oldest[unique].astype(np.int64))
        x[torch.from_numpy(unique),:,:12]=F.one_hot(codes,13)[...,1:].float()
    own=torch.tensor([r["self_elo"] for r in rows])
    opp=torch.tensor([r["oppo_elo"] for r in rows])
    value=torch.tensor([r["value_target"] for r in rows],dtype=torch.long)
    v=np.full((n,256),-1,np.int16)
    labels=np.empty(n,np.int64)
    counts=np.empty(n,np.int64)
    for i,r in enumerate(rows):
        legal=list(r["legal_idx"])
        if not 1<=len(legal)<=256 or len(set(legal))!=len(legal) or min(legal)<0 or max(legal)>=4352:
            raise ValueError("invalid legal vocabulary")
        v[i,:len(legal)]=legal
        counts[i]=len(legal)
        labels[i]=legal.index(r["move_idx"])
    idx=torch.from_numpy(v[:,:int(counts.max())].astype(np.int64))
    mask=idx>=0
    y=torch.from_numpy(labels)
    captured=[]
    hook=model.transformer.register_forward_hook(lambda m,i,o:captured.append(o.detach()))
    try:
        full,wdl,_=model(x,own,opp)
    finally:
        hook.remove()
    features=captured[0]
    logits=full.gather(1,idx.clamp_min(0)).masked_fill(~mask,-torch.inf)
    if parity_gate:
        z=LUT[idx.numpy()+1]
        a={"src_sq":torch.from_numpy(z[:,:,0]),"dst_sq":torch.from_numpy(z[:,:,1]),
           "promo_type":torch.from_numpy(z[:,:,2]),"action_mask":mask,
           "vocab_idx":idx,"legal_counts":torch.from_numpy(counts)}
        cached=score(base,features,a)
        torch.testing.assert_close(cached[mask],logits[mask],atol=3e-5,rtol=2e-5)
    probs=logits.softmax(1)
    top=logits.topk(min(5,logits.shape[1]),dim=1).indices
    ok=(top==y[:,None])&mask.gather(1,top)
    p=probs.gather(1,y[:,None]).squeeze(1)
    lp=logits.log_softmax(1).masked_fill(~mask,0)
    m=torch.stack((F.cross_entropy(logits,y,reduction="none"),ok[:,0],ok[:,:3].any(1),ok.any(1),
                   probs.square().sum(1)-2*p+1,-(probs*lp).sum(1),
                   wdl.argmax(1)==value,F.cross_entropy(wdl,value,reduction="none")),dim=1)
    if not torch.isfinite(m).all() or not torch.isfinite(features).all():
        raise ValueError("nonfinite outputs")
    return {"features":features.numpy(),"vocab_idx":v,"labels":labels,"legal_counts":counts,
            "official_metrics":m.numpy(),"self_elo":own.numpy(),"oppo_elo":opp.numpy()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if args.threads<1 or args.batch_size<1:
        p.error("positive threads/batch size required")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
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
            raise ValueError(f"input hash mismatch: {path}")
    if pilot["alignment_sha256"]!=alignment["alignment_sha256"] or pilot["checkpoint_sha256"]!=CKPT_SHA:
        raise ValueError("pilot provenance mismatch")
    if alignment["config"]["allie_sha256"]!=audit["inputs"]["allie"]["sha256"]:
        raise ValueError("alignment belongs to different source")
    if alignment["unmatched_rows"]!=0 or alignment["exact_unique_rows"]+alignment["ambiguous_rows"]!=N:
        raise ValueError("unexpected alignment status")
    al=pq.read_table(ap,columns=["row_index","matches","raw_game_index","oldest_board"])
    wt=pq.read_table(wp,columns=["row_index","weight"])
    ids=np.arange(N,dtype=np.int64)
    if not np.array_equal(al["row_index"].to_numpy(),ids) or not np.array_equal(wt["row_index"].to_numpy(),ids):
        raise ValueError("row order mismatch")
    exact=al["matches"].to_numpy()==1
    games=al["raw_game_index"].to_numpy()
    old=np.frombuffer(b"".join(al["oldest_board"].to_pylist()),dtype=np.uint8).reshape(N,64)
    weights=wt["weight"].to_numpy()
    if int(exact.sum())!=alignment["exact_unique_rows"] or not exact[PILOT].all() or not np.isfinite(weights).all() or (weights<0).any():
        raise ValueError("alignment or weight gate failed")
    del al,wt,ids
    states,placements=train_states(train)
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m")))
    if sha(ck)!=CKPT_SHA:
        raise ValueError("checkpoint hash mismatch")
    c=cfg()
    if c.history!=8:
        raise ValueError("expected eight-board official config")
    folder=root/"allie_cache_v1"
    folder.mkdir(exist_ok=True)
    config={"protocol":PROTOCOL,"source_sha256":audit["inputs"]["allie"]["sha256"],
            "train_sha256":audit["inputs"]["train"]["sha256"],"alignment_sha256":alignment["alignment_sha256"],
            "weights_sha256":audit["weights_sha256"],"checkpoint_sha256":CKPT_SHA,
            "history":"exact when uniquely aligned; oldest duplicated otherwise",
            "rows":N,"threads":args.threads,"batch_size":args.batch_size,"torch":str(torch.__version__),
            "fields":list(FIELDS),"feature_dtype":"float32"}
    specs={
        "features":("float32",(N,64,c.dim_vit)),
        "vocab_idx":("int16",(N,256)),"labels":("int64",(N,)),"legal_counts":("int64",(N,)),
        "official_metrics":("float32",(N,len(FIELDS))),
        "self_elo":("int32",(N,)),"oppo_elo":("int32",(N,)),
        "game_index":("int64",(N,)),"exact":("bool",(N,)),"weight":("float64",(N,)),
        "state_overlap":("bool",(N,)),"placement_overlap":("bool",(N,))
    }
    cp=folder/"config.json"
    progress=folder/"progress.json"
    if cp.exists():
        if json.loads(cp.read_text())!=config:
            raise ValueError("incompatible prior cache config; do not overwrite")
    else:
        if any(folder.iterdir()):
            raise ValueError("unexpected files in new cache folder")
        dump(cp,config)
    start=0
    if progress.exists():
        start=int(json.loads(progress.read_text())["rows_complete"])
        if not 0<=start<=N:
            raise ValueError("invalid progress")
    missing=[k for k in specs if not (folder/(k+".npy")).exists()]
    if start and missing:
        raise ValueError("missing array in previously written cache")
    required=sum(int(np.prod(specs[k][1]))*np.dtype(specs[k][0]).itemsize for k in missing)
    if shutil.disk_usage(folder).free < required+2*1024**3:
        raise RuntimeError(f"need {required/1024**3:.2f} GiB for new arrays plus 2 GiB safety margin")
    a={}
    for k,(dtype,shape) in specs.items():
        path=folder/(k+".npy")
        if path.exists():
            a[k]=np.load(path,mmap_mode="r+")
            if a[k].shape!=shape or a[k].dtype!=np.dtype(dtype):
                raise ValueError("existing array shape/dtype mismatch: "+k)
        else:
            a[k]=np.lib.format.open_memmap(path,mode="w+",dtype=dtype,shape=shape)
    if start<N:
        model=MAIA3Model(c).eval()
        raw=torch.load(ck,map_location="cpu",weights_only=True)
        model.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
        base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
        for name in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
            getattr(base,name).load_state_dict(getattr(model,name).state_dict())
        f=pq.ParquetFile(source)
        offset=0
        last_flush=start
        for rg in range(f.num_row_groups):
            size=f.metadata.row_group(rg).num_rows
            if offset+size<=start:
                offset+=size
                continue
            for rb in f.iter_batches(batch_size=args.batch_size,row_groups=[rg],columns=COLS):
                end=offset+rb.num_rows
                if end<=start:
                    offset=end
                    continue
                lo=max(offset,start)
                rows=rb.slice(lo-offset).to_pylist()
                sl=slice(lo,end)
                data=process(model,base,rows,old[sl],exact[sl],parity_gate=(lo==start))
                for k,v in data.items():
                    a[k][sl]=v
                a["exact"][sl]=exact[sl]
                a["weight"][sl]=weights[sl]
                a["game_index"][sl]=games[sl]
                for i,r in enumerate(rows,lo):
                    pkey=np.asarray(r["piece_ids"][-1],dtype=np.uint8).tobytes()
                    skey=pkey+bytes((int(r["castling"][-1]),int(r["ep_square"][-1])+1))
                    a["state_overlap"][i]=skey in states
                    a["placement_overlap"][i]=pkey in placements
                offset=end
                if offset-last_flush>=4096 or offset==N:
                    for arr in a.values():
                        arr.flush()
                    dump(progress,{"rows_complete":offset})
                    last_flush=offset
                    print("allie_reference_cache",offset,"/",N,flush=True)
        if offset!=N:
            raise ValueError("incomplete ALLIE")
    if not progress.exists() or json.loads(progress.read_text())["rows_complete"]!=N:
        raise ValueError("cache completion gate failed")
    report=summarize(a)
    expected=pilot["metrics"]["exact"]
    observed=report["pilot_exact"]
    # Different batch grouping can cause FP32 rounding; guard gross mismatches.
    for k in FIELDS:
        if abs(observed[k]-expected[k])>0.001:
            raise ValueError(f"exact pilot reproduction mismatch {k}: {observed[k]} vs {expected[k]}")
    report.update(config=config,published_accuracy=0.554,
                  exact_rows=int(exact.sum()),ambiguous_rows=int((~exact).sum()),
                  status="complete_reference_mixed_and_exact_subset",
                  limitations=["150 ambiguous rows use padded history in the full benchmark, not claimed exact.",
                               "Published benchmark metric conventions must be checked independently; no tuning against published score.",
                               "Shared WDL head unchanged for every later policy-head comparison.",
                               "Game-cluster statistical analysis must exclude ambiguous game identities."])
    dump(root/"reference_full.json",report)
    dump(folder/"manifest.json",{"config":config,"rows_complete":N,
                                "arrays":{k:{"dtype":dtype,"shape":list(shape)} for k,(dtype,shape) in specs.items()},
                                "reference_sha256":sha(root/"reference_full.json")})
    print("completed",root/"reference_full.json",json.dumps(report["metrics"]),flush=True)

if __name__=="__main__":
    main()
