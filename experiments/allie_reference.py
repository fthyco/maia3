"""S1.0 encoding/reference gate for the frozen official Maia3-5M.
The public ALLIE parquet stores seven boards. This tests the padded input
used in the previous head training; it does NOT establish full-history parity.
Default: fixed random 8192-row pilot. --full: all rows, resumable by chunk.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from experiments.checkpoint_study import (
    REPO, CKPT_SHA, COLS, cfg, sha, dump, tokens, LUT, history_orientation,
    check_legal, MAIA3Model, resolve_model_spec, resolve_checkpoint_path,
)
from experiments.verify import BaseHead, score

RAW_PATH = "allie_data/2022-test-annotated.jsonl"
N = 884049
FIELDS = ("nll", "accuracy", "top3", "top5", "brier", "entropy", "unmasked_accuracy", "illegal_top1", "wdl_accuracy", "wdl_nll")
EDGES = [1000,1200,1400,1600,1800,2000,2200,2400,2600]

def inspect_raw(root, revision):
    raw = Path(hf_hub_download(REPO, RAW_PATH, repo_type="dataset",
                              revision=revision, local_dir=root/"data"))
    with raw.open() as f:
        first = json.loads(next(line for line in f if line.strip()))
    # Report the actual schema and small public-game examples, never infer history layout.
    def describe(x, depth=0):
        if depth >= 3:
            return {"type":type(x).__name__}
        if isinstance(x,dict):
            return {k:describe(v,depth+1) for k,v in x.items()}
        if isinstance(x,list):
            return {"type":"list","length":len(x),"first":describe(x[0],depth+1) if x else None}
        if isinstance(x,str):
            return {"type":"str","length":len(x),"prefix":x[:240]}
        return {"type":type(x).__name__,"example":x}
    return {"path":str(raw),"sha256":sha(raw),"first_record_schema":describe(first)}

@torch.inference_mode()
def measure(model, base, rows, orientation):
    n=len(rows)
    counts=np.array([len(r["legal_idx"]) for r in rows],dtype=np.int64)
    v=np.full((n,int(counts.max())),-1,np.int64)
    y=np.empty(n,np.int64)
    for i,r in enumerate(rows):
        legal=list(r["legal_idx"])
        if not legal or len(legal)>256 or len(set(legal))!=len(legal) or min(legal)<0 or max(legal)>=4352:
            raise ValueError("invalid legal vocabulary")
        v[i,:len(legal)]=legal
        y[i]=legal.index(r["move_idx"])
    a=LUT[v+1]
    mask=torch.from_numpy(v>=0)
    idx=torch.from_numpy(v)
    actions={"src_sq":torch.from_numpy(a[:,:,0]),"dst_sq":torch.from_numpy(a[:,:,1]),
             "promo_type":torch.from_numpy(a[:,:,2]),"action_mask":mask,
             "vocab_idx":idx,"legal_counts":torch.from_numpy(counts)}
    own=torch.tensor([r["self_elo"] for r in rows])
    opp=torch.tensor([r["oppo_elo"] for r in rows])
    label=torch.from_numpy(y)
    feats=[]
    hook=model.transformer.register_forward_hook(lambda m,i,o:feats.append(o.detach()))
    try:
        full,wdl,_=model(tokens(rows,orientation),own,opp)
    finally:
        hook.remove()
    if not torch.isfinite(full).all() or not torch.isfinite(wdl).all():
        raise RuntimeError("nonfinite official output")
    logits=full.gather(1,idx.clamp_min(0)).masked_fill(~mask,-torch.inf)
    cached=score(base,feats[0],actions)
    torch.testing.assert_close(cached[mask],logits[mask],atol=3e-5,rtol=2e-5)
    parity=float((cached[mask]-logits[mask]).abs().max())
    probs=logits.softmax(-1)
    p=probs.gather(1,label[:,None]).squeeze(1)
    k=min(5,logits.shape[1])
    top=logits.topk(k,dim=-1).indices
    correct=(top==label[:,None]) & mask.gather(1,top)
    full_top=full.argmax(1)
    actual=idx.gather(1,label[:,None]).squeeze(1)
    value=torch.tensor([r["value_target"] for r in rows],dtype=torch.long)
    if not ((value>=0)&(value<=2)).all():
        raise ValueError("invalid WDL label")
    logp=logits.log_softmax(-1).masked_fill(~mask,0)
    m=torch.stack([F.cross_entropy(logits,label,reduction="none"),
                   correct[:,0],correct[:,:3].any(1),correct.any(1),
                   probs.square().sum(1)-2*p+1,-(probs*logp).sum(1),
                   full_top==actual,~((idx==full_top[:,None])&mask).any(1),
                   wdl.argmax(1)==value,F.cross_entropy(wdl,value,reduction="none")],dim=1).double().numpy()
    if not np.isfinite(m).all():
        raise ValueError("nonfinite metrics")
    bins=np.searchsorted(EDGES,own.numpy(),side="right")*(len(EDGES)+1)+np.searchsorted(EDGES,opp.numpy(),side="right")
    return m,bins,parity

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--full",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if args.threads<1 or args.batch_size<1:
        p.error("positive threads and batch size required")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    audit=json.loads((root/"distribution_audit.json").read_text())
    source=Path(audit["inputs"]["allie"]["path"])
    if sha(source)!=audit["inputs"]["allie"]["sha256"]:
        raise ValueError("ALLIE checksum mismatch")
    raw=inspect_raw(root,audit["dataset_revision"])
    dump(root/"allie_raw_schema.json",raw)
    print("raw_schema",json.dumps(raw["first_record_schema"]),flush=True)
    f=pq.ParquetFile(source)
    if f.metadata.num_rows!=N or (f.schema_arrow.metadata or {}).get(b"maia3_history")!=b"7":
        raise ValueError("ALLIE metadata mismatch")
    gate=next(f.iter_batches(batch_size=256,columns=COLS)).to_pylist()
    orientation,votes=history_orientation(gate)
    if orientation!=audit["encoding"]["allie"]:
        raise ValueError("orientation mismatch")
    for r in gate:
        check_legal(r)
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m")))
    if sha(ck)!=CKPT_SHA:
        raise ValueError("official checkpoint checksum mismatch")
    c=cfg()
    if c.history!=8:
        raise ValueError("unexpected official input shape")
    model=MAIA3Model(c).eval()
    state=torch.load(ck,map_location="cpu",weights_only=True)
    model.load_state_dict({k.replace("smolgen","gab"):v for k,v in state.get("model_state_dict",state).items()},strict=True)
    base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
    for name in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
        getattr(base,name).load_state_dict(getattr(model,name).state_dict())
    ids=np.arange(N) if args.full else np.sort(np.random.default_rng(42).choice(N,8192,replace=False))
    run=root/("reference_padded_full" if args.full else "reference_padded_pilot")
    run.mkdir(exist_ok=True)
    config={"protocol":"S1.0_padded_reference_v1","allie_sha256":sha(source),"checkpoint_sha256":CKPT_SHA,
            "raw_sha256":raw["sha256"],"history":"7 stored boards, duplicated oldest to 8",
            "orientation":orientation,"rows":len(ids),"seed":42,"batch_size":args.batch_size,
            "threads":args.threads,"torch_version":torch.__version__,"fields":list(FIELDS)}
    if (run/"config.json").exists() and json.loads((run/"config.json").read_text())!=config:
        raise ValueError("incompatible prior reference run")
    dump(run/"config.json",config)
    sums=np.zeros(len(FIELDS)); joint=np.zeros(((len(EDGES)+1)**2,len(FIELDS)+1))
    offset=seen=0; maxerr=0.
    for rg in range(f.num_row_groups):
        size=f.metadata.row_group(rg).num_rows
        a,b=np.searchsorted(ids,[offset,offset+size])
        if b>a:
            path=run/f"group-{rg:06d}.json"
            if path.exists():
                chunk=json.loads(path.read_text())
                if chunk["rows"]!=int(b-a):
                    raise ValueError("resume count mismatch")
            else:
                table=f.read_row_group(rg,columns=COLS).take(__import__("pyarrow").array(ids[a:b]-offset))
                total=np.zeros(len(FIELDS))
                grid=np.zeros_like(joint)
                err=0.
                for batch in table.to_batches(max_chunksize=args.batch_size):
                    m,labels,e=measure(model,base,batch.to_pylist(),orientation)
                    total+=m.sum(0)
                    np.add.at(grid[:,0],labels,1)
                    for j in range(len(FIELDS)):
                        np.add.at(grid[:,j+1],labels,m[:,j])
                    err=max(err,e)
                chunk={"rows":int(b-a),"sums":total.tolist(),"joint":grid.tolist(),"parity_max_abs":err}
                dump(path,chunk)
            sums+=np.array(chunk["sums"])
            joint+=np.array(chunk["joint"])
            maxerr=max(maxerr,chunk["parity_max_abs"])
            seen+=chunk["rows"]
            print("official_padded",seen,"/",len(ids),"accuracy",round(float(sums[1]/seen),6),flush=True)
        offset+=size
    if seen!=len(ids):
        raise ValueError("incomplete evaluation")
    report={"config":config,"raw_schema":raw,"encoding_gate_rows":256,"orientation_votes":votes,
            "metrics":dict(zip(FIELDS,(sums/seen).tolist())),
            "perplexity":float(np.exp(sums[0]/seen)),"cached_head_parity_max_abs":maxerr,
            "joint_elo_edges":EDGES,"joint_elo_counts_and_metric_sums":joint.tolist(),
            "published_accuracy":0.554,
            "status":"padded_history_diagnostic_not_exact_replication",
            "limitations":["One missing historical board is duplicated. Full-history reconstruction and row alignment still required.",
                           "Pilot rows are not the full published benchmark." if not args.full else "Full benchmark row set, approximate input history.",
                           "WDL labels follow public parquet encoding; official training loss convention not independently reproduced.",
                           "No head retraining, no model selection on ALLIE."]}
    dest=root/("reference_padded_full.json" if args.full else "reference_padded_pilot.json")
    dump(dest,report)
    print("completed",dest,report["metrics"],flush=True)

if __name__=="__main__":
    main()
