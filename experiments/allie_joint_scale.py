"""S4: paired continuation with trainable vs frozen encoder, and nested
training-data-size sensitivity with fixed head-training budget.

CPU-only, no new downloads. S4.1 starts at step 3200 (validation-selected
common checkpoint), 200 matched continuation steps. Policy loss only;
not multitask Maia retraining. S4.2 trains on a fixed 25k subset for 3200
steps and compares the existing 100k checkpoint at the same budget.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import (cfg,sha,dump,batch,tokens,make_head,CKPT_SHA,MAIA3Model,
    resolve_model_spec,resolve_checkpoint_path)
from experiments.verify import BaseHead,score
from experiments.allie_behavior import inspect_inputs,read_rows
import pyarrow as pa

START=3200
CONT=200
BS=16
SUBSET=25000
SCALE_STEPS=3200

def encoder(c,ck):
    m=MAIA3Model(c).eval()
    raw=torch.load(ck,weights_only=True,map_location="cpu")
    m.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
    # Only parameters that actually produce board tokens are trainable.
    for name,p in m.named_parameters():
        p.requires_grad_(name.startswith(("transformer.","token_projection.","elo_embedding_","abs_pe.","gab_shared_weight")))
    return m

def encode(m,x,own,opp):
    got=[]
    hook=m.transformer.register_forward_hook(lambda a,b,c:got.append(c))
    try:m(x,own,opp)
    finally:hook.remove()
    return got[0]

def tensor_rows(rows,old=None):
    x=tokens(rows,"per_board_mover")
    if old is not None:x[:,:,:12]=F.one_hot(torch.from_numpy(old.astype(np.int64)),13)[...,1:].float()
    own=torch.tensor([r["self_elo"] for r in rows]);opp=torch.tensor([r["oppo_elo"] for r in rows])
    return x,own,opp

def open_data(root):
    return {split:{k:np.load(root/split/(k+".npy"),mmap_mode="r") for k in ("features","vocab_idx","labels","legal_counts")} for split in ("train","val")}

def save(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp);tmp.replace(path)

def head_at(r,c):
    ck=torch.load(r["path"],weights_only=True,map_location="cpu")
    if ck["step"]!=r["step"] or ck["config"]["architecture"]!=r["architecture"] or ck["config"]["seed"]!=r["seed"]:
        raise ValueError("checkpoint mismatch")
    h=make_head(r["architecture"],c);h.load_state_dict(ck["head"]);return h

@torch.inference_mode()
def evaluate(h,ds,m=None,rows=None,old=None,bs=32):
    h.eval()
    if m is not None:m.eval()
    totals=np.zeros(4)
    for lo in range(0,len(ds["labels"]),bs):
        hi=min(lo+bs,len(ds["labels"]));ix=np.arange(lo,hi)
        b,a,y=batch(ds,ix)
        if m is not None:
            x,own,opp=tensor_rows(rows[lo:hi],None if old is None else old[lo:hi])
            b=encode(m,x,own,opp)
        z=score(h,b,a).masked_fill(~a["action_mask"],-torch.inf)
        p=z.softmax(1);q=p.gather(1,y[:,None]).squeeze(1)
        totals+=torch.stack((F.cross_entropy(z,y,reduction="sum"),(z.argmax(1)==y).sum(),
            (p.square().sum(1)-2*q+1).sum(),-(p*p.clamp_min(1e-30).log()).sum())).double().numpy()
    return dict(zip(("nll","accuracy","brier","entropy"),(totals/len(ds["labels"])).tolist()))

def test_data(rows):
    n=len(rows);v=np.full((n,256),-1,np.int16);labels=[];counts=[]
    for i,r in enumerate(rows):
        legal=r["legal_idx"];v[i,:len(legal)]=legal
        labels.append(legal.index(r["move_idx"]));counts.append(len(legal))
    # batch requires a features array, but evaluation replaces it via encoder.
    return {"features":np.zeros((n,1,1),np.float32),"vocab_idx":v,"labels":np.array(labels,np.int64),"legal_counts":np.array(counts,np.int64)}

def continuation(out,r,mode,c,ck,ds,train_rows,val_rows,test,test_rows,old):
    folder=out/f'{r["architecture"]}-{r["seed"]}-{mode}';folder.mkdir(exist_ok=True)
    report=folder/"metrics.json"
    if report.exists():return json.loads(report.read_text())
    h=head_at(r,c);m=encoder(c,ck)
    # Frozen arm uses cached features; verify numerical agreement with live encoder.
    ix=np.arange(16)
    with torch.inference_mode():
        live=encode(m,*tensor_rows([train_rows[i] for i in ix]))
        torch.testing.assert_close(live,torch.from_numpy(ds["train"]["features"][ix]),atol=2e-4,rtol=2e-4)
    opt=torch.optim.AdamW([{"params":h.parameters(),"lr":3e-4}]+([{"params":[p for p in m.parameters() if p.requires_grad],"lr":1e-5}] if mode=="joint" else []),weight_decay=.01)
    # Same fresh optimizer state and same sampled row schedule for both arms.
    schedule=np.random.default_rng(20261209+r["seed"]).integers(0,len(train_rows),size=(CONT,BS))
    path=folder/"resume.pt";start=0
    if path.exists():
        state=torch.load(path,weights_only=True,map_location="cpu")
        h.load_state_dict(state["head"]);m.load_state_dict(state["encoder"]);opt.load_state_dict(state["optimizer"]);start=state["step"]
    h.train();m.eval()
    for t in range(start,CONT):
        ids=schedule[t]
        b,a,y=batch(ds["train"],ids)
        if mode=="joint":b=encode(m,*tensor_rows([train_rows[i] for i in ids]))
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(score(h,b,a),y)
        if not torch.isfinite(loss):raise ValueError("nonfinite joint loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for group in opt.param_groups for p in group["params"]],3.5,error_if_nonfinite=True)
        opt.step()
        if (t+1)%50==0 or t+1==CONT:
            save(path,{"step":t+1,"head":h.state_dict(),"encoder":m.state_dict(),"optimizer":opt.state_dict()})
            print("joint_continuation",r["architecture"],r["seed"],mode,t+1,flush=True)
    result={"model":r,"mode":mode,"steps":CONT,"val":evaluate(h,ds["val"],m,val_rows),
            "allie_diagnostic":evaluate(h,test,m,test_rows,old),"checkpoint_sha256":sha(path)}
    dump(report,result);return result

def scaling(out,r0,r100,c,ds,test,test_rows,old,ck,subset):
    folder=out/f'{r0["architecture"]}-{r0["seed"]}-25k';folder.mkdir(exist_ok=True)
    report=folder/"metrics.json"
    if report.exists():return json.loads(report.read_text())
    h=head_at(r0,c)
    opt=torch.optim.AdamW(h.parameters(),lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    gen=torch.Generator().manual_seed(r0["seed"])
    schedule=subset[torch.randint(len(subset),(SCALE_STEPS,64),generator=gen).numpy()]
    start=0;path=folder/"resume.pt"
    if path.exists():
        st=torch.load(path,weights_only=True,map_location="cpu");start=st["step"];h.load_state_dict(st["head"]);opt.load_state_dict(st["optimizer"])
    h.train()
    for t in range(start,SCALE_STEPS):
        b,a,y=batch(ds["train"],schedule[t])
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(score(h,b,a),y)
        if not torch.isfinite(loss):raise ValueError("nonfinite scaling loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(h.parameters(),3.5,error_if_nonfinite=True);opt.step()
        if (t+1)%400==0 or t+1==SCALE_STEPS:
            save(path,{"step":t+1,"head":h.state_dict(),"optimizer":opt.state_dict()})
            print("data_scaling",r0["architecture"],r0["seed"],t+1,flush=True)
    m=encoder(c,ck)
    large=head_at(r100,c)
    result={"architecture":r0["architecture"],"seed":r0["seed"],"training_pool_25k":{"val":evaluate(h,ds["val"]),
            "allie_diagnostic":evaluate(h,test,m,test_rows,old),"checkpoint_sha256":sha(path)},
            "training_pool_100k":{"val":evaluate(large,ds["val"]),"allie_diagnostic":evaluate(large,test,m,test_rows,old),"checkpoint_sha256":r100["sha256"]}}
    dump(report,result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/human-fidelity");p.add_argument("--cache",default="results/cah-shared/cache");p.add_argument("--threads",type=int,default=4);p.add_argument("--stage",choices=["joint","scale","all"],default="all");args=p.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    root=Path(args.output).resolve();cache=Path(args.cache).resolve()
    src,raw,ids,al,w,s1=inspect_inputs(root)
    # fixed uniform 2048-row diagnostic; no test-based selection
    sel=np.sort(np.random.default_rng(20261209).choice(len(ids),2048,replace=False))
    test_ids=ids[sel];al=al.take(pa.array(sel))
    old=np.frombuffer(b"".join(al["oldest_board"].to_pylist()),np.uint8).reshape(len(sel),64)
    test_rows=read_rows(src,test_ids).to_pylist();test=test_data(test_rows)
    manifest=json.loads((cache/"manifest.json").read_text())
    if sha(cache/"manifest.json")!=s1["train_manifest_sha256"]:raise ValueError("training cache manifest mismatch")
    for split in ("train","val"):
        if sha(cache/split/"sample.parquet")!=manifest["splits"][split]["sample_sha256"]:raise ValueError("sample changed")
    ds=open_data(cache)
    train_rows=pq.read_table(cache/"train"/"sample.parquet").to_pylist()
    val_rows=pq.read_table(cache/"val"/"sample.parquet").to_pylist()
    if len(train_rows)!=100000 or len(val_rows)!=5000:raise ValueError("unexpected training size")
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA:raise ValueError("encoder changed")
    records=[r for r in s1["trajectory_models"][1:] if r["step"] in (0,START)]
    for r in records:
        if sha(r["path"])!=r["sha256"]:raise ValueError("checkpoint changed")
    starts=[r for r in records if r["step"]==START];zero={(r["architecture"],r["seed"]):r for r in records if r["step"]==0}
    if len(starts)!=18 or len(zero)!=18:raise ValueError("missing paired checkpoints")
    subset=np.sort(np.random.default_rng(20261209).choice(100000,SUBSET,replace=False))
    config={"models":records,"encoder":CKPT_SHA,"manifest":s1["train_manifest_sha256"],"start":START,"continuation_steps":CONT,"continuation_batch":BS,
        "head_lr":3e-4,"encoder_lr":1e-5,"test_sample_sha256":hashlib.sha256(test_ids.astype("<i8").tobytes()).hexdigest(),
        "subset_sha256":hashlib.sha256(subset.astype("<i8").tobytes()).hexdigest(),"scale_steps":SCALE_STEPS,"scale_batch":64,
        "threads":args.threads,"script_sha256":sha(__file__),"torch":str(torch.__version__)}
    out=root/"joint_scale_s4_v1";out.mkdir(exist_ok=True);cp=out/"config.json"
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError("resume config mismatch")
    dump(cp,config);c=cfg()
    if args.stage in ("all","joint"):
        result=[]
        for r in starts:
            for mode in ("frozen","joint"):result.append(continuation(out,r,mode,c,ck,ds,train_rows,val_rows,test,test_rows,old))
        dump(root/"joint_s4_summary.json",{"config":config,"runs":result,
             "limitations":["Short policy-only continuation from common 3200 step checkpoints; not full training from scratch.",
             "Encoder learning rate fixed, dropout disabled in both arms; fresh optimizer, WDL and ponder not trained.",
             "ALLIE diagnostic is not independent of earlier analyses; no test-based selection."]})
    if args.stage in ("all","scale"):
        result=[]
        for r in starts:result.append(scaling(out,zero[r["architecture"],r["seed"]],r,c,ds,test,test_rows,old,ck,subset))
        dump(root/"scaling_s4_summary.json",{"config":config,"runs":result,
             "limitations":["25k versus 100k nested data pools, equal steps and initial heads, different sampled rows.",
             "100k reference already trained; 25k trained from same initialization.",
             "Only data-size scaling, not encoder/model-size scaling."]})
if __name__=="__main__":main()
