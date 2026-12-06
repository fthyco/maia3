"""Remaining human-fidelity diagnostics: skill counterfactuals, representation
probes, and inference-time intervention trajectories. Reuses S2.2 annotations.
No additional engine calls or persistent encoder cache.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from experiments.allie_behavior import inspect_inputs, read_rows, atomic_npz
from experiments.allie_error import measures, THRESHOLDS
from experiments.checkpoint_study import cfg, sha, dump, batch, CKPT_SHA, MAIA3Model, resolve_model_spec, resolve_checkpoint_path
from experiments.allie_cache import process
from experiments.allie_streaming import load_heads
from experiments.verify import BaseHead, score

def setup(root,threads):
    torch.set_num_threads(threads); torch.set_num_interop_threads(1)
    src,raw,ids,al,w,s1=inspect_inputs(root)
    err=json.loads((root/"error_s2_summary.json").read_text())["config"]
    ix=np.sort(np.random.default_rng(err["seed"]).permutation(len(ids))[:err["size"]])
    ids=ids[ix]; al=al.take(pa.array(ix))
    if hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()!=err["sample_sha256"]:
        raise ValueError("error sample identity mismatch")
    folder=root/f'error_s2_v1_{err["size"]}_{err["nodes_per_action"]}_{err["sensitivity_size"]}_{err["sensitivity_nodes_per_action"]}'
    with np.load(folder/"policies.npz",allow_pickle=False) as z:
        if not np.array_equal(z["ids"],ids): raise ValueError("policy sample mismatch")
        labels=z["labels"]; counts=z["counts"]
    pieces=[]
    for p in sorted((folder/f'engine-{err["nodes_per_action"]}').glob("chunk-*.npz")):
        with np.load(p,allow_pickle=False) as z:
            pieces.append((z["ids"],z["points"]))
    if not np.array_equal(np.concatenate([x[0] for x in pieces]),ids):
        raise ValueError("engine annotation order mismatch")
    points=np.concatenate([x[1] for x in pieces])
    # Fixed nested subset chosen without observing model predictions.
    sel=np.sort(np.random.default_rng(20261208).choice(len(ids),min(1024,len(ids)),replace=False))
    ids=ids[sel]; al=al.take(pa.array(sel)); points=points[sel]; labels=labels[sel]; counts=counts[sel]
    rows=read_rows(src,ids).to_pylist()
    oldest=np.frombuffer(b"".join(al["oldest_board"].to_pylist()),np.uint8).reshape(len(ids),64)
    game=al["raw_game_index"].to_numpy()
    c=cfg()
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA: raise ValueError("encoder changed")
    model=MAIA3Model(c).eval()
    state=torch.load(ck,weights_only=True,map_location="cpu")
    model.load_state_dict({k.replace("smolgen","gab"):v for k,v in state.get("model_state_dict",state).items()},strict=True)
    base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
    for k in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
        getattr(base,k).load_state_dict(getattr(model,k).state_dict())
    records=s1["trajectory_models"][1:]
    for r in records:
        if sha(r["path"])!=r["sha256"]: raise ValueError("checkpoint changed")
    return c,model,base,records,s1,rows,oldest,ids,game,points,labels,counts

@torch.inference_mode()
def features(model,base,rows,oldest,own=None,opp=None):
    parts={}
    for lo in range(0,len(rows),64):
        hi=min(lo+64,len(rows))
        rr=[dict(r) for r in rows[lo:hi]]
        for r in rr:
            if own is not None:r["self_elo"]=own
            if opp is not None:r["oppo_elo"]=opp
        d=process(model,base,rr,oldest[lo:hi],np.ones(hi-lo,bool),parity_gate=(lo==0))
        for k,v in d.items():parts.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in parts.items()}

@torch.inference_mode()
def stages(h,kind,b,a):
    mask=a["action_mask"]
    original=score(h,b,a).masked_fill(~mask,-torch.inf)
    if kind in ("BASE","official"):
        u,v=h.proj_sq_from(b),h.proj_sq_to(b)
        def gather(x,k):return x.gather(1,a[k][...,None].expand(-1,-1,x.shape[-1]))
        return original,{"pair":gather(u,"src_sq")*gather(v,"dst_sq")},{},None
    m=h.constructor(b,a["src_sq"],a["dst_sq"],a["promo_type"])
    if kind=="LOCAL-FFN":
        return original,{"initial":m,"final":m+h.ffn(h.norm(m))},{},None
    z=h.cross_attention;n,l,d=m.shape
    split=lambda x:x.reshape(n,-1,z.num_heads,z.head_dim).transpose(1,2)
    source=m if kind=="SAH" else b
    q=split(z.q_proj(z.ln_q(b.mean(1,keepdim=True) if kind=="GLOBAL" else m)))
    k,v=split(z.k_proj(source)),split(z.v_proj(source))
    w=q@k.transpose(-2,-1)/(z.head_dim**.5)
    if kind=="SAH":w=w.masked_fill(~mask[:,None,None,:],-torch.inf)
    w=w.softmax(-1)
    def context(w):return z.out_proj((w@v).transpose(1,2).reshape(n,-1,d))
    ctx=context(w)
    if kind=="GLOBAL":ctx=ctx.expand(-1,l,-1);w=w.expand(-1,-1,l,-1)
    def final(ctx):
        u=m+ctx
        return u+z.ffn(z.ln_ffn(u))
    def logits(ctx):return h.fc2(h.act(h.fc1(h.ln(final(ctx))))).squeeze(-1).masked_fill(~mask,-torch.inf)
    torch.testing.assert_close(logits(ctx)[mask],original[mask],atol=3e-5,rtol=3e-5)
    mean=(ctx*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
    # Cycle legal contexts within each position, preserve marginal context values.
    perm=(torch.arange(l)[None,:]+1)%mask.sum(1)[:,None]
    shuffled=ctx.gather(1,perm[...,None].expand(-1,-1,d))
    uniform=torch.ones_like(w)
    if kind=="SAH":uniform=uniform*mask[:,None,None,:]
    uniform=uniform/uniform.sum(-1,keepdim=True)
    variants={"shared":logits(mean),"zero":logits(torch.zeros_like(ctx)),
              "cyclic":logits(shuffled),"uniform":logits(context(uniform))}
    wm=(w*mask[:,None,:,None]).sum(2,keepdim=True)/mask.sum(1)[:,None,None,None]
    div=(w-wm).abs().sum(-1).mean(1)
    return original,{"initial":m,"context":ctx,"residual":m+ctx,"final":final(ctx)},variants,div

def metrics(logits,y,loss,mask):
    p=logits.softmax(1)
    hl=loss[torch.arange(len(y)),y]
    ev=(loss[:,:,None]>=torch.tensor(THRESHOLDS)-1e-12)&mask[:,:,None]
    mass=(p[:,:,None]*ev).sum(1)
    rps=(mass-(hl[:,None]>=torch.tensor(THRESHOLDS)-1e-12).float()).square().mean(1)
    return torch.stack((F.cross_entropy(logits,y,reduction="none"),(logits.argmax(1)==y).float(),
         (p*loss).sum(1),rps,-(p*p.clamp_min(1e-30).log()).sum(1)),1).numpy()

def probes(reps,targets,groups):
    # Ridge linear probe, group-disjoint, training-only standardization.
    # Binary Brier and continuous MSE: no claim of optimal decoder.
    uniq=np.unique(groups)
    rng=np.random.default_rng(20261208)
    tr=np.isin(groups,rng.permutation(uniq)[:int(.7*len(uniq))])
    result={}
    for name,xx in reps.items():
        x=np.concatenate(xx).astype(np.float64)
        mu=x[tr].mean(0); sd=x[tr].std(0).clip(1e-6)
        x=(x-mu)/sd
        x=np.column_stack((x,np.ones(len(x))))
        y=targets.astype(float)
        reg=np.eye(x.shape[1]);reg[-1,-1]=0
        coef=np.linalg.solve(x[tr].T@x[tr]+reg*10,x[tr].T@y[tr])
        pred=x[~tr]@coef
        pred=pred.clip(0,1)
        result[name]={"human_choice_brier":float(((pred[:,0]-y[~tr,0])**2).mean()),
                      "engine_loss_mse":float(((pred[:,1]-y[~tr,1])**2).mean()),
                      "severe_error_brier":float(((pred[:,2]-y[~tr,2])**2).mean()),
                      "train_actions":int(tr.sum()),"test_actions":int((~tr).sum())}
    return result

@torch.inference_mode()
def analyze(h,kind,d,points,labels,counts,game,probe):
    fields=["nll","accuracy","expected_engine_loss","severity_rps","entropy"]
    allm={}; reps={}; ds=[]; target=[]; groups=[]
    for lo in range(0,len(labels),64):
        hi=min(lo+64,len(labels))
        b,a,y=batch(d,np.arange(lo,hi))
        mask=a["action_mask"];width=mask.shape[1]
        if not np.array_equal(y.numpy(),labels[lo:hi]) or not np.array_equal(a["legal_counts"].numpy(),counts[lo:hi]):
            raise ValueError("action alignment mismatch")
        pts=torch.from_numpy(points[lo:hi,:width])
        loss=(pts.masked_fill(~mask,-torch.inf).max(1).values[:,None]-pts).masked_fill(~mask,0).float()
        original,rep,variants,div=stages(h,kind,b,a)
        for name,z in {"original":original,**variants}.items():
            allm.setdefault(name,[]).append(metrics(z,y,loss,mask))
        if div is not None:ds.append(div[mask].numpy())
        if probe:
            for name,z in rep.items():reps.setdefault(name,[]).append(z[mask].numpy())
            chosen=torch.arange(width)[None,:]==y[:,None]
            target.append(torch.stack((chosen.float(),loss,(loss>=.2).float()),2)[mask].numpy())
            groups.append(np.repeat(game[lo:hi],counts[lo:hi]))
    raw={k:np.concatenate(v) for k,v in allm.items()}
    result={"metrics":{k:dict(zip(fields,v.mean(0,dtype=np.float64).tolist())) for k,v in raw.items()}}
    if ds:result["attention_l1_from_mean"]=float(np.concatenate(ds).mean(dtype=np.float64))
    if probe:result["probes"]=probes(reps,np.concatenate(target),np.concatenate(groups))
    # paired game bootstrap for intervention deltas, conditional on checkpoint.
    _,g=np.unique(game,return_inverse=True);ng=g.max()+1
    rng=np.random.default_rng(20261208)
    den=np.bincount(g)
    for k,v in raw.items():
        if k=="original":continue
        diff=v-raw["original"]
        num=np.stack([np.bincount(g,weights=diff[:,j]) for j in (0,2,3)],1)
        draws=[]
        for _ in range(16):
            cc=rng.multinomial(ng,np.full(ng,1/ng),size=64)
            draws.append((cc@num)/(cc@den)[:,None])
        result.setdefault("paired_interventions",{})[k]={"fields":[fields[j] for j in (0,2,3)],
          "delta":diff[:,[0,2,3]].mean(0,dtype=np.float64).tolist(),"ci95":np.quantile(np.concatenate(draws),[.025,.975],axis=0).T.tolist()}
    return result

@torch.inference_mode()
def skill(heads,d,points,counts):
    out=[]
    for h in heads:
        probs=[]
        for lo in range(0,len(counts),64):
            hi=min(lo+64,len(counts))
            b,a,y=batch(d,np.arange(lo,hi))
            p=score(h,b,a).masked_fill(~a["action_mask"],-torch.inf).softmax(1).numpy()
            padded=np.zeros((len(p),256),np.float32);padded[:,:p.shape[1]]=p
            probs.append(padded)
        out.append(np.concatenate(probs))
    return np.stack(out,1)

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/human-fidelity");p.add_argument("--threads",type=int,default=4);args=p.parse_args()
    root=Path(args.output).resolve()
    c,model,base,records,s1,rows,old,ids,game,points,labels,counts=setup(root,args.threads)
    out=root/"remaining_diagnostics_v1";out.mkdir(exist_ok=True)
    config={"sample_sha256":hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),"records":records,
            "encoder":CKPT_SHA,"script":sha(__file__),"threads":args.threads,"error_summary":sha(root/"error_s2_summary.json")}
    cp=out/"config.json"
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError("diagnostic resume mismatch")
    dump(cp,config)
    d=features(model,base,rows,old)
    for i,r in enumerate(records):
        dest=out/f"mechanism-{i:03d}.json"
        if dest.exists():continue
        h=load_heads([r],c,s1["train_manifest_sha256"])[0]
        res=analyze(h,r["architecture"],d,points,labels,counts,game,r["step"] in (0,3200,6400))
        dump(dest,{"record":r,**res})
        print("mechanism",i+1,len(records),r["architecture"],r["step"],flush=True)
    dump(root/"mechanism_s3_summary.json",{"config":config,"rows":len(ids),"games":len(np.unique(game)),
         "checkpoints":[json.loads((out/f"mechanism-{i:03d}.json").read_text()) for i in range(len(records))],
         "limitations":["Inference interventions, not training-time causal effects.","Ridge probes use held-out games, fixed regularization; no claim of optimal decoding.","Engine targets approximate; overlapping ALLIE subset; nominal per-checkpoint intervals."]})
    del d
    finals=[r for r in records if r["step"]==6400]
    heads=[base]+load_heads(finals,c,s1["train_manifest_sha256"])
    pairs=[(1600,1600)]+[(e,1600) for e in (800,1200,2000,2400)]+[(1600,e) for e in (800,1200,2000,2400)]
    valid=np.arange(256)[None,:]<counts[:,None]
    loss=np.where(valid,np.where(valid,points,-np.inf).max(1)[:,None]-points,0)
    ref=None;summary=[]
    for own,opp in pairs:
        dest=out/f"skill-{own}-{opp}.npz"
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z:probs=z["probs"]
        else:
            probs=skill(heads,features(model,base,rows,old,own,opp),points,counts)
            atomic_npz(dest,probs=probs)
        if probs.shape!=(len(ids),len(heads),256) or not np.allclose(probs.sum(2),1,atol=1e-5):raise ValueError("skill probabilities invalid")
        if ref is None:ref=probs
        summary.append({"self_elo":own,"opponent_elo":opp,
            "expected_loss":np.einsum("nma,na->nm",probs,loss).mean(0).tolist(),
            "error_probability":[np.einsum("nma,na->nm",probs,(loss>=t-1e-12)*valid).mean(0).tolist() for t in THRESHOLDS],
            "entropy":(-probs*np.log(np.maximum(probs,1e-30))).sum(2).mean(0).tolist(),
            "tv_from_1600":(.5*np.abs(probs-ref).sum(2)).mean(0).tolist(),
            "argmax_flip":(probs.argmax(2)!=ref.argmax(2)).mean(0).tolist()})
        print("skill",own,opp,flush=True)
    dump(root/"skill_s2_summary.json",{"config":config,"rows":len(ids),"models":[{"architecture":"official"}]+finals,
           "conditions":summary,"thresholds":list(THRESHOLDS),"limitations":["Counterfactual response, not observed human counterfactual ground truth.","Fixed position/history; encoder shared across heads but changes with conditioning.","No human accuracy computed for synthetic Elo."]})
if __name__=="__main__":main()
