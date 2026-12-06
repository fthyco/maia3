"""Full end-to-end policy optimization on the existing 100k/5k split.

All policy-path encoder parameters and the head train from step zero.
Equal-budget successive halving of the 3x3 LR grid, then three seeds.
CPU-only, game-aligned ALLIE diagnostic, no test-based model selection.
"""
import argparse, hashlib, itertools, json, multiprocessing as mp, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import (
    cfg, sha, dump, CKPT_SHA, KINDS, SEEDS, LUT, make_head,
    resolve_model_spec, resolve_checkpoint_path,
)
from experiments.allie_joint_scale import encoder, head_at, save
from experiments.allie_behavior import inspect_inputs, read_rows, atomic_npz
from experiments.allie_history import PILOT, N
from experiments.verify import BaseHead, score

PROTOCOL="end_to_end_policy_v1"
RATES=tuple(itertools.product((1e-5,3e-5,1e-4),(1e-4,3e-4,1e-3)))
ROUNDS=(100,300,600)
KEEP=(3,1,1)
BATCH=16
MIN_STEPS=1600
MAX_STEPS=6400
VAL_EVERY=400
PATIENCE=4
MIN_DELTA=0.0005
DIAGNOSTIC_N=20000
FIELDS=("nll","accuracy","top3","brier","entropy")
ROOT=None
DATA=None
META=None
CKPT=None

def digest(x):
    return hashlib.sha256(np.asarray(x,dtype="<i8").tobytes()).hexdigest()

def pack_rows(folder,rows,old=None):
    folder.mkdir(parents=True,exist_ok=True)
    n=len(rows)
    pieces=np.asarray([r["piece_ids"] for r in rows],np.uint8)
    if pieces.shape!=(n,7,64) or pieces.max()>12:raise ValueError("piece encoding")
    oldest=pieces[:,0] if old is None else old
    arr={"pieces":np.concatenate([oldest[:,None],pieces],axis=1),
         "own":np.asarray([r["self_elo"] for r in rows],np.int32),
         "opp":np.asarray([r["oppo_elo"] for r in rows],np.int32),
         "legal":np.full((n,256),-1,np.int16),
         "labels":np.empty(n,np.int64),"counts":np.empty(n,np.int64)}
    for i,r in enumerate(rows):
        v=r["legal_idx"]
        if not 1<=len(v)<=256 or len(set(v))!=len(v) or min(v)<0 or max(v)>=4352 or r["move_idx"] not in v:raise ValueError("legal vocabulary")
        arr["legal"][i,:len(v)]=v;arr["counts"][i]=len(v);arr["labels"][i]=v.index(r["move_idx"])
    for k,v in arr.items():
        p=folder/(k+".npy");tmp=p.with_suffix(".tmp")
        with tmp.open("wb") as f:np.save(f,v)
        tmp.replace(p)
    return {k:sha(folder/(k+".npy")) for k in arr}

def unpack(folder):
    return {k:np.load(folder/(k+".npy"),mmap_mode="r") for k in ("pieces","own","opp","legal","labels","counts")}

def inputs(ds,ix):
    ix=np.asarray(ix,np.int64)
    codes=torch.from_numpy(ds["pieces"][ix].astype(np.int64))
    x=F.one_hot(codes,13)[...,1:].permute(0,2,1,3).reshape(len(ix),64,96).float()
    own=torch.from_numpy(ds["own"][ix].astype(np.int64));opp=torch.from_numpy(ds["opp"][ix].astype(np.int64))
    counts=ds["counts"][ix];v=ds["legal"][ix,:int(counts.max())].astype(np.int64);a=LUT[v+1]
    act={"src_sq":torch.from_numpy(a[:,:,0]),"dst_sq":torch.from_numpy(a[:,:,1]),"promo_type":torch.from_numpy(a[:,:,2]),
         "action_mask":torch.from_numpy(v>=0),"vocab_idx":torch.from_numpy(v),"legal_counts":torch.from_numpy(counts)}
    return x,own,opp,act,torch.from_numpy(ds["labels"][ix])

def board_features(m,x,own,opp):
    # Exactly the original MAIA3Model forward up to transformer output.
    # Skip unused policy/WDL/ponder computations.
    n=x.shape[0]
    e1=m.interpolate_elo(own).unsqueeze(1).expand(-1,64,-1)
    e2=m.interpolate_elo(opp).unsqueeze(1).expand(-1,64,-1)
    z=m.token_projection(torch.cat((x,e1,e2),dim=-1))
    if hasattr(m,"abs_pe"):z=m.abs_pe(z)
    return m.transformer(z)

def official_head(m,c):
    h=BaseHead(c.dim_vit,c.head_hid_dim)
    for name in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
        getattr(h,name).load_state_dict(getattr(m,name).state_dict())
    return h.eval()

def init_worker(root,ck,meta,threads):
    global ROOT,DATA,META,CKPT
    ROOT=Path(root);CKPT=Path(ck);META=meta
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    DATA={k:unpack(ROOT/"data"/k) for k in ("train","val","test")}

@torch.inference_mode()
def evaluate(m,h,split,ix=None,rows=False):
    m.eval();h.eval();ds=DATA[split]
    if ix is None:ix=np.arange(len(ds["labels"]))
    metrics=[]
    for lo in range(0,len(ix),32):
        x,own,opp,a,y=inputs(ds,ix[lo:lo+32])
        z=score(h,board_features(m,x,own,opp),a).masked_fill(~a["action_mask"],-torch.inf)
        p=z.softmax(1);q=p.gather(1,y[:,None]).squeeze(1);top=z.topk(min(3,z.shape[1]),dim=1).indices
        vals=torch.stack((F.cross_entropy(z,y,reduction="none"),top[:,0]==y,
             ((top==y[:,None])&a["action_mask"].gather(1,top)).any(1),
             p.square().sum(1)-2*q+1,-(p*p.clamp_min(1e-30).log()).sum(1)),1)
        if not torch.isfinite(vals).all():raise ValueError("nonfinite evaluation")
        metrics.append(vals.cpu().numpy())
    arr=np.concatenate(metrics)
    result=dict(zip(FIELDS,arr.mean(0,dtype=np.float64).tolist()))
    return (result,arr) if rows else result

def initial(kind,seed):
    r=next(r for r in META["initial"] if r["architecture"]==kind and r["seed"]==seed)
    if sha(r["path"])!=r["sha256"]:raise ValueError("head changed")
    torch.manual_seed(seed)
    c=cfg();m=encoder(c,CKPT);h=head_at(r,c)
    return m,h

def rate_name(rate):
    return f"enc-{rate[0]:g}_head-{rate[1]:g}"

def train(task):
    kind,seed,rate,stage,cap=task
    folder=ROOT/stage/kind/f"seed-{seed}"/rate_name(rate);folder.mkdir(parents=True,exist_ok=True)
    finished=folder/f"summary-{cap}.json"
    if finished.exists():
        result=json.loads(finished.read_text())
        if stage=="main" and sha(result["best_checkpoint"])!=result["best_sha256"]:
            raise ValueError("completed best checkpoint changed")
        return result
    m,h=initial(kind,seed)
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":params,"lr":rate[0]},{"params":h.parameters(),"lr":rate[1]}],
                          betas=(.9,.999),eps=1e-8,weight_decay=.01)
    # All models and LR candidates receive identical sample order per seed.
    rng=torch.Generator().manual_seed(seed)
    schedule=torch.randint(len(DATA["train"]["labels"]),(MAX_STEPS,BATCH),generator=rng).numpy()
    valix=np.load(ROOT/"pilot_val_indices.npy") if stage=="pilot" else None
    resume=folder/"resume.pt";bestpath=None
    start=0;history=[];best=float("inf");beststep=None;anchor=float("inf");stale=0;stopped=False
    if resume.exists():
        s=torch.load(resume,weights_only=True,map_location="cpu")
        if s["identity"]!=[kind,seed,list(rate),stage]:raise ValueError("resume identity mismatch")
        m.load_state_dict(s["encoder"]);h.load_state_dict(s["head"]);opt.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"]);start=s["step"];history=s["history"];best=s["best"];beststep=s["beststep"];anchor=s["anchor"];stale=s["stale"];stopped=s["stopped"]
        if beststep is not None:
            bestpath=folder/f"best-{beststep:06d}.pt"
            if not bestpath.exists() or torch.load(bestpath,weights_only=True,map_location="cpu")["step"]!=beststep:
                raise ValueError("best checkpoint mismatch")
    def snapshot(step):
        return {"identity":[kind,seed,list(rate),stage],"step":step,"encoder":m.state_dict(),"head":h.state_dict()}
    def checkpoint(step,trainloss):
        nonlocal best,beststep,bestpath,anchor,stale,stopped
        val=evaluate(m,h,"val",valix)
        history.append({"step":step,"validation":val,"training_loss_since_last":trainloss})
        if val["nll"]<best:
            best=val["nll"];beststep=step;bestpath=folder/f"best-{step:06d}.pt";save(bestpath,snapshot(step))
        if val["nll"]<anchor-MIN_DELTA:
            anchor=val["nll"];stale=0
        else:stale+=1
        if stage=="main" and step>=MIN_STEPS and stale>=PATIENCE:stopped=True
        print("e2e",stage,kind,seed,rate_name(rate),step,val,"best",beststep,flush=True)
    def persist(step):
        save(resume,{**snapshot(step),"optimizer":opt.state_dict(),"rng":torch.get_rng_state(),"history":history,
                     "best":best,"beststep":beststep,"anchor":anchor,"stale":stale,"stopped":stopped})
        # Remove obsolete best snapshots only after the resume state is committed.
        for p in folder.glob("best-*.pt"):
            if p!=bestpath:p.unlink()
    if not history:
        checkpoint(0,None);persist(0)
    loss_sum=0.;loss_n=0
    if not stopped:
        for t in range(start,cap):
            # Encoder in eval mode disables stochastic dropout, not gradients.
            # All parameters on the policy path still receive optimizer updates.
            m.eval();h.train()
            x,own,opp,a,y=inputs(DATA["train"],schedule[t])
            opt.zero_grad(set_to_none=True)
            b=board_features(m,x,own,opp);z=score(h,b,a)
            loss=F.cross_entropy(z,y)
            if not torch.isfinite(loss):raise ValueError("nonfinite train loss")
            loss.backward()
            if t==0:
                if any(p.grad is None for p in params):raise ValueError("disconnected encoder parameter")
                if not any(p.grad.abs().max().item()>0 for p in params):raise ValueError("zero encoder gradient")
            torch.nn.utils.clip_grad_norm_(params+list(h.parameters()),3.5,error_if_nonfinite=True)
            opt.step();loss_sum+=float(loss.detach());loss_n+=1
            step=t+1
            valdue=step in ROUNDS if stage=="pilot" else step%VAL_EVERY==0
            if valdue or step==cap:
                checkpoint(step,loss_sum/max(loss_n,1));loss_sum=0.;loss_n=0
            if valdue or step==cap or step%100==0:persist(step)
            if stopped:break
    result={"architecture":kind,"seed":seed,"encoder_lr":rate[0],"head_lr":rate[1],
            "stage":stage,"last_step":history[-1]["step"],"best_step":beststep,"best_val_nll":best,
            "history":history,"early_stopped":stopped,"best_checkpoint":str(bestpath),
            "best_sha256":sha(bestpath),"trainable_encoder_parameters":sum(p.numel() for p in params),
            "head_parameters":sum(p.numel() for p in h.parameters())}
    # Round ranking at the common budget, not best over differently many checks.
    if stage=="pilot":
        match=[v for v in history if v["step"]==cap]
        if not match:raise ValueError("missing pilot evaluation")
        result["round_validation"]=match[0]["validation"]
    dump(folder/f"summary-{cap}.json",result)
    return result

def pool_run(tasks,args,root,ck,meta):
    if not tasks:return []
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
                             initializer=init_worker,initargs=(str(root),str(ck),meta,args.threads_per_worker)) as pool:
        fs=[pool.submit(train,t) for t in tasks]
        return [f.result() for f in as_completed(fs)]

def prepare(args,root,cache,hf):
    src,raw,s2ids,s2al,w,s1=inspect_inputs(hf)
    manifest=json.loads((cache/"manifest.json").read_text())
    if sha(cache/"manifest.json")!=s1["train_manifest_sha256"]:raise ValueError("cache provenance mismatch")
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA:raise ValueError("official encoder changed")
    initial_records=[r for r in s1["trajectory_models"] if r.get("step")==0 and r["architecture"] in KINDS]
    if len(initial_records)!=18:raise ValueError("missing initial heads")
    for r in initial_records:
        if sha(r["path"])!=r["sha256"]:raise ValueError("initial head changed")
    al=pq.read_table(hf/"allie_history_alignment.parquet",columns=["row_index","matches","oldest_board","raw_game_index"])
    if len(al)!=N or not np.array_equal(al["row_index"].to_numpy(),np.arange(N)):raise ValueError("alignment changed")
    eligible=np.flatnonzero(al["matches"].to_numpy()==1)
    eligible=np.setdiff1d(eligible,np.concatenate([s2ids,PILOT]))
    rng=np.random.default_rng(20261211)
    testids=np.sort(rng.choice(eligible,DIAGNOSTIC_N,replace=False))
    valix=np.sort(np.random.default_rng(20261212).choice(5000,1024,replace=False))
    meta={"protocol":PROTOCOL,"encoder_sha256":CKPT_SHA,"initial":initial_records,"manifest_sha256":s1["train_manifest_sha256"],
          "allie_sha256":s1["allie_sha256"],"alignment_sha256":s1["alignment_sha256"],"test_ids_sha256":digest(testids),
          "pilot_val_ids_sha256":digest(valix),"rates":RATES,"rounds":ROUNDS,"keep":KEEP,"batch":BATCH,
          "min_steps":MIN_STEPS,"max_steps":MAX_STEPS,"val_every":VAL_EVERY,"patience":PATIENCE,"min_delta":MIN_DELTA,
          "optimizer":{"name":"AdamW","betas":[.9,.999],"eps":1e-8,"weight_decay":.01,"clip":3.5},
          "threads_per_worker":args.threads_per_worker,"script_sha256":sha(__file__),"torch":str(torch.__version__),
          "history":"train/val original 7+oldest padding; diagnostic exact 8 boards",
          "seed_schedule":"torch.randint, identical across architectures and rates per seed"}
    meta=json.loads(json.dumps(meta));path=root/"config.json"
    if path.exists() and json.loads(path.read_text())!=meta:raise ValueError("config mismatch; use new --run-dir")
    dump(path,meta)
    def np_save(p,a):
        if p.exists():
            if not np.array_equal(np.load(p),a):raise ValueError("sample identity mismatch")
        else:np.save(p,a)
    np_save(root/"pilot_val_indices.npy",valix);np_save(root/"test_ids.npy",testids)
    np_save(root/"test_games.npy",al["raw_game_index"].to_numpy()[testids])
    pm=root/"data_manifest.json"
    if pm.exists():
        hashes=json.loads(pm.read_text())
        for split,hh in hashes.items():
            for k,v in hh.items():
                if sha(root/"data"/split/(k+".npy"))!=v:raise ValueError("packed data changed")
    else:
        hashes={}
        for split in ("train","val"):
            p=cache/split/"sample.parquet"
            if sha(p)!=manifest["splits"][split]["sample_sha256"]:raise ValueError("sample changed")
            if manifest["splits"][split]["orientation"]!="per_board_mover":raise ValueError("unsupported orientation")
            rows=pq.read_table(p).to_pylist()
            if len(rows)!=(100000 if split=="train" else 5000):raise ValueError("sample size mismatch")
            hashes[split]=pack_rows(root/"data"/split,rows)
            d=unpack(root/"data"/split)
            for a,b in (("legal","vocab_idx"),("labels","labels"),("counts","legal_counts")):
                if not np.array_equal(d[a],np.load(cache/split/(b+".npy"),mmap_mode="r")):raise ValueError("action order changed")
            del rows,d
        old=np.frombuffer(b"".join(al["oldest_board"].take(pa.array(testids)).to_pylist()),np.uint8).reshape(len(testids),64)
        hashes["test"]=pack_rows(root/"data"/"test",read_rows(src,testids).to_pylist(),old)
        dump(pm,hashes)
    # Numerical parity gate against the cached official board tokens.
    c=cfg()
    if c.history!=8 or c.include_time_info:raise ValueError("unsupported encoder input configuration")
    m=encoder(c,ck);d=unpack(root/"data"/"train");ix=np.arange(16)
    with torch.inference_mode():
        x,own,opp,a,y=inputs(d,ix)
        b=board_features(m,x,own,opp)
        expected=torch.from_numpy(np.load(cache/"train"/"features.npy",mmap_mode="r")[ix])
        torch.testing.assert_close(b,expected,atol=2e-4,rtol=2e-4)
        full,_,_=m(torch.cat([x,torch.zeros(len(x),64,1)],-1),own,opp)
        z=score(official_head(m,cfg()),b,a)
        mask=a["action_mask"];torch.testing.assert_close(z[mask],full.gather(1,a["vocab_idx"].clamp_min(0))[mask],atol=3e-5,rtol=3e-5)
    print("end_to_end_preflight passed",flush=True)
    return ck,meta,s1

def test_one(task):
    kind,seed,joint,frozen=task
    folder=ROOT/"test";folder.mkdir(exist_ok=True)
    p=folder/f"{kind}-{seed}.npz"
    if p.exists() and p.with_suffix(".json").exists():
        old=json.loads(p.with_suffix(".json").read_text())
        if old.get("joint_sha256")==joint["best_sha256"] and old.get("frozen_sha256")==frozen["sha256"] and sha(p)==old["sha256"]:return old
    c=cfg();m=encoder(c,CKPT)
    if sha(joint["best_checkpoint"])!=joint["best_sha256"]:raise ValueError("joint checkpoint changed")
    s=torch.load(joint["best_checkpoint"],weights_only=True,map_location="cpu")
    h=make_head(kind,c);m.load_state_dict(s["encoder"]);h.load_state_dict(s["head"])
    jm,jrows=evaluate(m,h,"test",rows=True)
    m=encoder(c,CKPT)
    if sha(frozen["path"])!=frozen["sha256"]:raise ValueError("frozen checkpoint changed")
    h=head_at(frozen,c);fm,frows=evaluate(m,h,"test",rows=True)
    folder=ROOT/"test";folder.mkdir(exist_ok=True)
    p=folder/f"{kind}-{seed}.npz";atomic_npz(p,joint=jrows,frozen=frows)
    result={"architecture":kind,"seed":seed,"joint":jm,"frozen":fm,"joint_step":joint["best_step"],
            "frozen_step":frozen["step"],"joint_sha256":joint["best_sha256"],"frozen_sha256":frozen["sha256"],"paired_delta":{k:jm[k]-fm[k] for k in FIELDS},"row_metrics":str(p),"sha256":sha(p)}
    dump(p.with_suffix(".json"),result);return result

def paired_stats(results,root):
    games=np.load(root/"test_games.npy");_,gi=np.unique(games,return_inverse=True);ng=gi.max()+1;den=np.bincount(gi)
    def interval(diff):
        num=np.stack([np.bincount(gi,weights=diff[:,i]) for i in range(diff.shape[1])],1)
        rng=np.random.default_rng(20261213);draw=[]
        for _ in range(16):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=64)
            draw.append((w@num)/(w@den)[:,None])
        ci=np.quantile(np.concatenate(draw),[.025,.975],axis=0)
        return {k:{"delta":float(diff[:,i].mean()),"ci95":ci[:,i].tolist()} for i,k in enumerate(FIELDS)}
    by={}
    for k in KINDS:
        d=[]
        for r in sorted([r for r in results if r["architecture"]==k],key=lambda x:x["seed"]):
            with np.load(r["row_metrics"],allow_pickle=False) as z:d.append((z["joint"],z["frozen"]))
        by[k]=np.asarray(d,dtype=np.float64)
    report={k:interval((v[:,0]-v[:,1]).mean(0)) for k,v in by.items()}
    contrasts={k:interval((by["CAH"][:,0]-v[:,0]).mean(0)) for k,v in by.items() if k!="CAH"}
    return {"joint_minus_frozen":report,"joint_CAH_minus_control":contrasts,"games":ng,
            "method":"1024 paired game-cluster bootstrap replicates, seed-averaged row metrics; conditional on three trained seeds; nominal intervals"}

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/human-fidelity");p.add_argument("--cache",default="results/cah-shared/cache")
    p.add_argument("--run-dir");p.add_argument("--workers",type=int,default=4);p.add_argument("--threads-per-worker",type=int,default=1)
    p.add_argument("--stage",choices=("pilot","all"),default="all");args=p.parse_args()
    if args.workers<1 or args.threads_per_worker<1:p.error("positive worker/thread counts")
    torch.set_num_threads(args.threads_per_worker);torch.set_num_interop_threads(1)
    hf=Path(args.output).resolve();cache=Path(args.cache).resolve();root=Path(args.run_dir).resolve() if args.run_dir else hf/"end_to_end_v1"
    root.mkdir(parents=True,exist_ok=True)
    ck,meta,s1=prepare(args,root,cache,hf)
    active={k:list(RATES) for k in KINDS};pilots=[]
    for cap,keep in zip(ROUNDS,KEEP):
        results=pool_run([(k,42,r,"pilot",cap) for k in KINDS for r in active[k]],args,root,ck,meta)
        pilots.append({"step":cap,"results":results})
        for k in KINDS:
            rs=sorted([r for r in results if r["architecture"]==k],key=lambda r:(r["round_validation"]["nll"],r["encoder_lr"],r["head_lr"]))
            active[k]=[(r["encoder_lr"],r["head_lr"]) for r in rs[:keep]]
        dump(root/"pilot_progress.json",{"rounds":pilots,"survivors":active})
    selected={k:active[k][0] for k in KINDS}
    dump(root/"pilot_summary.json",{"config":meta,"rounds":pilots,"selected":selected})
    if args.stage=="pilot":return
    mainruns=pool_run([(k,s,selected[k],"main",MAX_STEPS) for k in KINDS for s in SEEDS],args,root,ck,meta)
    dump(root/"main_training.json",{"config":meta,"selected":selected,"runs":mainruns})
    # Frozen reference chosen per seed using the original validation NLL only.
    tasks=[];references=[]
    for r in mainruns:
        k,s=r["architecture"],r["seed"]
        candidates=[q for q in s1["trajectory_models"] if q["architecture"]==k and q["seed"]==s]
        def val(q):
            path=Path(q["path"])
            if sha(path)!=q["sha256"]:raise ValueError("frozen candidate changed")
            v=torch.load(path,weights_only=True,map_location="cpu")["metrics"]["val"]["nll"]
            return v,q["step"]
        f=min(candidates,key=val)
        references.append(f);tasks.append((k,s,r,f))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),initializer=init_worker,
                             initargs=(str(root),str(ck),meta,args.threads_per_worker)) as pool:
        tests=list(pool.map(test_one,tasks))
    # Do not reinitialize torch interop threads in the parent.
    global ROOT,DATA,META,CKPT
    ROOT=root;DATA={k:unpack(root/"data"/k) for k in ("train","val","test")};META=meta;CKPT=ck
    m=encoder(cfg(),ck);official=evaluate(m,official_head(m,cfg()),"test")
    report={"config":meta,"pilot":pilots,"selected":selected,"main_runs":mainruns,"frozen_references":references,
            "test_rows":DIAGNOSTIC_N,"official":official,"test":tests,"paired_statistics":paired_stats(tests,root),
            "limitations":["End-to-end policy fine-tuning from a shared pretrained human encoder, not random-init training or WDL/ponder multitask training.",
            "Encoder dropout disabled; all policy-path parameters optimized. LR grid and step cap finite; plateau not guaranteed.",
            "Pilot selection uses one seed and 1024 validation positions; main selection uses 5000 validation positions.",
            "20k exact-history ALLIE diagnostic excludes prior S2/pilot rows but comes from the previously analyzed ALLIE corpus; not a newly independent benchmark.",
            "Original frozen reference has different batch size/training exposure. Comparisons assess tuned joint vs prior best-validation frozen, not a strictly matched causal training comparison.",
            "Game bootstrap conditional on three seeds; nominal intervals; no multiplicity adjustment."]}
    dump(hf/"end_to_end_summary.json",report)
    print("completed",hf/"end_to_end_summary.json",flush=True)
if __name__=="__main__":main()
