"""Engine-target adaptation: paired human vs Stockfish top-move supervision.
Separate experimental campaign on raw-aligned ALLIE game-disjoint splits.
Never replace the human-fidelity benchmark or its checkpoints.
"""
import argparse, hashlib, json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.util import Finalize
from pathlib import Path
import chess, chess.engine
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from experiments.allie_behavior import inspect_inputs, read_rows, atomic_npz
from experiments.allie_error import replay_tasks, find_engine, engine_identity, engine_setup
from experiments.allie_cache import process
from experiments.checkpoint_study import (
    cfg, sha, dump, batch, make_head, CKPT_SHA, KINDS, SEEDS, MAIA3Model,
    resolve_model_spec, resolve_checkpoint_path,
)
from experiments.verify import BaseHead, score
from maia3.actions import legal_moves_to_actions

PROTOCOL="engine_top_move_adaptation_v1"
SEED=20261210
SIZES={"train":12000,"val":2000,"test":2000}
STEPS=1600
SCHEDULE=(0,100,200,400,800,1600)
BATCH=64
ENGINE=None
NODES=None
DATA=None
INIT=None
ROOT=None

def split_rows(ids,al):
    games=al["raw_game_index"].to_numpy()
    rng=np.random.default_rng(SEED)
    groups=rng.permutation(np.unique(games))
    a,b=int(.70*len(groups)),int(.85*len(groups))
    result={}
    for name,gg in zip(SIZES,(groups[:a],groups[a:b],groups[b:])):
        ix=np.flatnonzero(np.isin(games,gg))
        if len(ix)<SIZES[name]:raise ValueError("insufficient game-disjoint sample")
        result[name]=np.sort(rng.choice(ix,SIZES[name],replace=False))
    for i,x in enumerate(result.values()):
        for y in list(result.values())[i+1:]:
            if np.intersect1d(games[x],games[y]).size:raise ValueError("game leakage")
    return result

def init_engine(path,nodes):
    global ENGINE,NODES
    ENGINE=engine_setup(path);NODES=nodes
    Finalize(None,ENGINE.quit,exitpriority=10)

def label(task):
    i,prefix,uci=task
    board=chess.Board()
    for u in prefix:board.push_uci(u)
    legal=[chess.Move.from_uci(u) for u in uci]
    if set(legal)!=set(board.legal_moves):raise ValueError("root legal mismatch")
    info=ENGINE.analyse(board,chess.engine.Limit(nodes=NODES),game=object(),info=chess.engine.INFO_ALL)
    if not info.get("pv") or "score" not in info or info["pv"][0] not in legal:
        raise ValueError("invalid engine PV")
    return i,legal.index(info["pv"][0]),int(info.get("nodes",0)),int(info.get("depth",0))

def annotate(out,tasks,ids,nodes,engine,workers):
    folder=out/f"labels-{nodes}";folder.mkdir(exist_ok=True)
    n=len(ids);result=np.empty((n,3),np.int64)
    missing=[]
    def read(lo,hi,path):
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z["ids"],ids[lo:hi]) or z["values"].shape!=(hi-lo,3):
                raise ValueError("label chunk mismatch")
            result[lo:hi]=z["values"]
    for lo in range(0,n,128):
        hi=min(lo+128,n);path=folder/f"{lo:06d}.npz"
        if path.exists():read(lo,hi,path)
        else:missing.append((lo,hi,path))
    if missing:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=init_engine,initargs=(str(engine),nodes)) as pool:
            for lo,hi,path in missing:
                v=[]
                for k,r in enumerate(pool.map(label,tasks[lo:hi],chunksize=1)):
                    if r[0]!=lo+k:raise ValueError("label order mismatch")
                    v.append(r[1:])
                atomic_npz(path,ids=ids[lo:hi],values=np.asarray(v,np.int64))
                read(lo,hi,path)
                print("engine_labels",out.name,nodes,hi,"/",n,flush=True)
    if any(not 0<=x[0]<len(t[2]) or x[2]<1 for x,t in zip(result,tasks)):raise ValueError("invalid labels")
    return result

def load_encoder():
    c=cfg();ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA:raise ValueError("encoder checksum mismatch")
    m=MAIA3Model(c).eval()
    raw=torch.load(ck,weights_only=True,map_location="cpu")
    m.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
    b=BaseHead(c.dim_vit,c.head_hid_dim).eval()
    for k in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
        getattr(b,k).load_state_dict(getattr(m,k).state_dict())
    return m,b

def prepare_features(out,rows,selected,ids,counts,human,model,base):
    complete=out/"features_manifest.json"
    names=("features","vocab_idx","labels","legal_counts")
    if complete.exists():
        info=json.loads(complete.read_text())
        if info["row_hash"]!=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest():raise ValueError("feature identity mismatch")
        for k in names:
            if sha(out/(k+".npy"))!=info["hashes"][k]:raise ValueError("feature cache changed")
        return
    n=len(ids);d=cfg().dim_vit
    arrays={k:np.lib.format.open_memmap(out/(k+".npy"),mode="w+",dtype=dt,shape=sh) for k,dt,sh in
            (("features",np.float32,(n,64,d)),("vocab_idx",np.int16,(n,256)),("labels",np.int64,(n,)),("legal_counts",np.int64,(n,)))}
    old=np.frombuffer(b"".join(selected["oldest_board"].to_pylist()),np.uint8).reshape(n,64)
    for lo in range(0,n,64):
        hi=min(lo+64,n)
        r=process(model,base,rows.slice(lo,hi-lo).to_pylist(),old[lo:hi],np.ones(hi-lo,bool),parity_gate=(lo==0))
        if not np.array_equal(r["labels"],human[lo:hi]) or not np.array_equal(r["legal_counts"],counts[lo:hi]):
            raise ValueError("feature/action alignment mismatch")
        for k in names:arrays[k][lo:hi]=r[k]
        if hi%1024==0 or hi==n:print("engine_features",out.name,hi,"/",n,flush=True)
    for a in arrays.values():a.flush()
    dump(complete,{"row_hash":hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                   "hashes":{k:sha(out/(k+".npy")) for k in names}})

def init_worker(root,records):
    global DATA,INIT,ROOT
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ROOT=Path(root);INIT={(r["architecture"],r["seed"]):r for r in records}
    DATA={}
    for split in SIZES:
        p=ROOT/split
        ds={k:np.load(p/(k+".npy"),mmap_mode="r") for k in ("features","vocab_idx","labels","legal_counts")}
        with np.load(p/"targets.npz",allow_pickle=False) as z:
            ds["engine"]=z["engine"];ds["deep"]=z["deep"]
        DATA[split]=ds

@torch.inference_mode()
def evaluate(h,split):
    ds=DATA[split];n=len(ds["labels"]);tot=np.zeros((3,4),np.float64)
    stable=np.zeros((3,4),np.float64);ns=0
    for lo in range(0,n,128):
        hi=min(lo+128,n);ix=np.arange(lo,hi)
        b,a,y=batch(ds,ix)
        z=score(h,b,a).masked_fill(~a["action_mask"],-torch.inf)
        top=z.topk(min(3,z.shape[1]),dim=1).indices
        p=z.softmax(1);same=torch.from_numpy(ds["engine"][ix]==ds["deep"][ix])
        ns+=int(same.sum())
        for j,target in enumerate((y,torch.from_numpy(ds["engine"][ix]),torch.from_numpy(ds["deep"][ix]))):
            prob=p.gather(1,target[:,None]).squeeze(1)
            v=torch.stack((F.cross_entropy(z,target,reduction="none"),
                top[:,0]==target,(top==target[:,None]).any(1),p.square().sum(1)-2*prob+1),1).double()
            tot[j]+=v.sum(0).numpy()
            stable[j]+=v[same].sum(0).numpy()
    fields=("nll","accuracy","top3","brier")
    return {"rows":n,"engine_agreement_rows":ns,
            "targets":{k:dict(zip(fields,v.tolist())) for k,v in zip(("human","engine","deep_engine"),tot/n)},
            "agreement_subset":{k:dict(zip(fields,v.tolist())) for k,v in zip(("human","engine","deep_engine"),stable/ns)} if ns else None}

def save(path,obj):
    tmp=path.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(path)

def run(task):
    kind,seed,target=task
    r=INIT[kind,seed]
    path=ROOT/"runs"/kind/f"seed-{seed}"/target;path.mkdir(parents=True,exist_ok=True)
    report=path/"summary.json"
    if report.exists():return json.loads(report.read_text())
    torch.manual_seed(seed)
    h=make_head(kind,cfg());st=torch.load(r["path"],weights_only=True,map_location="cpu")
    if st["step"]!=0 or sha(r["path"])!=r["sha256"]:raise ValueError("initial checkpoint changed")
    h.load_state_dict(st["head"],strict=True)
    opt=torch.optim.AdamW(h.parameters(),lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    schedule=torch.randint(SIZES["train"],(STEPS,BATCH),generator=torch.Generator().manual_seed(seed)).numpy()
    checkpoints=sorted(path.glob("step-*.pt"));start=0
    if checkpoints:
        ck=torch.load(checkpoints[-1],weights_only=True,map_location="cpu")
        h.load_state_dict(ck["head"]);opt.load_state_dict(ck["optimizer"]);start=ck["step"];torch.set_rng_state(ck["rng"])
    def record(step):
        h.eval();v=evaluate(h,"val")
        dest=path/f"step-{step:06d}.pt"
        save(dest,{"head":h.state_dict(),"optimizer":opt.state_dict(),"step":step,"rng":torch.get_rng_state(),"validation":v})
        print("adaptation",kind,seed,target,step,v["targets"][target],flush=True)
    if not checkpoints:record(0)
    ds=DATA["train"]
    for t in range(start,STEPS):
        ix=schedule[t];b,a,y=batch(ds,ix)
        if target=="engine":y=torch.from_numpy(ds["engine"][ix])
        h.train();opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(score(h,b,a),y)
        if not torch.isfinite(loss):raise ValueError("nonfinite training loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(h.parameters(),3.5,error_if_nonfinite=True);opt.step()
        if t+1 in SCHEDULE:record(t+1)
    trajectory=[]
    for p in sorted(path.glob("step-*.pt")):
        ck=torch.load(p,weights_only=True,map_location="cpu")
        trajectory.append({"step":ck["step"],"validation":ck["validation"],"path":str(p),"sha256":sha(p)})
    best=min(trajectory,key=lambda x:x["validation"]["targets"][target]["nll"])
    final=trajectory[-1]
    results={}
    for name,x in (("best_validation",best),("final",final)):
        h.load_state_dict(torch.load(x["path"],weights_only=True,map_location="cpu")["head"]);h.eval()
        results[name]={"step":x["step"],"test":evaluate(h,"test")}
    result={"architecture":kind,"seed":seed,"training_target":target,"trajectory":trajectory,**results}
    dump(report,result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/human-fidelity");p.add_argument("--stockfish");p.add_argument("--workers",type=int,default=4);p.add_argument("--threads",type=int,default=4);p.add_argument("--nodes",type=int,default=8000);p.add_argument("--deep-nodes",type=int,default=32000);args=p.parse_args()
    if not 1<=args.workers<=8 or args.threads<1 or not 1<=args.nodes<args.deep_nodes:p.error("invalid compute budget")
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    source,raw,ids,al,weights,s1=inspect_inputs(root)
    ix=split_rows(ids,al)
    records=[r for r in s1["trajectory_models"] if r.get("step")==0 and r["architecture"] in KINDS]
    if len(records)!=18 or {(r["architecture"],r["seed"]) for r in records}!={(k,s) for k in KINDS for s in SEEDS}:raise ValueError("missing initial heads")
    engine=find_engine(args.stockfish)
    out=root/f"engine_adaptation_v1_{args.nodes}_{args.deep_nodes}";out.mkdir(exist_ok=True)
    config={"protocol":PROTOCOL,"sizes":SIZES,"steps":STEPS,"schedule":SCHEDULE,"batch":BATCH,"lr":3e-4,
            "seed":SEED,"initial_heads":records,"encoder":CKPT_SHA,"source_sha256":s1["allie_sha256"],"raw_sha256":sha(raw),
            "alignment_sha256":s1["alignment_sha256"],"engine":engine_identity(engine),"nodes":args.nodes,"deep_nodes":args.deep_nodes,
            "splits":{k:{"hash":hashlib.sha256(ids[v].astype("<i8").tobytes()).hexdigest(),"games":len(np.unique(al["raw_game_index"].to_numpy()[v]))} for k,v in ix.items()},
            "script":sha(__file__),"torch":str(torch.__version__)}
    # Normalize tuples before config comparison.
    config=json.loads(json.dumps(config));cp=out/"config.json"
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError("resume config mismatch")
    dump(cp,config)
    model,base=load_encoder();diagnostics={}
    for split,sel in ix.items():
        folder=out/split;folder.mkdir(exist_ok=True)
        rows=read_rows(source,ids[sel]);selected=al.take(pa.array(sel))
        tasks,human,counts,_=replay_tasks(raw,rows,selected)
        low=annotate(folder,tasks,ids[sel],args.nodes,engine,args.workers)
        # Higher-budget validation is not used to select checkpoint. Deep test
        # agreement is evaluated independently on all held-out rows.
        high=annotate(folder,tasks,ids[sel],args.deep_nodes,engine,args.workers) if split=="test" else low
        atomic_npz(folder/"targets.npz",engine=low[:,0].astype(np.int64),deep=high[:,0].astype(np.int64))
        prepare_features(folder,rows,selected,ids[sel],counts,human,model,base)
        diagnostics[split]={"rows":len(sel),"human_engine_agreement":float(np.mean(human==low[:,0])),
              "engine_deep_agreement":float(np.mean(low[:,0]==high[:,0])) if split=="test" else None,
              "mean_search_depth":float(low[:,2].mean()),"total_nodes":int(low[:,1].sum())}
    del model,base
    # Same row splits, step-0 heads, schedules and optimizer for both targets.
    tasks=[(k,s,t) for s in SEEDS for k in KINDS for t in ("human","engine")]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),initializer=init_worker,initargs=(str(out),records)) as pool:
        results=list(pool.map(run,tasks,chunksize=1))
    # Official human model is an untrained-for-engine reference on the same test.
    init_worker_main(out,records)
    _,official=load_encoder()
    reference=evaluate(official,"test")
    dump(root/"engine_adaptation_summary.json",{"config":config,"annotation_diagnostics":diagnostics,"official_reference":reference,
         "runs":results,"limitations":["Dedicated ALLIE game-disjoint experiment; original ALLIE benchmark must not be reused to assess these newly trained heads as independent.",
           "Fixed frozen human-trained encoder with actual Elo inputs; not optimal-engine training from scratch.",
           "Top move is finite-node Stockfish PV, not a unique true optimum; deeper agreement subset tests label noise.",
           "Train/val deep target duplicates primary target; deep comparison is meaningful only on test.",
           "12k pilot and common LR/steps; no claim of asymptotic architecture ranking."]})
    print("completed",root/"engine_adaptation_summary.json",flush=True)

def init_worker_main(root,records):
    global DATA,INIT,ROOT
    ROOT=Path(root);INIT={(r["architecture"],r["seed"]):r for r in records};DATA={}
    for split in SIZES:
        p=ROOT/split
        ds={k:np.load(p/(k+".npy"),mmap_mode="r") for k in ("features","vocab_idx","labels","legal_counts")}
        with np.load(p/"targets.npz",allow_pickle=False) as z:ds["engine"]=z["engine"];ds["deep"]=z["deep"]
        DATA[split]=ds

if __name__=="__main__":main()
