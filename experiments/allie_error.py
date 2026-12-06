"""S2.2: human error fidelity, with a fixed-budget Stockfish reference.

Reuses a deterministic nested subset of S2.1's exact ALLIE rows.
All policies see the same positions and legal moves. The engine annotates
every legal root action separately, not just the model/human choice.
Primary severity is loss of engine-derived expected score, not human win
probability. A higher-node nested sensitivity study checks annotation noise.
No new training or encoder cache. Engine workers use one thread each.
"""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from multiprocessing.util import Finalize
from pathlib import Path
import shutil
import chess
import chess.engine
import numpy as np
import pyarrow as pa
import torch
from experiments.allie_behavior import (
    inspect_inputs, read_rows, contexts, atomic_npz, CONTEXT, MOVES,
)
from experiments.allie_history import encode
from experiments.allie_cache import process
from experiments.allie_streaming import load_heads
from experiments.checkpoint_study import (
    CKPT_SHA, KINDS, SEEDS, cfg, sha, dump, batch, MAIA3Model,
    resolve_model_spec, resolve_checkpoint_path,
)
from experiments.verify import BaseHead, score
from maia3.actions import legal_moves_to_actions
from maia3.utils import mirror_move

PROTOCOL="S2_error_fidelity_v1"
SEED=20261207
THRESHOLDS=(0.05,0.10,0.20)
ENGINE=None
NODES=None

def find_engine(value):
    p=Path(value).expanduser() if value else None
    if p is None:
        found=shutil.which("stockfish")
        p=Path(found) if found else Path("/usr/games/stockfish")
    if not p.is_file():
        raise FileNotFoundError("Stockfish not found; install it or pass --stockfish /path/to/stockfish")
    return p.resolve()

def engine_setup(path):
    e=chess.engine.SimpleEngine.popen_uci(str(path),timeout=120)
    if "Threads" not in e.options or "Hash" not in e.options:
        e.quit()
        raise ValueError("expected Stockfish UCI options")
    e.configure({"Threads":1,"Hash":32})
    return e

def engine_identity(path):
    e=engine_setup(path)
    try:
        identity=dict(e.id)
        if "stockfish" not in identity.get("name","").lower():
            raise ValueError("expected Stockfish engine")
        return {"binary":str(path),"sha256":sha(path),"uci_id":identity,
                "threads":1,"hash_mib":32,"python_chess_version":chess.__version__,
                "wdl_conversion":"python-chess Score.wdl(model='sf', ply=root ply).expectation()"}
    finally:
        e.quit()

def engine_init(path,nodes):
    global ENGINE,NODES
    ENGINE=engine_setup(path)
    NODES=nodes
    Finalize(None,ENGINE.quit,exitpriority=10)

def engine_position(task):
    i,prefix,uci=task
    board=chess.Board()
    for move in prefix:
        board.push_uci(move)
    legal=[chess.Move.from_uci(m) for m in uci]
    if set(legal)!=set(board.legal_moves) or len(legal)!=len(set(legal)):
        raise ValueError("engine task legal mismatch")
    n=len(legal)
    points=np.empty(n,np.float64)
    cp=np.empty(n,np.int32)
    mates=np.empty(n,bool)
    nodes=np.empty(n,np.int64)
    depths=np.empty(n,np.int16)
    for j,move in enumerate(legal):
        # New game token resets search state for every root, with full history sent.
        info=ENGINE.analyse(board,chess.engine.Limit(nodes=NODES),root_moves=[move],
                            game=object(),info=chess.engine.INFO_ALL)
        if not info.get("pv") or info["pv"][0]!=move or "score" not in info:
            raise RuntimeError("engine did not evaluate requested root move")
        s=info["score"].pov(board.turn)
        points[j]=s.wdl(model="sf",ply=board.ply()).expectation()
        cp[j]=s.score(mate_score=100000)
        mates[j]=s.is_mate()
        nodes[j]=info.get("nodes",0)
        depths[j]=info.get("depth",0)
    if not np.isfinite(points).all() or (points<0).any() or (points>1).any() or (depths<1).any():
        raise ValueError("invalid engine annotation")
    return i,points,cp,mates,nodes,depths

def replay_tasks(raw,rows,selected):
    n=len(rows)
    games=selected["raw_game_index"].to_numpy()
    plies=selected["ply"].to_numpy()
    names=selected["game_id"].to_pylist()
    oldest=selected["oldest_board"].to_pylist()
    rr=rows.to_pylist()
    by_game=defaultdict(lambda:defaultdict(list))
    for i,(g,p) in enumerate(zip(games,plies)):
        by_game[int(g)][int(p)].append(i)
    tasks=[None]*n
    context=np.empty((n,len(CONTEXT)),np.int16)
    labels=np.empty(n,np.int16)
    counts=np.empty(n,np.int16)
    raw_index=-1
    with raw.open() as f:
        for line in f:
            if not line.strip():
                continue
            raw_index+=1
            wanted=by_game.get(raw_index)
            if wanted is None:
                continue
            game=json.loads(line)
            ratings=(int(game["white-elo"]),int(game["black-elo"]))
            moves=game["moves-uci"].split()
            board=chess.Board()
            hist=deque([encode(board)],maxlen=8)
            for ply,uci in enumerate(moves):
                if ply>max(wanted):
                    break
                move=chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    raise ValueError("illegal raw move")
                if ply in wanted:
                    own,opp=ratings if board.turn else ratings[::-1]
                    played=MOVES[uci if board.turn else mirror_move(uci)]
                    legal={a[4]:a[3] if board.turn else mirror_move(a[3]) for a in legal_moves_to_actions(board)}
                    for i in wanted[ply]:
                        r=rr[i]
                        order=r["legal_idx"]
                        if (tasks[i] is not None or game["game-id"]!=names[i] or
                            own!=r["self_elo"] or opp!=r["oppo_elo"] or
                            played!=r["move_idx"] or set(order)!=set(legal) or len(hist)!=8 or
                            b"".join(list(hist)[-7:])!=np.asarray(r["piece_ids"],np.uint8).tobytes() or
                            hist[0]!=oldest[i]):
                            raise ValueError("raw row alignment mismatch")
                        tasks[i]=(i,moves[:ply],[legal[v] for v in order])
                        labels[i]=order.index(played)
                        counts[i]=len(order)
                        context[i]=contexts(board,own,ply,len(order))
                board.push(move)
                hist.append(encode(board))
    if any(t is None for t in tasks):
        raise ValueError("incomplete game replay")
    return tasks,labels,counts,context

@torch.inference_mode()
def policies(root,rows,selected,ids,labels,counts,records,s1,args):
    dest=root/"policies.npz"
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:
            if not np.array_equal(z["ids"],ids) or not np.array_equal(z["labels"],labels) or not np.array_equal(z["counts"],counts):
                raise ValueError("cached policy row mismatch")
            probs=z["probs"]
    else:
        c=cfg()
        ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
        if sha(ck)!=CKPT_SHA:
            raise ValueError("official checkpoint mismatch")
        model=MAIA3Model(c).eval()
        state=torch.load(ck,weights_only=True,map_location="cpu")
        model.load_state_dict({k.replace("smolgen","gab"):v for k,v in state.get("model_state_dict",state).items()},strict=True)
        del state
        base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
        for k in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
            getattr(base,k).load_state_dict(getattr(model,k).state_dict())
        heads=[base]+load_heads(records[1:],c,s1["train_manifest_sha256"])
        oldest=np.frombuffer(b"".join(selected["oldest_board"].to_pylist()),np.uint8).reshape(len(ids),64)
        probs=np.zeros((len(ids),len(records),256),np.float32)
        for lo in range(0,len(ids),args.batch_size):
            hi=min(lo+args.batch_size,len(ids))
            data=process(model,base,rows.slice(lo,hi-lo).to_pylist(),oldest[lo:hi],
                         np.ones(hi-lo,bool),parity_gate=(lo==0))
            if not np.array_equal(data["labels"],labels[lo:hi]) or not np.array_equal(data["legal_counts"],counts[lo:hi]):
                raise ValueError("policy/engine action mismatch")
            b,a,y=batch(data,np.arange(hi-lo))
            for j,h in enumerate(heads):
                logits=score(h,b,a).masked_fill(~a["action_mask"],-torch.inf)
                if not torch.isfinite(logits[a["action_mask"]]).all():
                    raise ValueError("nonfinite policy")
                q=logits.softmax(1).numpy()
                probs[lo:hi,j,:q.shape[1]]=q
            if hi%512==0 or hi==len(ids):
                print("error_policy_inference",hi,"/",len(ids),flush=True)
        atomic_npz(dest,ids=ids,labels=labels,counts=counts,probs=probs)
    valid=np.arange(256)[None,:]<counts[:,None]
    if probs.shape!=(len(ids),len(records),256) or not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(2),1,atol=1e-5) or np.any(probs*(~valid[:,None,:])):
        raise ValueError("invalid cached probabilities")
    return probs

def annotations(out,tasks,indices,ids,counts,engine,nodes,workers):
    folder=out/f"engine-{nodes}"
    folder.mkdir(exist_ok=True)
    fields=("points","cp","mates","nodes","depth")
    values={"points":np.zeros((len(indices),256),np.float64),
            "cp":np.zeros((len(indices),256),np.int32),
            "mates":np.zeros((len(indices),256),bool),
            "nodes":np.zeros((len(indices),256),np.int64),
            "depth":np.zeros((len(indices),256),np.int16)}
    chunks=[]
    for lo in range(0,len(indices),32):
        hi=min(lo+32,len(indices))
        p=folder/f"chunk-{lo:06d}-{hi:06d}.npz"
        chunks.append((lo,hi,p))
    def load_chunk(lo,hi,p):
        with np.load(p,allow_pickle=False) as z:
            if not np.array_equal(z["ids"],ids[indices[lo:hi]]):
                raise ValueError("engine chunk row mismatch")
            for k in fields:
                if z[k].shape!=(hi-lo,256):
                    raise ValueError("engine chunk shape mismatch")
                values[k][lo:hi]=z[k]
    missing=[]
    for lo,hi,p in chunks:
        if p.exists():
            load_chunk(lo,hi,p)
        else:
            missing.append((lo,hi,p))
    done=len(indices)-sum(hi-lo for lo,hi,p in missing)
    if missing:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                                 initializer=engine_init,initargs=(str(engine),nodes)) as pool:
            for lo,hi,p in missing:
                local={k:np.zeros((hi-lo,256),v.dtype) for k,v in values.items()}
                for j,res in enumerate(pool.map(engine_position,[tasks[i] for i in indices[lo:hi]],chunksize=1)):
                    i,*a=res
                    if i!=indices[lo+j] or any(len(x)!=counts[i] for x in a):
                        raise ValueError("engine response mismatch")
                    for k,x in zip(fields,a):
                        local[k][j,:len(x)]=x
                atomic_npz(p,ids=ids[indices[lo:hi]],**local)
                load_chunk(lo,hi,p)
                done+=hi-lo
                print("engine_annotations",nodes,"nodes",done,"/",len(indices),flush=True)
    valid=np.arange(256)[None,:]<counts[indices,None]
    v=values["points"][valid]
    if not np.isfinite(v).all() or (v<0).any() or (v>1).any() or (values["depth"][valid]<1).any():
        raise ValueError("invalid engine cache")
    return values

def measures(ann,probs,labels,counts):
    n=len(labels)
    valid=np.arange(256)[None,:]<counts[:,None]
    points=ann["points"]
    best=np.where(valid,points,-np.inf).max(1)
    loss=np.where(valid,best[:,None]-points,0.)
    human=loss[np.arange(n),labels]
    expected=(probs*loss[:,None,:]).sum(2)
    top=probs.argmax(2)
    argmax_loss=loss[np.arange(n)[:,None],top]
    exact_match=top==labels[:,None]
    event=np.stack([(loss>=t-1e-12)&valid for t in THRESHOLDS],axis=2)
    human_event=event[np.arange(n),labels]
    mass=np.einsum("nma,nat->nmt",probs,event.astype(np.float64))
    informative=event.any(1)&(event.sum(1)<counts[:,None])
    return {"human_loss":human,"expected_loss":expected,"argmax_loss":argmax_loss,
            "match":exact_match,"human_event":human_event,"event_mass":mass,
            "informative":informative,"best":best,"loss":loss}

def report_metrics(m,w):
    w=np.asarray(w,np.float64)
    def mean(a,ww):
        if ww.sum()<=0:
            return None
        return (np.tensordot(ww,a,axes=1)/ww.sum()).tolist()
    if w.sum()<=0:
        return None
    r={"rows":int((w>0).sum()),"weight_sum":float(w.sum()),
       "human_mean_loss":mean(m["human_loss"],w),
       "model_expected_loss":mean(m["expected_loss"],w),
       "model_argmax_loss":mean(m["argmax_loss"],w),
       "human_move_match":mean(m["match"],w),"thresholds":[]}
    for j,t in enumerate(THRESHOLDS):
        y=m["human_event"][:,j].astype(float)
        p=m["event_mass"][:,:,j].clip(0,1)
        wi=w*m["informative"][:,j]
        q=p.clip(1e-7,1-1e-7)
        brier=(p-y[:,None])**2
        nll=-(y[:,None]*np.log(q)+(1-y[:,None])*np.log1p(-q))
        r["thresholds"].append({"expected_score_loss_at_least":t,
            "choice_rows":int((wi>0).sum()),"human_error_rate":mean(y,w),
            "model_error_probability":mean(p,w),
            "human_error_rate_given_choice":mean(y,wi),
            "model_error_probability_given_choice":mean(p,wi),
            "event_brier_given_choice":mean(brier,wi),
            "event_nll_given_choice":mean(nll,wi),
            "model_probability_of_error_on_human_error_rows":mean(p,w*y),
            "exact_move_match_on_human_error_rows":mean(m["match"],w*y),
            "exact_move_match_on_other_rows":mean(m["match"],w*(1-y))})
    # Ranked probability score over the ordered four severity bins.
    r["severity_rps"]=mean(((m["event_mass"]-m["human_event"][:,None,:])**2).mean(2),w)
    return r

def bootstrap(m,games,records):
    # Mean of seed-paired RPS and conditional event Brier contrasts.
    _,g=np.unique(games,return_inverse=True)
    ng=int(g.max()+1)
    lookup={(r["architecture"],r["seed"]):i for i,r in enumerate(records) if i}
    controls=[k for k in KINDS if k!="CAH"]
    b=(m["event_mass"]-m["human_event"][:,None,:])**2
    outcomes=[("severity_rps",b.mean(2),np.ones(len(g),bool))]
    outcomes += [(f"event_brier_{t:g}",b[:,:,j],m["informative"][:,j]) for j,t in enumerate(THRESHOLDS)]
    rng=np.random.default_rng(SEED)
    result={}
    for name,v,eligible in outcomes:
        den=np.bincount(g,weights=eligible.astype(float),minlength=ng)
        if den.sum()==0:
            continue
        num=[]; seeds=[]
        for k in controls:
            d=np.stack([v[:,lookup["CAH",s]]-v[:,lookup[k,s]] for s in SEEDS],1)
            seeds.append(d[eligible].mean(0).tolist())
            num.append(np.bincount(g,weights=d.mean(1)*eligible,minlength=ng))
        num=np.stack(num,1)
        draws=[]
        for lo in range(0,1000,32):
            c=rng.multinomial(ng,np.full(ng,1/ng),size=min(32,1000-lo))
            d=c@den
            good=d>0
            if good.any():
                draws.append((c[good]@num)/d[good,None])
        if not draws:
            continue
        low,high=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
        result[name]={"eligible_rows":int(eligible.sum()),"eligible_games":int((den>0).sum()),
                      "comparisons":[{"control":k,"CAH_minus_control":float(num[:,i].sum()/den.sum()),
                                      "ci95":[float(low[i]),float(high[i])],"per_seed":seeds[i]}
                                     for i,k in enumerate(controls)]}
    return result

def sensitivity(low,high,indices):
    l=low["loss"][indices]
    h=high["loss"]
    return {"rows":len(indices),
            "human_mean_absolute_loss_change":float(np.abs(low["human_loss"][indices]-high["human_loss"]).mean()),
            "mean_absolute_model_expected_loss_change":np.abs(low["expected_loss"][indices]-high["expected_loss"]).mean(0).tolist(),
            "human_error_label_flip_rate":(low["human_event"][indices]!=high["human_event"]).mean(0).tolist(),
            "model_error_probability_mean_absolute_change":np.abs(low["event_mass"][indices]-high["event_mass"]).mean(0).tolist(),
            "reference_best_action_set_changed_rate":float(np.any((l<=1e-12)!=(h<=1e-12),axis=1).mean())}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--stockfish")
    p.add_argument("--size",type=int,default=2048)
    p.add_argument("--nodes",type=int,default=2000)
    p.add_argument("--sensitivity-size",type=int,default=256)
    p.add_argument("--sensitivity-nodes",type=int,default=8000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if not 1<=args.size<=32768 or not 1<=args.sensitivity_size<=args.size or not 1<=args.nodes<args.sensitivity_nodes or not 1<=args.workers<=8 or args.threads<1 or args.batch_size<1:
        p.error("invalid study sizes, search budgets or worker counts")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    engine=find_engine(args.stockfish)
    identity=engine_identity(engine)
    source,raw,all_ids,all_selected,all_weights,s1=inspect_inputs(root)
    s2=json.loads((root/"behavior_s2_summary.json").read_text())["config"]
    if s2["sample_sha256"]!=hashlib.sha256(all_ids.astype("<i8").tobytes()).hexdigest():
        raise ValueError("S2 sample provenance mismatch")
    records=s1["full_models"]
    if records!=s2["models"] or len(records)!=19 or records[0]["sha256"]!=CKPT_SHA or {(r["architecture"],r["seed"]) for r in records[1:]}!={(k,s) for k in KINDS for s in SEEDS}:
        raise ValueError("S1/S2 checkpoint identity mismatch")
    for r in records[1:]:
        if sha(r["path"])!=r["sha256"]:
            raise ValueError("trained checkpoint hash mismatch")
    order=np.random.default_rng(SEED).permutation(len(all_ids))
    ix=np.sort(order[:args.size])
    hi_ix=np.sort(np.searchsorted(ix,order[:args.sensitivity_size]))
    ids=all_ids[ix]
    selected=all_selected.take(pa.array(ix))
    weights=all_weights[ix]
    games=selected["raw_game_index"].to_numpy()
    config={"protocol":PROTOCOL,"source_sha256":s1["allie_sha256"],"alignment_sha256":s1["alignment_sha256"],
            "weights_sha256":s1["weights_sha256"],"s2_sample_sha256":s2["sample_sha256"],
            "raw_sha256":s2["raw_sha256"],"seed":SEED,"size":len(ids),"sensitivity_size":len(hi_ix),
            "sample_sha256":hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
            "sensitivity_sha256":hashlib.sha256(ids[hi_ix].astype("<i8").tobytes()).hexdigest(),
            "nodes_per_action":args.nodes,"sensitivity_nodes_per_action":args.sensitivity_nodes,
            "engine":identity,"models":records,"thresholds":list(THRESHOLDS),"torch":str(torch.__version__),
            "batch_size":args.batch_size,"threads":args.threads,"script_sha256":sha(Path(__file__))}
    out=root/f"error_s2_v1_{args.size}_{args.nodes}_{args.sensitivity_size}_{args.sensitivity_nodes}"
    out.mkdir(exist_ok=True)
    cp=out/"config.json"
    if cp.exists():
        if json.loads(cp.read_text())!=config:
            raise ValueError("incompatible previous error study")
    else:
        if any(out.iterdir()):
            raise ValueError("unexpected existing output")
        dump(cp,config)
    rows=read_rows(source,ids)
    tasks,labels,counts,context=replay_tasks(raw,rows,selected)
    print("error_study",len(ids),"positions",int(counts.sum()),"root searches; sensitivity",
          int(counts[hi_ix].sum()),"root searches; engine",identity["uci_id"],flush=True)
    probs=policies(out,rows,selected,ids,labels,counts,records,s1,args)
    low=annotations(out,tasks,np.arange(len(ids)),ids,counts,engine,args.nodes,args.workers)
    high=annotations(out,tasks,hi_ix,ids,counts,engine,args.sensitivity_nodes,args.workers)
    m=measures(low,probs,labels,counts)
    mh=measures(high,probs[hi_ix],labels[hi_ix],counts[hi_ix])
    ml={k:v[hi_ix] for k,v in m.items()}
    one=np.ones(len(ids),float)
    print("error_aggregation",flush=True)
    report={"config":config,"games":len(np.unique(games)),
            "overall":report_metrics(m,one),"distribution_matched":report_metrics(m,weights),
            "contexts":{name:[{"group":label,"metrics":report_metrics(m,one*(context[:,j]==i))}
                              for i,label in enumerate(groups) if (context[:,j]==i).any()]
                        for j,(name,groups) in enumerate(CONTEXT.items())},
            "paired_game_bootstrap":bootstrap(m,games,records),
            "sensitivity":{"low_budget":report_metrics(ml,np.ones(len(hi_ix))),
                           "high_budget":report_metrics(mh,np.ones(len(hi_ix))),
                           "stability":sensitivity(m,mh,hi_ix)},
            "engine_diagnostics":{},
            "limitations":["Fixed-node per-root scores are approximate; best action is best among these estimates, not proven optimal.",
                           "Expected-score loss uses engine WDL conversion, not observed human win probability.",
                           "Thresholds are operational definitions, not absolute chess error labels.",
                           "Same S2 source, exploratory subset, frozen encoder; bootstrap conditional on three seeds and engine annotations, nominal unadjusted.",
                           "Sensitivity subset checks engine-budget dependence; it does not eliminate all search uncertainty.",
                           "Matching weights inherited from S0; not refitted on this subsample."]}
    for name,ann,cc in (("primary",low,counts),("sensitivity",high,counts[hi_ix])):
        valid=np.arange(256)[None,:]<cc[:,None]
        report["engine_diagnostics"][name]={"root_actions":int(valid.sum()),"nodes_total":int(ann["nodes"][valid].sum()),
             "mean_depth":float(ann["depth"][valid].mean()),"mate_score_fraction":float(ann["mates"][valid].mean())}
    dest=root/"error_s2_summary.json"
    dump(dest,report)
    print("completed",dest,flush=True)

if __name__=="__main__":
    main()
