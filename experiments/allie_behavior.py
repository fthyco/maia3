"""S2.1/S2.3: behavioral fidelity on shared, exactly aligned ALLIE positions.

Compare probability mass of observable move events with the human event.
No engine, training, feature cache, or new downloads. No claim of tactical
error, sacrifice, intention, or clock interpretation from these proxies.
"""
import argparse
import json
from pathlib import Path
import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from experiments.checkpoint_study import (
    COLS, CKPT_SHA, KINDS, SEEDS, cfg, sha, dump, batch,
    MAIA3Model, resolve_model_spec, resolve_checkpoint_path,
)
from experiments.verify import BaseHead, score
from experiments.allie_cache import process
from experiments.allie_streaming import load_heads
from experiments.allie_history import N, PILOT, encode
from maia3.actions import get_all_moves_dict, legal_moves_to_actions
from maia3.utils import mirror_move

PROTOCOL="S2_observed_behavior_v1"
EVENTS=("capture","check","recapture","castling","promotion","move_attacked_piece",
        "destination_attacked_after","pawn","knight","bishop","rook","queen","king")
PIECE_START=7
SEED=20261206
SIZE=32768
CHUNK=512
MOVES=get_all_moves_dict()
ELO_EDGES=[1200,1600,2000,2400]
CONTEXT={
    "elo": ["<1200","1200-1599","1600-1999","2000-2399","2400+"],
    "ply": ["<40","40-79","80+"],
    "pieces": ["<=12","13-20","21-28","29+"],
    "legal": ["<=15","16-25","26-35","36+"],
    "material": ["behind_3+","within_2","ahead_3+"],
    "in_check": ["no","yes"],
}

def inspect_inputs(root):
    audit=json.loads((root/"distribution_audit.json").read_text())
    alignment=json.loads((root/"allie_history_alignment.json").read_text())
    raw_info=json.loads((root/"allie_raw_schema.json").read_text())
    s1=json.loads((root/"streaming_s1_summary.json").read_text())["config"]
    src=Path(audit["inputs"]["allie"]["path"])
    raw=Path(raw_info["path"])
    ap=root/"allie_history_alignment.parquet"
    wp=root/"allie_matching_weights.parquet"
    for p,h in ((src,audit["inputs"]["allie"]["sha256"]),(raw,raw_info["sha256"]),
                (ap,alignment["alignment_sha256"]),(wp,audit["weights_sha256"])):
        if sha(p)!=h:
            raise ValueError("source checksum mismatch: "+str(p))
    for k,h in (("allie_sha256",audit["inputs"]["allie"]["sha256"]),
                ("alignment_sha256",alignment["alignment_sha256"]),("weights_sha256",audit["weights_sha256"])):
        if s1[k]!=h:
            raise ValueError("S1 provenance mismatch: "+k)
    al=pq.read_table(ap,columns=["row_index","matches","raw_game_index","game_id","ply","oldest_board"])
    w=pq.read_table(wp,columns=["row_index","weight"])
    if len(al)!=N or not np.array_equal(al["row_index"].to_numpy(),np.arange(N)) or not np.array_equal(w["row_index"].to_numpy(),np.arange(N)):
        raise ValueError("ALLIE alignment row mismatch")
    eligible=np.flatnonzero(al["matches"].to_numpy()==1)
    eligible=np.setdiff1d(eligible,PILOT,assume_unique=True)
    ids=np.sort(np.random.default_rng(SEED).choice(eligible,SIZE,replace=False))
    selected=al.take(pa.array(ids))
    weights=w["weight"].to_numpy()[ids]
    del al,w
    if not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
        raise ValueError("invalid weights")
    return src,raw,ids,selected,weights,s1

def read_rows(src,ids):
    f=pq.ParquetFile(src)
    if f.metadata.num_rows!=N:
        raise ValueError("wrong ALLIE size")
    parts=[]
    offset=0
    for rg in range(f.num_row_groups):
        n=f.metadata.row_group(rg).num_rows
        lo,hi=np.searchsorted(ids,[offset,offset+n])
        if hi>lo:
            parts.append(f.read_row_group(rg,columns=COLS).take(pa.array(ids[lo:hi]-offset)))
        offset+=n
    t=pa.concat_tables(parts)
    if len(t)!=len(ids):
        raise ValueError("sample row count mismatch")
    return t

def contexts(board,own,ply,count):
    vals=[1,3,3,5,9,0]
    material=sum(vals[p.piece_type-1]*(1 if p.color==board.turn else -1)
                 for p in board.piece_map().values())
    return [np.searchsorted(ELO_EDGES,own,side="right"),
            np.searchsorted([40,80],ply,side="right"),
            np.searchsorted([13,21,29],len(board.piece_map()),side="right"),
            np.searchsorted([16,26,36],count,side="right"),
            0 if material<=-3 else 2 if material>=3 else 1,
            int(board.is_check())]

def annotate(board,move,last):
    piece=board.piece_type_at(move.from_square)
    capture=board.is_capture(move)
    castling=board.is_castling(move)
    attacked=board.is_attacked_by(not board.turn,move.from_square)
    recapture=capture and last is not None and move.to_square==last.to_square
    board.push(move)
    try:
        check=board.is_check()
        # For standard castling, the king destination is the actual destination.
        dest=board.is_attacked_by(board.turn,move.to_square)
    finally:
        board.pop()
    return [capture,check,recapture,castling,move.promotion is not None,
            attacked,dest]+[piece==p for p in range(1,7)]

def replay(raw,rows,selected):
    from collections import defaultdict,deque
    by_game=defaultdict(lambda:defaultdict(list))
    games=selected["raw_game_index"].to_numpy()
    plies=selected["ply"].to_numpy()
    names=selected["game_id"].to_pylist()
    oldest=selected["oldest_board"].to_pylist()
    for i,(g,ply) in enumerate(zip(games,plies)):
        by_game[int(g)][int(ply)].append(i)
    flags=np.zeros((SIZE,256,len(EVENTS)),bool)
    context=np.zeros((SIZE,len(CONTEXT)),np.int16)
    counts=np.empty(SIZE,np.int16)
    labels=np.empty(SIZE,np.int16)
    seen=np.zeros(SIZE,bool)
    raw_index=-1
    with raw.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            raw_index+=1
            wanted=by_game.get(raw_index)
            if wanted is None:
                continue
            g=json.loads(line)
            ratings=(int(g["white-elo"]),int(g["black-elo"]))
            board=chess.Board()
            hist=deque([encode(board)],maxlen=8)
            last=None
            for ply,uci in enumerate(g["moves-uci"].split()):
                if ply>max(wanted):
                    break
                move=chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    raise ValueError("illegal raw move")
                if ply in wanted:
                    own,opp=ratings if board.turn else ratings[::-1]
                    played=MOVES[uci if board.turn else mirror_move(uci)]
                    legal={a[4]:chess.Move.from_uci(a[3] if board.turn else mirror_move(a[3]))
                           for a in legal_moves_to_actions(board)}
                    for i in wanted[ply]:
                        r=rows.slice(i,1).to_pylist()[0]
                        order=r["legal_idx"]
                        if (g["game-id"]!=names[i] or own!=r["self_elo"] or opp!=r["oppo_elo"] or
                            played!=r["move_idx"] or set(order)!=set(legal) or len(hist)!=8 or
                            b"".join(list(hist)[-7:])!=np.asarray(r["piece_ids"],np.uint8).tobytes() or
                            hist[0]!=oldest[i] or seen[i]):
                            raise ValueError("raw/ALLIE row identity mismatch")
                        counts[i]=len(order)
                        labels[i]=order.index(played)
                        for j,v in enumerate(order):
                            flags[i,j]=annotate(board,legal[v],last)
                        context[i]=contexts(board,own,ply,len(order))
                        seen[i]=True
                board.push(move)
                hist.append(encode(board))
                last=move
            if raw_index%1000==0:
                print("behavior_replay",int(seen.sum()),"/",SIZE,flush=True)
    if not seen.all():
        raise ValueError("incomplete raw replay")
    for i,n in enumerate(counts):
        if not (flags[i,:n,PIECE_START:].sum(1)==1).all():
            raise ValueError("piece categories not exclusive")
    return flags,context,counts,labels

def atomic_npz(path,**data):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**data)
    tmp.replace(path)

@torch.inference_mode()
def infer(head,b,a,flags):
    logits=score(head,b,a).masked_fill(~a["action_mask"],-torch.inf)
    if not torch.isfinite(logits[a["action_mask"]]).all():
        raise ValueError("nonfinite policy logits")
    p=logits.softmax(1)
    mass=(p[:,:,None]*flags).sum(1)
    if not torch.isfinite(mass).all() or not torch.allclose(mass[:,PIECE_START:].sum(1),torch.ones(len(b)),atol=1e-5):
        raise ValueError("invalid event mass")
    return mass.clamp(0,1).numpy()

def event_report(mass,human,informative,available,w):
    # Event Brier and Bernoulli NLL are proper scores for the event marginal.
    # Conditional-on-choice scoring excludes deterministic event opportunities.
    w=np.asarray(w,float)
    out=[]
    for j,event in enumerate(EVENTS):
        p=mass[:,:,j].astype(float)
        y=human[:,j].astype(float)
        wi=w*informative[:,j]
        wa=w*available[:,j]
        total=w.sum()
        den=wi.sum()
        def mean(v,ww):
            return (ww@v/ww.sum()).tolist() if ww.sum()>0 else None
        q=np.clip(p,1e-7,1-1e-7)
        b=(p-y[:,None])**2
        loss=-(y[:,None]*np.log(q)+(1-y[:,None])*np.log1p(-q))
        out.append({"event":event,"rows":int((w>0).sum()),"weight_sum":float(total),
                    "available_rows":int((wa>0).sum()),"informative_rows":int((wi>0).sum()),
                    "informative_weight_sum":float(den),
                    "human_rate":float(w@y/total) if total else None,
                    "predicted_rate":mean(p,w),
                    "human_rate_given_choice":float(wi@y/den) if den else None,
                    "predicted_rate_given_choice":mean(p,wi),
                    "brier_all":mean(b,w),"brier_given_choice":mean(b,wi),
                    "nll_given_choice":mean(loss,wi)})
    return out

def calibration(mass,human,informative):
    result=[]
    edges=np.linspace(0,1,11)
    for j,event in enumerate(EVENTS):
        mask=informative[:,j]
        per=[]
        for i in range(mass.shape[1]):
            p=mass[mask,i,j].astype(float); y=human[mask,j].astype(float)
            bins=np.minimum(9,np.searchsorted(edges,p,side="right")-1)
            cnt=np.bincount(bins,minlength=10)
            pp=np.bincount(bins,weights=p,minlength=10)
            yy=np.bincount(bins,weights=y,minlength=10)
            ece=float(abs(pp-yy).sum()/len(p)) if len(p) else None
            per.append({"ece":ece,"count":cnt.tolist(),"prob_sum":pp.tolist(),"human_sum":yy.tolist()})
        result.append({"event":event,"models":per})
    return result

def bootstrap(mass,human,informative,game,records,weights):
    # Nominal intervals for mean seed-paired event Brier differences, game clusters.
    groups,g=np.unique(game,return_inverse=True)
    lookup={(r["architecture"],r["seed"]):i for i,r in enumerate(records) if i}
    rng=np.random.default_rng(SEED)
    comparisons=[k for k in KINDS if k!="CAH"]
    results={}
    for j,event in enumerate(EVENTS):
        w=weights*informative[:,j]
        if w.sum()==0:
            continue
        den=np.bincount(g,weights=w,minlength=len(groups))
        y=human[:,j].astype(float)
        nums=[]
        point_seeds=[]
        for k in comparisons:
            ds=np.stack([(mass[:,lookup["CAH",s],j]-y)**2-(mass[:,lookup[k,s],j]-y)**2 for s in SEEDS],axis=1)
            point_seeds.append((w@ds/w.sum()).tolist())
            nums.append(np.bincount(g,weights=w*ds.mean(1),minlength=len(groups)))
        nums=np.stack(nums,axis=1)
        # Multinomial game bootstrap, same draw for each contrast within event.
        draws=[]
        for start in range(0,1000,32):
            c=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=min(32,1000-start))
            d=c@den
            good=d>0
            if good.any():
                draws.append((c[good]@nums)/d[good,None])
        if not draws:
            continue
        dr=np.concatenate(draws)
        lo,hi=np.quantile(dr,[.025,.975],axis=0)
        results[event]={"choice_rows":int((w>0).sum()),"choice_games":int((den>0).sum()),
                       "valid_replicates":len(dr),
                       "comparisons":[{"control":k,"delta_brier":float(nums[:,i].sum()/den.sum()),
                                       "ci95":[float(lo[i]),float(hi[i])],
                                       "per_seed":point_seeds[i]} for i,k in enumerate(comparisons)]}
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if args.threads<1 or args.batch_size<1:
        p.error("positive threads and batch size required")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    source,raw,ids,selected,weights,s1=inspect_inputs(root)
    records=s1["full_models"]
    if len(records)!=19 or records[0]["architecture"]!="official" or {(r["architecture"],r["seed"]) for r in records[1:]}!={(k,s) for k in KINDS for s in SEEDS} or any(r["step"]!=6400 for r in records[1:]):
        raise ValueError("unexpected final models")
    for r in records[1:]:
        if sha(r["path"])!=r["sha256"]:
            raise ValueError("trained checkpoint hash mismatch")
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA or records[0]["sha256"]!=CKPT_SHA:
        raise ValueError("official checkpoint mismatch")
    config={"protocol":PROTOCOL,"allie_sha256":s1["allie_sha256"],"alignment_sha256":s1["alignment_sha256"],
            "weights_sha256":s1["weights_sha256"],"raw_sha256":sha(raw),
            "sample_sha256":__import__("hashlib").sha256(ids.astype("<i8").tobytes()).hexdigest(),
            "size":SIZE,"seed":SEED,"selection":"uniform without replacement among exact rows excluding prior 8192 pilot",
            "models":records,"events":list(EVENTS),"contexts":CONTEXT,"threads":args.threads,
            "batch_size":args.batch_size,"torch":str(torch.__version__),"script_sha256":sha(Path(__file__))}
    out=root/"behavior_s2_v1"
    out.mkdir(exist_ok=True)
    cp=out/"config.json"
    if cp.exists():
        if json.loads(cp.read_text())!=config:
            raise ValueError("incompatible S2 resume config")
    else:
        if any(out.iterdir()):
            raise ValueError("unexpected preexisting S2 files")
        dump(cp,config)
    rows=read_rows(source,ids)
    ap=out/"annotations.npz"
    if ap.exists():
        with np.load(ap,allow_pickle=False) as z:
            if not np.array_equal(z["ids"],ids):
                raise ValueError("annotation row mismatch")
            flags=z["flags"]; context=z["context"]; counts=z["counts"]; labels=z["labels"]
    else:
        flags,context,counts,labels=replay(raw,rows,selected)
        atomic_npz(ap,ids=ids,flags=flags,context=context,counts=counts,labels=labels)
    if flags.shape!=(SIZE,256,len(EVENTS)) or context.shape!=(SIZE,len(CONTEXT)) or counts.shape!=(SIZE,) or labels.shape!=(SIZE,) or not ((counts>=1)&(counts<=256)&(labels>=0)&(labels<counts)).all():
        raise ValueError("annotation shape/range mismatch")
    human=flags[np.arange(SIZE),labels]
    available=flags.any(1)
    informative=available&(flags.sum(1)<counts[:,None])
    game=selected["raw_game_index"].to_numpy()
    oldest=np.frombuffer(b"".join(selected["oldest_board"].to_pylist()),np.uint8).reshape(SIZE,64)
    c=cfg()
    model=base=heads=None
    all_mass=[]
    for start in range(0,SIZE,CHUNK):
        end=min(start+CHUNK,SIZE)
        dest=out/f"mass-{start:06d}.npz"
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z:
                if not np.array_equal(z["ids"],ids[start:end]):
                    raise ValueError("metric row mismatch")
                mass=z["mass"]
        else:
            if model is None:
                model=MAIA3Model(c).eval()
                state=torch.load(ck,weights_only=True,map_location="cpu")
                model.load_state_dict({k.replace("smolgen","gab"):v for k,v in state.get("model_state_dict",state).items()},strict=True)
                base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
                for k in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
                    getattr(base,k).load_state_dict(getattr(model,k).state_dict())
                del state
                heads=[base]+load_heads(records[1:],c,s1["train_manifest_sha256"])
            mass=np.empty((end-start,len(records),len(EVENTS)),np.float32)
            for lo in range(start,end,args.batch_size):
                hi=min(lo+args.batch_size,end)
                rr=rows.slice(lo,hi-lo).to_pylist()
                data=process(model,base,rr,oldest[lo:hi],np.ones(hi-lo,bool),parity_gate=(lo==start))
                if not np.array_equal(data["labels"],labels[lo:hi]) or not np.array_equal(data["legal_counts"],counts[lo:hi]):
                    raise ValueError("annotation/action alignment mismatch")
                b,a,y=batch(data,np.arange(hi-lo))
                ff=torch.from_numpy(flags[lo:hi,:a["action_mask"].shape[1]]).float()
                for i,h in enumerate(heads):
                    mass[lo-start:hi-start,i]=infer(h,b,a,ff)
            atomic_npz(dest,ids=ids[start:end],mass=mass)
        if mass.shape!=(end-start,len(records),len(EVENTS)) or not np.isfinite(mass).all() or (mass<0).any() or (mass>1).any():
            raise ValueError("invalid mass output")
        all_mass.append(mass)
        print("behavior_inference",end,"/",SIZE,flush=True)
    del model,base,heads
    mass=np.concatenate(all_mass)
    one=np.ones(SIZE,float)
    print("behavior_aggregation",flush=True)
    result={"config":config,"games":int(len(np.unique(game))),
            "overall":event_report(mass,human,informative,available,one),
            "matched":event_report(mass,human,informative,available,weights),
            "calibration_given_choice":calibration(mass,human,informative),
            "context":{},
            "definitions":{
                "recapture":"capture on immediately preceding move destination; not a tactical correctness claim",
                "move_attacked_piece":"source attacked by opponent before move, including pinned attacks as defined by python-chess",
                "destination_attacked_after":"destination geometrically attacked by opponent after move; not actual loss or sacrifice",
                "informative":"at least one legal move satisfies event and at least one does not",
                "material":"mover material difference using pawn=1 knight/bishop=3 rook=5 queen=9",
                "pieces":"material-stage proxy; ply separately measured",
                "score":"expected probability mass versus observed binary event; lower Brier/NLL better",
            },
            "limitations":["Exploratory ALLIE subsample, not independent of S1 benchmark.",
                           "Events overlap except six moving-piece categories.",
                           "Observational context groups are not causal interventions.",
                           "No engine evaluation, clock reconstruction, or inferred player intention.",
                           "Matched weights inherited from S0, not re-estimated within sample.",
                           "Frozen encoder; intervals conditional on three seeds, nominal unadjusted."]}
    for j,(name,labels_) in enumerate(CONTEXT.items()):
        result["context"][name]=[{"group":label,"events":event_report(mass,human,informative,available,one*(context[:,j]==i))}
                                for i,label in enumerate(labels_) if (context[:,j]==i).any()]
    # Multiclass proper Brier for moving piece identity, separate from binary event scores.
    piece=(mass[:,:,PIECE_START:]-human[:,None,PIECE_START:])**2
    result["piece_multiclass_brier"]=piece.sum(2).mean(0,dtype=np.float64).tolist()
    print("behavior_game_bootstrap",flush=True)
    result["paired_game_bootstrap_brier"]=bootstrap(mass,human,informative,game,records,one)
    dump(root/"behavior_s2_summary.json",result)
    print("completed",root/"behavior_s2_summary.json",flush=True)

if __name__=="__main__":
    main()
