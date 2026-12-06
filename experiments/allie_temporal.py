"""S2.5: teacher-forced and sampled continuation fidelity, paired by raw game.
Short fixed-horizon continuations, not a full-game realism claim.
"""
import argparse, json, hashlib
from collections import deque
from pathlib import Path
import chess
import numpy as np
import torch
from maia3.dataset import tokenize_board, get_historical_tokens
from maia3.actions import legal_moves_to_actions, collate_legal_actions
from maia3.utils import mirror_move
from experiments.allie_behavior import annotate, EVENTS, atomic_npz
from experiments.checkpoint_study import cfg, sha, dump, CKPT_SHA, MAIA3Model, resolve_model_spec, resolve_checkpoint_path
from experiments.allie_streaming import load_heads
from experiments.verify import BaseHead, score

SEED=20261208
PREFIX=20
HORIZON=24
GAMES=64
REPEATS=2

def prepare(raw):
    eligible=[]
    with raw.open() as f:
        for line in f:
            if not line.strip():continue
            g=json.loads(line)
            moves=g["moves-uci"].split()
            if len(moves)>=PREFIX+HORIZON:
                eligible.append((g["game-id"],moves[:PREFIX+HORIZON],int(g["white-elo"]),int(g["black-elo"])))
    idx=np.sort(np.random.default_rng(SEED).choice(len(eligible),GAMES,replace=False))
    return [eligible[i] for i in idx]

def initial(g):
    board=chess.Board()
    history=deque([tokenize_board(board)],maxlen=8)
    for u in g[1][:PREFIX]:
        board.push_uci(u);history.append(tokenize_board(board))
    return {"board":board,"history":history,"g":g,"flags":[],"material":[],"repeated":[]}

def advance(state,move):
    b=state["board"]
    last=b.peek() if b.move_stack else None
    state["flags"].append(annotate(b,move,last))
    b.push(move);state["history"].append(tokenize_board(b))
    values=(1,3,3,5,9,0)
    state["material"].append(sum(values[p.piece_type-1] for p in b.piece_map().values()))
    state["repeated"].append(int(b.is_repetition(2)))

@torch.inference_mode()
def encode_active(model,active,c):
    x=torch.stack([get_historical_tokens(s["history"],c,0.,0.,0.,0.) for s in active])
    own=torch.tensor([s["g"][2] if s["board"].turn else s["g"][3] for s in active])
    opp=torch.tensor([s["g"][3] if s["board"].turn else s["g"][2] for s in active])
    captured=[]
    hook=model.transformer.register_forward_hook(lambda m,i,o:captured.append(o.detach()))
    try:full,_,_=model(x,own,opp)
    finally:hook.remove()
    legal=[legal_moves_to_actions(s["board"]) for s in active]
    if not all(legal):raise ValueError("terminal in active batch")
    a=collate_legal_actions(legal)
    return captured[0],a,legal,full

def real_move(board,a):
    return chess.Move.from_uci(a[3] if board.turn else mirror_move(a[3]))

@torch.inference_mode()
def teacher(model,heads,games,c):
    states=[initial(g) for g in games]
    n=len(games);m=len(heads)
    nll=np.empty((n,HORIZON,m),np.float32)
    event=np.empty((n,HORIZON,m,len(EVENTS)),np.float32)
    human=np.empty((n,HORIZON,len(EVENTS)),bool)
    for t in range(HORIZON):
        b,a,legal,full=encode_active(model,states,c)
        mask=a["action_mask"]
        flags=np.zeros((*mask.shape,len(EVENTS)),bool)
        ys=[]
        for i,s in enumerate(states):
            board=s["board"];target=chess.Move.from_uci(s["g"][1][PREFIX+t])
            lm=[real_move(board,z) for z in legal[i]]
            ys.append(lm.index(target))
            for j,move in enumerate(lm):flags[i,j]=annotate(board,move,board.peek())
            human[i,t]=flags[i,ys[-1]]
        y=torch.tensor(ys)
        ff=torch.from_numpy(flags).float()
        for j,h in enumerate(heads):
            z=score(h,b,a).masked_fill(~mask,-torch.inf)
            if j==0:
                expected=full.gather(1,a["vocab_idx"].clamp_min(0))
                torch.testing.assert_close(z[mask],expected[mask],atol=3e-5,rtol=3e-5)
            p=z.softmax(1)
            nll[:,t,j]=-z.log_softmax(1)[torch.arange(n),y].numpy()
            event[:,t,j]=(p[:,:,None]*ff).sum(1).numpy()
        for i,s in enumerate(states):advance(s,chess.Move.from_uci(s["g"][1][PREFIX+t]))
    return nll,event,human,states

def trace(s):
    return {"plies":len(s["flags"]),"event_counts":np.asarray(s["flags"],int).sum(0).tolist() if s["flags"] else [0]*len(EVENTS),
            "material":s["material"],"repetition_count":sum(s["repeated"]),
            "terminal":s["board"].is_game_over(claim_draw=False)}

@torch.inference_mode()
def rollout(model,h,games,c,rep):
    states=[initial(g) for g in games]
    uniforms=np.random.default_rng(SEED+rep).random((HORIZON,len(games)))
    for t in range(HORIZON):
        ids=[i for i,s in enumerate(states) if not s["board"].is_game_over(claim_draw=False)]
        if not ids:break
        for lo in range(0,len(ids),32):
            idx=ids[lo:lo+32];active=[states[i] for i in idx]
            b,a,legal,_=encode_active(model,active,c)
            p=score(h,b,a).masked_fill(~a["action_mask"],-torch.inf).softmax(1).numpy()
            for j,i in enumerate(idx):
                q=p[j,:len(legal[j])].astype(float);q/=q.sum()
                k=min(int(np.searchsorted(np.cumsum(q),uniforms[t,i],side="right")),len(q)-1)
                advance(states[i],real_move(states[i]["board"],legal[j][k]))
    return [trace(s) for s in states]

def summarize(traces):
    plies=sum(s["plies"] for s in traces)
    counts=np.sum([s["event_counts"] for s in traces],axis=0)
    return {"games":len(traces),"plies":plies,"event_rates":(counts/max(1,plies)).tolist(),
            "mean_final_material":float(np.mean([s["material"][-1] for s in traces if s["plies"]])),
            "repetition_rate":sum(s["repetition_count"] for s in traces)/max(1,plies),
            "early_terminal_fraction":float(np.mean([s["plies"]<HORIZON for s in traces])),
            "mean_plies":plies/len(traces)}

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",default="results/human-fidelity");p.add_argument("--threads",type=int,default=4);args=p.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    r=json.loads((root/"allie_raw_schema.json").read_text());raw=Path(r["path"])
    if sha(raw)!=r["sha256"]:raise ValueError("raw changed")
    s1=json.loads((root/"streaming_s1_summary.json").read_text())["config"]
    records=s1["full_models"]
    for x in records[1:]:
        if sha(x["path"])!=x["sha256"]:raise ValueError("checkpoint changed")
    games=prepare(raw)
    config={"raw_sha256":r["sha256"],"models":records,"games":[g[0] for g in games],"seed":SEED,
            "prefix":PREFIX,"horizon":HORIZON,"repeats":REPEATS,"threads":args.threads,"script":sha(__file__)}
    out=root/"temporal_s2_v1";out.mkdir(exist_ok=True);cp=out/"config.json"
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError("resume mismatch")
    dump(cp,config)
    c=cfg();ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck)!=CKPT_SHA:raise ValueError("encoder changed")
    model=MAIA3Model(c).eval();state=torch.load(ck,weights_only=True,map_location="cpu")
    model.load_state_dict({k.replace("smolgen","gab"):v for k,v in state.get("model_state_dict",state).items()},strict=True)
    base=BaseHead(c.dim_vit,c.head_hid_dim).eval()
    for k in ("proj_sq_from","proj_sq_to","promo_bias_proj"):getattr(base,k).load_state_dict(getattr(model,k).state_dict())
    heads=[base]+load_heads(records[1:],c,s1["train_manifest_sha256"])
    path=out/"teacher.json"
    if path.exists():tf=json.loads(path.read_text())
    else:
        nll,event,human,states=teacher(model,heads,games,c)
        tf={"human":summarize([trace(s) for s in states]),"mean_nll":nll.mean((0,1),dtype=np.float64).tolist(),
            "nll_by_ply":nll.mean(0,dtype=np.float64).tolist(),"event_probability":event.mean((0,1),dtype=np.float64).tolist(),
            "event_brier":((event-human[:,:,None,:])**2).mean((0,1),dtype=np.float64).tolist(),
            "human_traces":[trace(s) for s in states]}
        dump(path,tf)
    results=[]
    for j,h in enumerate(heads):
        alltr=[]
        for rep in range(REPEATS):
            path=out/f"rollout-{j:02d}-{rep}.json"
            if path.exists():tr=json.loads(path.read_text())
            else:
                tr=rollout(model,h,games,c,rep);dump(path,tr)
            alltr.extend(tr)
            print("temporal",j+1,len(heads),"repeat",rep,flush=True)
        results.append({"model":records[j],"metrics":summarize(alltr),"traces":alltr})
    dump(root/"temporal_s2_summary.json",{"config":config,"events":list(EVENTS),"teacher_forced":tf,"sampled":results,
         "limitations":["64 eligible raw games with at least 44 plies, not a random sample of all games.",
         "24-ply continuations, not complete games; same prefix and actual Elo for both sides.",
         "Rollouts use stochastic sampling (temperature 1); divergent states cannot share encoder.",
         "Observed event frequencies and repetition are descriptive, not proof of full-game fidelity."]})
if __name__=="__main__":main()
