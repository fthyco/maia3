"""P3/P4/P5/P6: frozen checkpoint diagnostics and direct-policy matches.
All stages use five CPU processes, one thread per process. Outputs are resumable.
No claim of full end-to-end learning, search strength or independent test accuracy.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import faulthandler
import time
import itertools
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import io
import random
import requests
import zstandard

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import cfg, sha, dump, batch, open_cache, evaluate, CKPT_SHA, KINDS, SEEDS, SCHEDULE, VOCAB
from experiments.cah_controls import make_head
from experiments.verify import score, BaseHead
from maia3.actions import collate_legal_actions, legal_moves_to_actions
from maia3.dataset import tokenize_board, get_historical_tokens
from maia3.utils import mirror_move
from maia3.model_registry import resolve_model_spec, resolve_checkpoint_path
from maia3.models import MAIA3Model

DATA = None
MODEL = None
OFFICIAL = None
ENGINE = None
C = None
OUT = None
PROBE = None
OPENINGS = (
    "e2e4 e7e5 g1f3 b8c6", "d2d4 d7d5 c2c4 e7e6",
    "e2e4 c7c5 g1f3 d7d6", "e2e4 e7e6 d2d4 d7d5",
    "e2e4 c7c6 d2d4 d7d5", "d2d4 g8f6 c2c4 g7g6",
    "c2c4 e7e5 b1c3 g8f6", "g1f3 d7d5 g2g3 g8f6",
    "e2e4 d7d5 e4d5 d8d5", "d2d4 f7f5 g1f3 g8f6",
)

def init(root, out, mode):
    global DATA, MODEL, OFFICIAL, C, OUT, ENGINE, PROBE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    C = cfg()
    OUT = Path(out)
    if mode == "test":
        DATA = {"test":{n:np.load(Path(root)/"test"/(n+".npy"),mmap_mode="r") for n in ("features","vocab_idx","labels","legal_counts")}}
        return
    if mode == "diagnostics":
        DATA = open_cache(Path(root))
        PROBE = np.load(OUT/"probe_targets.npz")
        return
    ck = Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m"),local_files_only=True))
    if sha(ck) != CKPT_SHA:
        raise ValueError("backbone changed")
    raw = torch.load(ck,weights_only=True,map_location="cpu")
    MODEL = MAIA3Model(C).eval()
    MODEL.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
    OFFICIAL = BaseHead(C.dim_vit,C.head_hid_dim).eval()
    for name in ("proj_sq_from","proj_sq_to","promo_bias_proj"):
        getattr(OFFICIAL,name).load_state_dict(getattr(MODEL,name).state_dict())
    # Engine annotations are independent of greedy policy decisions.
    # Do not launch UCI subprocesses in tournament workers.
    faulthandler.enable()
    faulthandler.dump_traceback_later(300,repeat=True)

def load_head(path):
    if path == "official":
        return OFFICIAL
    ck = torch.load(path,weights_only=True,map_location="cpu")
    h = make_head(ck["config"]["architecture"],C)
    h.load_state_dict(ck["head"])
    return h.eval()

def key(path):
    if path == "official":
        return path
    p = Path(path)
    return "__".join((p.parent.parent.parent.name,p.parent.parent.name,p.parent.name,p.stem))

def checkpoint_paths(root):
    runs = json.loads((root/"completed.json").read_text())
    if len(runs) != 18 or {(r["model"],r["seed"]) for r in runs} != set(itertools.product(KINDS,SEEDS)):
        raise RuntimeError("main training incomplete")
    if len({r["lr"] for r in runs}) != 1:
        raise RuntimeError("expected common LR")
    paths = []
    for r in sorted(runs,key=lambda x:(x["model"],x["seed"])):
        for step in SCHEDULE:
            p = Path(r["path"])/f"step-{step:06d}.pt"
            if not p.is_file():
                raise FileNotFoundError(p)
            paths.append(str(p))
    return paths

def stats(x,mask):
    v = x[mask].double()
    c = v-v.mean(0)
    eig = torch.linalg.eigvalsh(c.T@c).clamp_min(0)
    p = eig/eig.sum().clamp_min(1e-30)
    rank = torch.exp(-(p*p.clamp_min(1e-30).log()).sum())
    u = F.normalize(x,dim=-1)*mask[...,None]
    n = mask.sum(1)
    sim = ((u.sum(1).square().sum(-1)-u.square().sum((1,2)))/(n*(n-1)).clamp_min(1))[n>1]
    return {"effective_rank_covariance":float(rank),"mean_norm":float(v.norm(dim=-1).mean()),
            "within_position_mean_cosine":float(sim.mean()) if len(sim) else None}

def cka(x,y):
    x,y = x.double(),y.double()
    x,y = x-x.mean(0),y-y.mean(0)
    return float((x.T@y).square().sum()/((x.T@x).norm()*(y.T@y).norm()).clamp_min(1e-30))

def prepare_probe_targets(root):
    import pyarrow.parquet as pq
    data = open_cache(root/"cache")["val"]
    ids = np.sort(np.random.default_rng(2026).choice(len(data["labels"]),1000,replace=False))
    table = pq.read_table(root/"cache"/"val"/"sample.parquet", columns=["piece_ids","ep_square"]).take(__import__("pyarrow").array(ids))
    targets, groups = [], []
    for i,r in enumerate(table.to_pylist()):
        board = chess.Board(None)
        for sq,p in enumerate(r["piece_ids"][-1]):
            if p:
                board.set_piece_at(sq,chess.Piece((p-1)%6+1,p<=6))
        ep=int(r["ep_square"][-1])
        board.ep_square=None if ep<0 else ep
        legal=[chess.Move.from_uci(VOCAB[int(v)])
               for v in data["vocab_idx"][ids[i],:data["legal_counts"][ids[i]]]]
        expected=set(legal)
        for rights in range(16):
            board.castling_rights=sum(chess.BB_SQUARES[sq] for j,sq in enumerate((chess.A1,chess.H1,chess.A8,chess.H8)) if rights & (1<<j))
            if board.is_valid() and set(board.legal_moves)==expected:
                break
        else:
            raise ValueError("probe position legal-mask mismatch")
        for move in legal:
            targets.append([board.is_capture(move),board.gives_check(move),
                            board.is_attacked_by(chess.BLACK,move.to_square),
                            board.is_pinned(chess.WHITE,move.from_square)])
            groups.append(i)
    np.savez(root/"probe_targets.npz",ids=ids,targets=np.asarray(targets,dtype=np.float32),groups=np.asarray(groups))

def probes(x):
    # Fixed position-level split, identical labels and probe capacity across heads.
    labels=torch.from_numpy(PROBE["targets"])
    groups=PROBE["groups"]
    train_groups=np.random.default_rng(712).permutation(1000)[:700]
    train=torch.from_numpy(np.isin(groups,train_groups))
    test=~train
    x=torch.from_numpy(x).float()
    if len(x)!=len(labels):
        raise ValueError("probe alignment mismatch")
    mu=x[train].mean(0)
    sd=x[train].std(0,unbiased=False).clamp_min(1e-5)
    x=(x-mu)/sd
    results={}
    for j,name in enumerate(("capture","gives_check","destination_attacked","source_pinned")):
        y=labels[:,j]
        if y[train].sum()==0 or (1-y[train]).sum()==0 or y[test].sum()==0 or (1-y[test]).sum()==0:
            results[name]={"status":"insufficient_classes"}
            continue
        torch.manual_seed(42)
        h=torch.nn.Linear(x.shape[-1],1)
        opt=torch.optim.Adam(h.parameters(),lr=.01)
        ix=train.nonzero().flatten()
        pos=y[train].sum()
        weight=((len(ix)-pos)/pos).reshape(1)
        g=torch.Generator().manual_seed(42)
        for _ in range(5):
            for ids in ix[torch.randperm(len(ix),generator=g)].split(256):
                opt.zero_grad(set_to_none=True)
                loss=F.binary_cross_entropy_with_logits(h(x[ids]).flatten(),y[ids],pos_weight=weight)
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred=h(x[test]).flatten()>=0
            yt=y[test].bool()
            tpr=float(pred[yt].float().mean())
            tnr=float((~pred[~yt]).float().mean())
        results[name]={"balanced_accuracy":(tpr+tnr)/2,"positive_rate":float(yt.float().mean()),"test_actions":int(test.sum())}
    return results

@torch.no_grad()
def diagnostics(path):
    folder = OUT/"representations"/key(path)
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/"metrics.json"
    if dest.exists() and json.loads(dest.read_text()).get("checkpoint_sha256")==sha(path) and (folder/"representations.npz").exists():
        return str(dest)
    h = load_head(path)
    kind = torch.load(path,weights_only=True,map_location="cpu")["config"]["architecture"]
    # Same 1000 validation rows for every checkpoint, fixed independently of predictions.
    ids = PROBE["ids"]
    np.save(folder/"row_ids.npy",ids)
    vals, reps = [], {}
    def store(name,x,mask):
        reps.setdefault(name,[]).append(x[mask].cpu().numpy())
    for start in range(0,len(ids),32):
        b,a,y = batch(DATA["val"],ids[start:start+32])
        mask = a["action_mask"]
        logits = score(h,b,a)
        prob = logits.softmax(-1)
        result = {"policy_entropy":float((-(prob*prob.clamp_min(1e-30).log()).sum(1)).sum()),
                  "nll":float(F.cross_entropy(logits,y,reduction="sum")), "n":len(y)}
        if isinstance(h,BaseHead):
            u,v = h.proj_sq_from(b),h.proj_sq_to(b)
            src = u.gather(1,a["src_sq"][...,None].expand(-1,-1,u.shape[-1]))
            dst = v.gather(1,a["dst_sq"][...,None].expand(-1,-1,v.shape[-1]))
            # Pairwise scoring features, not an explicit learned action token.
            store("bilinear_product",src*dst,mask)
        else:
            m = h.constructor(b,a["src_sq"],a["dst_sq"],a["promo_type"])
            store("initial_action",m,mask)
            if kind=="LOCAL-FFN":
                c = m+h.ffn(h.norm(m))
                store("final_action",c,mask)
            else:
                z = h.cross_attention
                n,l,d = m.shape
                split = lambda x:x.reshape(n,-1,z.num_heads,z.head_dim).transpose(1,2)
                q = split(z.q_proj(z.ln_q(b.mean(1,keepdim=True) if kind=="GLOBAL" else m)))
                source = m if kind=="SAH" else b
                k,v = split(z.k_proj(source)),split(z.v_proj(source))
                w = q@k.transpose(-2,-1)/math.sqrt(z.head_dim)
                if kind=="SAH":
                    w=w.masked_fill(~mask[:,None,None,:],-torch.inf)
                w=w.softmax(-1)
                ctx=z.out_proj((w@v).transpose(1,2).reshape(n,-1,d))
                if kind=="GLOBAL":
                    ctx=ctx.expand(-1,l,-1)
                    w=w.expand(-1,-1,l,-1)
                u=m+ctx
                c=u+z.ffn(z.ln_ffn(u))
                reconstructed=h.fc2(h.act(h.fc1(h.ln(c)))).squeeze(-1).masked_fill(~mask,-torch.inf)
                torch.testing.assert_close(reconstructed[mask],logits[mask],atol=2e-5,rtol=2e-5)
                store("context",ctx,mask)
                store("residual_action",u,mask)
                store("final_action",c,mask)
                # Intervention: replace each legal move's context with position mean, leave learned weights unchanged.
                mean=(ctx*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
                changed=m+mean
                changed=changed+z.ffn(z.ln_ffn(changed))
                altered=h.fc2(h.act(h.fc1(h.ln(changed)))).squeeze(-1).masked_fill(~mask,-torch.inf)
                result["shared_context_delta_nll"]=float(F.cross_entropy(altered,y,reduction="sum")-F.cross_entropy(logits,y,reduction="sum"))
                result["shared_context_flip"]=float((altered.argmax(1)!=logits.argmax(1)).sum())
                entropy=-(w*w.clamp_min(1e-30).log()).sum(-1).mean(1)
                result["attention_entropy_sum"]=float(entropy[mask].sum())
                result["legal_actions"]=int(mask.sum())
                wm=(w*mask[:,None,:,None]).sum(2,keepdim=True)/mask.sum(1)[:,None,None,None]
                result["attention_l1_from_mean_sum"]=float(((w-wm).abs().sum(-1).mean(1)*mask).sum())
            # Within-position dispersion of actual final decision representations.
            norms=F.normalize(c,dim=-1)*mask[...,None]
            count=mask.sum(1)
            sim=(norms.sum(1).square().sum(-1)-norms.square().sum((1,2)))/(count*(count-1)).clamp_min(1)
            result["cosine_sum"]=float(sim[count>1].sum())
            result["cosine_n"]=int((count>1).sum())
        vals.append(result)
    flat={name:np.concatenate(xs) for name,xs in reps.items()}
    # Store full legal-action representations aligned by row and legal-action order.
    np.savez(folder/"representations.npz",**flat)
    n=sum(v["n"] for v in vals)
    m={"checkpoint":path,"checkpoint_sha256":sha(path),"split":"validation_diagnostic_not_independent_test",
       "positions":n,"policy_entropy":sum(v["policy_entropy"] for v in vals)/n,
       "nll":sum(v["nll"] for v in vals)/n,"representations":{}}
    for name,x in flat.items():
        t=torch.from_numpy(x).double()
        centered=t-t.mean(0)
        eig=torch.linalg.eigvalsh(centered.T@centered).clamp_min(0)
        p=eig/eig.sum().clamp_min(1e-30)
        m["representations"][name]={"effective_rank_covariance":float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum())),"mean_norm":float(t.norm(dim=-1).mean())}
        if name in ("bilinear_product","initial_action","final_action"):
            with torch.enable_grad():
                m["representations"][name]["linear_probes"]=probes(x)
    if "initial_action" in flat:
        m["initial_final_cka"]=cka(torch.from_numpy(flat["initial_action"]),torch.from_numpy(flat["final_action"]))
        denom=sum(v["cosine_n"] for v in vals)
        m["final_within_position_cosine"]=sum(v["cosine_sum"] for v in vals)/max(1,denom)
    if "context" in flat:
        count=sum(v["legal_actions"] for v in vals)
        m.update(shared_context_delta_nll=sum(v["shared_context_delta_nll"] for v in vals)/n,
                 shared_context_flip_rate=sum(v["shared_context_flip"] for v in vals)/n,
                 attention_entropy=sum(v["attention_entropy_sum"] for v in vals)/count,
                 attention_l1_from_mean=sum(v["attention_l1_from_mean_sum"] for v in vals)/count)
    dump(dest,m)
    print("diagnostics",key(path),flush=True)
    return str(dest)

def new_game(opening, reverse):
    board=chess.Board()
    history=deque([tokenize_board(board)],maxlen=C.history)
    for u in opening.split():
        board.push_uci(u)
        history.append(tokenize_board(board))
    return {"board":board,"history":history,"reverse":reverse,"moves":[]}

def finished_record(g,i,left,right,outcome):
    white_left=not g["reverse"]
    result=outcome.result() if outcome else "*"
    left_score=.5 if outcome is None or outcome.winner is None else float(outcome.winner==white_left)
    pgn=chess.pgn.Game.from_board(g["board"])
    pgn.headers["White"]=key(left if white_left else right)
    pgn.headers["Black"]=key(right if white_left else left)
    pgn.headers["Result"]=result
    return {"opening":OPENINGS[i//2],"left_white":white_left,"result":result,
            "termination":outcome.termination.name if outcome else "PLY_CAP_UNRESOLVED",
            "left_score_operational":left_score,"moves":g["moves"],"pgn":str(pgn)}

@torch.no_grad()
def tournament(task):
    left,right,group=task
    folder=OUT/"matches_v2"/group
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(key(left)+"__VS__"+key(right)+".json")
    hashes=[sha(p) if p!="official" else CKPT_SHA for p in (left,right)]
    cap=240
    if dest.exists():
        old=json.loads(dest.read_text())
        if old.get("protocol_version")==2 and old.get("hashes")==hashes and len(old.get("games",[]))==20 and old.get("ply_cap")==cap and old.get("elo_condition")==1500:
            return str(dest)
        raise ValueError("existing match protocol mismatch: "+str(dest))
    partial=dest.with_suffix(".partial")
    records={}
    if partial.exists():
        old=json.loads(partial.read_text())
        if old.get("protocol_version")!=2 or old.get("hashes")!=hashes:
            raise ValueError("partial checkpoint mismatch")
        records={int(i):g for i,g in old["records"].items()}
    heads=[load_head(left),load_head(right)]
    games={i:new_game(OPENINGS[i//2],bool(i%2)) for i in range(20) if i not in records}
    captured=[]
    hook=MODEL.transformer.register_forward_hook(lambda m,i,o:captured.append(o.detach()))
    last=time.monotonic()
    print("match_start",group,key(left),key(right),f"{len(records)}/20",flush=True)
    try:
        while games:
            for i,g in list(games.items()):
                outcome=g["board"].outcome(claim_draw=True)
                if outcome is not None or g["board"].ply()>=cap:
                    records[i]=finished_record(g,i,left,right,outcome)
                    dump(partial,{"protocol_version":2,"hashes":hashes,"records":records})
                    del games[i]
                    print("game_finished",key(left),key(right),f"{len(records)}/20",records[i]["result"],flush=True)
            if not games:
                break
            active=list(games.values())
            if time.monotonic()-last>=30:
                print("match_progress",key(left),key(right),f"{len(records)}/20","active",len(active),"max_ply",max(g["board"].ply() for g in active),flush=True)
                last=time.monotonic()
            toks=torch.stack([get_historical_tokens(g["history"],C,0.,0.,0.,0.) for g in active])
            elo=torch.full((len(active),),1500)
            MODEL(toks,elo,elo)
            features=captured.pop()
            # Freeze ownership BEFORE any board is mutated. Every encoder row
            # corresponds to exactly one pre-move board and one player.
            owners=[int((not g["board"].turn)^g["reverse"]) for g in active]
            before=[g["board"].fen() for g in active]
            plies=[g["board"].ply() for g in active]
            pending=[]
            for side in (0,1):
                idx=[i for i,owner in enumerate(owners) if owner==side]
                if not idx:
                    continue
                rows=[active[i] for i in idx]
                legal=[legal_moves_to_actions(g["board"]) for g in rows]
                if not all(legal):
                    raise RuntimeError("terminal board entered active batch")
                a=collate_legal_actions(legal)
                logits=score(heads[side],features[idx],a)
                if logits.shape!=a["action_mask"].shape:
                    raise RuntimeError("policy shape mismatch")
                logits=logits.masked_fill(~a["action_mask"],-torch.inf)
                if not torch.isfinite(logits[a["action_mask"]]).all():
                    raise RuntimeError("nonfinite legal logits")
                probs=logits.softmax(-1)
                ent=-(probs*probs.clamp_min(1e-30).log()).sum(1)
                for j,g in enumerate(rows):
                    board=g["board"]
                    if board.fen()!=before[idx[j]]:
                        raise RuntimeError("stale encoder features")
                    u=legal[j][int(logits[j,:len(legal[j])].argmax())][3]
                    move=chess.Move.from_uci(u if board.turn else mirror_move(u))
                    row={"side":side,"ply":board.ply(),"fen":board.fen(),"uci":move.uci(),
                         "entropy":float(ent[j]),"capture":board.is_capture(move),
                         "check":board.gives_check(move),"promotion":bool(move.promotion)}
                    if move not in board.legal_moves:
                        raise RuntimeError("illegal selected move")
                    pending.append((idx[j],g,move,row))
            if sorted(i for i,_,_,_ in pending)!=list(range(len(active))):
                raise RuntimeError("expected exactly one decision per active game")
            # Apply decisions only after both player groups have been scored.
            for i,g,move,row in pending:
                if g["board"].fen()!=before[i]:
                    raise RuntimeError("board changed before applying decision")
                g["moves"].append(row)
                g["board"].push(move)
                g["history"].append(tokenize_board(g["board"]))
                if g["board"].ply()!=plies[i]+1:
                    raise RuntimeError("expected exactly one ply per encoder pass")
    finally:
        hook.remove()
    records=[records[i] for i in range(20)]
    mean=sum(r["left_score_operational"] for r in records)/len(records)
    smooth=(mean*len(records)+.5)/(len(records)+1)
    dump(dest,{"protocol_version":2,"left":left,"right":right,"hashes":hashes,"elo_condition":1500,
               "selection":"greedy legal policy, no search","ply_cap":cap,
               "engine":None,"score":mean,"relative_elo_smoothed":400*math.log10(smooth/(1-smooth)),
               "unresolved":sum(r["result"]=="*" for r in records),"games":records})
    partial.unlink(missing_ok=True)
    print("matches",group,key(left),key(right),mean,flush=True)
    return str(dest)

def parallel(tasks,fn,cache,out,mode,workers=5):
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=init,
                             initargs=(str(cache),str(out),mode)) as pool:
        # Keep only one task per worker in flight; stop dispatching on error.
        queue=iter(tasks)
        fs={pool.submit(fn,x) for x in itertools.islice(queue,workers)}
        results=[]
        while fs:
            f=next(as_completed(fs))
            fs.remove(f)
            try:
                results.append(f.result())
            except BaseException:
                for other in fs:
                    other.cancel()
                raise
            nxt=next(queue,None)
            if nxt is not None:
                fs.add(pool.submit(fn,nxt))
        return results

def prepare_holdout(root):
    """Generate a single shared held-out Parquet from fresh games, independent of LR selection."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder=root/"cache"/"test"
    folder.mkdir(parents=True,exist_ok=True)
    source="https://database.lichess.org/standard/lichess_db_standard_rated_2026-08.pgn.zst"
    dest=folder/"sample.parquet"
    manifest=folder/"manifest.json"
    if manifest.exists():
        m=json.loads(manifest.read_text())
        if m["sample_sha256"]!=sha(dest) or m["source"]!=source or m["encoder_sha256"]!=CKPT_SHA:
            raise ValueError("holdout manifest mismatch")
        return
    c=cfg()
    if not dest.exists():
        rng=random.Random(8122026)
        rows=[]
        seen=set()
        with requests.get(source,stream=True,timeout=(30,120)) as resp:
            resp.raise_for_status()
            with zstandard.ZstdDecompressor().stream_reader(resp.raw) as raw:
                with io.TextIOWrapper(raw,encoding="utf-8") as stream:
                    while len(rows)<10000:
                        game=chess.pgn.read_game(stream)
                        if game is None:
                            raise RuntimeError("holdout source exhausted")
                        h=game.headers
                        if h.get("Event")!="Rated Blitz game" or game.errors or not h.get("UTCDate","").startswith("2026.08") or h.get("Variant","Standard")!="Standard":
                            continue
                        if any(h.get(x+"Title")=="BOT" for x in ("White","Black")):
                            continue
                        try:
                            ratings=[int(h[x+"Elo"]) for x in ("White","Black")]
                        except (KeyError,ValueError):
                            continue
                        if not all(800<=v<=3000 for v in ratings):
                            continue
                        moves=list(game.mainline_moves())
                        if len(moves)<24 or game.board().fen()!=chess.Board().fen():
                            continue
                        gid=hashlib.sha256(" ".join(m.uci() for m in moves).encode()).hexdigest()
                        if gid in seen:
                            continue
                        seen.add(gid)
                        # One position per game avoids within-game dependence.
                        chosen=rng.randrange(8,len(moves))
                        board=game.board()
                        history=deque([tokenize_board(board)],maxlen=c.history)
                        for move in moves[:chosen]:
                            board.push(move)
                            history.append(tokenize_board(board))
                        legal=legal_moves_to_actions(board)
                        label=moves[chosen].uci() if board.turn else mirror_move(moves[chosen].uci())
                        target=next(i for i,a in enumerate(legal) if a[3]==label)
                        elo,opp=ratings if board.turn else ratings[::-1]
                        tokens=get_historical_tokens(history,c,0.,0.,0.,0.)
                        rows.append({"game_hash":gid,"fen":board.fen(),"ply":chosen,
                                     "tokens":tokens.to(torch.uint8).numpy().tobytes(),
                                     "self_elo":elo,"oppo_elo":opp,"legal_idx":[a[4] for a in legal],"target":target})
                        if len(rows)%1000==0:
                            print("holdout sample",len(rows),flush=True)
        tmp=dest.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(rows),tmp)
        tmp.replace(dest)
        del rows
    f=pq.ParquetFile(dest)
    if f.metadata.num_rows!=10000:
        raise ValueError("incomplete holdout")
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m")))
    if sha(ck)!=CKPT_SHA:
        raise ValueError("backbone changed")
    model=MAIA3Model(c).eval()
    raw=torch.load(ck,weights_only=True,map_location="cpu")
    model.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
    n=10000
    arrays={k:np.lib.format.open_memmap(folder/(k+".npy"),mode="w+",dtype=dtype,shape=shape)
            for k,dtype,shape in (("features","float32",(n,64,c.dim_vit)),("vocab_idx","int16",(n,256)),("labels","int64",(n,)),("legal_counts","int64",(n,)))}
    captured=[]
    hook=model.transformer.register_forward_hook(lambda m,i,o:captured.append(o.detach()))
    offset=0
    try:
        with torch.no_grad():
            for rb in f.iter_batches(batch_size=64):
                rows=rb.to_pylist()
                for i,r in enumerate(rows,offset):
                    legal=r["legal_idx"]
                    arrays["vocab_idx"][i]=-1
                    arrays["vocab_idx"][i,:len(legal)]=legal
                    arrays["labels"][i]=r["target"]
                    arrays["legal_counts"][i]=len(legal)
                x=np.stack([np.frombuffer(r["tokens"],dtype=np.uint8).reshape(64,12*c.history+1) for r in rows])
                model(torch.from_numpy(x).float(),torch.tensor([r["self_elo"] for r in rows]),torch.tensor([r["oppo_elo"] for r in rows]))
                arrays["features"][offset:offset+len(rows)]=captured.pop().numpy()
                offset+=len(rows)
                if offset%1024==0 or offset==n:
                    print("holdout cache",offset,flush=True)
    finally:
        hook.remove()
    for a in arrays.values():
        a.flush()
    dump(manifest,{"source":source,"sample_sha256":sha(dest),"encoder_sha256":CKPT_SHA,"positions":n,
                   "history":8,"sampling":"one position per unique move-sequence game; rated blitz 800-3000 Elo, August 2026",
                   "limitation":"different source period and full history vs padded training data; no proof of original-pretraining disjointness"})

def test_checkpoint(path):
    folder=OUT/"heldout"
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(key(path)+".json")
    digest=sha(path)
    if dest.exists() and json.loads(dest.read_text()).get("checkpoint_sha256")==digest:
        return str(dest)
    h=load_head(path)
    metrics,_=evaluate(h,DATA["test"])
    dump(dest,{"checkpoint":path,"checkpoint_sha256":digest,"metrics":metrics,
               "test_manifest_sha256":sha(OUT/"cache"/"test"/"manifest.json")})
    print("heldout",key(path),metrics,flush=True)
    return str(dest)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("diagnostics","matches","test"))
    p.add_argument("--root",default="results/cah-shared")
    p.add_argument("--workers",type=int,choices=range(1,6),default=5)
    a=p.parse_args()
    root=Path(a.root).resolve()
    paths=checkpoint_paths(root/"train")
    if a.stage=="diagnostics":
        prepare_probe_targets(root)
        files=parallel(paths,diagnostics,root/"cache",root,"diagnostics")
        dump(root/"diagnostics_completed.json",files)
    elif a.stage=="test":
        prepare_holdout(root)
        files=parallel([p for p in paths if Path(p).stem=="step-006400"],test_checkpoint,root/"cache",root,"test")
        dump(root/"heldout_completed.json",files)
    else:
        jobs=[(p,"official","reference") for p in paths]
        final={ (Path(p).parent.parent.parent.name,int(Path(p).parent.parent.name.split("-")[1])):p
                for p in paths if Path(p).stem=="step-006400"}
        jobs += [(final[(a,s)],final[(b,s)],"final") for s in SEEDS for a,b in itertools.combinations(KINDS,2)]
        files=parallel(jobs,tournament,root/"cache",root,"matches",workers=a.workers)
        dump(root/"matches_completed.json",files)

if __name__=="__main__":
    main()
