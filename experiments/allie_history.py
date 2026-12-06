"""Recover exact eighth board and game ID by content matching, not assumed row order.

S1.0b: align every ALLIE parquet row with raw game replay, then evaluate the
same fixed 8192 pilot positions with full eight-board history.
Ambiguous/unmatched rows are reported and block exact-history evaluation.
"""
import argparse
from collections import deque
import hashlib
import json
import struct
from pathlib import Path
import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from experiments.checkpoint_study import (
    COLS, CKPT_SHA, cfg, sha, dump, MAIA3Model,
    resolve_model_spec, resolve_checkpoint_path, tokens,
)
from experiments.allie_reference import N
from maia3.actions import get_all_moves_dict, legal_moves_to_actions
from maia3.utils import mirror_move
from maia3.dataset import tokenize_board

MOVES = get_all_moves_dict()
PILOT = np.sort(np.random.default_rng(42).choice(N,8192,replace=False))

def key(history, own, opp, target):
    return hashlib.sha256(history + struct.pack("<iii",int(own),int(opp),int(target))).digest()

def legal_key(legal):
    return hashlib.sha256(np.asarray(sorted(legal),dtype="<u2").tobytes()).digest()

def encode(board):
    b=bytearray(64)
    black=not board.turn
    for sq,p in board.piece_map().items():
        b[sq^56 if black else sq]=p.piece_type + (6 if p.color!=board.turn else 0)
    return bytes(b)

def align(source,raw,dest):
    f=pq.ParquetFile(source)
    if f.metadata.num_rows!=N:
        raise ValueError("unexpected benchmark size")
    index={}
    expected_legal=np.empty((N,32),dtype=np.uint8)
    offset=0
    for batch in f.iter_batches(batch_size=4096,columns=COLS):
        for r in batch.to_pylist():
            h=np.asarray(r["piece_ids"],dtype=np.uint8)
            if h.shape!=(7,64):
                raise ValueError("unexpected history")
            k=key(h.tobytes(),r["self_elo"],r["oppo_elo"],r["move_idx"])
            index.setdefault(k,[]).append(offset)
            expected_legal[offset]=np.frombuffer(legal_key(r["legal_idx"]),np.uint8)
            offset+=1
    if offset!=N:
        raise ValueError("incomplete row index")
    oldest=np.zeros((N,64),dtype=np.uint8)
    game=np.full(N,-1,dtype=np.int64)
    ply_index=np.full(N,-1,dtype=np.int32)
    hits=np.zeros(N,dtype=np.uint32)
    names=[]
    seen_names=set()
    candidates=0
    token_gate=0
    with raw.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            g=json.loads(line)
            gid=g["game-id"]
            if gid in seen_names:
                raise ValueError("duplicate raw game ID: "+gid)
            seen_names.add(gid)
            game_no=len(names)
            names.append(gid)
            ratings=(int(g["white-elo"]),int(g["black-elo"]))
            board=chess.Board()
            h=deque([encode(board)],maxlen=8)
            for ply,uci in enumerate(g["moves-uci"].split()):
                move=chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    raise ValueError(f"illegal raw move {gid} ply {ply}")
                if token_gate<256:
                    t=tokenize_board(board).numpy()
                    expected=np.where(t.any(axis=1),t.argmax(axis=1)+1,0).astype(np.uint8).tobytes()
                    if h[-1]!=expected:
                        raise ValueError("raw encoder differs from repository tokenizer")
                    token_gate+=1
                if len(h)==8:
                    own,opp=ratings if board.turn else ratings[::-1]
                    m=MOVES[uci if board.turn else mirror_move(uci)]
                    k=key(b"".join(list(h)[-7:]),own,opp,m)
                    possible=index.get(k)
                    if possible:
                        lk=np.frombuffer(legal_key([a[4] for a in legal_moves_to_actions(board)]),np.uint8)
                        for row in possible:
                            if not np.array_equal(lk,expected_legal[row]):
                                continue
                            candidates+=1
                            hits[row]+=1
                            if hits[row]==1:
                                oldest[row]=np.frombuffer(h[0],np.uint8)
                                game[row]=game_no
                                ply_index[row]=ply
                board.push(move)
                h.append(encode(board))
            if len(names)%2000==0:
                print("raw_games",len(names),"matched_rows",int((hits>0).sum()),flush=True)
    unique=hits==1
    # Identical observed histories may match multiple raw games: do not assign arbitrarily.
    game_names=[names[game[i]] if unique[i] else None for i in range(N)]
    game[~unique]=-1
    ply_index[~unique]=-1
    oldest[~unique]=0
    table=pa.table({"row_index":np.arange(N,dtype=np.int64),
                    "raw_game_index":game,"game_id":game_names,
                    "ply":ply_index,"matches":hits,
                    "oldest_board":pa.FixedSizeBinaryArray.from_buffers(pa.binary(64),N,[None,pa.py_buffer(oldest)])})
    table=table.replace_schema_metadata({b"allie_sha256":sha(source).encode(),
                                         b"raw_sha256":sha(raw).encode(),
                                         b"protocol":b"S1_full_history_content_alignment_v1"})
    tmp=dest.with_suffix(".tmp")
    pq.write_table(table,tmp); tmp.replace(dest)
    return {"raw_games":len(names),"exact_unique_rows":int(unique.sum()),
            "unmatched_rows":int((hits==0).sum()),"ambiguous_rows":int((hits>1).sum()),
            "candidate_matches":candidates,"tokenizer_parity_boards":token_gate,
            "pilot_unique_rows":int(unique[PILOT].sum()),"alignment_sha256":sha(dest)}

@torch.inference_mode()
def exact_pilot(source,alignment,ck,batch_size):
    align_table=pq.read_table(alignment,columns=["matches","oldest_board","game_id"])
    aligned=align_table.take(pa.array(PILOT))
    if not np.all(aligned["matches"].to_numpy()==1):
        raise ValueError("pilot alignment incomplete or ambiguous; review alignment report first")
    oldest=np.stack([np.frombuffer(x,dtype=np.uint8) for x in aligned["oldest_board"].to_pylist()])
    c=cfg()
    model=MAIA3Model(c).eval()
    raw=torch.load(ck,map_location="cpu",weights_only=True)
    model.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()},strict=True)
    fields=["nll","accuracy","top3","top5","brier","entropy","wdl_accuracy","wdl_nll"]
    totals=np.zeros((2,len(fields)),float)
    flips=0; offset=0; seen=0
    f=pq.ParquetFile(source)
    for rg in range(f.num_row_groups):
        size=f.metadata.row_group(rg).num_rows
        lo,hi=np.searchsorted(PILOT,[offset,offset+size])
        if hi>lo:
            table=f.read_row_group(rg,columns=COLS).take(pa.array(PILOT[lo:hi]-offset))
            for batch in table.to_batches(max_chunksize=batch_size):
                rows=batch.to_pylist()
                n=len(rows)
                padded=tokens(rows,"per_board_mover")
                exact=padded.clone()
                codes=torch.from_numpy(oldest[seen:seen+n].astype(np.int64))
                exact[:,:,:12]=F.one_hot(codes,13)[...,1:].float()
                own=torch.tensor([r["self_elo"] for r in rows])
                opp=torch.tensor([r["oppo_elo"] for r in rows])
                y=torch.tensor([r["move_idx"] for r in rows])
                value=torch.tensor([r["value_target"] for r in rows],dtype=torch.long)
                mask=torch.zeros(n,4352,dtype=torch.bool)
                for i,r in enumerate(rows):
                    mask[i,r["legal_idx"]]=True
                preds=[]
                for j,x in enumerate((padded,exact)):
                    full,wdl,_=model(x,own,opp)
                    logits=full.masked_fill(~mask,-torch.inf)
                    prob=logits.softmax(1)
                    top=logits.topk(5,dim=1).indices
                    correct=(top==y[:,None])&mask.gather(1,top)
                    logp=logits.log_softmax(1).masked_fill(~mask,0)
                    p=prob.gather(1,y[:,None]).squeeze(1)
                    m=torch.stack((F.cross_entropy(logits,y,reduction="none"),
                        correct[:,0],correct[:,:3].any(1),correct.any(1),
                        prob.square().sum(1)-2*p+1,-(prob*logp).sum(1),
                        wdl.argmax(1)==value,F.cross_entropy(wdl,value,reduction="none")),dim=1)
                    if not torch.isfinite(m).all():
                        raise ValueError("nonfinite official metric")
                    totals[j]+=m.double().sum(0).numpy()
                    preds.append(top[:,0])
                flips+=int((preds[0]!=preds[1]).sum())
                seen+=n
            print("paired_history_pilot",seen,"/",len(PILOT),flush=True)
        offset+=size
    if seen!=len(PILOT):
        raise ValueError("incomplete pilot")
    results={k:dict(zip(fields,(totals[j]/seen).tolist())) for j,k in enumerate(("padded","exact"))}
    return {"rows":seen,"distinct_games":len(set(aligned["game_id"].to_pylist())),
            "metrics":results,"exact_minus_padded":dict(zip(fields,((totals[1]-totals[0])/seen).tolist())),
            "perplexity":{k:float(np.exp(v["nll"])) for k,v in results.items()},
            "top1_flip_rate":flips/seen,"published_accuracy":0.554,
            "status":"paired_pilot_not_full_benchmark"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results/human-fidelity")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    root=Path(args.output).resolve()
    audit=json.loads((root/"distribution_audit.json").read_text())
    raw_info=json.loads((root/"allie_raw_schema.json").read_text())
    source=Path(audit["inputs"]["allie"]["path"])
    raw=Path(raw_info["path"])
    if sha(source)!=audit["inputs"]["allie"]["sha256"] or sha(raw)!=raw_info["sha256"]:
        raise ValueError("source hash mismatch")
    dest=root/"allie_history_alignment.parquet"
    report_path=root/"allie_history_alignment.json"
    config={"allie_sha256":sha(source),"raw_sha256":sha(raw),"protocol":"S1_full_history_content_alignment_v1"}
    if dest.exists() and report_path.exists():
        report=json.loads(report_path.read_text())
        if report["config"]!=config or report["alignment_sha256"]!=sha(dest):
            raise ValueError("existing alignment mismatch")
    else:
        report=align(source,raw,dest)
        report["config"]=config
        dump(report_path,report)
    print("alignment",json.dumps(report),flush=True)
    if report["pilot_unique_rows"]!=len(PILOT):
        raise RuntimeError("alignment gate failed; report saved, no exact-history inference")
    ck=Path(resolve_checkpoint_path(resolve_model_spec("maia3-5m")))
    if sha(ck)!=CKPT_SHA:
        raise ValueError("official checkpoint hash mismatch")
    result=exact_pilot(source,dest,ck,args.batch_size)
    result["config"]=config
    result["checkpoint_sha256"]=CKPT_SHA
    result["alignment_sha256"]=report["alignment_sha256"]
    dump(root/"reference_exact_pilot.json",result)
    print("paired_reference",json.dumps(result),flush=True)

if __name__=="__main__":
    main()
