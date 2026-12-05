"""Shared Parquet cache and checkpoint training (frozen Maia3-5M).
First run prepare; then run pilot. No hosted runner or new virtualenv.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F
from experiments.cah_controls import KINDS, make_head
from experiments.verify import score
from maia3.actions import legal_moves_to_actions
from maia3.utils import get_all_possible_moves
from maia3.models import MAIA3Model
from maia3.model_registry import apply_model_config, resolve_model_spec, resolve_checkpoint_path

REPO = "mcmcmcmc/maia3-training-data"
FILES = {"train": "lichess_parquet/train_2025-07_precomputed.parquet",
         "val": "valid_2019-01_history_7_precomputed.parquet"}
SIZES = {"train": 100000, "val": 5000}
SEEDS = (42, 123, 456)
SCHEDULE = (0, 100, 200, 400, 800, 1600, 3200, 4800, 6400)
CKPT_SHA = "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f"
VOCAB = get_all_possible_moves()
COLS = ["piece_ids", "castling", "ep_square", "move_idx", "legal_idx", "self_elo", "oppo_elo", "value_target"]
DATA = None

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for x in iter(lambda: f.read(2**20), b""):
            h.update(x)
    return h.hexdigest()

def dump(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)

def cfg():
    c = SimpleNamespace()
    apply_model_config(c, resolve_model_spec("maia3-5m"))
    return c

def mirror_codes(x):
    x = np.asarray(x)
    return np.where(x == 0, 0, (x - 1 + 6) % 12 + 1)[..., np.arange(64) ^ 56]

def history_orientation(rows):
    # Empirically distinguish per-board mover orientation from fixed latest-mover orientation.
    votes = [0, 0]
    for row in rows:
        x = np.asarray(row["piece_ids"], dtype=np.int16)
        if x.shape != (7, 64) or x.min() < 0 or x.max() > 12:
            raise ValueError("unexpected history shape or piece codes")
        a, b = x[:-1], x[1:]
        fixed = (a != b).sum(-1)
        own = (mirror_codes(a) != b).sum(-1)
        votes[0] += int(((fixed >= 2) & (fixed <= 4) & (own > 4)).sum())
        votes[1] += int(((own >= 2) & (own <= 4) & (fixed > 4)).sum())
    winner = int(np.argmax(votes))
    if votes[winner] < 50 or votes[winner] < 10 * max(1, votes[1-winner]):
        raise ValueError(f"ambiguous historical orientation: {votes}")
    return ("fixed_latest_mover" if winner == 0 else "per_board_mover"), votes

def check_legal(row):
    # Check current-board orientation and vocabulary without assuming a castling bit layout.
    board = chess.Board(None)
    board.turn = chess.WHITE
    for sq, p in enumerate(row["piece_ids"][-1]):
        if p:
            board.set_piece_at(sq, chess.Piece((p-1)%6+1, p<=6))
    ep = int(row["ep_square"][-1])
    board.ep_square = None if ep < 0 else ep
    if board.ep_square is not None and not 0 <= board.ep_square < 64:
        raise ValueError("invalid ep square")
    expected = set(row["legal_idx"])
    # Enumerate possible rights on the four standard rook squares. Exact legal set is the gate.
    corners = (chess.A1, chess.H1, chess.A8, chess.H8)
    for rights in range(16):
        board.castling_rights = sum(chess.BB_SQUARES[sq] for i,sq in enumerate(corners) if rights & (1<<i))
        if not board.is_valid():
            continue
        if {a[4] for a in legal_moves_to_actions(board)} == expected:
            return
    raise ValueError("Parquet legal indices disagree with reconstructed board; stop before training")

def tokens(rows, orientation):
    x = np.asarray([r["piece_ids"] for r in rows], dtype=np.int16)
    if x.shape != (len(rows), 7, 64) or x.min() < 0 or x.max() > 12:
        raise ValueError("unexpected piece encoding")
    if orientation == "fixed_latest_mover":
        x[:, 1::2, :] = mirror_codes(x[:, 1::2, :])
    # Existing inference expects 8 boards, independently oriented by each board's mover.
    # Approximate unavailable oldest board with the earliest available board, matching padding convention.
    x = np.concatenate([x[:, :1, :], x], axis=1)
    t = F.one_hot(torch.from_numpy(x.astype(np.int64)), 13)[...,1:]
    t = t.permute(0,2,1,3).reshape(len(rows),64,96).float()
    return torch.cat([t, torch.zeros(len(rows),64,1)], dim=-1)

def sample_parquet(source, dest, n, seed):
    import pyarrow as pa
    import pyarrow.parquet as pq
    f = pq.ParquetFile(source)
    if not set(COLS).issubset(f.schema_arrow.names):
        raise ValueError("unexpected parquet schema")
    if (f.schema_arrow.metadata or {}).get(b"maia3_history") != b"7":
        raise ValueError("unexpected history metadata")
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(f.metadata.num_rows, size=n, replace=False))
    offset = 0
    with pq.ParquetWriter(dest, pa.schema([f.schema_arrow.field(c) for c in COLS], metadata=f.schema_arrow.metadata)) as w:
        for i in range(f.num_row_groups):
            size = f.metadata.row_group(i).num_rows
            a,b = np.searchsorted(ids, [offset,offset+size])
            if b > a:
                t = f.read_row_group(i, columns=COLS)
                w.write_table(t.take(pa.array(ids[a:b]-offset)).replace_schema_metadata(f.schema_arrow.metadata))
            offset += size
    return hashlib.sha256(ids.tobytes()).hexdigest()

def prepare(root):
    import pyarrow.parquet as pq
    import shutil
    from huggingface_hub import HfApi, hf_hub_download
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 9 * 1024**3:
        raise RuntimeError("At least 9 GiB free required for FP32 feature cache and samples; allow extra HF download storage")
    if (root/"manifest.json").exists():
        raise RuntimeError("cache exists; use pilot or choose a new cache directory")
    revision = HfApi().dataset_info(REPO).sha
    spec = resolve_model_spec("maia3-5m")
    checkpoint = Path(resolve_checkpoint_path(spec))
    if sha(checkpoint) != CKPT_SHA:
        raise ValueError("official checkpoint checksum mismatch")
    c = cfg()
    model = MAIA3Model(c).eval()
    raw = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict({k.replace("smolgen","gab"):v for k,v in raw.get("model_state_dict",raw).items()}, strict=True)
    manifest = {"dataset": REPO, "revision": revision, "encoder_sha256": CKPT_SHA,
                "history": "7 stored, left-pad to 8; approximate oldest history", "splits": {},
                "test_status": "not accessed; independent test required later"}
    orientation = None
    # Validate both split encodings before the long feature extraction.
    gated = {}
    for split, name in FILES.items():
        folder = root/split
        folder.mkdir(exist_ok=True)
        source = hf_hub_download(REPO, name, repo_type="dataset", revision=revision)
        dest = folder/"sample.parquet"
        ids_hash = sample_parquet(source, dest, SIZES[split], 42)
        f = pq.ParquetFile(dest)
        rows = next(f.iter_batches(batch_size=256)).to_pylist()
        orient, votes = history_orientation(rows)
        if orientation is not None and orient != orientation:
            raise ValueError("different orientation across splits")
        orientation = orient
        for r in rows:
            check_legal(r)
        print("encoding_gate", split, orient, votes, len(rows), "legal masks checked", flush=True)
        gated[split] = (name, ids_hash, votes)
    for split, (name, ids_hash, votes) in gated.items():
        folder = root/split
        dest = folder/"sample.parquet"
        f = pq.ParquetFile(dest)
        # Store compact action indices and FP32 features on disk; no /dev/shm allocation.
        n = SIZES[split]
        arrays = {"features": np.lib.format.open_memmap(folder/"features.npy", mode="w+", dtype="float32", shape=(n,64,c.dim_vit)),
                  "vocab_idx": np.lib.format.open_memmap(folder/"vocab_idx.npy", mode="w+", dtype="int16", shape=(n,256)),
                  "labels": np.lib.format.open_memmap(folder/"labels.npy", mode="w+", dtype="int64", shape=(n,)),
                  "legal_counts": np.lib.format.open_memmap(folder/"legal_counts.npy", mode="w+", dtype="int64", shape=(n,))}
        captured = []
        hook = model.transformer.register_forward_hook(lambda m,i,o: captured.append(o.detach().cpu()))
        offset = 0
        try:
            with torch.inference_mode():
                for rb in f.iter_batches(batch_size=64):
                    rows = rb.to_pylist()
                    for i,r in enumerate(rows, offset):
                        legal = list(map(int,r["legal_idx"]))
                        if not 1 <= len(legal) <= 256 or len(set(legal)) != len(legal) or min(legal)<0 or max(legal)>=4352 or r["move_idx"] not in legal:
                            raise ValueError(f"bad action row {i}")
                        arrays["vocab_idx"][i] = -1
                        arrays["vocab_idx"][i,:len(legal)] = legal
                        arrays["labels"][i] = legal.index(r["move_idx"])
                        arrays["legal_counts"][i] = len(legal)
                    model(tokens(rows,orientation), torch.tensor([r["self_elo"] for r in rows]), torch.tensor([r["oppo_elo"] for r in rows]))
                    arrays["features"][offset:offset+len(rows)] = captured.pop().numpy()
                    offset += len(rows)
                    if offset % 4096 == 0 or offset == n:
                        print("cache", split, offset, "/", n, flush=True)
            assert offset == n
        finally:
            hook.remove()
        for a in arrays.values():
            a.flush()
        manifest["splits"][split] = {"source": name, "rows":n, "sample_ids_hash":ids_hash,
                                      "sample_sha256":sha(dest), "orientation":orientation,
                                      "orientation_votes":votes, "legal_gate_rows":256}
    dump(root/"manifest.json",manifest)

def open_cache(root):
    ds = {}
    for k in FILES:
        folder = root/k
        ds[k] = {name:np.load(folder/(name+".npy"),mmap_mode="r")
                 for name in ("features","vocab_idx","labels","legal_counts")}
    return ds

LUT = np.zeros((4353,3),dtype=np.int64)
for i,m in enumerate(VOCAB):
    LUT[i+1] = (chess.parse_square(m[:2]),chess.parse_square(m[2:4])," qrbn".index(m[4:]) if len(m)==5 else 0)

def batch(ds,ids):
    ids = np.asarray(ids)
    counts = ds["legal_counts"][ids]
    v = ds["vocab_idx"][ids,:int(counts.max())].astype(np.int64)
    a = LUT[v+1]
    actions = {"src_sq":torch.from_numpy(a[:,:,0]),"dst_sq":torch.from_numpy(a[:,:,1]),
               "promo_type":torch.from_numpy(a[:,:,2]),"action_mask":torch.from_numpy(v>=0),
               "vocab_idx":torch.from_numpy(v),"legal_counts":torch.from_numpy(counts)}
    return torch.from_numpy(ds["features"][ids]),actions,torch.from_numpy(ds["labels"][ids])

@torch.no_grad()
def evaluate(head,ds):
    head.eval()
    total = torch.zeros(4,dtype=torch.float64)
    n = len(ds["labels"])
    for start in range(0,n,128):
        b,a,y = batch(ds,np.arange(start,min(start+128,n)))
        logits = score(head,b,a)
        probs = logits.softmax(-1)
        p = probs.gather(1,y[:,None]).squeeze(1)
        top = logits.topk(min(3,logits.shape[-1]),dim=-1).indices
        total += torch.stack((F.cross_entropy(logits,y,reduction="none").double().sum(),
                             (top[:,0]==y).double().sum(),
                             ((top==y[:,None]) & a["action_mask"].gather(1,top)).any(1).double().sum(),
                             (probs.square().sum(1)-2*p+1).double().sum()))
    return dict(zip(("nll","accuracy","top3","brier"),(total/n).tolist())),None

def init_worker(root):
    global DATA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DATA = open_cache(Path(root))

def train_one(task):
    root, out, kind, seed, lr, steps = task
    root,out = Path(root),Path(out)
    run = out/kind/f"seed-{seed}"/f"lr-{lr:g}"
    run.mkdir(parents=True, exist_ok=True)
    schedule = np.load(out/f"batches-{seed}.npy", mmap_mode="r")
    config = {"architecture":kind, "seed":seed, "lr":lr, "steps":steps, "batch_size":64,
              "optimizer":"AdamW", "betas":[.9,.999], "eps":1e-8, "weight_decay":.01,
              "clip_grad_norm":3.5, "precision":"float32", "scheduler":"constant",
              "manifest_sha256":sha(root/"manifest.json"), "batch_schedule_sha256":sha(out/f"batches-{seed}.npy"),
              "model_config":vars(cfg()), "torch_version":str(torch.__version__)}
    torch.manual_seed(seed)
    head = make_head(kind,cfg())
    # Align structurally identical action-head parameters, including CAH controls.
    torch.manual_seed(seed)
    common = make_head("CAH",cfg()).state_dict()
    state = head.state_dict()
    head.load_state_dict({k:common[k].clone() if k in common and common[k].shape==v.shape else v for k,v in state.items()})
    opt = torch.optim.AdamW(head.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    checkpoints = sorted({s for s in SCHEDULE if s<=steps}|{steps})
    start = 0
    existing = sorted(run.glob("step-*.pt"))
    if existing:
        ck = torch.load(existing[-1],map_location="cpu",weights_only=True)
        if ck["config"] != config:
            raise ValueError("resume config mismatch")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        start = ck["step"]
    else:
        dump(run/"config.json",config)
    def record(step, loss=None, grad=None):
        val,_ = evaluate(head,DATA["val"])
        metrics = {"step":step, "val":val, "training_loss":loss, "gradient_norm":grad,
                   "parameter_count":sum(p.numel() for p in head.parameters())}
        dest = run/f"step-{step:06d}.pt"
        temp = dest.with_suffix(".tmp")
        torch.save({"step":step,"head":head.state_dict(),"optimizer":opt.state_dict(),
                    "rng":torch.get_rng_state(),"config":config,"metrics":metrics},temp)
        temp.replace(dest)
        dump(dest.with_suffix(".json"),metrics)
        print("checkpoint", kind, seed, lr, step, json.dumps(val),flush=True)
    if not existing:
        record(0)
    for step in range(start+1,steps+1):
        head.train()
        ids = torch.from_numpy(schedule[step-1].copy())
        b,a,y = batch(DATA["train"],ids)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(score(head,b,a),y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(),3.5,error_if_nonfinite=True)
        opt.step()
        if step in checkpoints:
            record(step,float(loss.detach()),float(grad))
    final = json.loads((run/f"step-{steps:06d}.json").read_text())
    return {"model":kind,"seed":seed,"lr":lr,"step":steps,"path":str(run),"final_validation":final["val"]}

def launch(root,out,stage,lr):
    manifest = json.loads((root/"manifest.json").read_text())
    for split in FILES:
        if sha(root/split/"sample.parquet") != manifest["splits"][split]["sample_sha256"]:
            raise ValueError("sample hash mismatch: "+split)
    out.mkdir(parents=True,exist_ok=True)
    steps = 800 if stage=="pilot" else 6400
    seeds = (42,) if stage=="pilot" else SEEDS
    rates = (1e-4,3e-4) if stage=="pilot" else (lr,)
    for seed in seeds:
        # Prefix identical across pilot/main. Explicitly materialize schedule only once.
        g = torch.Generator().manual_seed(seed)
        expected = torch.randint(manifest["splits"]["train"]["rows"], (6400,64), generator=g).numpy()
        path = out/f"batches-{seed}.npy"
        if path.exists():
            if not np.array_equal(np.load(path),expected):
                raise ValueError("batch schedule mismatch")
        else:
            np.save(path,expected)
    jobs = [(str(root),str(out),k,s,r,steps) for s in seeds for k in KINDS for r in rates]
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context("spawn"),initializer=init_worker,initargs=(str(root),)) as pool:
        futures = [pool.submit(train_one,j) for j in jobs]
        results = [f.result() for f in as_completed(futures)]
    dump(out/"completed.json",results)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","pilot","train"))
    p.add_argument("--cache",default="results/cah-shared/cache")
    p.add_argument("--output",default=None)
    p.add_argument("--lr",type=float,default=3e-4,choices=(1e-4,3e-4))
    a = p.parse_args()
    torch.set_num_threads(1)
    root = Path(a.cache).resolve()
    if a.stage=="prepare":
        prepare(root)
    else:
        launch(root,Path(a.output or ("results/cah-shared/"+a.stage)).resolve(),a.stage,a.lr)

if __name__=="__main__":
    main()
