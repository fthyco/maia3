"""Screening pilot: real PGN games, frozen 5M features, identical legal targets."""
import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import chess
import chess.pgn
import requests
import zstandard
import torch
from torch.nn import functional as F

from maia3.actions import collate_legal_actions, legal_moves_to_actions
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.model_registry import apply_model_config, resolve_model_spec, resolve_checkpoint_path
from maia3.models import MAIA3Model
from maia3.utils import mirror_move
from experiments.verify import BaseHead, new_head, score

SOURCE = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-06.pgn.zst"
SEEDS = (42, 123, 456)
KINDS = ("BASE", "ACT", "ACT-matched", "CAH")


def sample_games(cfg, quotas):
    rng = random.Random(42)
    data = {k: [] for k in quotas}
    seen = set()
    with requests.get(SOURCE, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        with zstandard.ZstdDecompressor().stream_reader(response.raw) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8", errors="strict") as stream:
                while any(len(data[k]) < n for k, n in quotas.items()):
                    game = chess.pgn.read_game(stream)
                    if game is None:
                        raise RuntimeError("PGN exhausted before quotas")
                    h = game.headers
                    if h.get("Event") != "Rated Blitz game" or game.errors or h.get("Variant", "Standard") != "Standard":
                        continue
                    if any(h.get(c + "Title") == "BOT" for c in ("White", "Black")):
                        continue
                    if not h.get("UTCDate", "").startswith("2026.06"):
                        continue
                    try:
                        ratings = [int(h[c + "Elo"]) for c in ("White", "Black")]
                    except (ValueError, KeyError):
                        continue
                    if not all(800 <= r <= 3000 for r in ratings):
                        continue
                    moves = list(game.mainline_moves())
                    if len(moves) < 24 or game.board().fen() != chess.Board().fen():
                        continue
                    gid = hashlib.sha256(" ".join(m.uci() for m in moves).encode()).hexdigest()
                    if gid in seen:
                        continue
                    seen.add(gid)
                    x = int(gid[:8], 16) % 10
                    split = "train" if x < 6 else "val" if x < 8 else "test"
                    if len(data[split]) >= quotas[split]:
                        continue
                    eligible = list(range(8, len(moves)))
                    selected = set(rng.sample(eligible, min(4, len(eligible), quotas[split] - len(data[split]))))
                    board = game.board()
                    history = deque([tokenize_board(board)], maxlen=cfg.history)
                    for ply, move in enumerate(moves):
                        if ply in selected:
                            actions = legal_moves_to_actions(board)
                            label = move.uci() if board.turn else mirror_move(move.uci())
                            target = next(i for i, a in enumerate(actions) if a[3] == label)
                            elo, opp = ratings if board.turn else ratings[::-1]
                            tokens = get_historical_tokens(history, cfg, 0., 0., 0., 0.)
                            data[split].append((tokens, elo, opp, actions, target, gid, ply))
                        board.push(move)
                        history.append(tokenize_board(board))
                    if len(seen) % 1000 == 0:
                        print("sample", {k: len(v) for k, v in data.items()}, flush=True)
    return data


def cache(model, rows, batch_size=64):
    features = []
    def capture(m, i, o):
        features.append(o.detach().cpu())
    hook = model.transformer.register_forward_hook(capture)
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            model(torch.stack([r[0] for r in chunk]), torch.tensor([r[1] for r in chunk]), torch.tensor([r[2] for r in chunk]))
    hook.remove()
    actions = collate_legal_actions([r[3] for r in rows])
    return torch.cat(features), actions, torch.tensor([r[4] for r in rows]), [r[5] for r in rows]


def batch(ds, ids):
    features, actions, labels, _ = ds
    a = {k: v[ids] for k, v in actions.items()}
    # Trim padding to the current batch.
    n = int(a["legal_counts"].max())
    a = {k: v[:, :n] if v.ndim == 2 else v for k, v in a.items()}
    return features[ids], a, labels[ids]


@torch.no_grad()
def evaluate(head, ds):
    head.eval()
    per = []
    for start in range(0, len(ds[2]), 128):
        ids = torch.arange(start, min(start + 128, len(ds[2])))
        b, a, y = batch(ds, ids)
        logits = score(head, b, a)
        probs = logits.softmax(-1)
        p = probs.gather(1, y[:, None]).squeeze(1)
        nll = F.cross_entropy(logits, y, reduction="none")
        top = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
        per.extend(zip(nll.tolist(), (top[:, 0] == y).int().tolist(), (top == y[:, None]).any(1).int().tolist(), (probs.square().sum(1) - 2*p + 1).tolist()))
    t = torch.tensor(per, dtype=torch.float64)
    return dict(zip(("nll", "accuracy", "top3", "brier"), t.mean(0).tolist())), per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=4000)
    p.add_argument("--val", type=int, default=1000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--output", default="results/pilot")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = SimpleNamespace()
    spec = resolve_model_spec("maia3-5m")
    apply_model_config(cfg, spec)
    checkpoint = resolve_checkpoint_path(spec)
    sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    assert sha == "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f", "checkpoint differs from P0"
    raw = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = MAIA3Model(cfg).eval()
    model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in raw.get("model_state_dict", raw).items()}, strict=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = sample_games(cfg, {"train": args.train, "val": args.val, "test": args.test})
    manifest = {k: [{"game_hash": r[5], "ply": r[6], "elo": r[1], "opponent_elo": r[2], "target": r[3][r[4]][3]} for r in v] for k, v in rows.items()}
    (out / "sample.json").write_text(json.dumps(manifest))
    assert all(not ({r[5] for r in rows[a]} & {r[5] for r in rows[b]}) for a,b in (("train","val"),("train","test"),("val","test")))
    datasets = {k: cache(model, v) for k, v in rows.items()}
    del rows
    reference = BaseHead(cfg.dim_vit, cfg.head_hid_dim)
    for name in ("proj_sq_from", "proj_sq_to", "promo_bias_proj"):
        getattr(reference, name).load_state_dict(getattr(model, name).state_dict())
    result = {"source": SOURCE, "checkpoint_sha256": sha, "sizes": {k: len(v[2]) for k,v in datasets.items()}, "sample_sha256": hashlib.sha256((out / "sample.json").read_bytes()).hexdigest(), "steps": args.steps, "batch": 64, "seeds": list(SEEDS), "runs": []}
    predictions = []
    def save():
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
        (out / "test_per_position.json").write_text(json.dumps(predictions))
    metrics, per = evaluate(reference, datasets["test"])
    result["official_reference"] = metrics
    predictions.append({"model": "official", "seed": None, "metrics": per})
    save()
    for seed in SEEDS:
        generator = torch.Generator().manual_seed(seed)
        batches = [torch.randint(len(datasets["train"][2]), (64,), generator=generator) for _ in range(args.steps)]
        for kind in KINDS:
            torch.manual_seed(seed)
            head = new_head(kind, cfg)
            opt = torch.optim.AdamW(head.parameters(), lr=0.001)
            curve = []
            t0 = time.perf_counter()
            for step, ids in enumerate(batches, 1):
                head.train()
                b,a,y = batch(datasets["train"], ids)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(score(head,b,a), y)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                if step in (1, 25, 50, 100, args.steps):
                    m,_ = evaluate(head, datasets["val"])
                    curve.append({"step": step, **m})
            elapsed = time.perf_counter()-t0
            metrics, per = evaluate(head, datasets["test"])
            run = {"model":kind, "seed":seed, "parameters":sum(p.numel() for p in head.parameters()), "elapsed_train_and_validation_seconds":elapsed, "validation_curve":curve, "test":metrics}
            result["runs"].append(run)
            predictions.append({"model":kind, "seed":seed, "metrics":per})
            print(json.dumps(run), flush=True)
            save()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
