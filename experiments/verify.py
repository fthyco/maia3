"""P0 gate. Released checkpoint parity + synthetic memorization, NOT human accuracy."""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import chess
import torch
from torch import nn
from torch.nn import functional as F

from maia3.actions import collate_legal_actions, legal_moves_to_actions, get_all_moves_dict
from maia3.action_head import CFActPolicyHead
from maia3.action_head_cah import CFCahPolicyHead
from maia3.dataset import tokenize_board, get_historical_tokens, get_legal_moves_mask
from maia3.model_registry import apply_model_config, resolve_model_spec, resolve_checkpoint_path
from maia3.models import MAIA3Model
from maia3.models_cf_act import MAIA3ActModel
from maia3.models_cf_cah import MAIA3CahModel


class BaseHead(nn.Module):
    """Original bilinear policy equation on cached final square features."""
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.proj_sq_from = nn.Linear(d, h, bias=False)
        self.proj_sq_to = nn.Linear(d, h, bias=False)
        self.promo_bias_proj = nn.Linear(h, 4, bias=False)

    def forward(self, b, actions):
        s = self.proj_sq_from(b)
        t = self.proj_sq_to(b)
        src, dst = actions["src_sq"], actions["dst_sq"]
        u = s.gather(1, src[..., None].expand(-1, -1, self.h))
        v = t.gather(1, dst[..., None].expand(-1, -1, self.h))
        logits = (u * v).sum(-1) / math.sqrt(self.h)
        promo = actions["promo_type"]
        bonus = self.promo_bias_proj(v).gather(-1, (promo - 1).clamp_min(0)[..., None]).squeeze(-1)
        logits = logits + torch.where(promo > 0, bonus * math.sqrt(self.h), 0.0)
        return logits.masked_fill(~actions["action_mask"], -torch.inf)


def new_head(kind, cfg):
    d, h = cfg.dim_vit, cfg.head_hid_dim
    if kind == "BASE":
        return BaseHead(d, h)
    if kind == "ACT":
        return CFActPolicyHead(d)
    if kind == "CAH":
        return CFCahPolicyHead(d, num_heads=cfg.num_heads, dropout=0.)
    if kind == "ACT-matched":
        count = lambda m: sum(p.numel() for p in m.parameters())
        target = count(CFCahPolicyHead(d, num_heads=cfg.num_heads))
        base = count(CFActPolicyHead(d, mlp_dim=1))
        width = max(1, 1 + round((target - base) / (d + 2)))
        return CFActPolicyHead(d, mlp_dim=width)
    raise ValueError(kind)


def score(head, features, a):
    if isinstance(head, BaseHead):
        return head(features, a)
    return head(features, a["src_sq"], a["dst_sq"], a["promo_type"], a["action_mask"])[0]


def positions(cfg):
    rng = random.Random(42)
    boards, tokens, labels = [], [], []
    for _ in range(3):
        board = chess.Board()
        history = deque([tokenize_board(board)], maxlen=cfg.history)
        for ply in range(20):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            if ply >= 8 and ply % 2 == 0 or ply >= 9 and ply % 2 == 1:
                actions = legal_moves_to_actions(board)
                oriented = move.uci() if board.turn else chess.square_name(chess.square_mirror(move.from_square)) + chess.square_name(chess.square_mirror(move.to_square)) + (chess.piece_symbol(move.promotion) if move.promotion else "")
                labels.append(next(i for i, a in enumerate(actions) if a[3] == oriented))
                boards.append(board.copy())
                tokens.append(get_historical_tokens(history, cfg, 0., 0., 0., 0.))
            board.push(move)
            history.append(tokenize_board(board))
    return boards, torch.stack(tokens), torch.tensor(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", default="results/p0.json")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = SimpleNamespace()
    spec = resolve_model_spec("maia3-5m")
    apply_model_config(cfg, spec)
    checkpoint = args.checkpoint or resolve_checkpoint_path(spec)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = raw["model_state_dict"] if "model_state_dict" in raw else raw
    state = {k.replace("smolgen", "gab"): v for k, v in state.items()}
    baseline = MAIA3Model(cfg).eval()
    baseline.load_state_dict(state, strict=True)
    act, cah = MAIA3ActModel(cfg).eval(), MAIA3CahModel(cfg).eval()
    transfers = [m.load_baseline_checkpoint(checkpoint, strict=True) for m in (act, cah)]
    boards, tokens, labels = positions(cfg)
    a = collate_legal_actions([legal_moves_to_actions(b) for b in boards])
    elo = torch.full((len(boards),), 1500)
    masks = torch.stack([get_legal_moves_mask(b, get_all_moves_dict()) for b in boards])
    reconstructed = torch.zeros_like(masks)
    rows, cols = a["action_mask"].nonzero(as_tuple=True)
    reconstructed[rows, a["vocab_idx"][rows, cols]] = True
    assert torch.equal(masks, reconstructed), "vocabulary mismatch"
    captured = []
    hook = baseline.transformer.register_forward_hook(lambda m, i, o: captured.append(o.detach()))
    with torch.no_grad():
        official, wdl, ponder = baseline(tokens, elo, elo)
        hook.remove()
        features = captured[0]
        parity = {}
        for name, model in (("ACT", act), ("CAH", cah)):
            b, v, p = model.encode_board(tokens, elo, elo)
            for key, x, y in (("encoder", b, features), ("wdl", v, wdl), ("ponder", p, ponder)):
                torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
                parity[name + "_" + key] = (x-y).abs().max().item()
        base_head = BaseHead(cfg.dim_vit, cfg.head_hid_dim)
        for name in ("proj_sq_from", "proj_sq_to", "promo_bias_proj"):
            getattr(base_head, name).load_state_dict(getattr(baseline, name).state_dict())
        cached = score(base_head, features, a)
        target = official.gather(1, a["vocab_idx"].clamp_min(0))
        torch.testing.assert_close(cached[a["action_mask"]], target[a["action_mask"]], atol=2e-5, rtol=1e-5)
        parity["cached_base_logits"] = (cached[a["action_mask"]] - target[a["action_mask"]]).abs().max().item()

    smoke = {}
    for kind in ("BASE", "ACT", "ACT-matched", "CAH"):
        torch.manual_seed(42)
        head = new_head(kind, cfg)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        losses = []
        for step in range(41):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(score(head, features, a), labels)
            assert torch.isfinite(loss)
            losses.append(float(loss.detach()))
            if step == 40:
                break
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
            opt.step()
        assert losses[-1] < losses[0], f"{kind} failed synthetic learnability smoke"
        smoke[kind] = {"parameters": sum(p.numel() for p in head.parameters()), "initial_loss": losses[0], "final_loss": losses[-1], "losses": losses}
    result = {"status": "passed", "checkpoint_sha256": digest, "torch": torch.__version__, "positions": len(boards), "parity_max_abs": parity, "transfers": transfers, "synthetic_only": True, "smoke": smoke}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
