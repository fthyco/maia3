"""CAH-centered controls; production architecture untouched."""
import torch
from torch import nn
from torch.nn import functional as F
from maia3.action_head import CFActPolicyHead
from maia3.action_head_cah import CFCahPolicyHead
from experiments.verify import BaseHead


class ContextControl(CFCahPolicyHead):
    """Exactly matched parameters: change only which tokens query/are retrieved."""
    def __init__(self, d, heads, mode):
        super().__init__(d, num_heads=heads, dropout=0.)
        self.mode = mode

    def forward(self, b, src, dst, promo, mask):
        m = self.constructor(b, src, dst, promo)
        a = self.cross_attention
        n,l,d = m.shape
        def split(x):
            return x.reshape(n, -1, a.num_heads, a.head_dim).transpose(1,2)
        # GLOBAL: one board-conditioned query shared by every move.
        # SAH: independent action queries retrieve other legal actions.
        if self.mode == "GLOBAL":
            q = split(a.q_proj(a.ln_q(b.mean(1, keepdim=True))))
            k, v = split(a.k_proj(b)), split(a.v_proj(b))
            z = F.scaled_dot_product_attention(q,k,v)
            z = z.transpose(1,2).reshape(n,1,d).expand(-1,l,-1)
        elif self.mode == "SAH":
            q = split(a.q_proj(a.ln_q(m)))
            k, v = split(a.k_proj(m)), split(a.v_proj(m))
            safe = mask.clone()
            safe[~mask.any(1),0] = True
            z = F.scaled_dot_product_attention(q,k,v,attn_mask=safe[:,None,None,:])
            z = z.transpose(1,2).reshape(n,l,d)
        else:
            raise ValueError(self.mode)
        u = m + a.out_proj(z)
        c = (u + a.ffn(a.ln_ffn(u))).masked_fill(~mask[...,None],0.)
        logits = self.fc2(self.act(self.fc1(self.ln(c)))).squeeze(-1).masked_fill(~mask,-torch.inf)
        safe = torch.where(mask.any(1,keepdim=True),logits,0.)
        probs = torch.where(mask.any(1,keepdim=True),safe.softmax(-1),0.)
        return logits,probs,m


class LocalFFN(CFActPolicyHead):
    """Action-local residual FFN, width matched to CAH; no contextual retrieval."""
    def __init__(self,d,width):
        super().__init__(d)
        self.norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Linear(width,d))

    def forward(self,b,src,dst,promo,mask):
        m = self.constructor(b,src,dst,promo)
        c = m + self.ffn(self.norm(m))
        logits = self.fc2(self.act(self.fc1(self.ln(c)))).squeeze(-1).masked_fill(~mask,-torch.inf)
        safe = torch.where(mask.any(1,keepdim=True),logits,0.)
        probs = torch.where(mask.any(1,keepdim=True),safe.softmax(-1),0.)
        return logits,probs,m


def count(m):
    return sum(p.numel() for p in m.parameters())


KINDS = ("BASE", "LOCAL-FFN", "GLOBAL", "SAH", "CAH", "CAH-attention-only")


def make_head(kind,cfg):
    d,h=cfg.dim_vit,cfg.head_hid_dim
    if kind=="BASE":
        return BaseHead(d,h)
    if kind in ("GLOBAL","SAH"):
        return ContextControl(d,cfg.num_heads,kind)
    if kind=="LOCAL-FFN":
        target=count(CFCahPolicyHead(d,num_heads=cfg.num_heads))
        width=1+round((target-count(LocalFFN(d,1)))/(2*d+1))
        return LocalFFN(d,width)
    if kind in ("CAH","CAH-attention-only"):
        model=CFCahPolicyHead(d,num_heads=cfg.num_heads,dropout=0.)
        if kind=="CAH-attention-only":
            model.cross_attention.ffn=Zero()
            model.cross_attention.ln_ffn=nn.Identity()
        return model
    raise ValueError(kind)


class Zero(nn.Module):
    def forward(self,x):
        return torch.zeros_like(x)
