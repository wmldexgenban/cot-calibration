"""Small decoder-only Transformer (pre-norm GPT-style) for the from-scratch
experiments. The paper's main from-scratch model is d_model=384, 6 layers,
6 heads (config ``student_large`` below). No weight tying; default PyTorch init.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    max_seq_len: int = 256


STUDENT_LARGE = dict(d_model=384, n_layers=6, n_heads=6, d_ff=1536, dropout=0.1, max_seq_len=256)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model), nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)   # NOT tied

    def forward(self, input_ids):
        b, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.token_embed(input_ids) + self.pos_embed(pos))
        for blk in self.blocks:
            x = blk(x)
        return {"logits": self.head(self.ln_f(x))}

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=24, eos_token_id=2):
        for _ in range(max_new_tokens):
            if input_ids.shape[1] >= self.cfg.max_seq_len:
                break
            logits = self.forward(input_ids[:, -self.cfg.max_seq_len:])["logits"][:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, nxt], dim=1)
            if bool((nxt == eos_token_id).all()):
                break
        return input_ids


def build_transformer(vocab_size: int, **overrides) -> Transformer:
    cfg = dict(STUDENT_LARGE)
    cfg.update(overrides)
    return Transformer(TransformerConfig(vocab_size=vocab_size, **cfg))
