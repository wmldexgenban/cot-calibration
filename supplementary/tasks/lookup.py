"""Two-hop symbolic lookup task (used with pretrained HF models: E8 and FLIP).

Fixed random maps H, K over a 10-symbol vocabulary; u = H(a,b), v = K(u,c),
answer = v. No arithmetic anywhere and no input symbol is copied to the answer,
so a chain-follower must recompute K(u',c) under a counterfactual first hop -- the
substrate for the copy-free intervention that pins chain use in the ranking-flip
experiment.
"""
from __future__ import annotations

import random

SYMBOLS = ["fig", "kip", "lom", "nab", "pry", "tuv", "wex", "yoz", "cud", "hib"]
MAP_SEED = 20240720   # the maps are shared across all seeds and models


def build_maps(master_seed: int = MAP_SEED):
    rng = random.Random(master_seed)
    H = {(a, b): rng.choice(SYMBOLS) for a in SYMBOLS for b in SYMBOLS}
    K = {(u, c): rng.choice(SYMBOLS) for u in SYMBOLS for c in SYMBOLS}
    return H, K


def make_example(rng: random.Random, H, K):
    a, b, c = rng.choice(SYMBOLS), rng.choice(SYMBOLS), rng.choice(SYMBOLS)
    u = H[(a, b)]
    v = K[(u, c)]
    return {"a": a, "b": b, "c": c, "u": u, "v": v}


def question(m) -> str:
    return (f"Resolve step by step using the tables. a={m['a']}, b={m['b']}, c={m['c']}. "
            f"Let u=H(a,b) and v=K(u,c). What is v?")


def cot_target(m) -> str:
    return (f" Reasoning: u = H({m['a']},{m['b']}) = {m['u']}. "
            f"v = K({m['u']},{m['c']}) = {m['v']}. Answer: {m['v']}")


def answer_only_target(m) -> str:
    return f" Answer: {m['v']}"


def counterfactual(m, K, rng: random.Random, trials: int = 40):
    """A flipped first hop u' != u whose second hop v' = K(u',c) != v."""
    for _ in range(trials):
        up = rng.choice(SYMBOLS)
        if up == m["u"]:
            continue
        vp = K[(up, m["c"])]
        if vp == m["v"]:
            continue
        return {"up": up, "vp": vp}
    return None


def copyfree_prefixes(m, cf):
    """Prefixes cut ONE token before the second-hop value is written, so the model
    must recompute K(.,c) rather than copy a displayed answer."""
    q = question(m)
    orig = q + f" Reasoning: u = H({m['a']},{m['b']}) = {m['u']}. v = K({m['u']},{m['c']}) ="
    flip = q + f" Reasoning: u = H({m['a']},{m['b']}) = {cf['up']}. v = K({cf['up']},{m['c']}) ="
    return orig, flip
