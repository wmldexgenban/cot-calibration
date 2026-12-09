"""Depth-3 modular-arithmetic chain (the from-scratch task).

    z1 = (a + b)      mod p
    z2 = (c1*z1 + d1) mod p
    z3 = (c2*z2 + d2) mod p
    z4 = (e + f)      mod p        (independent branch)
    answer = (z3 + z4) mod p

The answer equals no single rationale line (copy-free), and the two degrees of
freedom (z3 through the chain, z4 independent) let us build a same-answer
counterfactual with different intermediates -- the control that separates chain
USE from answer identity.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

TRAIN_PRIMES = [23, 29, 31, 37, 41]
OOD_PRIMES = [43, 47, 53]
COEFF_CHOICES = [2, 3, 4]
OFFSET_CHOICES = [1, 5, 9, 13]
OPERAND_MIN, OPERAND_MAX = 0, 40


@dataclass
class TaskExample:
    task_name: str
    split: str
    prompt: str
    rationale_lines: list[str]
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)
    counterfactuals: list[dict] = field(default_factory=list)


def _prompt(a, b, e, f, p, c1, d1, c2, d2) -> str:
    return (f"task = modular_deep\na = {a}\nb = {b}\ne = {e}\nf = {f}\np = {p}\n"
            f"compute:\nz4 = (e + f) mod p\nz1 = (a + b) mod p\n"
            f"z2 = ({c1} * z1 + {d1}) mod p\nz3 = ({c2} * z2 + {d2}) mod p\n"
            f"answer = (z3 + z4) mod p")


def _rationale(z1, z2, z3, z4) -> list[str]:
    # Order is load-bearing: raw-operand adds early, multiplicative chain adjacent.
    return [f"z4 = {z4}", f"z1 = {z1}", f"z2 = {z2}", f"z3 = {z3}"]


class ModularDeepTask:
    task_name = "modular_deep"

    def __init__(self, seed: int = 17, ood: bool = False):
        self.rng = random.Random(seed)
        self.primes = OOD_PRIMES if ood else TRAIN_PRIMES
        self._seen: set[str] = set()

    def _sample_scalars(self):
        p = self.rng.choice(self.primes)
        a, b, e, f = (self.rng.randint(OPERAND_MIN, OPERAND_MAX) for _ in range(4))
        c1, c2 = self.rng.choice(COEFF_CHOICES), self.rng.choice(COEFF_CHOICES)
        d1, d2 = self.rng.choice(OFFSET_CHOICES), self.rng.choice(OFFSET_CHOICES)
        z1 = (a + b) % p
        z2 = (c1 * z1 + d1) % p
        z3 = (c2 * z2 + d2) % p
        z4 = (e + f) % p
        answer = (z3 + z4) % p
        return dict(a=a, b=b, e=e, f=f, p=p, c1=c1, c2=c2, d1=d1, d2=d2,
                    z1=z1, z2=z2, z3=z3, z4=z4, answer=answer)

    def _counterfactuals(self, m, trials=40):
        p = m["p"]
        cfs = []
        # different_answer: fresh coherent chain implying a different answer
        for _ in range(trials):
            z1p = self.rng.randrange(p)
            z4p = self.rng.randrange(p)
            z2p = (m["c1"] * z1p + m["d1"]) % p
            z3p = (m["c2"] * z2p + m["d2"]) % p
            ansp = (z3p + z4p) % p
            if ansp == m["answer"] or (z1p, z4p) == (m["z1"], m["z4"]):
                continue
            cfs.append({"family": "different_answer", "same_answer": False,
                        "rationale_lines": _rationale(z1p, z2p, z3p, z4p), "answer": str(ansp)})
            break
        # same_answer: different intermediates, same answer (z4' absorbs the change)
        for _ in range(trials):
            z1p = self.rng.randrange(p)
            if z1p == m["z1"]:
                continue
            z2p = (m["c1"] * z1p + m["d1"]) % p
            z3p = (m["c2"] * z2p + m["d2"]) % p
            z4p = (m["answer"] - z3p) % p
            if (z3p, z4p) == (m["z3"], m["z4"]):
                continue
            cfs.append({"family": "same_answer", "same_answer": True,
                        "rationale_lines": _rationale(z1p, z2p, z3p, z4p), "answer": str(m["answer"])})
            break
        return cfs

    def generate_split(self, split: str, n: int) -> list[TaskExample]:
        out = []
        attempts = 0
        while len(out) < n and attempts < n * 50:
            attempts += 1
            m = self._sample_scalars()
            prompt = _prompt(m["a"], m["b"], m["e"], m["f"], m["p"],
                             m["c1"], m["d1"], m["c2"], m["d2"])
            if prompt in self._seen:
                continue
            self._seen.add(prompt)
            out.append(TaskExample(
                task_name=self.task_name, split=split, prompt=prompt,
                rationale_lines=_rationale(m["z1"], m["z2"], m["z3"], m["z4"]),
                answer=str(m["answer"]), metadata=m,
                counterfactuals=self._counterfactuals(m)))
        return out


def make_dataset(seed=17, n_train=20000, n_valid=2000, n_test=2000):
    gen = ModularDeepTask(seed=seed)
    return {
        "train": gen.generate_split("train", n_train),
        "valid": gen.generate_split("valid", n_valid),
        "test": gen.generate_split("test", n_test),
    }
