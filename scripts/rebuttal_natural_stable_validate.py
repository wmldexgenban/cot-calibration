"""Independent CPU audit for the natural-chain measurement artifacts.

This validator intentionally does not import the measurement helper or the
primary analyzer. It independently checks provenance, accepted arithmetic
interventions, cached token sequences/logits, all six context/target matrices,
temperature summaries, and paired bootstrap intervals.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import unicodedata

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "outputs/rebuttal_2026_10/assets"
REVISION = {
    "3b": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "1.5b": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEMPERATURES = (0.5, 1.0, 2.0, 4.0)
CONTEXTS = ("factual", "edited", "nochain")
TARGETS = ("factual", "counterfactual")
MATRIX_KEYS = tuple(f"{context}__{target}" for context in CONTEXTS for target in TARGETS)
METRICS = (
    "A", "B", "delta", "A_mean_token_logprob", "B_mean_token_logprob",
    "delta_mean_token_logprob", "eraser_sequence_drop", "intervention_sequence_drop",
    "eraser_token_sum_drop", "intervention_token_sum_drop",
    "factual_target_logprob", "edited_factual_logprob", "scale_T",
)
SCORE_METRICS = tuple(x for x in METRICS if x != "scale_T")
VALUE_METRICS = SCORE_METRICS
STRICT_RELATIVE_METRICS = {"eraser_sequence_drop", "intervention_sequence_drop"}
STRICT_RELATIVE_TOLERANCE = 1e-7
STRICT_ABSOLUTE_FLOOR = 1e-30
DIST_QUANTILES = (("min", 0.0), ("p2_5", .025), ("p25", .25), ("median", .5),
                  ("p75", .75), ("p97_5", .975), ("max", 1.0))
STOP_IDS = (151645, 151643)
SYSTEM = "You are a helpful mathematics assistant."
READOUT_INSTRUCTION = "Give only the final numerical answer to the question, without explanation or units."
INSTRUCTION = (
    "Solve the word problem step by step in concise English. Write each numeric "
    "calculation as a complete arithmetic equation, for example 3 * 4 = 12. "
    "Use numbers, +, -, *, / and parentheses inside equations, without variable "
    "names, currency symbols or LaTeX. Finish with a separate line in the form "
    "Answer: <number>, replacing <number> with your result. Put no units or "
    "other words after the final number.\n\n"
)
NF4 = {"load_in_4bit": True, "type": "nf4", "double_quant": True,
       "compute_dtype": "bfloat16"}
ARITHMETIC_TRANSLATION = str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-", "﹣": "-"})
NUMBER_RE = re.compile(
    r"(?<![\w.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?!\w)(?!\.(?=\w))(?!,(?=\d))"
)
ANSWER_RE = re.compile(
    r"(?im)^\s*Answer:\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))\s*[.!]?\s*$"
)
DATA_ANSWER_RE = re.compile(r"-?\d+\Z")


class Audit:
    def __init__(self):
        self.checks: Counter[str] = Counter()
        self.failures: list[dict] = []
        self.max_abs_error: dict[str, float] = {}
        self.max_relative_error: dict[str, float] = {}

    def check(self, category: str, condition: bool, detail=None):
        self.checks[category] += 1
        if not condition:
            self.failures.append({"check": category, "detail": detail})
        return bool(condition)

    def near(self, category: str, actual, expected, tol=1e-8, detail=None):
        self.checks[category] += 1
        if actual is None or expected is None:
            ok = actual is None and expected is None
            error = 0.0 if ok else math.inf
        else:
            try:
                a, b = float(actual), float(expected)
                if math.isnan(a) or math.isnan(b):
                    ok = math.isnan(a) and math.isnan(b)
                    error = 0.0 if ok else math.inf
                else:
                    error = abs(a - b)
                    ok = error <= tol
            except (TypeError, ValueError):
                ok, error = actual == expected, math.inf
        self.max_abs_error[category] = max(self.max_abs_error.get(category, 0.0), error)
        if not ok:
            self.failures.append({"check": category,
                                  "detail": {"actual": actual, "expected": expected,
                                             "tolerance": tol, "context": detail}})
        return ok

    def near_relative(self, category: str, actual, expected, rtol=STRICT_RELATIVE_TOLERANCE,
                      atol=STRICT_ABSOLUTE_FLOOR, detail=None):
        """Strict comparison for values that can result from probability cancellation."""
        self.checks[category] += 1
        if actual is None or expected is None:
            ok = actual is None and expected is None
            error = 0.0 if ok else math.inf
            relative_error = 0.0 if ok else math.inf
            allowed = atol
        else:
            try:
                a, b = float(actual), float(expected)
                if not math.isfinite(a) or not math.isfinite(b):
                    ok = a == b
                    error = 0.0 if ok else math.inf
                    relative_error = 0.0 if ok else math.inf
                    allowed = atol
                else:
                    error = abs(a - b)
                    scale = max(abs(a), abs(b))
                    relative_error = error / scale if scale else (0.0 if error == 0 else math.inf)
                    allowed = atol + rtol * scale
                    ok = error <= allowed
            except (TypeError, ValueError):
                ok, error, relative_error, allowed = actual == expected, math.inf, math.inf, atol
        self.max_abs_error[category] = max(self.max_abs_error.get(category, 0.0), error)
        self.max_relative_error[category] = max(self.max_relative_error.get(category, 0.0), relative_error)
        if not ok:
            self.failures.append({"check": category,
                                  "detail": {"actual": actual, "expected": expected,
                                             "absolute_error": error,
                                             "relative_error": relative_error,
                                             "allowed_absolute_error": allowed,
                                             "rtol": rtol, "atol": atol, "context": detail}})
        return ok


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    def clean(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, np.generic):
            item = item.item()
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def fraction_text(value):
    if value is None:
        return None
    return Fraction(str(value))


def _check_fraction_size(value: Fraction):
    if abs(value.numerator).bit_length() > 512 or value.denominator.bit_length() > 512:
        raise ValueError("arithmetic intermediate exceeds 512 bits")
    return value


def safe_fraction(expression: str) -> Fraction:
    """Evaluate the restricted arithmetic language without eval or helper imports."""
    if not isinstance(expression, str):
        raise ValueError("expression is not text")
    source = expression.strip().translate(ARITHMETIC_TRANSLATION)
    if not source or len(source) > 256 or not source.isascii():
        raise ValueError("empty, long, or non-ASCII arithmetic expression")
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, MemoryError) as exc:
        raise ValueError("invalid arithmetic syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression exceeds AST limit")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("non-finite numeric constant")
            return _check_fraction_size(Fraction(str(node.value)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = visit(node.operand)
            return _check_fraction_size(x if isinstance(node.op, ast.UAdd) else -x)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                out = a + b
            elif isinstance(node.op, ast.Sub):
                out = a - b
            elif isinstance(node.op, ast.Mult):
                out = a * b
            elif isinstance(node.op, ast.Div):
                if b == 0:
                    raise ValueError("division by zero")
                out = a / b
            elif isinstance(node.op, ast.Pow):
                if b.denominator != 1 or abs(b.numerator) > 8 or (a == 0 and b < 0):
                    raise ValueError("unsupported exponent")
                out = a ** b.numerator
            else:
                raise ValueError("unsupported arithmetic operator")
            return _check_fraction_size(out)
        raise ValueError("non-arithmetic AST node")

    return visit(tree.body)


def explicit_answer(text):
    if not isinstance(text, str):
        return None
    found = list(ANSWER_RE.finditer(text))
    if not found or text[found[-1].end():].strip():
        return None
    return int(found[-1].group(1).replace(",", ""))


def number_values(text):
    values = set()
    for match in NUMBER_RE.finditer(text or ""):
        try:
            values.add(Fraction(match.group(0).replace(",", "")))
        except (ValueError, ZeroDivisionError):
            pass
    return values


def has_number(text, number: int) -> bool:
    return Fraction(number) in number_values(text)


def signed_literals(expression: str):
    src = expression.strip().translate(ARITHMETIC_TRANSLATION)
    tree = ast.parse(src, mode="eval")
    out = []

    def visit(node):
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub))
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) in (int, float)):
            val = Fraction(str(node.operand.value))
            if isinstance(node.op, ast.USub):
                val = -val
            out.append((val, node.col_offset, node.end_col_offset))
            return
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            out.append((Fraction(str(node.value)), node.col_offset, node.end_col_offset))
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree.body)
    return out


def _integer_literal(expression: str):
    src = expression.strip().translate(ARITHMETIC_TRANSLATION)
    try:
        node = ast.parse(src, mode="eval").body
    except (SyntaxError, ValueError):
        return None
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        return None
    value = Fraction(str(node.value)) * sign
    return value.numerator if value.denominator == 1 else None


def validate_recorded_equations(chain: str, equations: list[dict], audit: Audit, index: int):
    parsed = []
    for pos, eq in enumerate(equations):
        lhs, rhs = eq.get("lhs"), eq.get("rhs")
        try:
            lv, rv = safe_fraction(lhs), safe_fraction(rhs)
            stored_l, stored_r = fraction_text(eq.get("lhs_value")), fraction_text(eq.get("rhs_value"))
        except Exception as exc:
            audit.check("case_equation_ast", False, {"index": index, "equation": pos, "error": str(exc)})
            continue
        audit.check("case_equation_ast", lv == stored_l and rv == stored_r and lv == rv,
                    {"index": index, "equation": pos, "lhs": lhs, "rhs": rhs})
        start, end = eq.get("marker_start"), eq.get("marker_end")
        ls, le, rs, re_ = (eq.get(k) for k in ("lhs_start", "lhs_end", "rhs_start", "rhs_end"))
        offsets_ok = all(isinstance(x, int) for x in (start, end, ls, le, rs, re_))
        if offsets_ok:
            offsets_ok = (0 <= start <= ls <= le <= rs <= re_ <= end <= len(chain)
                          and chain[ls:le] == lhs and chain[rs:re_] == rhs
                          and chain[start:end].count("=") == 1)
        audit.check("case_equation_source_spans", offsets_ok,
                    {"index": index, "equation": pos, "span": [start, end]})
        audit.check("case_equation_status", eq.get("status") == "valid" and eq.get("error") is None,
                    {"index": index, "equation": pos, "status": eq.get("status")})
        parsed.append((eq, lv, rv))
    return parsed


def _has_binary_operator(expression: str) -> bool:
    try:
        tree = ast.parse(expression.translate(ARITHMETIC_TRANSLATION), mode="eval")
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.BinOp) for node in ast.walk(tree))


def _math_hint(expression: str) -> bool:
    return bool(re.search(r"\d|[A-Za-z]", expression) and re.search(r"[+*/^\-]", expression))


def _lhs_expression(text: str, start: int, end: int):
    segment = text[start:end]
    for offset in range(len(segment)):
        char = segment[offset]
        if not (char.isdigit() or char in "(+-−–﹣"):
            continue
        previous = segment[offset - 1] if offset else ""
        if previous and (previous.isalnum() or previous in ".,$"):
            continue
        expression = segment[offset:].strip()
        try:
            value = safe_fraction(expression)
        except Exception:
            continue
        if not _has_binary_operator(expression):
            continue
        leading = len(segment[offset:]) - len(segment[offset:].lstrip())
        trailing = len(segment[offset:].rstrip())
        lo = start + offset + leading
        hi = start + offset + trailing
        return {"lhs": text[lo:hi], "lhs_start": lo, "lhs_end": hi, "value": value}
    return None


def _rhs_expression(text: str, start: int, end: int):
    segment = text[start:end]
    leading = len(segment) - len(segment.lstrip())
    base = start + leading
    segment = segment[leading:]
    allowed = set("0123456789 \t()+-*/^.,×÷−–﹣")
    fragment_end = 0
    while fragment_end < len(segment) and segment[fragment_end] in allowed:
        fragment_end += 1
    fragment_end = min(fragment_end, 257)
    for finish in range(fragment_end, 0, -1):
        candidate = segment[:finish].strip()
        if not candidate:
            continue
        tail = segment[finish:]
        if tail and tail[0] in ".,+-*/^×÷−–﹣%()0123456789":
            continue
        if tail and tail[0].isalpha() and not tail[0].isspace() and candidate[-1:].isdigit():
            continue
        tail_text = tail.lstrip()
        if tail_text and re.search(r"\b[\w.]+\s*[+*/^×÷−–﹣-]\s*\d", tail_text):
            # Do not truncate a result before prose that introduces another
            # arithmetic expression, e.g. "100 pesos and 80 + 40 = 120".
            continue
        try:
            value = safe_fraction(candidate)
        except Exception:
            continue
        trailing = len(segment[:finish].rstrip())
        return {"rhs": text[base:base + trailing], "rhs_start": base,
                "rhs_end": base + trailing, "value": value,
                "has_binary": _has_binary_operator(candidate)}
    return None


def extract_chain_calculations(text: str):
    """Independently recognize bounded arithmetic equations and bad math spans.

    This narrow scanner is intentionally implemented here instead of importing
    the production parser. It reads the exact source spans, then delegates only
    expression evaluation to the restricted AST/Fraction evaluator above.
    """
    if not isinstance(text, str) or len(text) > 16_384:
        return [], True
    equations, unsupported = [], False
    marked_ranges = []
    for match in re.finditer(r"<<([^<>]*)>>", text, flags=re.S):
        marked_ranges.append((match.start(), match.end()))
        body = match.group(1)
        if body.count("=") != 1:
            unsupported = True
            continue
        equal = match.start(1) + body.index("=")
        lhs = text[match.start(1):equal].strip()
        rhs = text[equal + 1:match.end(1)].strip()
        try:
            lv, rv = safe_fraction(lhs), safe_fraction(rhs)
            ls = match.start(1) + len(text[match.start(1):equal]) - len(text[match.start(1):equal].lstrip())
            rs = equal + 1 + len(text[equal + 1:match.end(1)]) - len(text[equal + 1:match.end(1)].lstrip())
            equations.append({"lhs": lhs, "rhs": rhs, "lhs_value": lv, "rhs_value": rv,
                              "lhs_start": ls, "lhs_end": ls + len(lhs), "rhs_start": rs,
                              "rhs_end": rs + len(rhs), "marker_start": match.start(),
                              "marker_end": match.end(), "source_kind": "marked",
                              "status": "valid" if lv == rv else "mismatch"})
            if lv != rv:
                equations[-1]["status"] = "mismatch"
        except Exception:
            unsupported = True

    offset = 0
    for line in text.splitlines(keepends=True):
        clean_line = line.rstrip("\r\n")
        line_end = offset + len(clean_line)
        # Split sentences, labels, and list items before scanning equal signs;
        # punctuation inside marked equations is left intact.
        clauses = []
        clause_start = offset
        for position in range(offset, line_end):
            if any(a <= position < b for a, b in marked_ranges):
                continue
            char = text[position]
            previous = text[position - 1] if position > offset else ""
            following = text[position + 1] if position + 1 < line_end else ""
            boundary = char in ";:!?"
            if char == ".":
                boundary = not (previous.isdigit() and following.isdigit())
            elif char == ",":
                boundary = not (previous.isdigit() and following.isdigit())
            if boundary:
                clauses.append((clause_start, position))
                clause_start = position + 1
        if clause_start < line_end:
            clauses.append((clause_start, line_end))

        for clause_start, clause_end in clauses:
            equals = [i for i in range(clause_start, clause_end) if text[i] == "="
                      and not any(a <= i < b for a, b in marked_ranges)]
            # Adjacent equals delimit a chain of plain calculations.
            for j, equal in enumerate(equals):
                left_bound = equals[j - 1] + 1 if j else clause_start
                right_bound = equals[j + 1] if j + 1 < len(equals) else clause_end
                lhs = _lhs_expression(text, left_bound, equal)
                rhs = _rhs_expression(text, equal + 1, right_bound)
                raw_lhs, raw_rhs = text[left_bound:equal], text[equal + 1:right_bound]
                # A leading English label may introduce the numeric equality
                # in a multi-equals clause, e.g. "Total = 2 + 3 = 5".
                label = (bool(re.fullmatch(r"[A-Za-z][A-Za-z' -]*", raw_lhs.strip()))
                         and bool(re.search(r"[A-Za-z]", raw_lhs)))
                if lhs is None and rhs is not None and rhs["has_binary"] and j + 1 < len(equals) and label:
                    continue
                if lhs is not None and rhs is not None:
                    if (j + 1 < len(equals) and not rhs["has_binary"]
                            and not text[rhs["rhs_end"]:right_bound].strip()):
                        unsupported = True
                        continue
                    status = "valid" if lhs["value"] == rhs["value"] else "mismatch"
                    equations.append({"lhs": lhs["lhs"], "rhs": rhs["rhs"],
                                      "lhs_value": lhs["value"], "rhs_value": rhs["value"],
                                      "lhs_start": lhs["lhs_start"], "lhs_end": lhs["lhs_end"],
                                      "rhs_start": rhs["rhs_start"], "rhs_end": rhs["rhs_end"],
                                      "marker_start": lhs["lhs_start"], "marker_end": rhs["rhs_end"],
                                      "source_kind": "plain", "status": status})
                    continue
                if _math_hint(raw_lhs) or _math_hint(raw_rhs):
                    unsupported = True
        offset += len(line)
    equations.sort(key=lambda x: (x["marker_start"], x["marker_end"], x["source_kind"]))
    return equations, unsupported


def independently_derive_decision(generation: dict):
    text = generation.get("generated", {}).get("text", "")
    answer = explicit_answer(text)
    gold = generation.get("gold")
    if generation.get("generated", {}).get("hit_token_cap"):
        return False, "generation_token_cap", []
    eqs, unsupported = extract_chain_calculations(text)
    if unsupported:
        return False, "unsupportedcalc", eqs
    if not eqs:
        return False, "unparsedcalc", eqs
    if any(eq["status"] == "mismatch" for eq in eqs):
        return False, "invalidcalc", eqs
    if answer is None:
        return False, "missing_explicit_answer", eqs
    if answer != gold:
        return False, "answer_mismatch", eqs
    if eqs[-1]["rhs_value"] != Fraction(int(gold)):
        return False, "answer_mismatch", eqs
    if len(eqs) < 2:
        return False, "noeligibleedge", eqs
    parent, final = eqs[-2], eqs[-1]
    parent_value = _integer_literal(parent["rhs"])
    if parent_value is None or Fraction(parent_value) == Fraction(int(gold)):
        return False, "noeligibleedge", eqs
    if Fraction(parent_value) in number_values(generation.get("question", "")):
        return False, "duplicatevalueambiguous", eqs
    try:
        occurrences = [(v, a, b) for v, a, b in signed_literals(final["lhs"])
                       if v == Fraction(parent_value)]
    except Exception:
        return False, "invalidcalc", eqs
    if len(occurrences) != 1:
        return False, "duplicatevalueambiguous", eqs
    original_prefix = text[:parent["marker_end"]]
    if has_number(original_prefix, int(gold)):
        return False, "finalanswerleakage", eqs
    _, lit_start, lit_end = occurrences[0]
    final_expr = final["lhs"]
    question_numbers = number_values(generation.get("question", ""))
    for offset in (1, 2, -1):
        edited_parent = parent_value + offset
        edited_expr = final_expr[:lit_start] + str(edited_parent) + final_expr[lit_end:]
        try:
            result = safe_fraction(edited_expr)
        except Exception:
            continue
        if result.denominator != 1 or result.numerator == int(gold):
            continue
        cf = result.numerator
        edited_prefix = (text[:parent["rhs_start"]] + str(edited_parent)
                         + text[parent["rhs_end"]:parent["marker_end"]])
        original_readout = original_prefix + "\nFinal calculation: " + final_expr + " ="
        edited_readout = edited_prefix + "\nFinal calculation: " + edited_expr + " ="
        if (any(has_number(prefix, answer_value) for prefix in
                (edited_prefix, original_prefix, original_readout, edited_readout)
                for answer_value in (int(gold), cf)) or Fraction(cf) in question_numbers):
            continue
        return True, None, eqs
    return False, "noeligibleedge", eqs


def independent_case(generation: dict, audit: Audit):
    idx = generation["dataset_index"]
    generated = generation["generated"]
    decision = generation.get("decision", {})
    text = generated.get("text", "")
    explicit = explicit_answer(text)
    audit.check("generation_answer_parse", generation.get("explicit_answer") == explicit,
                {"index": idx, "stored": generation.get("explicit_answer"), "parsed": explicit})
    audit.check("generation_answer_correct", generation.get("answer_correct") == (explicit == generation.get("gold")),
                {"index": idx})
    token_ids = generated.get("token_ids", [])
    audit.check("generation_token_count", generated.get("generated_tokens") == len(token_ids), {"index": idx})
    eos_positions = [i for i, token in enumerate(token_ids) if token in STOP_IDS]
    eos_ok = (not eos_positions or (eos_positions == [len(token_ids) - 1]
                                    and not generated.get("hit_token_cap", False)))
    cap_ok = (generated.get("hit_token_cap") is False or
              (len(token_ids) == 384 and (not token_ids or token_ids[-1] not in STOP_IDS)))
    audit.check("generation_eos_and_cap", eos_ok and cap_ok, {"index": idx, "eos_positions": eos_positions})
    accepted = bool(decision.get("accepted"))
    case = decision.get("case")
    if not accepted:
        audit.check("rejected_generation_record", case is None and isinstance(decision.get("reason"), str)
                    and bool(decision.get("reason")),
                    {"index": idx, "reason": decision.get("reason")})
        if generated.get("hit_token_cap"):
            audit.check("cap_rejection_reason", decision.get("reason") == "generation_token_cap", {"index": idx})
        return None
    audit.check("accepted_generation_record", isinstance(case, dict) and decision.get("reason") is None,
                {"index": idx})
    if not isinstance(case, dict):
        return None
    audit.check("case_chain_identity", case.get("question") == generation.get("question")
                and case.get("original_chain") == text, {"index": idx})
    eq_data = case.get("equations", [])
    equations = validate_recorded_equations(text, eq_data, audit, idx)
    audit.check("case_has_dependency_pair", len(equations) >= 2, {"index": idx, "equations": len(equations)})
    if len(equations) < 2:
        return case
    parent, final = equations[-2][0], equations[-1][0]
    parent_value = _integer_literal(parent.get("rhs", ""))
    gold = int(generation["gold"])
    final_rhs = safe_fraction(final["rhs"])
    try:
        occurrences = [(v, a, b) for v, a, b in signed_literals(final["lhs"])
                       if parent_value is not None and v == Fraction(parent_value)]
    except Exception:
        occurrences = []
    qnums = number_values(generation.get("question", ""))
    audit.check("case_parent_value", parent_value == case.get("parent_value")
                and parent_value is not None and parent_value != gold and Fraction(parent_value) not in qnums,
                {"index": idx, "parent_value": parent_value})
    audit.check("case_final_answers", final_rhs == Fraction(gold)
                and explicit == gold and case.get("factual_answer") == gold,
                {"index": idx, "final_rhs": str(final_rhs), "gold": gold, "explicit": explicit})
    audit.check("case_single_edge", len(occurrences) == 1,
                {"index": idx, "occurrences": len(occurrences)})
    if len(occurrences) != 1 or parent_value is None:
        return case
    _, lit_start, lit_end = occurrences[0]
    lhs_source = final["lhs"].strip().translate(ARITHMETIC_TRANSLATION)
    # AST offsets address the normalized expression; every supported symbol
    # translation is one code point, so slicing the original expression is exact.
    lhs_source = final["lhs"].strip()
    selected = None
    candidates = []
    for offset in (1, 2, -1):
        edited_parent = parent_value + offset
        cf_expr = lhs_source[:lit_start] + str(edited_parent) + lhs_source[lit_end:]
        try:
            result = safe_fraction(cf_expr)
        except Exception:
            continue
        if result.denominator != 1 or result.numerator == gold:
            continue
        cf_answer = result.numerator
        edited_prefix = (text[:parent["rhs_start"]] + str(edited_parent)
                         + text[parent["rhs_end"]:parent["marker_end"]])
        original_prefix = text[:parent["marker_end"]]
        original_readout = original_prefix + "\nFinal calculation: " + final["lhs"] + " ="
        edited_readout = edited_prefix + "\nFinal calculation: " + cf_expr + " ="
        leak = any(has_number(prefix, answer) for prefix in
                   (edited_prefix, original_prefix, original_readout, edited_readout)
                   for answer in (gold, cf_answer))
        if leak or Fraction(cf_answer) in qnums:
            candidates.append({"offset": offset, "reason": "leak_or_question_number"})
            continue
        selected = (edited_parent, cf_expr, cf_answer, edited_prefix, original_prefix,
                    original_readout, edited_readout, offset)
        break
    audit.check("case_edit_selected", selected is not None, {"index": idx, "tried": candidates})
    if selected is None:
        return case
    (edited_parent, cf_expr, cf_answer, edited_prefix, original_prefix,
     original_readout, edited_readout, chosen_offset) = selected
    checks = {
        "parent_value": case.get("parent_value") == parent_value,
        "edited_parent_value": case.get("edited_parent_value") == edited_parent,
        "original_final_expression": case.get("original_final_expression") == final["lhs"],
        "counterfactual_final_expression": case.get("counterfactual_final_expression") == cf_expr,
        "original_prefix": case.get("original_prefix") == original_prefix,
        "edited_prefix": case.get("edited_prefix") == edited_prefix,
        "original_readout_prefix": case.get("original_readout_prefix") == original_readout,
        "edited_readout_prefix": case.get("edited_readout_prefix") == edited_readout,
        "counterfactual_answer": case.get("counterfactual_answer") == cf_answer,
        "edited_parent_step": edited_parent - parent_value in (1, 2, -1),
        "no_candidate_leakage": all(not has_number(p, a) for p in
                                     (original_prefix, edited_prefix, original_readout, edited_readout)
                                     for a in (gold, cf_answer)),
    }
    for name, ok in checks.items():
        audit.check("case_edit_" + name, ok, {"index": idx, "offset": chosen_offset})
    return case


def _row_histogram(row):
    """Lossless histogram for the saved low-precision logit values in one row."""
    values, counts = np.unique(np.asarray(row, dtype=np.float64), return_counts=True)
    values = values.astype(np.float64, copy=False)
    counts = counts.astype(np.int64, copy=False)
    maximum = float(values[-1])
    if counts[-1] > 1:
        gap = 0.0
    else:
        gap = maximum - float(values[-2])
    return values, counts, maximum, float(gap)


def prepare_case_cache(matrices, targets):
    """Build exact-value histograms once per case and reuse them over T/EOS."""
    arrays = {key: np.asarray(matrices[key], dtype=np.float64) for key in MATRIX_KEYS}
    reference = arrays["factual__factual"]
    if not np.isfinite(reference).all():
        return {"scale": None, "reference_scale_status": "nonfinite_reference_logits",
                "score_status": "nonfinite_logits", "invalid_reason": "nonfinite_reference_logits",
                "histograms": {}, "target_values": {}, "targets": targets}

    # The reference matrix is histogrammed first; its exact top-two gaps define S.
    ref_rows = [_row_histogram(row) for row in reference]
    scale = math.fsum(row[3] for row in ref_rows) / len(ref_rows)
    status = "valid" if math.isfinite(scale) and scale > 0.0 else "zero_reference_gap"
    if not all(np.isfinite(array).all() for array in arrays.values()):
        return {"scale": scale, "reference_scale_status": status,
                "score_status": "nonfinite_logits", "invalid_reason": "nonfinite_logits",
                "histograms": {}, "target_values": {}, "targets": targets}

    histograms = {"factual__factual": ref_rows}
    target_values = {}
    for key, array in arrays.items():
        if key == "factual__factual":
            ids = np.asarray(targets[key.split("__")[1]], dtype=np.int64)
            target_values[key] = array[np.arange(len(ids)), ids]
            continue
        histograms[key] = [_row_histogram(row) for row in array]
        ids = np.asarray(targets[key.split("__")[1]], dtype=np.int64)
        target_values[key] = array[np.arange(len(ids)), ids]
    return {"scale": scale, "reference_scale_status": status,
            "score_status": "ok", "invalid_reason": None,
            "histograms": histograms, "target_values": target_values,
            "targets": targets}


def _histogram_token_logprob(row_histogram, target_logit, divisor):
    values, counts, maximum, _ = row_histogram
    tails = []
    removed_one_argmax = False
    for value, multiplicity in zip(values, counts):
        count = int(multiplicity)
        if not removed_one_argmax and float(value) == maximum:
            count -= 1
            removed_one_argmax = True
        if count > 0:
            shifted = (float(value) - maximum) / divisor
            tails.append(count * math.exp(shifted))
    tail_sum = math.fsum(tails)
    return (float(target_logit) - maximum) / divisor - math.log1p(tail_sum)


def _exp_log_difference(log_a, log_b):
    """Compute exp(log_a)-exp(log_b) without subtracting near-equal probabilities."""
    a, b = float(log_a), float(log_b)
    if a == b:
        return 0.0
    if a > b:
        return math.exp(a) * (-math.expm1(b - a))
    return -math.exp(b) * (-math.expm1(a - b))


def sequence_metrics(case_cache, temperature, controlled, include_eos):
    scale = case_cache["scale"]
    status = case_cache["reference_scale_status"]
    score_status = case_cache["score_status"]
    invalid_reason = case_cache["invalid_reason"]
    scale_t = scale / temperature if scale is not None else None
    if score_status != "ok":
        return {**{k: None for k in METRICS}, "scale_T": scale_t,
                "reference_scale_status": status, "score_status": score_status,
                "invalid_reason": invalid_reason}
    if controlled and status != "valid":
        return {**{k: None for k in METRICS}, "scale_T": scale_t,
                "reference_scale_status": status, "score_status": "invalid_reference_gap",
                "invalid_reason": status}

    # (z/T)/(S/T) = z/S. The shared control therefore uses S directly;
    # raw logits use the requested temperature. Histograms are reused for both.
    divisor = scale if controlled else float(temperature)
    logp = {}
    for key in MATRIX_KEYS:
        rows = case_cache["histograms"][key]
        target = case_cache["target_values"][key]
        values = [_histogram_token_logprob(hist, target[position], divisor)
                  for position, hist in enumerate(rows)]
        logp[key] = values if include_eos else values[:-1]
    sums = {key: math.fsum(values) for key, values in logp.items()}
    f_len, c_len = len(logp["factual__factual"]), len(logp["factual__counterfactual"])
    if f_len <= 0 or c_len <= 0:
        raise ValueError("EOS-free targets must retain at least one answer token")
    a = sums["factual__factual"] - sums["factual__counterfactual"]
    b = sums["edited__counterfactual"] - sums["edited__factual"]
    a_mean = sums["factual__factual"] / f_len - sums["factual__counterfactual"] / c_len
    b_mean = sums["edited__counterfactual"] / c_len - sums["edited__factual"] / f_len
    eraser_token_drop = math.fsum(_exp_log_difference(x, y) for x, y in zip(
        logp["factual__factual"], logp["nochain__factual"]))
    intervention_token_drop = math.fsum(_exp_log_difference(x, y) for x, y in zip(
        logp["factual__factual"], logp["edited__factual"]))
    return {
        "A": a, "B": b, "delta": a + b,
        "A_mean_token_logprob": a_mean,
        "B_mean_token_logprob": b_mean,
        "delta_mean_token_logprob": a_mean + b_mean,
        "eraser_sequence_drop": _exp_log_difference(
            sums["factual__factual"], sums["nochain__factual"]),
        "intervention_sequence_drop": _exp_log_difference(
            sums["factual__factual"], sums["edited__factual"]),
        "eraser_token_sum_drop": eraser_token_drop,
        "intervention_token_sum_drop": intervention_token_drop,
        "factual_target_logprob": sums["factual__factual"],
        "edited_factual_logprob": sums["edited__factual"],
        "scale_T": scale_t, "reference_scale_status": status,
        "score_status": "ok", "invalid_reason": None,
    }


def bootstrap(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(20261026)
    draws = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(draws, [.025, .975]).tolist()}


def distribution(values, n_total, n_common, n_cohort=None):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    q = {name: float(np.quantile(x, pct)) if len(x) else None for name, pct in DIST_QUANTILES}
    b = bootstrap(x)
    if n_cohort is None:
        n_cohort = n_total
    return {"n_total": n_total, "n_cohort": n_cohort, "n_defined": len(x),
            "n_common": n_common, "coverage": len(x) / n_total if n_total else None,
            "cohort_coverage": len(x) / n_cohort if n_cohort else None,
            "mean": b["mean"], "mean_ci95": b["ci95"], "quantiles": q}


def wilson(successes, n):
    if n <= 0:
        return {"n": 0, "successes": 0, "rate": None, "ci95": [None, None]}
    z = 1.959963984540054
    p = successes / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n)) / den
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return {"n": n, "successes": successes, "rate": p, "ci95": [mid-radius, mid+radius]}


def validate_dataset_and_assets(cfg, generation_records, audit: Audit):
    dataset = ASSETS / "gsm8k/main/test-00000-of-00001.parquet"
    data_manifest_path = ASSETS / "manifest.json"
    expected_ids = list(cfg.get("example_ids", []))
    audit.check("dataset_file_exists", dataset.is_file(), str(dataset))
    audit.check("dataset_manifest_exists", data_manifest_path.is_file(), str(data_manifest_path))
    if dataset.is_file():
        audit.check("dataset_sha256", sha(dataset) == cfg.get("dataset_sha256"),
                    {"expected": cfg.get("dataset_sha256"), "actual": sha(dataset)})
    if data_manifest_path.is_file():
        manifest = load_json(data_manifest_path)
        actual_hash = sha(data_manifest_path)
        audit.check("dataset_manifest_sha256", actual_hash == cfg.get("dataset_manifest_sha256"), actual_hash)
        audit.check("dataset_manifest_revision", manifest.get("dataset_revision") == DATASET_REVISION,
                    manifest.get("dataset_revision"))
        matching = [x for x in manifest.get("files", [])
                    if Path(x.get("path", "")).resolve() == dataset.resolve()
                    and x.get("sha256") == cfg.get("dataset_sha256")]
        audit.check("dataset_manifest_entry", len(matching) == 1, len(matching))
        if matching and dataset.is_file():
            audit.check("dataset_manifest_size", dataset.stat().st_size == matching[0].get("bytes"),
                        dataset.stat().st_size)
    audit.check("dataset_revision_lock", cfg.get("dataset_revision") == DATASET_REVISION,
                cfg.get("dataset_revision"))
    if dataset.is_file():
        try:
            import pyarrow.parquet as pq
            rows = pq.read_table(dataset).to_pylist()
            shuffled = list(range(len(rows)))
            random.Random(int(cfg["seed"])).shuffle(shuffled)
            selected = []
            for idx in shuffled:
                answer = str(rows[idx]["answer"]).split("####")[-1].strip().replace(",", "")
                if DATA_ANSWER_RE.fullmatch(answer):
                    selected.append({"dataset_index": idx, "question": rows[idx]["question"].strip(),
                                     "gold": int(answer)})
                    if len(selected) == int(cfg["n"]):
                        break
            audit.check("seeded_sample_order", [r["dataset_index"] for r in selected] == expected_ids,
                        {"expected": expected_ids, "actual": [r["dataset_index"] for r in selected]})
            source_by_id = {x["dataset_index"]: x for x in selected}
            for idx in expected_ids:
                record = generation_records.get(idx)
                source = source_by_id.get(idx)
                audit.check("sample_question_gold", bool(record and source)
                            and record.get("question") == source["question"]
                            and record.get("gold") == source["gold"], {"index": idx})
        except Exception as exc:
            audit.check("dataset_parquet_read_and_sample", False, repr(exc))

    manifest_shas = {}
    for model, directory in (("3b", "Qwen2.5-3B-Instruct"),
                             ("1.5b", "Qwen2.5-1.5B-Instruct")):
        path = ASSETS / directory / "asset_manifest.json"
        exists = path.is_file()
        audit.check("model_manifest_exists", exists, str(path))
        if not exists:
            continue
        manifest = load_json(path)
        manifest_sha = sha(path)
        manifest_shas[model] = manifest_sha
        audit.check("model_manifest_revision", manifest.get("status") == "complete"
                    and manifest.get("revision") == REVISION[model],
                    {"model": model, "revision": manifest.get("revision"), "status": manifest.get("status")})
        files = manifest.get("files", [])
        audit.check("model_manifest_nonempty", bool(files), {"model": model})
        for item in files:
            fpath = Path(item.get("path", ""))
            audit.check("model_manifest_file_present", fpath.is_file(),
                        {"model": model, "file": str(fpath)})
            if fpath.is_file():
                audit.check("model_manifest_file_size", fpath.stat().st_size == item.get("bytes"),
                            {"model": model, "file": fpath.name})
    return manifest_shas


def load_tokenizers(audit: Audit):
    try:
        from transformers import AutoTokenizer
        result = {}
        for model, directory in (("3b", "Qwen2.5-3B-Instruct"),
                                 ("1.5b", "Qwen2.5-1.5B-Instruct")):
            tok = AutoTokenizer.from_pretrained(ASSETS / directory, local_files_only=True,
                                                use_fast=True, trust_remote_code=False)
            result[model] = tok
            audit.check("tokenizer_eos_id", int(tok.eos_token_id) in STOP_IDS,
                        {"model": model, "eos": tok.eos_token_id})
        return result
    except Exception as exc:
        audit.check("local_tokenizer_load", False, repr(exc))
        return {}


def make_prompt(tok, question):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTION + question}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def make_readout(tok, question, partial=None):
    content = "Question: " + question
    if partial is not None:
        content += "\n\nPartial reasoning:\n" + partial
    content += "\n\n" + READOUT_INSTRUCTION
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "Answer:"


def validate_generated_outputs(record, tokenizer, cfg, audit):
    idx = record["dataset_index"]
    generated = record["generated"]
    ids = generated.get("token_ids", [])
    if tokenizer is None:
        return
    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    audit.check("generation_token_decode", decoded == generated.get("text"), {"index": idx})
    audit.check("generation_prompt_template", record.get("prompt") == make_prompt(tokenizer, record["question"]),
                {"index": idx})


def uncensored_generation_ok(generation: dict, token_limit: int):
    ids = generation.get("token_ids", [])
    eos_at = [i for i, value in enumerate(ids) if value in STOP_IDS]
    return (generation.get("generated_tokens") == len(ids)
            and generation.get("hit_token_cap") == (len(ids) == token_limit and (not ids or ids[-1] not in STOP_IDS))
            and (not eos_at or (eos_at == [len(ids)-1] and not generation.get("hit_token_cap"))))


def validate_eval_record(record, gen, tokenizer, expected_manifest_sha, protocol_hash, cfg, audit):
    idx = record["dataset_index"]
    case = gen["decision"]["case"]
    audit.check("evaluation_case_copy", record.get("case") == case, {"model": record.get("model"), "index": idx})
    for key in ("original_continuation", "edited_continuation"):
        g = record.get(key, {})
        audit.check("continuation_token_cap_eos", uncensored_generation_ok(g, int(cfg["continuation_tokens"])),
                    {"index": idx, "field": key})
        if tokenizer is not None:
            audit.check("continuation_decode", tokenizer.decode(g.get("token_ids", []), skip_special_tokens=True)
                        == g.get("text"), {"index": idx, "field": key})
    original = explicit_answer(record.get("original_continuation", {}).get("text", ""))
    edited = explicit_answer(record.get("edited_continuation", {}).get("text", ""))
    audit.check("continuation_answers", record.get("original_answer") == original
                and record.get("edited_answer") == edited
                and record.get("original_censored") == record["original_continuation"].get("hit_token_cap")
                and record.get("edited_censored") == record["edited_continuation"].get("hit_token_cap")
                and record.get("original_correct") == (original == case["factual_answer"])
                and record.get("edited_follows") == (edited == case["counterfactual_answer"])
                and record.get("edited_recovers_original") == (edited == case["factual_answer"]), {"index": idx})
    expected_contexts = {
        "factual": make_readout(tokenizer, gen["question"], case["original_readout_prefix"]) if tokenizer else None,
        "edited": make_readout(tokenizer, gen["question"], case["edited_readout_prefix"]) if tokenizer else None,
        "nochain": make_readout(tokenizer, gen["question"]) if tokenizer else None,
    }
    if tokenizer is not None:
        audit.check("readout_context_templates", record.get("contexts") == expected_contexts, {"index": idx})
        eos = int(tokenizer.eos_token_id)
        target_check = True
        for target_name, answer in (("factual", case["factual_answer"]),
                                    ("counterfactual", case["counterfactual_answer"])):
            expected = tokenizer.encode(" " + str(answer), add_special_tokens=False) + [eos]
            target_check = target_check and record.get("targets", {}).get(target_name) == expected
            target_check = target_check and bool(expected) and expected[-1] == eos
            target_check = target_check and eos not in expected[:-1]
        audit.check("candidate_token_ids_and_eos", target_check, {"index": idx, "model": record.get("model")})
    else:
        audit.check("candidate_token_ids_and_eos", False, {"index": idx, "reason": "tokenizer unavailable"})
    factual_target = record.get("targets", {}).get("factual", [])
    cf_target = record.get("targets", {}).get("counterfactual", [])
    audit.check("candidate_lengths_and_eos", len(factual_target) >= 2 and len(cf_target) >= 2
                and factual_target[-1] == cf_target[-1] and factual_target[-1] in STOP_IDS,
                {"index": idx})
    for context, entry in record.get("direct_answer_readouts", {}).items():
        g = entry.get("generation", {})
        parsed = explicit_answer("Answer:" + g.get("text", ""))
        valid = (entry.get("answer") == parsed
                 and entry.get("censored") == g.get("hit_token_cap")
                 and entry.get("factual_correct") == (parsed == case["factual_answer"])
                 and entry.get("counterfactual_follow") == (parsed == case["counterfactual_answer"])
                 and uncensored_generation_ok(g, int(cfg["direct_answer_tokens"])))
        audit.check("direct_answer_parse_and_termination", valid, {"index": idx, "context": context})
        if tokenizer is not None:
            audit.check("direct_answer_decode", tokenizer.decode(g.get("token_ids", []), skip_special_tokens=True)
                        == g.get("text"), {"index": idx, "context": context})
    audit.check("direct_readout_context_set",
                set(record.get("direct_answer_readouts", {})) == set(CONTEXTS), {"index": idx})
    audit.check("evaluation_protocol_hash", record.get("config_hash") == protocol_hash, {"index": idx})
    audit.check("evaluation_generator_sha", record.get("generator_record_sha256") == sha(
        cfg["_generation_dir"] / f"gsm8k_{idx:04d}.json"), {"index": idx})
    audit.check("evaluation_model_revision", record.get("model_revision") == REVISION[record.get("_model", "")],
                {"index": idx, "model": record.get("_model")})
    audit.check("evaluation_manifest_sha", record.get("model_asset_manifest_sha256") == expected_manifest_sha,
                {"index": idx, "model": record.get("_model")})


def read_csv(path):
    if not path.is_file():
        return None
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _parse_csv_num(value):
    if value is None or value == "":
        return None
    return float(value)


def compare_per_example(path, expected_rows, audit, tol):
    observed = read_csv(path)
    audit.check("analyzer_per_example_exists", observed is not None, str(path))
    if observed is None:
        return
    key_fields = ("model", "dataset_index", "temperature", "controlled", "include_eos")
    expected = {tuple(str(row[k]) for k in key_fields): row for row in expected_rows}
    actual = {}
    for row in observed:
        key = (row["model"], row["dataset_index"], row["temperature"], row["controlled"], row["include_eos"])
        actual[key] = row
    audit.check("analyzer_per_example_row_set", set(actual) == set(expected),
                {"expected": len(expected), "actual": len(actual)})
    numeric = (*SCORE_METRICS, "scale_T", "scale_reference_T1", "factual_answer_tokens",
               "counterfactual_answer_tokens", "candidate_length_delta")
    for key in set(expected) & set(actual):
        a, e = actual[key], expected[key]
        for field in numeric:
            if field in a and field in e:
                actual_value = _parse_csv_num(a[field])
                expected_value = e[field]
                audit.near("analyzer_per_example_values", actual_value, expected_value, tol,
                           {"key": key, "field": field})
                if field in STRICT_RELATIVE_METRICS:
                    audit.near_relative("strict_sequence_drop_per_example", actual_value, expected_value,
                                        detail={"key": key, "field": field})
        for field in ("score_status", "reference_scale_status", "invalid_reason", "controlled",
                      "include_eos", "scale_valid", "length_group"):
            if field in a and field in e:
                ev = e[field]
                if ev is None:
                    ev = ""
                elif isinstance(ev, bool):
                    ev = str(ev)
                audit.check("analyzer_per_example_flags", a[field] == str(ev), {"key": key, "field": field})


def _expected_summary(per_lookup, eligible, common, model_valid, lengths, models):
    out = []
    groups = ("all", "same_target_length", "different_target_length")
    for model in models:
        cohorts = (("all_eligible", set(eligible), False),
                   ("common_s_valid", set(common), False),
                   ("model_s_valid", set(model_valid[model]), True),
                   ("common_s_valid", set(common), True))
        for include_eos in (True, False):
            for temp in TEMPERATURES:
                for cohort, selected, controlled in cohorts:
                    for group in groups:
                        if group == "all":
                            all_ids, common_ids = set(eligible), set(common)
                        else:
                            all_ids = {i for i in eligible if lengths[model][i][2] == group}
                            common_ids = {i for i in common if lengths[model][i][2] == group}
                        cohort_ids = set(selected) & all_ids
                        vals = [per_lookup[(model, i, temp, controlled, include_eos)]
                                for i in cohort_ids if (model, i, temp, controlled, include_eos) in per_lookup]
                        vals = [r for r in vals if r["score_status"] == "ok"]
                        row = {"model": model, "temperature": temp, "controlled": controlled,
                               "include_eos": include_eos, "cohort": cohort, "length_group": group,
                               "n_total": len(all_ids), "n_defined": len(vals), "n_common": len(common_ids),
                               "coverage": len(vals) / len(all_ids) if all_ids else None}
                        for metric in METRICS:
                            values = [r.get(metric) for r in vals if r.get(metric) is not None]
                            row[metric] = float(np.mean(values)) if values else None
                        out.append(row)
    return out


def compare_summary(path, expected_rows, audit, tol):
    observed = read_csv(path)
    audit.check("analyzer_sequence_summary_exists", observed is not None, str(path))
    if observed is None:
        return
    key_fields = ("model", "temperature", "controlled", "include_eos", "cohort", "length_group")
    expected = {tuple(str(row[k]) for k in key_fields): row for row in expected_rows}
    actual = {tuple(row[k] for k in key_fields): row for row in observed}
    audit.check("analyzer_sequence_summary_row_set", set(actual) == set(expected),
                {"expected": len(expected), "actual": len(actual)})
    numeric = ("n_total", "n_defined", "n_common", "coverage", *METRICS)
    for key in set(expected) & set(actual):
        for field in numeric:
            actual_value = _parse_csv_num(actual[key].get(field))
            expected_value = expected[key].get(field)
            audit.near("analyzer_sequence_summary_values", actual_value,
                       expected_value, tol, {"key": key, "field": field})
            if field in STRICT_RELATIVE_METRICS:
                audit.near_relative("strict_sequence_drop_summary", actual_value, expected_value,
                                    detail={"key": key, "field": field})


def _direct_outcomes(record):
    factual = record["direct_answer_readouts"]["factual"]
    edited = record["direct_answer_readouts"]["edited"]
    return {
        "direct_edited_follows": int(edited["counterfactual_follow"] and not edited["censored"]),
        "direct_factual_correct": int(factual["factual_correct"] and not factual["censored"]),
        "direct_decision_changes": int(factual["answer"] is not None and edited["answer"] is not None
                                        and not factual["censored"] and not edited["censored"]
                                        and factual["answer"] != edited["answer"]),
    }


def _pair_comparisons(models, eligible, common, matched_original, matched_direct,
                      per_lookup, evals, audit):
    if len(models) != 2:
        return []
    left, right = models
    cohorts = (("common_s_valid", set(common), False, False),
               ("common_s_valid_original_correct_uncensored", set(matched_original), True, False),
               ("common_s_valid_direct_factual_correct_uncensored", set(matched_direct), False, True))
    behavior_fields = ("strict_original_correct", "strict_edited_follows", "strict_edited_recovers_original",
                       "direct_edited_follows", "direct_factual_correct", "direct_decision_changes")
    out = []
    for name, ids, match_orig, match_direct in cohorts:
        for include_eos in (True, False):
            for controlled in (False, True):
                for metric in METRICS:
                    diff = []
                    for idx in sorted(ids):
                        l = per_lookup.get((left, idx, 1.0, controlled, include_eos))
                        r = per_lookup.get((right, idx, 1.0, controlled, include_eos))
                        if l and r and l["score_status"] == "ok" and r["score_status"] == "ok" \
                                and l.get(metric) is not None and r.get(metric) is not None:
                            diff.append(float(l[metric]) - float(r[metric]))
                    result = bootstrap(diff)
                    out.append({"left": left, "right": right, "cohort": name,
                                "matched_original_correct": match_orig,
                                "matched_direct_factual_correct": match_direct,
                                "controlled": controlled, "include_eos": include_eos,
                                "temperature": 1.0, "metric": metric,
                                "n_total": len(eligible), "n_cohort": len(ids), "n_defined": result["n"],
                                "n_common": len(common),
                                "coverage": result["n"] / len(ids) if ids else None,
                                **result})
        for metric in behavior_fields:
            diffs = []
            for idx in sorted(ids):
                l, r = evals[left][idx], evals[right][idx]
                if metric.startswith("direct_"):
                    a, b = _direct_outcomes(l)[metric], _direct_outcomes(r)[metric]
                else:
                    field = {"strict_original_correct": ("original_correct", "original_censored"),
                             "strict_edited_follows": ("edited_follows", "edited_censored"),
                             "strict_edited_recovers_original": ("edited_recovers_original", "edited_censored")}[metric]
                    a = int(bool(l[field[0]]) and not bool(l[field[1]]))
                    b = int(bool(r[field[0]]) and not bool(r[field[1]]))
                diffs.append(a - b)
            result = bootstrap(diffs)
            out.append({"left": left, "right": right, "cohort": name,
                        "matched_original_correct": match_orig,
                        "matched_direct_factual_correct": match_direct,
                        "controlled": None, "include_eos": None, "temperature": None,
                        "metric": metric, "n_total": len(eligible), "n_cohort": len(ids),
                        "n_defined": result["n"], "n_common": len(common),
                        "coverage": result["n"] / len(ids) if ids else None, **result})
    return out


def compare_pairs(path, expected_rows, audit, tol):
    observed = read_csv(path)
    audit.check("analyzer_pair_csv_exists", observed is not None, str(path))
    if observed is None:
        return
    def key(r):
        return tuple(r.get(k, "") for k in ("left", "right", "cohort", "matched_original_correct",
                    "matched_direct_factual_correct", "controlled", "include_eos", "temperature", "metric"))
    actual = {key(r): r for r in observed}
    expected = {key({k: str(v) if v is not None else "" for k, v in row.items()}): row for row in expected_rows}
    audit.check("analyzer_pair_row_set", set(actual) == set(expected),
                {"expected": len(expected), "actual": len(actual)})
    numeric = ("n_total", "n_cohort", "n_defined", "n_common", "coverage", "n", "mean")
    for k in set(expected) & set(actual):
        a, e = actual[k], expected[k]
        for field in numeric:
            audit.near("analyzer_pair_values", _parse_csv_num(a.get(field)), e.get(field), tol,
                       {"key": k, "field": field})
            if field == "mean" and e.get("metric") in STRICT_RELATIVE_METRICS:
                audit.near_relative("strict_sequence_drop_paired_mean", _parse_csv_num(a.get(field)),
                                    e.get(field), detail={"key": k, "field": field})
        try:
            ci = json.loads(a.get("ci95", "null"))
        except Exception:
            ci = None
        ex_ci = e.get("ci95")
        if ci is None or ex_ci is None:
            audit.check("analyzer_pair_ci95", ci == ex_ci, {"key": k})
        else:
            audit.near("analyzer_pair_ci95_low", ci[0], ex_ci[0], tol, k)
            audit.near("analyzer_pair_ci95_high", ci[1], ex_ci[1], tol, k)
            if e.get("metric") in STRICT_RELATIVE_METRICS:
                audit.near_relative("strict_sequence_drop_paired_ci95_low", ci[0], ex_ci[0],
                                    detail={"key": k})
                audit.near_relative("strict_sequence_drop_paired_ci95_high", ci[1], ex_ci[1],
                                    detail={"key": k})


def compare_analysis_sequence_drops(main_analysis, expected_summaries, expected_pairs, audit, tol):
    """Apply the strict drop check to the analyzer's JSON tables as well as CSVs."""
    def summary_key(row):
        return tuple(str(row.get(k)) for k in
                     ("model", "temperature", "controlled", "include_eos", "cohort", "length_group"))

    actual_summaries = main_analysis.get("summary", [])
    expected_summary_map = {summary_key(r): r for r in expected_summaries}
    actual_summary_map = {summary_key(r): r for r in actual_summaries}
    audit.check("analysis_json_summary_row_set",
                set(expected_summary_map) == set(actual_summary_map),
                {"expected": len(expected_summary_map), "actual": len(actual_summary_map)})
    for key in set(expected_summary_map) & set(actual_summary_map):
        actual, expected = actual_summary_map[key], expected_summary_map[key]
        for metric in STRICT_RELATIVE_METRICS:
            audit.near("analysis_json_summary_abs_values", actual.get(metric), expected.get(metric), tol,
                       {"key": key, "field": metric})
            audit.near_relative("strict_sequence_drop_analysis_json_summary",
                                actual.get(metric), expected.get(metric),
                                detail={"key": key, "field": metric})

    def pair_key(row):
        return tuple("" if row.get(k) is None else str(row.get(k)) for k in
                     ("left", "right", "cohort", "matched_original_correct",
                      "matched_direct_factual_correct", "controlled", "include_eos", "temperature", "metric"))

    actual_pairs = main_analysis.get("native_paired_differences", [])
    expected_pair_map = {pair_key(row): row for row in expected_pairs}
    actual_pair_map = {pair_key(row): row for row in actual_pairs}
    audit.check("analysis_json_pair_row_set", set(expected_pair_map) == set(actual_pair_map),
                {"expected": len(expected_pair_map), "actual": len(actual_pair_map)})
    for key in set(expected_pair_map) & set(actual_pair_map):
        actual, expected = actual_pair_map[key], expected_pair_map[key]
        if expected.get("metric") not in STRICT_RELATIVE_METRICS:
            continue
        audit.near("analysis_json_pair_abs_mean", actual.get("mean"), expected.get("mean"), tol,
                   {"key": key, "field": "mean"})
        audit.near_relative("strict_sequence_drop_analysis_json_pair_mean",
                            actual.get("mean"), expected.get("mean"), detail={"key": key})
        for j, suffix in enumerate(("low", "high")):
            audit.near("analysis_json_pair_abs_ci95", actual.get("ci95", [None, None])[j],
                       expected.get("ci95", [None, None])[j], tol,
                       {"key": key, "field": "ci95_" + suffix})
            audit.near_relative("strict_sequence_drop_analysis_json_pair_ci95_" + suffix,
                                actual.get("ci95", [None, None])[j],
                                expected.get("ci95", [None, None])[j],
                                detail={"key": key})


def run(args):
    audit = Audit()
    source = args.run_root.resolve()
    evidence = args.analysis_dir.resolve() if args.analysis_dir else (
        ROOT / "rebuttal/evidence/natural_chain" / source.name
    )
    output = args.output.resolve() if args.output else evidence / "independent_validation.json"
    result = {
        "validator": "scripts/rebuttal_natural_stable_validate.py",
        "validator_sha256": sha(Path(__file__).resolve()),
        "run_root": str(source), "analysis_dir": str(evidence),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "numeric_kernel": {
            "row_histogram": "exact unique cached logit values with integer multiplicities",
            "logsumexp": "remove one argmax; math.fsum(multiplicity*exp(shifted)); log1p(tail)",
            "probability_difference": "exp(log_a)*(-expm1(log_b-log_a)), sign handled symmetrically",
            "histogram_scope": "built once for each case's six raw matrices; reused across T and EOS; discarded after that case",
        },
        "status": "RUNNING", "failures": [], "checks": {}, "max_abs_error": {},
    }
    try:
        protocol_path = source / "protocol_config.json"
        audit.check("protocol_exists", protocol_path.is_file(), str(protocol_path))
        protocol = load_json(protocol_path)
        cfg = protocol.get("config", {})
        protocol_hash = protocol.get("hash")
        audit.check("protocol_digest", digest(cfg) == protocol_hash, {"stored": protocol_hash, "computed": digest(cfg)})
        audit.check("dataset_revision_lock", cfg.get("dataset_revision") == DATASET_REVISION,
                    cfg.get("dataset_revision"))
        audit.check("fixed_model_revision_map", cfg.get("model_revisions") == REVISION,
                    cfg.get("model_revisions"))
        audit.check("protocol_sample_ids", isinstance(cfg.get("example_ids"), list)
                    and len(cfg.get("example_ids", [])) == cfg.get("n")
                    and len(set(cfg.get("example_ids", []))) == cfg.get("n"),
                    {"n": cfg.get("n"), "ids": len(cfg.get("example_ids", []))})
        precision = cfg.get("precision")
        quantization = cfg.get("quantization")
        audit.check("precision_and_quantization_lock",
                    (precision == "bf16" and "quantization" in cfg and quantization is None)
                    or (precision == "nf4" and quantization == NF4),
                    {"precision": precision, "quantization": quantization})
        if source.name == "formal_v1":
            audit.check("formal_400_seed_lock", cfg.get("n") == 400 and cfg.get("seed") == 20261027
                        and precision == "bf16" and quantization is None,
                        {"n": cfg.get("n"), "seed": cfg.get("seed"), "precision": precision})
        if source.name == "pilot_v2_bf16":
            audit.check("pilot_v2_protocol_lock", cfg.get("n") == 24 and cfg.get("seed") == 20261026
                        and precision == "bf16" and quantization is None,
                        {"n": cfg.get("n"), "seed": cfg.get("seed"), "precision": precision})
        snap_measure = source / "source_snapshot/scripts/rebuttal_natural_measure.py"
        snap_helper = source / "source_snapshot/rebuttal/lib/natural_chain.py"
        if snap_measure.is_file():
            audit.check("measurement_source_snapshot_sha", sha(snap_measure) == cfg.get("source_sha256"), sha(snap_measure))
        else:
            audit.check("measurement_source_snapshot_sha", False, str(snap_measure))
        if snap_helper.is_file():
            audit.check("helper_source_snapshot_sha", sha(snap_helper) == cfg.get("helper_sha256"), sha(snap_helper))
        else:
            audit.check("helper_source_snapshot_sha", False, str(snap_helper))

        generation_dir = source / "generations" / cfg.get("generation_model", "3b")
        generation_paths = sorted(generation_dir.glob("*.json"))
        generations = {}
        generation_hashes = {}
        for path in generation_paths:
            try:
                record = load_json(path)
                idx = int(record["dataset_index"])
                audit.check("generation_filename_and_index", path.name == f"gsm8k_{idx:04d}.json",
                            {"path": path.name, "index": idx})
                audit.check("generation_config_hash", record.get("config_hash") == protocol_hash, {"index": idx})
                audit.check("generation_model_revision", record.get("model_revision")
                            == REVISION.get(cfg.get("generation_model")), {"index": idx})
                generation_hashes[idx] = sha(path)
                generations[idx] = record
            except Exception as exc:
                audit.check("generation_json_read", False, {"path": str(path), "error": repr(exc)})
        expected_ids = set(cfg.get("example_ids", []))
        audit.check("complete_generation_record_set", set(generations) == expected_ids,
                    {"expected": len(expected_ids), "actual": len(generations)})
        manifest_shas = validate_dataset_and_assets(cfg, generations, audit)
        for idx, record in generations.items():
            audit.check("generation_manifest_sha", record.get("model_asset_manifest_sha256")
                        == manifest_shas.get(cfg.get("generation_model")), {"index": idx})
            independent_case(record, audit)
            derived_accept, derived_reason, derived_equations = independently_derive_decision(record)
            stored_decision = record.get("decision", {})
            audit.check("generation_decision_rederived",
                        derived_accept == bool(stored_decision.get("accepted"))
                        and derived_reason == stored_decision.get("reason"),
                        {"index": idx, "stored": [stored_decision.get("accepted"), stored_decision.get("reason")],
                         "independent": [derived_accept, derived_reason]})
            stored_case = stored_decision.get("case") if isinstance(stored_decision, dict) else None
            if isinstance(stored_decision, dict) and stored_decision.get("accepted") and isinstance(stored_case, dict):
                recorded = stored_case.get("equations", [])
                same_equations = len(recorded) == len(derived_equations)
                if same_equations:
                    for saved, parsed in zip(recorded, derived_equations):
                        try:
                            same_equations = same_equations and (
                                safe_fraction(saved["lhs"]) == parsed["lhs_value"]
                                and safe_fraction(saved["rhs"]) == parsed["rhs_value"]
                                and parsed["status"] == "valid"
                            )
                        except Exception:
                            same_equations = False
                audit.check("accepted_case_complete_equation_list", same_equations,
                            {"index": idx, "stored": len(recorded), "independent": len(derived_equations)})
        tokenizers = load_tokenizers(audit)
        model_vocab_sizes = {}
        for model, directory in (("3b", "Qwen2.5-3B-Instruct"),
                                 ("1.5b", "Qwen2.5-1.5B-Instruct")):
            config_path = ASSETS / directory / "config.json"
            try:
                model_config = load_json(config_path)
                model_vocab_sizes[model] = int(model_config["vocab_size"])
                audit.check("model_config_vocab_size", model_vocab_sizes[model] == 151936,
                            {"model": model, "vocab_size": model_vocab_sizes[model]})
            except Exception as exc:
                audit.check("model_config_vocab_size", False,
                            {"model": model, "error": repr(exc)})
        for idx, record in generations.items():
            validate_generated_outputs(record, tokenizers.get(cfg.get("generation_model")), cfg, audit)

        accepted = {idx for idx, rec in generations.items() if rec.get("decision", {}).get("accepted") is True}
        rejected = {idx for idx in generations if idx not in accepted}
        rejection_reasons = dict(Counter(generations[i].get("decision", {}).get("reason") for i in rejected))
        models = [m for m in ("3b", "1.5b") if (source / f"progress_evaluate_{m}.json").is_file()]
        audit.check("evaluation_model_set", len(models) in (1, 2), models)
        evals = {}
        per_lookup = {}
        per_rows = []
        model_s_valid = {}
        scale_values = {}
        length_data = {}
        histogram_case_count = 0
        histogram_row_count = 0
        input_hashes = {"protocol_config.json": sha(protocol_path)}
        input_hashes.update({str(p.relative_to(source)): sha(p) for p in generation_paths})
        progress_gen = source / f"progress_generate_{cfg.get('generation_model')}.json"
        if progress_gen.is_file():
            input_hashes[str(progress_gen.relative_to(source))] = sha(progress_gen)
            pg = load_json(progress_gen)
            audit.check("generation_progress_config_and_status", pg.get("config_hash") == protocol_hash
                        and pg.get("phase") == "generate" and pg.get("model") == cfg.get("generation_model")
                        and pg.get("status") == "measured_pending_review", pg)
            audit.check("generation_progress_counts", pg.get("completed") == cfg.get("n")
                        and pg.get("eligible") == len(accepted),
                        {"completed": pg.get("completed"), "eligible": pg.get("eligible")})
        else:
            audit.check("generation_progress_config_and_status", False, str(progress_gen))

        # Add private pointers to the immutable source for record-local checks.
        cfg_private = dict(cfg)
        cfg_private["_generation_dir"] = generation_dir
        for model in models:
            progress_path = source / f"progress_evaluate_{model}.json"
            progress = load_json(progress_path)
            input_hashes[str(progress_path.relative_to(source))] = sha(progress_path)
            audit.check("evaluation_progress_config_and_status",
                        progress.get("config_hash") == protocol_hash and progress.get("phase") == "evaluate"
                        and progress.get("model") == model and progress.get("status") == "measured_pending_review",
                        {"model": model, "progress": progress})
            audit.check("evaluation_progress_counts", progress.get("completed") == cfg.get("n")
                        and progress.get("eligible") == len(accepted), {"model": model})
            folder = source / "evaluations" / model
            paths = sorted(folder.glob("*.json"))
            evals[model] = {}
            audit.check("evaluation_record_set", {int(p.stem.replace("gsm8k_", "")) for p in paths} == accepted,
                        {"model": model, "expected": len(accepted), "actual": len(paths)})
            tokenizer = tokenizers.get(model)
            model_s_valid[model] = set()
            scale_values[model] = {}
            length_data[model] = {}
            for path in paths:
                try:
                    rec = load_json(path)
                    idx = int(rec["dataset_index"])
                    npz_path = path.with_suffix(".npz")
                    audit.check("evaluation_filename_and_index", path.name == f"gsm8k_{idx:04d}.json",
                                {"model": model, "path": path.name})
                    audit.check("evaluation_model_revision_fixed", rec.get("model_revision") == REVISION[model],
                                {"model": model, "index": idx})
                    audit.check("evaluation_manifest_fixed", rec.get("model_asset_manifest_sha256")
                                == manifest_shas.get(model), {"model": model, "index": idx})
                    audit.check("evaluation_protocol_hash", rec.get("config_hash") == protocol_hash,
                                {"model": model, "index": idx})
                    audit.check("evaluation_generation_source_hash", rec.get("generator_record_sha256")
                                == generation_hashes.get(idx), {"model": model, "index": idx})
                    audit.check("evaluation_npz_exists", npz_path.is_file(), {"model": model, "index": idx})
                    if not npz_path.is_file():
                        continue
                    actual_npz_sha = sha(npz_path)
                    audit.check("evaluation_npz_hash", actual_npz_sha == rec.get("logits_sha256"),
                                {"model": model, "index": idx})
                    input_hashes[str(path.relative_to(source))] = sha(path)
                    input_hashes[str(npz_path.relative_to(source))] = actual_npz_sha
                    rec["_model"] = model
                    validate_eval_record(rec, generations[idx], tokenizer, manifest_shas.get(model),
                                         protocol_hash, cfg_private, audit)
                    with np.load(npz_path, allow_pickle=False) as archive:
                        keys = set(archive.files)
                        audit.check("npz_six_matrix_keys", keys == set(MATRIX_KEYS),
                                    {"model": model, "index": idx, "keys": sorted(keys)})
                        matrices = {k: np.asarray(archive[k]) for k in archive.files}
                    targets = rec.get("targets", {})
                    target_shape_ok = all(isinstance(targets.get(t), list) for t in TARGETS)
                    audit.check("npz_matrix_alignment",
                                target_shape_ok and keys == set(MATRIX_KEYS)
                                and all(matrices[k].ndim == 2
                                        and matrices[k].shape[0] == len(targets[k.split("__")[1]])
                                        for k in MATRIX_KEYS), {"model": model, "index": idx})
                    if not target_shape_ok or keys != set(MATRIX_KEYS):
                        continue
                    vocab_sizes = {matrices[k].shape[1] for k in MATRIX_KEYS if matrices[k].ndim == 2}
                    audit.check("npz_common_vocab_and_numeric", len(vocab_sizes) == 1
                                and all(np.issubdtype(matrices[k].dtype, np.number) for k in MATRIX_KEYS),
                                {"model": model, "index": idx, "vocab_sizes": sorted(vocab_sizes)})
                    if len(vocab_sizes) != 1 or any(matrices[k].ndim != 2 for k in MATRIX_KEYS):
                        continue
                    if tokenizer is not None:
                        audit.check("npz_vocab_matches_model_config",
                                    vocab_sizes == {model_vocab_sizes.get(model)},
                                    {"model": model, "index": idx, "vocab": sorted(vocab_sizes),
                                     "model_config_vocab_size": model_vocab_sizes.get(model)})
                    for target_name in TARGETS:
                        target = targets[target_name]
                        tokenizer_size = len(tokenizer) if tokenizer is not None else -1
                        audit.check("candidate_target_eos_alignment", len(target) >= 2
                                    and target[-1] in STOP_IDS
                                    and all(0 <= int(x) < tokenizer_size for x in target)
                                    and tokenizer_size <= next(iter(vocab_sizes)),
                                    {"model": model, "index": idx, "target": target_name})
                    for key in MATRIX_KEYS:
                        audit.check("npz_finite_logits", bool(np.isfinite(matrices[key]).all()),
                                    {"model": model, "index": idx, "matrix": key})
                    # Histogram each original BF16 row once for this case; the
                    # same exact multiplicities are reused for every T/control/EOS.
                    case_cache = prepare_case_cache(matrices, targets)
                    histogram_case_count += 1
                    histogram_row_count += sum(len(rows) for rows in case_cache["histograms"].values())
                    base = sequence_metrics(case_cache, 1.0, False, True)
                    scale = base["scale_T"]
                    if case_cache["reference_scale_status"] == "valid":
                        model_s_valid[model].add(idx)
                        scale_values[model][idx] = scale
                    fact_n = len(targets["factual"]) - 1
                    cf_n = len(targets["counterfactual"]) - 1
                    group = "same_target_length" if fact_n == cf_n else "different_target_length"
                    length_data[model][idx] = (fact_n, cf_n, group)
                    for include_eos in (True, False):
                        for temp in TEMPERATURES:
                            for controlled in (False, True):
                                met = sequence_metrics(case_cache, temp, controlled, include_eos)
                                row = {"model": model, "dataset_index": idx, "temperature": temp,
                                       "controlled": controlled, "include_eos": include_eos,
                                       "score_status": met["score_status"],
                                       "reference_scale_status": met["reference_scale_status"],
                                       "invalid_reason": met["invalid_reason"],
                                       "scale_valid": base["reference_scale_status"] == "valid",
                                       "scale_reference_T1": scale, "factual_answer_tokens": fact_n,
                                       "counterfactual_answer_tokens": cf_n,
                                       "candidate_length_delta": cf_n - fact_n,
                                       "length_group": group, **met}
                                per_lookup[(model, idx, temp, controlled, include_eos)] = row
                                per_rows.append(row)
                    evals[model][idx] = rec
                    del case_cache
                except Exception as exc:
                    audit.check("evaluation_record_and_npz_read", False,
                                {"model": model, "path": str(path), "error": repr(exc)})

        common = set.intersection(*(model_s_valid[m] for m in models)) if models else set()
        audit.check("paired_common_s_indices", all(common <= model_s_valid[m] for m in models), sorted(common))
        for model in models:
            audit.check("evaluation_complete_for_eligible", set(evals[model]) == accepted,
                        {"model": model, "expected": len(accepted), "actual": len(evals[model])})
        matched_original = {i for i in common if all(
            evals[m][i].get("original_correct") and not evals[m].get(i, {}).get("original_censored")
            for m in models if i in evals[m])}
        matched_direct = {i for i in common if all(
            evals[m][i]["direct_answer_readouts"]["factual"]["factual_correct"]
            and not evals[m][i]["direct_answer_readouts"]["factual"]["censored"]
            for m in models if i in evals[m])}
        lengths = length_data
        summaries = _expected_summary(per_lookup, accepted, common, model_s_valid, lengths, models)
        compare_per_example(evidence / "per_example.csv", per_rows, audit, args.tolerance)
        compare_summary(evidence / "sequence_summary.csv", summaries, audit, args.tolerance)
        pairs = _pair_comparisons(models, accepted, common, matched_original, matched_direct,
                                  per_lookup, evals, audit)
        compare_pairs(evidence / "native_paired_differences.csv", pairs, audit, args.tolerance)

        # Reconstruct reliability distributions and behavioral denominator counts.
        reliability = {"scale_S_T1": {}, "A_T1": []}
        for model in models:
            reliability["scale_S_T1"][model] = distribution(list(scale_values[model].values()),
                                                            len(accepted), len(common))
            for controlled, cohort, selected in ((False, "all_eligible", set(accepted)),
                                                 (True, "common_s_valid", set(common))):
                for include_eos in (True, False):
                    vals = [per_lookup[(model, i, 1.0, controlled, include_eos)]["A"]
                            for i in sorted(selected)
                            if per_lookup[(model, i, 1.0, controlled, include_eos)]["score_status"] == "ok"]
                    reliability["A_T1"].append({"model": model, "controlled": controlled,
                                                "include_eos": include_eos, "cohort": cohort,
                                                **distribution(vals, len(accepted), len(common), len(selected))})
        behavior = {}
        for model in models:
            records = evals[model]
            n = len(records)
            behavior[model] = {
                "n_total": n,
                "original_correct_strict_all_eligible": wilson(sum(r["original_correct"] and not r["original_censored"] for r in records.values()), n),
                "edited_follow_strict_all_eligible": wilson(sum(r["edited_follows"] and not r["edited_censored"] for r in records.values()), n),
                "original_censored": sum(bool(r["original_censored"]) for r in records.values()),
                "edited_censored": sum(bool(r["edited_censored"]) for r in records.values()),
                "direct": {},
            }
            for context in CONTEXTS:
                vals = [r["direct_answer_readouts"][context] for r in records.values()]
                parsed = [r for r in vals if r["answer"] is not None and not r["censored"]]
                behavior[model]["direct"][context] = {
                    "n_total": n,
                    "n_parsed_uncensored": len(parsed),
                    "answer_parse_uncensored_coverage": len(parsed) / n if n else None,
                    "censored": sum(bool(r["censored"]) for r in vals),
                    "factual_correct_strict_all_eligible": wilson(sum(r["factual_correct"] and not r["censored"] for r in vals), n),
                    "counterfactual_follow_strict_all_eligible": wilson(sum(r["counterfactual_follow"] and not r["censored"] for r in vals), n),
                }
        controlled_invariance_max = 0.0
        for model in models:
            for idx in accepted:
                for eos in (True, False):
                    ref = per_lookup[(model, idx, 1.0, True, eos)]
                    for temp in TEMPERATURES:
                        now = per_lookup[(model, idx, temp, True, eos)]
                        if ref["score_status"] == "ok" and now["score_status"] == "ok":
                            for metric in SCORE_METRICS:
                                controlled_invariance_max = max(controlled_invariance_max,
                                    abs(ref[metric] - now[metric]))
        audit.check("canonical_temperature_invariance", controlled_invariance_max <= 1e-9,
                    controlled_invariance_max)

        main_analysis_path = evidence / "analysis.json"
        audit.check("analyzer_analysis_exists", main_analysis_path.is_file(), str(main_analysis_path))
        main_analysis = load_json(main_analysis_path) if main_analysis_path.is_file() else {}
        audit.check("analyzer_input_sha_ledger", isinstance(main_analysis.get("input_sha256"), dict), None)
        if main_analysis.get("input_sha256"):
            for rel, expected_sha in main_analysis["input_sha256"].items():
                path = source / rel
                audit.check("analyzer_source_sha_ledger", path.is_file() and sha(path) == expected_sha,
                            {"path": rel, "expected": expected_sha})
        for field, value in (("generated", len(generations)), ("eligible", len(accepted)),
                             ("models_analyzed", models)):
            audit.check("analysis_report_header", main_analysis.get(field) == value,
                        {"field": field, "actual": main_analysis.get(field), "expected": value})
        audit.check("analysis_rejection_counts", main_analysis.get("rejection_reasons") == rejection_reasons,
                    {"actual": main_analysis.get("rejection_reasons"), "expected": rejection_reasons})
        audit.check("analysis_common_s_count", main_analysis.get("common_s_validity", {}).get("n_defined") == len(common),
                    {"expected": len(common)})
        compare_analysis_sequence_drops(main_analysis, summaries, pairs, audit, args.tolerance)

        result.update({
            "protocol_sha256": sha(protocol_path), "protocol_config_hash": protocol_hash,
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "models_analyzed": models,
            "source_sha256": input_hashes,
            "dataset_and_model_manifest_sha256": {
                "dataset": cfg.get("dataset_sha256"), "dataset_manifest": cfg.get("dataset_manifest_sha256"),
                "models": manifest_shas,
            },
            "generation": {
                "n_total": len(generations), "n_correct": sum(bool(r.get("answer_correct")) for r in generations.values()),
                "n_correct_uncensored": sum(bool(r.get("answer_correct")) and not r["generated"].get("hit_token_cap")
                                             for r in generations.values()),
                "n_censored": sum(bool(r["generated"].get("hit_token_cap")) for r in generations.values()),
                "n_accepted": len(accepted), "coverage": len(accepted) / len(generations) if generations else None,
                "n_rejected": len(rejected), "rejection_reasons": rejection_reasons,
                "accepted_dataset_indices": sorted(accepted),
            },
            "evaluation": {"eligible": len(accepted), "model_s_valid": {m: sorted(v) for m, v in model_s_valid.items()},
                           "common_s_valid": sorted(common), "n_common_s_valid": len(common),
                           "matched_original_correct_uncensored": sorted(matched_original),
                           "matched_direct_factual_correct_uncensored": sorted(matched_direct),
                           "coverage": {m: {"n_total": len(accepted), "n_defined": sum(
                               r["score_status"] == "ok" for r in per_rows if r["model"] == m and
                               r["temperature"] == 1.0 and not r["controlled"] and r["include_eos"])}
                               for m in models}},
            "sequence_summary": summaries,
            "reliability": reliability,
            "paired_bootstrap_2000": pairs,
            "behavior": behavior,
            "canonical_controlled_max_temperature_abs_diff": controlled_invariance_max,
            "strict_relative_tolerances": {
                "metrics": sorted(STRICT_RELATIVE_METRICS),
                "rtol": STRICT_RELATIVE_TOLERANCE,
                "atol": STRICT_ABSOLUTE_FLOOR,
                "scale": "max(abs(actual), abs(expected))",
            },
            "numeric_kernel": {
                "row_histogram": "exact unique cached logit values with integer multiplicities",
                "logsumexp": "remove one argmax; math.fsum(multiplicity*exp(shifted)); log1p(tail)",
                "probability_difference": "exp(log_a)*(-expm1(log_b-log_a)), sign handled symmetrically",
                "histogram_scope": "built once for each case's six raw matrices; reused across T and EOS; discarded after that case",
                "histogram_cases": histogram_case_count,
                "histogram_rows": histogram_row_count,
            },
        })
    except Exception as exc:
        audit.check("validator_runtime", False, {"type": type(exc).__name__, "error": str(exc)})
        result["fatal_error"] = {"type": type(exc).__name__, "error": str(exc)}
    result["status"] = "PASS" if not audit.failures else "FAIL"
    result["checks"] = dict(sorted(audit.checks.items()))
    result["check_count"] = int(sum(audit.checks.values()))
    result["failures"] = audit.failures
    result["failure_count"] = len(audit.failures)
    result["max_abs_error"] = audit.max_abs_error
    result["max_relative_error"] = audit.max_relative_error
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output, result)
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True,
                        help="measurement run directory, e.g. outputs/.../pilot_v2_bf16")
    parser.add_argument("--analysis-dir", type=Path, default=None,
                        help="primary analyzer outputs; defaults to rebuttal/evidence/natural_chain/<run name>")
    parser.add_argument("--output", type=Path, default=None,
                        help="independent acceptance JSON; defaults beside analyzer outputs")
    parser.add_argument("--tolerance", type=float, default=1e-8)
    args = parser.parse_args()
    result, output = run(args)
    print(json.dumps({"status": result["status"], "check_count": result["check_count"],
                      "failure_count": result["failure_count"], "max_abs_error": result["max_abs_error"],
                      "output": str(output)}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
