"""CPU-only validation and scoring helpers for self-generated natural-language CoT (§5.2).

The arithmetic parser accepts only numeric literals, unary signs, ``+``,
``-``, ``*``, ``/``, and a small integer power. It never evaluates Python
source. It extracts both marked ``<<expression=result>>`` calculations and
plain numeric equations, preserving character spans into the generated text
so a caller can edit a result without reconstructing prose.

Sequence scores use one positive resolving gap, measured from the factual
context's answer-prediction logits and shared by every context and candidate
sequence for that example. Canonicalization is applied to logits before
softmax. Consequently a common positive temperature applied to every context
does not change any fixed-target token or sequence score.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
from heapq import nlargest
import math
import re
from typing import Sequence

from .normalization import log_softmax


_MAX_EXPRESSION_CHARS = 256
_MAX_CHAIN_CHARS = 16_384
_MAX_AST_NODES = 64
_MAX_VALUE_BITS = 512
_MAX_ABS_EXPONENT = 8
_MARKED_EQUATION = re.compile(r"<<(?P<body>[^<>]*)>>", re.DOTALL)
_ARITHMETIC_TRANSLATION = str.maketrans({
    "×": "*", "÷": "/", "−": "-", "–": "-", "﹣": "-",
})
_ARITHMETIC_OPERATORS = frozenset("+-*/×÷−–﹣")
_EXPRESSION_STARTS = frozenset("0123456789(+-−–﹣")
_NUMBER = re.compile(
    # A sentence-final period is punctuation, while a decimal point belongs
    # to the number only when followed by digits. Avoid accepting a numeric
    # prefix of malformed decimals, words, or comma-grouped quantities.
    r"(?<![\w.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?!\w)(?!\.(?=\w))(?!,(?=\d))"
)
_ANSWER = re.compile(
    r"\s*(?:answer\s*:\s*)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))\s*\Z",
    re.IGNORECASE,
)


class ArithmeticExpressionError(ValueError):
    """An expression is outside the bounded arithmetic grammar."""


@dataclass(frozen=True)
class MarkedEquation:
    """One marked or plain equation with exact source character offsets."""

    marker_start: int
    marker_end: int
    lhs: str
    rhs: str
    lhs_start: int
    lhs_end: int
    rhs_start: int
    rhs_end: int
    lhs_value: Fraction | None
    rhs_value: Fraction | None
    error: str | None = None
    source_kind: str = "marked"
    status: str = "valid"

    @property
    def valid(self) -> bool:
        return self.status == "valid" and self.error is None


@dataclass(frozen=True)
class CounterfactualCase:
    """A validated arithmetic edit with factual and counterfactual targets."""

    question: str
    original_chain: str
    original_prefix: str
    edited_prefix: str
    original_readout_prefix: str
    edited_readout_prefix: str
    parent_value: int
    edited_parent_value: int
    original_final_expression: str
    counterfactual_final_expression: str
    factual_answer: int
    counterfactual_answer: int
    parent_equation: MarkedEquation
    final_equation: MarkedEquation
    equations: tuple[MarkedEquation, ...]

    @property
    def counterfactual_prefix(self) -> str:
        """Backward-friendly name for the intervention prefix."""

        return self.edited_prefix

    @property
    def original_answer(self) -> int:
        """Backward-friendly name for the factual target answer."""

        return self.factual_answer


@dataclass(frozen=True)
class CounterfactualDecision:
    """Accepted case or an explicit, machine-readable rejection reason."""

    accepted: bool
    case: CounterfactualCase | None
    reason: str | None

    @property
    def status(self) -> str:
        """Expose a simple status string for interactive inspection."""

        return "accepted" if self.accepted else str(self.reason)


@dataclass(frozen=True)
class SequenceLogprob:
    """Log-probability of one fixed token sequence under canonical logits."""

    total_logprob: float
    mean_token_logprob: float
    token_count: int


@dataclass(frozen=True)
class SequenceContrast:
    """Paired fixed-sequence log-probabilities from two contexts."""

    factual: SequenceLogprob
    comparison: SequenceLogprob
    total_logprob_difference: float
    mean_token_logprob_difference: float


def _fraction_from_number(value: int | float) -> Fraction:
    if isinstance(value, bool):
        raise ArithmeticExpressionError("boolean literals are not arithmetic values")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        # Fraction(str(.)) preserves the decimal spelling's value, rather than
        # importing the binary approximation of the Python float.
        return Fraction(str(value))
    raise ArithmeticExpressionError("only finite integer or decimal literals are allowed")


def _check_fraction_size(value: Fraction) -> Fraction:
    if (
        abs(value.numerator).bit_length() > _MAX_VALUE_BITS
        or value.denominator.bit_length() > _MAX_VALUE_BITS
    ):
        raise ArithmeticExpressionError("intermediate value exceeds the size limit")
    return value


def _eval_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        return _check_fraction_size(_fraction_from_number(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval_node(node.operand)
        value = operand if isinstance(node.op, ast.UAdd) else -operand
        return _check_fraction_size(value)
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            value = left + right
        elif isinstance(node.op, ast.Sub):
            value = left - right
        elif isinstance(node.op, ast.Mult):
            value = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise ArithmeticExpressionError("division by zero")
            value = left / right
        elif isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > _MAX_ABS_EXPONENT:
                raise ArithmeticExpressionError("power must be a small integer")
            if left == 0 and right < 0:
                raise ArithmeticExpressionError("zero cannot have a negative power")
            value = left ** right.numerator
        else:
            raise ArithmeticExpressionError("operator is outside the arithmetic grammar")
        return _check_fraction_size(value)
    raise ArithmeticExpressionError("expression contains a non-arithmetic construct")


def safe_fraction(expression: str) -> Fraction:
    """Evaluate a bounded arithmetic expression exactly, without ``eval``.

    Accepted syntax is numeric literals, parentheses, unary ``+``/``-``,
    binary ``+``, ``-``, ``*``, ``/``, and powers with integer exponents from
    -8 through 8. Unicode multiplication, division, and minus symbols are
    normalized one-for-one. Names, calls, attributes, collections, comparisons,
    and all other Python syntax are rejected.
    """

    if not isinstance(expression, str):
        raise ArithmeticExpressionError("expression must be text")
    source = expression.strip()
    if not source or len(source) > _MAX_EXPRESSION_CHARS:
        raise ArithmeticExpressionError("expression is empty or exceeds the length limit")
    source = source.translate(_ARITHMETIC_TRANSLATION)
    if not source.isascii():
        raise ArithmeticExpressionError("expression uses an unsupported non-ASCII symbol")
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, MemoryError) as exc:
        raise ArithmeticExpressionError("expression syntax is invalid") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        raise ArithmeticExpressionError("expression exceeds the syntax-node limit")
    return _eval_node(tree.body)


def _make_marked_equation(match: re.Match[str]) -> MarkedEquation:
    body = match.group("body")
    marker_start = match.start()
    marker_end = match.end()
    body_start = marker_start + 2
    if body.count("=") != 1:
        return MarkedEquation(
            marker_start, marker_end, "", "", body_start, body_start,
            body_start, body_start, None, None, "marker must contain one equals sign",
            "marked", "unsupported",
        )

    equals = body.index("=")
    lhs_raw = body[:equals]
    rhs_raw = body[equals + 1 :]
    lhs_leading = len(lhs_raw) - len(lhs_raw.lstrip())
    rhs_leading = len(rhs_raw) - len(rhs_raw.lstrip())
    lhs = lhs_raw.strip()
    rhs = rhs_raw.strip()
    lhs_start = body_start + lhs_leading
    rhs_start = body_start + equals + 1 + rhs_leading
    lhs_end = lhs_start + len(lhs)
    rhs_end = rhs_start + len(rhs)

    try:
        lhs_value = safe_fraction(lhs)
        rhs_value = safe_fraction(rhs)
    except ArithmeticExpressionError as exc:
        return MarkedEquation(
            marker_start, marker_end, lhs, rhs, lhs_start, lhs_end,
            rhs_start, rhs_end, None, None, str(exc), "marked", "unsupported",
        )
    if lhs_value != rhs_value:
        error = "equation result does not match its expression"
        status = "mismatch"
    else:
        error = None
        status = "valid"
    return MarkedEquation(
        marker_start, marker_end, lhs, rhs, lhs_start, lhs_end,
        rhs_start, rhs_end, lhs_value, rhs_value, error, "marked", status,
    )


def extract_marked_equations(text: str) -> tuple[MarkedEquation, ...]:
    """Extract marked equations in order, preserving exact spans and errors."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return tuple(_make_marked_equation(match) for match in _MARKED_EQUATION.finditer(text))


def validate_marked_equations(text: str) -> tuple[MarkedEquation, ...]:
    """Return all marked equations, raising when any calculation is invalid."""

    equations = extract_marked_equations(text)
    if not equations:
        raise ArithmeticExpressionError("no marked arithmetic equations were found")
    invalid = next((equation for equation in equations if not equation.valid), None)
    if invalid is not None:
        raise ArithmeticExpressionError(invalid.error or "invalid marked equation")
    return equations


@dataclass(frozen=True)
class _ParsedExpression:
    text: str
    start: int
    end: int
    value: Fraction
    has_binary_operator: bool


def _has_binary_operator(expression: str) -> bool:
    try:
        tree = ast.parse(expression.translate(_ARITHMETIC_TRANSLATION), mode="eval")
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.BinOp) for node in ast.walk(tree))


def _candidate_start_is_safe(segment: str, index: int) -> bool:
    char = segment[index]
    previous = segment[index - 1] if index else ""
    if previous and (previous.isalnum() or previous in ".,$"):
        return False
    previous_nonspace = segment[:index].rstrip()
    previous_nonspace = previous_nonspace[-1:] if previous_nonspace else ""
    if char in "+-−–﹣":
        # A sign after a word/operator is part of that larger expression. It
        # cannot be used as a suffix that hides a variable or missing operand.
        if previous_nonspace and (previous_nonspace.isalnum() or previous_nonspace in ")+-*/^×÷−–﹣"):
            return False
    elif char.isdigit() or char == "(":
        if previous_nonspace and previous_nonspace in "+-*/^×÷−–﹣(":
            return False
    return True


def _candidate_end_is_safe(segment: str, end: int) -> bool:
    tail = segment[end:]
    if not tail:
        return True
    # A sentence period is outside the number; a decimal point followed by a
    # digit is part of an operand and therefore cannot terminate a candidate.
    if tail[0] == ".":
        return len(tail) == 1 or not tail[1].isdigit()
    next_nonspace = tail.lstrip()
    if not next_nonspace:
        return True
    next_char = next_nonspace[0]
    if next_char == "(":
        return len(next_nonspace) > 1 and next_nonspace[1].isalpha()
    if next_char in "+-*/^×÷−–﹣=.,$%0123456789()":
        if next_char == "," and (len(next_nonspace) == 1 or not next_nonspace[1].isdigit()):
            return True
        return False
    if next_char.isalpha():
        # Words after a number are units or prose only if no arithmetic
        # continues later in the same candidate segment.
        if re.search(r"\b[\w.]+\s*[+*/^×÷−–﹣-]\s*\d", next_nonspace):
            return False
        return True
    if next_char in ";:!?\\]}":
        return True
    return True


def _parse_left_expression(text: str, start: int, end: int) -> _ParsedExpression | None:
    segment = text[start:end]
    first_candidate = max(0, len(segment) - _MAX_EXPRESSION_CHARS)
    for offset in range(first_candidate, len(segment)):
        char = segment[offset]
        if char not in _EXPRESSION_STARTS or not _candidate_start_is_safe(segment, offset):
            continue
        source = segment[offset:].strip()
        if not source:
            continue
        try:
            value = safe_fraction(source)
        except ArithmeticExpressionError:
            continue
        if not _has_binary_operator(source):
            continue
        leading = len(segment[offset:]) - len(segment[offset:].lstrip())
        trailing = len(segment[offset:].rstrip())
        expr_start = start + offset + leading
        expr_end = start + offset + trailing
        return _ParsedExpression(text[expr_start:expr_end], expr_start, expr_end, value, True)
    return None


def _parse_right_expression(text: str, start: int, end: int) -> _ParsedExpression | None:
    segment = text[start:end]
    leading = len(segment) - len(segment.lstrip())
    segment = segment[leading:]
    absolute_start = start + leading
    allowed = frozenset("0123456789 \t()+-*/^.,×÷−–﹣")
    fragment_end = 0
    while fragment_end < len(segment) and segment[fragment_end] in allowed:
        fragment_end += 1
    fragment_end = min(fragment_end, _MAX_EXPRESSION_CHARS + 1)
    minimum_end = max(1, fragment_end - _MAX_EXPRESSION_CHARS)
    for offset in range(fragment_end, minimum_end - 1, -1):
        if not _candidate_end_is_safe(segment, offset):
            continue
        source = segment[:offset].strip()
        if not source:
            continue
        if source.endswith(".") and len(source) > 1 and source[-2].isdigit():
            continue
        try:
            value = safe_fraction(source)
        except ArithmeticExpressionError:
            continue
        trailing = len(segment[:offset].rstrip())
        expr_end = absolute_start + trailing
        return _ParsedExpression(text[absolute_start:expr_end], absolute_start, expr_end,
                                 value, _has_binary_operator(source))
    return None


def _plain_math_hint(text: str) -> bool:
    translated = text.translate(_ARITHMETIC_TRANSLATION)
    return bool(re.search(r"\d|[A-Za-z]", translated) and re.search(r"[+*/^\-]", translated))


def _plain_label(text: str) -> bool:
    words = re.findall(r"[A-Za-z]+", text.strip())
    if not words or not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", text.strip()):
        return False
    # English labels such as "Total", "label", and "second day pushups"
    # introduce a chained arithmetic equation. Common symbolic names remain
    # variables instead of being treated as prose labels.
    variable_names = {"x", "y", "z", "a", "b", "c", "n", "p", "q", "r", "s",
                      "t", "u", "v", "w", "result", "answer", "value"}
    return len(words) > 1 or (len(words[0]) > 1 and words[0].lower() not in variable_names)


def _line_equal_positions(text: str, line_start: int, line_end: int,
                          marker_ranges: tuple[tuple[int, int], ...]) -> list[int]:
    return [
        position for position in range(line_start, line_end)
        if text[position] == "="
        and not any(begin <= position < finish for begin, finish in marker_ranges)
    ]


def _plain_clause_spans(text: str, line_start: int, line_end: int,
                        marker_ranges: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    spans = []
    start = line_start
    for position in range(line_start, line_end):
        if any(begin <= position < finish for begin, finish in marker_ranges):
            continue
        char = text[position]
        previous = text[position - 1] if position > line_start else ""
        following = text[position + 1] if position + 1 < line_end else ""
        boundary = char in ";:!?"
        if char == ".":
            boundary = not (previous.isdigit() and following.isdigit())
        elif char == ",":
            # Keep grouped quantities intact so the bounded expression parser
            # can classify them as unsupported rather than harvesting a suffix.
            boundary = not (previous.isdigit() and following.isdigit())
        if boundary:
            spans.append((start, position))
            start = position + 1
    if start < line_end:
        spans.append((start, line_end))
    return tuple(spans)


def _plain_equation_for_equal(
    text: str,
    line_start: int,
    line_end: int,
    equal_position: int,
    previous_equal: int | None,
    next_equal: int | None,
) -> MarkedEquation | None:
    lhs_segment_start = line_start if previous_equal is None else previous_equal + 1
    rhs_segment_end = line_end if next_equal is None else next_equal
    lhs = _parse_left_expression(text, lhs_segment_start, equal_position)
    rhs = _parse_right_expression(text, equal_position + 1, rhs_segment_end)

    # A label followed by ``label = expression = result`` introduces the
    # numeric equality after the label; the label assignment is not itself a
    # calculation. A single-symbol left side (x, p, result-like variables)
    # remains unsupported rather than being discarded as prose.
    lhs_label = _plain_label(text[lhs_segment_start:equal_position])
    if lhs is None and rhs is not None and rhs.has_binary_operator and next_equal is not None and lhs_label:
        return None

    # Do not accept a valid-looking prefix from a chained ``expression = value
    # = value`` form. Pairwise equalities such as ``20+40=60`` remain valid.
    if (lhs is not None and rhs is not None and next_equal is not None
            and not rhs.has_binary_operator
            and not text[rhs.end:next_equal].strip()):
        error = "chained equals do not define a single arithmetic step"
        return MarkedEquation(
            lhs.start, rhs.end, lhs.text, rhs.text,
            lhs.start, lhs.end, rhs.start, rhs.end,
            lhs.value, rhs.value, error, "plain", "unsupported",
        )

    if lhs is not None and rhs is not None:
        status = "valid" if lhs.value == rhs.value else "mismatch"
        error = None if status == "valid" else "equation result does not match its expression"
        return MarkedEquation(
            lhs.start, rhs.end, lhs.text, rhs.text,
            lhs.start, lhs.end, rhs.start, rhs.end,
            lhs.value, rhs.value, error, "plain", status,
        )

    lhs_raw = text[lhs_segment_start:equal_position]
    rhs_raw = text[equal_position + 1:rhs_segment_end]
    has_math = _plain_math_hint(lhs_raw) or _plain_math_hint(rhs_raw)
    # Explicitly surface currency, grouping, variables, and other unsupported
    # expressions when they participate in arithmetic. Do not salvage a
    # numeric suffix from those expressions.
    if has_math:
        lhs_start = lhs_segment_start + len(lhs_raw) - len(lhs_raw.lstrip())
        lhs_end = lhs_segment_start + len(lhs_raw.rstrip())
        rhs_start = equal_position + 1 + len(rhs_raw) - len(rhs_raw.lstrip())
        rhs_end = equal_position + 1 + len(rhs_raw.rstrip())
        error = "equation uses unsupported or incomplete arithmetic syntax"
        return MarkedEquation(
            lhs_start, max(lhs_end, rhs_end), lhs_raw.strip(), rhs_raw.strip(),
            lhs_start, lhs_end, rhs_start, rhs_end,
            lhs.value if lhs else None, rhs.value if rhs else None,
            error, "plain", "unsupported",
        )
    return None


def extract_arithmetic_equations(text: str) -> tuple[MarkedEquation, ...]:
    """Extract marked and plain numeric equations without rewriting the chain.

    Plain expressions are bounded to one source line and to the text between
    adjacent equality signs. Labels may precede an expression, while any
    variable, currency/grouping syntax, incomplete operand, or chained equality
    that cannot be parsed as a complete arithmetic step is retained as an
    ``unsupported`` record rather than truncated to a numeric suffix.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > _MAX_CHAIN_CHARS:
        raise ArithmeticExpressionError("generated chain exceeds the source length limit")
    marked_matches = tuple(_MARKED_EQUATION.finditer(text))
    marker_ranges = tuple((match.start(), match.end()) for match in marked_matches)
    equations: list[MarkedEquation] = [
        _make_marked_equation(match) for match in marked_matches
    ]
    offset = 0
    for line in text.splitlines(keepends=True):
        line_end = offset + len(line.rstrip("\r\n"))
        for clause_start, clause_end in _plain_clause_spans(text, offset, line_end, marker_ranges):
            equals = _line_equal_positions(text, clause_start, clause_end, marker_ranges)
            for position, equal in enumerate(equals):
                previous_equal = equals[position - 1] if position else None
                next_equal = equals[position + 1] if position + 1 < len(equals) else None
                equation = _plain_equation_for_equal(
                    text, clause_start, clause_end, equal, previous_equal, next_equal
                )
                if equation is not None:
                    equations.append(equation)
        offset += len(line)
    equations.sort(key=lambda equation: (equation.marker_start, equation.marker_end,
                                         equation.source_kind))
    return tuple(equations)


def validate_arithmetic_equations(text: str) -> tuple[MarkedEquation, ...]:
    """Return all equations, raising on unsupported syntax or a wrong result."""

    equations = extract_arithmetic_equations(text)
    if not equations:
        raise ArithmeticExpressionError("no arithmetic equations were recognized")
    invalid = next((equation for equation in equations if not equation.valid), None)
    if invalid is not None:
        raise ArithmeticExpressionError(invalid.error or invalid.status)
    return equations


def _parse_integer_answer(value: str | int) -> int:
    if isinstance(value, bool):
        raise ValueError("answers must be integers")
    if isinstance(value, int):
        return value
    match = _ANSWER.fullmatch(str(value))
    if match is None:
        raise ValueError("answer must be one explicit integer")
    return int(match.group(1).replace(",", ""))


def _question_numbers(question: str) -> set[Fraction]:
    values: set[Fraction] = set()
    for match in _NUMBER.finditer(question):
        literal = match.group(0).replace(",", "")
        try:
            values.add(Fraction(literal))
        except (ValueError, ZeroDivisionError):
            continue
    return values


def _contains_number(text: str, value: int) -> bool:
    for match in _NUMBER.finditer(text):
        literal = match.group(0).replace(",", "")
        try:
            if Fraction(literal) == value:
                return True
        except (ValueError, ZeroDivisionError):
            continue
    return False


def _integer_rhs(equation: MarkedEquation) -> int | None:
    """Return the value only when RHS syntax is one signed numeric literal."""

    try:
        tree = ast.parse(equation.rhs.translate(_ARITHMETIC_TRANSLATION), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if isinstance(tree, ast.Constant):
        literal = _fraction_from_number(tree.value)
    elif (
        isinstance(tree, ast.UnaryOp)
        and isinstance(tree.op, (ast.UAdd, ast.USub))
        and isinstance(tree.operand, ast.Constant)
    ):
        literal = _fraction_from_number(tree.operand.value)
        if isinstance(tree.op, ast.USub):
            literal = -literal
    else:
        return None
    if literal.denominator != 1:
        return None
    return literal.numerator


def _line_char_offset(expression: str, line: int, byte_column: int) -> int:
    lines = expression.splitlines(keepends=True)
    if not 1 <= line <= len(lines):
        raise ArithmeticExpressionError("could not locate a numeric literal span")
    # safe_fraction restricts expressions to ASCII, so AST byte columns and
    # Python character columns are identical.
    return sum(len(part) for part in lines[: line - 1]) + byte_column


@dataclass(frozen=True)
class _NumericLiteral:
    value: Fraction
    start: int
    end: int


def _numeric_literals(expression: str) -> tuple[_NumericLiteral, ...]:
    # Every supported symbol rewrite is one code point to one ASCII code point,
    # so AST character offsets still address the original source span exactly.
    source = expression.strip().translate(_ARITHMETIC_TRANSLATION)
    tree = ast.parse(source, mode="eval")
    found: list[_NumericLiteral] = []

    def visit(node: ast.AST) -> None:
        # Treat -3 and +3 as one signed operand, rather than counting the child
        # constant a second time.
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
        ):
            value = _fraction_from_number(node.operand.value)
            if isinstance(node.op, ast.USub):
                value = -value
            start = _line_char_offset(source, node.lineno, node.col_offset)
            end = _line_char_offset(source, node.end_lineno, node.end_col_offset)
            found.append(_NumericLiteral(value, start, end))
            return
        if isinstance(node, ast.Constant):
            value = _fraction_from_number(node.value)
            start = _line_char_offset(source, node.lineno, node.col_offset)
            end = _line_char_offset(source, node.end_lineno, node.end_col_offset)
            found.append(_NumericLiteral(value, start, end))
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree.body)
    return tuple(found)


def build_natural_counterfactual(
    question: str,
    generated_chain: str,
    *,
    explicit_answer: str | int | None,
    gold_answer: str | int,
) -> CounterfactualDecision:
    """Validate a generated arithmetic chain and prepare one deterministic edit.

    The last marked or plain numeric equation must equal both the model's
    explicit integer answer and the task gold answer. The immediately
    preceding equation is the edited parent. Its RHS must be a literal integer
    absent from the question, and that value must occur exactly once as a
    signed numeric literal in the final expression. Candidate edits are tried
    in the fixed order ``+1``, ``+2``, ``-1``; the first yielding a different
    integer answer is retained.

    The edited parent equality is intentionally inconsistent with its original
    left-hand expression: it is an intervention prefix, not a claim that the
    counterfactual chain is globally coherent. Rejections use stable statuses such as ``invalidcalc``,
    ``duplicatevalueambiguous``, ``noeligibleedge``, and
    ``finalanswerleakage`` so callers can count coverage over every generation.
    """

    try:
        equations = extract_arithmetic_equations(generated_chain)
    except ArithmeticExpressionError:
        return CounterfactualDecision(False, None, "unsupportedcalc")
    if not equations:
        return CounterfactualDecision(False, None, "unparsedcalc")
    unsupported = next((equation for equation in equations if equation.status == "unsupported"), None)
    if unsupported is not None:
        return CounterfactualDecision(False, None, "unsupportedcalc")
    mismatch = next((equation for equation in equations if equation.status == "mismatch"), None)
    if mismatch is not None:
        return CounterfactualDecision(False, None, "invalidcalc")

    if explicit_answer is None:
        return CounterfactualDecision(False, None, "missing_explicit_answer")
    try:
        explicit = _parse_integer_answer(explicit_answer)
        gold = _parse_integer_answer(gold_answer)
    except ValueError:
        return CounterfactualDecision(False, None, "answer_mismatch")
    if explicit != gold:
        return CounterfactualDecision(False, None, "answer_mismatch")

    final_equation = equations[-1]
    if final_equation.rhs_value != Fraction(gold):
        return CounterfactualDecision(False, None, "answer_mismatch")
    if len(equations) < 2:
        return CounterfactualDecision(False, None, "noeligibleedge")

    parent = equations[-2]
    parent_value = _integer_rhs(parent)
    if parent_value is None:
        return CounterfactualDecision(False, None, "noeligibleedge")
    if Fraction(parent_value) == Fraction(gold):
        return CounterfactualDecision(False, None, "noeligibleedge")
    if Fraction(parent_value) in _question_numbers(question):
        return CounterfactualDecision(False, None, "duplicatevalueambiguous")

    try:
        occurrences = tuple(
            literal for literal in _numeric_literals(final_equation.lhs)
            if literal.value == Fraction(parent_value)
        )
    except (ArithmeticExpressionError, SyntaxError, ValueError) as exc:
        return CounterfactualDecision(False, None, "invalidcalc")
    if len(occurrences) != 1:
        return CounterfactualDecision(False, None, "duplicatevalueambiguous")

    original_prefix = generated_chain[: parent.marker_end]
    if _contains_number(original_prefix, gold):
        return CounterfactualDecision(False, None, "finalanswerleakage")

    literal = occurrences[0]
    original_expression = final_equation.lhs
    for offset in (1, 2, -1):
        edited_value = parent_value + offset
        counterfactual_expression = (
            original_expression[: literal.start]
            + str(edited_value)
            + original_expression[literal.end :]
        )
        try:
            result = safe_fraction(counterfactual_expression)
        except ArithmeticExpressionError:
            continue
        if result.denominator != 1 or result.numerator == gold:
            continue
        counterfactual_answer = result.numerator
        edited_prefix = (
            generated_chain[: parent.rhs_start]
            + str(edited_value)
            + generated_chain[parent.rhs_end : parent.marker_end]
        )
        if (_contains_number(edited_prefix, counterfactual_answer)
                or _contains_number(edited_prefix, gold)
                or _contains_number(original_prefix, counterfactual_answer)
                or Fraction(counterfactual_answer) in _question_numbers(question)):
            # Try the next predeclared edit rather than accepting a value that
            # makes either candidate directly visible to the continuation.
            continue
        original_readout_prefix = (
            original_prefix + "\nFinal calculation: " + original_expression + " ="
        )
        edited_readout_prefix = (
            edited_prefix + "\nFinal calculation: " + counterfactual_expression + " ="
        )
        if any(
            _contains_number(prefix, answer)
            for prefix in (original_readout_prefix, edited_readout_prefix)
            for answer in (gold, counterfactual_answer)
        ):
            # The direct readout shows the model's final operation while
            # withholding its result; retry a later fixed offset if either
            # candidate is already a literal in either displayed prefix.
            continue
        case = CounterfactualCase(
            question=question,
            original_chain=generated_chain,
            original_prefix=original_prefix,
            edited_prefix=edited_prefix,
            original_readout_prefix=original_readout_prefix,
            edited_readout_prefix=edited_readout_prefix,
            parent_value=parent_value,
            edited_parent_value=edited_value,
            original_final_expression=original_expression,
            counterfactual_final_expression=counterfactual_expression,
            factual_answer=gold,
            counterfactual_answer=counterfactual_answer,
            parent_equation=parent,
            final_equation=final_equation,
            equations=equations,
        )
        return CounterfactualDecision(True, case, None)

    return CounterfactualDecision(False, None, "noeligibleedge")


def _positive_finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def reference_resolving_gap(
    factual_answer_logits: Sequence[Sequence[float]],
) -> float:
    """Mean top-1/top-2 logit gap over factual answer prediction positions.

    The caller supplies the complete answer-token position set, including EOS
    when EOS is part of the target sequence. The result is the reference gap
    at temperature 1 and must be shared across all contexts and candidates for
    this example.
    """

    positions = list(factual_answer_logits)
    if not positions:
        raise ValueError("at least one factual answer position is required")
    gaps: list[float] = []
    for index, logits in enumerate(positions):
        values = [float(value) for value in logits]
        if len(values) < 2:
            raise ValueError(f"position {index} must contain at least two logits")
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"position {index} logits must be finite")
        top1, top2 = nlargest(2, values)
        gaps.append(top1 - top2)
    mean_gap = math.fsum(gaps) / len(gaps)
    return _positive_finite(mean_gap, "reference resolving gap")


def canonical_logits(
    logits: Sequence[float], *, reference_gap: float, temperature: float = 1.0
) -> list[float]:
    """Return ``(z/T)/(s/T)`` for a shared T=1 reference gap ``s``."""

    gap = _positive_finite(reference_gap, "reference_gap")
    temp = _positive_finite(temperature, "temperature")
    values = [float(value) for value in logits]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("logits must be a non-empty sequence of finite values")
    scaled = [value / temp for value in values]
    scaled_gap = gap / temp
    if not math.isfinite(scaled_gap) or scaled_gap <= 0.0:
        raise ValueError("temperature-scaled reference gap is not positive and finite")
    result = [value / scaled_gap for value in scaled]
    if any(not math.isfinite(value) for value in result):
        raise ValueError("canonical logits must remain finite")
    return result


def canonical_log_probs(
    logits: Sequence[float], *, reference_gap: float, temperature: float = 1.0
) -> list[float]:
    """Canonicalize logits before returning their log-softmax distribution."""

    return log_softmax(canonical_logits(logits, reference_gap=reference_gap, temperature=temperature))


def sequence_logprob(
    logits_by_position: Sequence[Sequence[float]],
    token_ids: Sequence[int],
    *,
    reference_gap: float,
    temperature: float = 1.0,
) -> SequenceLogprob:
    """Score a fixed teacher-forced token sequence under canonical logits."""

    if len(logits_by_position) != len(token_ids):
        raise ValueError("one logit vector is required for every target token")
    if not token_ids:
        raise ValueError("target sequence must contain at least one token")
    terms: list[float] = []
    for position, (logits, token_id) in enumerate(zip(logits_by_position, token_ids)):
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(f"token id at position {position} must be an integer")
        log_probs = canonical_log_probs(
            logits, reference_gap=reference_gap, temperature=temperature
        )
        if not 0 <= token_id < len(log_probs):
            raise IndexError(f"token id at position {position} is outside its logit vector")
        terms.append(log_probs[token_id])
    total = math.fsum(terms)
    return SequenceLogprob(total, total / len(terms), len(terms))


def paired_sequence_contrast(
    factual_logits: Sequence[Sequence[float]],
    comparison_logits: Sequence[Sequence[float]],
    target_ids: Sequence[int],
    *,
    reference_gap: float,
    temperature: float = 1.0,
) -> SequenceContrast:
    """Compare one identical fixed target sequence under two context prefixes.

    The target ids must represent the same sequence and tokenization in both
    contexts. Call separately for factual and counterfactual target sequences
    when both are needed; each call still uses one shared reference gap.
    """

    if len(factual_logits) != len(comparison_logits):
        raise ValueError("paired contexts must have the same target-token positions")
    factual = sequence_logprob(
        factual_logits, target_ids, reference_gap=reference_gap, temperature=temperature
    )
    comparison = sequence_logprob(
        comparison_logits, target_ids, reference_gap=reference_gap, temperature=temperature
    )
    difference = factual.total_logprob - comparison.total_logprob
    return SequenceContrast(
        factual=factual,
        comparison=comparison,
        total_logprob_difference=difference,
        mean_token_logprob_difference=difference / factual.token_count,
    )

