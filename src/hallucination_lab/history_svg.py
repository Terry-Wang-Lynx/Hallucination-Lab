"""Render the score history in a run report without a plotting dependency."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .results import StepRecord


def render_history_svg(
    history: tuple[StepRecord, ...], *, final: StepRecord | None, best: StepRecord | None,
) -> str | None:
    """Plot the committed scores, marking the two records chosen by the engine."""
    if not history:
        return None

    first, last = history[0].step, history[-1].step
    scores = [record.score for record in history]
    low, high = min(scores), max(scores)
    left, right, top, bottom = 110, 690, 60, 228

    def x(step: int) -> float:
        if last == first:
            return (left + right) / 2
        return left + (right - left) * (step - first) / (last - first)

    # Keep nearby scores distinct. Only halve the operands if the span overflows.
    scale = 2.0 if math.isinf(high - low) else 1.0

    def y(score: float) -> float:
        if high == low:
            return (top + bottom) / 2
        fraction = (high / scale - score / scale) / (high / scale - low / scale)
        return top + (bottom - top) * fraction

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="284" viewBox="0 0 720 284" role="img">',
        '<title>Score history</title>',
        '<rect width="720" height="284" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="15" fill="#243e5e">',
        '<text x="28" y="30" font-size="16" font-weight="bold">Score</text>',
        '<text x="400" y="273" text-anchor="middle">Step</text>',
    ]
    # A single evaluation and a flat series each need only one tick on that axis.
    total = low + high
    midpoint = total / 2 if math.isfinite(total) else low / 2 + high / 2
    for score in dict.fromkeys((high, midpoint, low)):
        pos = y(score)
        svg.extend([
            f'<path d="M{left} {pos:.1f}H{right}" stroke="#d8e1eb"/>',
            f'<text x="{left - 12}" y="{pos + 5:.1f}" text-anchor="end">{score:.5g}</text>',
        ])
    for step in sorted({first, (first + last) // 2, last}):
        svg.append(f'<text x="{x(step):.1f}" y="252" text-anchor="middle">{step}</text>')

    if len(history) > 1:
        points = " ".join(f"{x(r.step):.2f},{y(r.score):.2f}" for r in history)
        svg.append(f'<polyline points="{points}" fill="none" stroke="#315885" '
                   'stroke-width="2.5" stroke-linejoin="round"/>')

    markers = [("Best", best, "#087769"), ("Final", final, "#253f70")]
    if best is not None and final is not None and best.step == final.step:
        markers = [("Best &amp; Final", best, "#253f70")]
    for i, (name, record, color) in enumerate(markers):
        if record is None:
            continue
        label = f"{name}: step {record.step} ({record.score:.5g})"
        svg.extend([
            f'<circle cx="{x(record.step):.2f}" cy="{y(record.score):.2f}" '
            f'r="5.5" fill="{color}" stroke="white" stroke-width="1.5"/>',
            f'<text x="{420 + i * 270}" y="30" fill="{color}" text-anchor="end">{label}</text>',
        ])
    return "\n".join([*svg, "</g>", "</svg>", ""])
