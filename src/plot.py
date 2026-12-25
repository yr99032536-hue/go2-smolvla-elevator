"""Render the call-aligned command traces using only the standard library."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(rows):
    left, width = 102, 914

    def x(t):
        return left + width * float(t) / 7

    def y(angle):
        return 250 - 1.29 * float(angle)

    def points(key):
        return [f"{x(row['seconds']):.1f},{y(row[key]):.1f}" for row in rows]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="486" viewBox="0 0 1100 486">',
        "<title>Elbow targets after the first accepted call, in external joint degrees</title>",
        '<rect width="1100" height="486" fill="#0b151f" rx="14"/>',
        '<g fill="#b4c6d1" font-size="19" font-family="DejaVu Sans, sans-serif">',
        '<text x="45" y="53" font-size="24" fill="white" font-weight="bold">Elbow target (°)</text>',
        '<text x="385" y="53" fill="#54dec4">Teacher median + P10–90 (200)</text>',
        '<text x="773" y="53" fill="#ffdc51">SmolVLA calls (3)</text>',
    ]
    for v in (-100, -50, 0, 50, 100):
        svg.append(f'<path d="M{left} {y(v)}h{width}" stroke="#314351"/>')
        svg.append(f'<text x="83" y="{y(v) + 7}" text-anchor="end">{v}</text>')
    for t in range(8):
        svg.append(f'<text x="{x(t)}" y="415" text-anchor="middle">{t}</text>')
    band = " ".join(points("teacher_p90") + points("teacher_p10")[::-1])
    svg.append(f'<polygon points="{band}" fill="#54dec4" opacity=".24"/>')
    for k in rows[0]:
        if k.startswith("seed_") or k == "teacher_p50":
            col = "#ffdc51" if k.startswith("seed_") else "#54dec4"
            path = " ".join(points(k))
            svg.append(
                f'<polyline points="{path}" fill="none" stroke="{col}" stroke-width="3"/>'
            )
    svg.extend(
        [
            '<text x="560" y="458" text-anchor="middle">Seconds after first accepted call</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    with (ROOT / "data/elbow.csv").open(encoding="utf-8") as f:
        graph = render(list(csv.DictReader(f)))
    (ROOT / "assets/elbow.svg").write_text(graph, encoding="utf-8")
