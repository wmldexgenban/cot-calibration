"""Generate Figure 1 (frozen-checkpoint scale mechanism) as vector PDF and PNG preview.

Uses LaTeX/TikZ (`pdflatex`) when available to produce the exact Type-1 vector PDF
used in the AAAI-27 camera-ready paper, and renders a 600-DPI PNG preview via
`pdftoppm` (or falls back to Matplotlib if a TeX distribution is not installed).
"""

import json
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

from pathlib import Path as _Path


def _load_curves(source: Path):
    data = json.loads(source.read_text(encoding="utf-8"))
    temps = data["temps"]
    at_one = temps.index(1.0)
    agg_post = [data["aggregate_rcc_primary_by_T"][str(t)] for t in temps]
    rel_post = [v / agg_post[at_one] for v in agg_post]

    stored_agg = []
    for t in temps:
        runs = [t * run["curve"][str(t)]["rcc_logit"] for run in data["per_seed"].values()]
        stored_agg.append(sum(runs) / len(runs))
    rel_stored = [v / stored_agg[at_one] for v in stored_agg]

    post_upper, post_lower = [], []
    for i, t in enumerate(temps):
        vals = [
            run["curve"][str(t)]["rcc_primary"] / agg_post[at_one]
            for run in data["per_seed"].values()
        ]
        sd = statistics.stdev(vals)
        post_upper.append(rel_post[i] + sd)
        post_lower.append(rel_post[i] - sd)
    return temps, rel_post, rel_stored, post_upper, post_lower


def build_tikz(data: dict) -> str:
    temps = data["temps"]
    at_one = temps.index(1.0)
    agg_post = [data["aggregate_rcc_primary_by_T"][str(t)] for t in temps]
    rel_post = [v / agg_post[at_one] for v in agg_post]

    stored_agg = []
    for t in temps:
        runs = [t * run["curve"][str(t)]["rcc_logit"] for run in data["per_seed"].values()]
        stored_agg.append(sum(runs) / len(runs))
    rel_stored = [v / stored_agg[at_one] for v in stored_agg]

    post_upper, post_lower = [], []
    for i, t in enumerate(temps):
        vals = [
            run["curve"][str(t)]["rcc_primary"] / agg_post[at_one]
            for run in data["per_seed"].values()
        ]
        sd = statistics.stdev(vals)
        post_upper.append(rel_post[i] + sd)
        post_lower.append(rel_post[i] - sd)

    x0, x1 = 11.6, 82.4
    y0, y1 = 9.8, 50.0
    tmin, tmax = 0.12, 3.12
    ymin, ymax = 0.0, 4.35

    def mx(t: float) -> float:
        return x0 + (t - tmin) / (tmax - tmin) * (x1 - x0)

    def my(v: float) -> float:
        return y0 + (v - ymin) / (ymax - ymin) * (y1 - y0)

    def pts(xs, ys) -> str:
        return " -- ".join(f"({mx(x):.3f},{my(y):.3f})" for x, y in zip(xs, ys))

    poly_band = (
        " -- ".join(f"({mx(t):.3f},{my(u):.3f})" for t, u in zip(temps, post_upper))
        + " -- "
        + " -- ".join(
            f"({mx(t):.3f},{my(l):.3f})"
            for t, l in zip(reversed(temps), reversed(post_lower))
        )
        + " -- cycle"
    )

    post_path = pts(temps, rel_post)
    stored_path = pts(temps, rel_stored)
    greedy_path = pts([temps[0], temps[-1]], [1.0, 1.0])

    stored_idx = [0, 2, 4, 6, 8, 9]
    greedy_ts = [temps[1], temps[3], temps[7], 2.6]

    post_markers = "\n  ".join(
        f"\\filldraw[fill=cPost, draw=white, line width=0.55pt] ({mx(t):.3f},{my(v):.3f}) circle[radius=0.62mm];"
        for t, v in zip(temps, rel_post)
    )
    stored_markers = "\n  ".join(
        f"\\filldraw[fill=white, draw=cStored, line width=0.75pt] "
        f"({mx(temps[i]):.3f},{my(rel_stored[i])+0.74:.3f}) -- "
        f"({mx(temps[i])-0.65:.3f},{my(rel_stored[i])-0.48:.3f}) -- "
        f"({mx(temps[i])+0.65:.3f},{my(rel_stored[i])-0.48:.3f}) -- cycle;"
        for i in stored_idx
    )
    greedy_markers = "\n  ".join(
        f"\\filldraw[fill=cGreedy, draw=white, line width=0.5pt] "
        f"({mx(t)-0.50:.3f},{my(1.0)-0.50:.3f}) rectangle ({mx(t)+0.50:.3f},{my(1.0)+0.50:.3f});"
        for t in greedy_ts
    )

    y_ticks_tikz = []
    for yv in [1.0, 2.0, 3.0, 4.0]:
        yy = my(yv)
        grid_style = "cRef, line width=0.6pt, densely dotted" if yv == 1.0 else "cGrid, line width=0.5pt"
        y_ticks_tikz.append(f"\\draw[{grid_style}] ({x0:.3f},{yy:.3f}) -- ({x1:.3f},{yy:.3f});")
        y_ticks_tikz.append(f"\\draw[cAxis, line width=0.6pt] ({x0:.3f},{yy:.3f}) -- ({x0-0.9:.3f},{yy:.3f});")
        y_ticks_tikz.append(
            f"\\node[anchor=east, inner sep=1.2pt, font=\\small] at ({x0-1.1:.3f},{yy:.3f}) {{${int(yv)}$}};"
        )
    y_ticks_tikz.append(f"\\draw[cAxis, line width=0.6pt] ({x0:.3f},{y0:.3f}) -- ({x0-0.9:.3f},{y0:.3f});")
    y_ticks_tikz.append(f"\\node[anchor=east, inner sep=1.2pt, font=\\small] at ({x0-1.1:.3f},{y0:.3f}) {{$0$}};")

    x_ticks_tikz = []
    for xv, lbl in [(0.25, "0.25"), (1.0, "1.0"), (1.5, "1.5"), (2.0, "2.0"), (2.5, "2.5"), (3.0, "3.0")]:
        xx = mx(xv)
        x_ticks_tikz.append(f"\\draw[cAxis, line width=0.6pt] ({xx:.3f},{y0:.3f}) -- ({xx:.3f},{y0-0.9:.3f});")
        x_ticks_tikz.append(
            f"\\node[anchor=north, inner sep=1.2pt, font=\\small] at ({xx:.3f},{y0-1.2:.3f}) {{${lbl}$}};"
        )

    x_t1 = mx(1.0)
    y_t1 = my(1.0)
    x_span = mx(0.25)
    y_top = my(rel_post[0])
    y_bot = my(rel_post[-1])
    x_end = mx(3.0)

    return rf"""\documentclass[10pt]{{standalone}}
\usepackage[T1]{{fontenc}}
\usepackage{{newtxtext}}
\usepackage{{amsmath}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,calc}}

\definecolor{{cPost}}{{HTML}}{{B8331A}}
\definecolor{{cPostFill}}{{HTML}}{{FDF2F0}}
\definecolor{{cStored}}{{HTML}}{{0D6E57}}
\definecolor{{cStoredFill}}{{HTML}}{{ECFDF5}}
\definecolor{{cGreedy}}{{HTML}}{{1B4F8A}}
\definecolor{{cAxis}}{{HTML}}{{1E293B}}
\definecolor{{cGrid}}{{HTML}}{{E2E8F0}}
\definecolor{{cRef}}{{HTML}}{{94A3B8}}
\definecolor{{cCard}}{{HTML}}{{F8FAFC}}
\definecolor{{cBorder}}{{HTML}}{{64748B}}
\definecolor{{cGateFill}}{{HTML}}{{FFF7ED}}
\definecolor{{cGateBorder}}{{HTML}}{{C2410C}}

\begin{{document}}
\begin{{tikzpicture}}[x=1mm, y=1mm, >=Latex]
  \useasboundingbox (0,0) rectangle (84.1, 77.2);

  \filldraw[rounded corners=1.3mm, fill=cCard, draw=cGrid, line width=0.6pt]
    (0.5, 54.0) rectangle (83.6, 76.7);

  \node[draw=cBorder, fill=white, rounded corners=0.9mm, line width=0.65pt,
        minimum width=23.6mm, minimum height=6.3mm, inner sep=1.2pt, font=\small]
        (logits) at (13.8, 71.8) {{Frozen logits $z$}};

  \node[draw=cGateBorder, fill=cGateFill, rounded corners=0.9mm, line width=0.65pt,
        minimum width=19.4mm, minimum height=6.3mm, inner sep=1.2pt, font=\small]
        (scale) at (42.8, 71.8) {{Scale $z/T$}};

  \node[draw=cBorder, fill=white, rounded corners=0.9mm, line width=0.65pt,
        minimum width=23.2mm, minimum height=6.3mm, inner sep=1.2pt, font=\small]
        (softmax) at (70.4, 71.8) {{Softmax $p_T$}};

  \draw[->, draw=cAxis, line width=0.7pt] (logits.east) -- (scale.west);
  \draw[->, draw=cAxis, line width=0.7pt] (scale.east) -- (softmax.west);

  \node[draw=cStored, fill=cStoredFill, rounded corners=0.9mm, line width=0.65pt,
        minimum width=43.2mm, minimum height=6.5mm, inner sep=1.2pt, font=\small]
        (tapPre) at (23.6, 59.2) {{Raw $z$ \& Argmax (invariant)}};

  \node[draw=cPost, fill=cPostFill, rounded corners=0.9mm, line width=0.65pt,
        minimum width=34.2mm, minimum height=6.5mm, inner sep=1.2pt, font=\small]
        (tapPost) at (64.9, 59.2) {{Post-softmax ($11.6\times$)}};

  \fill[cStored] (29.0, 71.8) circle[radius=0.52mm];
  \draw[->, draw=cStored, line width=0.75pt] (29.0, 71.8) -- (29.0, 62.45);
  \draw[->, draw=cPost, line width=0.75pt] (softmax.south) -- (70.4, 62.45);

  {"\n  ".join(y_ticks_tikz)}
  {"\n  ".join(x_ticks_tikz)}

  \draw[cRef, line width=0.6pt, densely dotted] ({x_t1:.3f}, {y0:.3f}) -- ({x_t1:.3f}, {my(1.62):.3f});
  \node[anchor=south, font=\small, text=cAxis, fill=white, inner sep=1.0pt, rounded corners=0.4mm]
    at ({x_t1:.3f}, {my(1.64):.3f}) {{$T{{=}}1$}};

  \fill[cPost, fill opacity=0.16] {poly_band};

  \draw[cStored, line width=1.35pt] {stored_path};
  {stored_markers}

  \draw[cGreedy, line width=1.25pt, densely dashed] {greedy_path};
  {greedy_markers}

  \draw[cPost, line width=1.6pt] {post_path};
  {post_markers}

  \draw[cAxis, line width=0.7pt] ({x_t1:.3f}, {y_t1:.3f}) circle[radius=1.15mm];

  \node[anchor=west, font=\small, text=cPost, fill=white, inner sep=1.0pt, rounded corners=0.4mm]
    at ({x_span+1.7:.3f}, {y_top-0.7:.3f}) {{$3.99\times$ ($11.6\times$ span)}};
  \node[anchor=south east, font=\small, text=cPost, fill=white, inner sep=1.0pt, rounded corners=0.4mm]
    at ({x_end+0.2:.3f}, {y_bot+1.25:.3f}) {{$0.34\times$}};
  \node[anchor=south, font=\small, text=cStored, fill=white, inner sep=1.0pt, rounded corners=0.4mm]
    at ({mx(2.05):.3f}, {my(1.0)+1.35:.3f}) {{$<4\%$ drift}};

  \draw[cAxis, line width=0.7pt] ({x0:.3f}, {y1:.3f}) -- ({x0:.3f}, {y0:.3f}) -- ({x1:.3f}, {y0:.3f});

  \filldraw[fill=white, fill opacity=0.96, text opacity=1.0, draw=cGrid,
            rounded corners=0.8mm, line width=0.55pt]
    (46.0, 32.0) rectangle (82.0, 50.2);

  \fill[cPost, fill opacity=0.18] (47.5, 46.2) rectangle (52.7, 48.2);
  \draw[cPost, line width=1.55pt] (47.5, 47.2) -- (52.7, 47.2);
  \filldraw[fill=cPost, draw=white, line width=0.55pt] (50.1, 47.2) circle[radius=0.60mm];
  \node[anchor=west, font=\small, inner sep=1pt] at (53.6, 47.2) {{Post-softmax score}};

  \draw[cStored, line width=1.35pt] (47.5, 41.1) -- (52.7, 41.1);
  \filldraw[fill=white, draw=cStored, line width=0.75pt]
    (50.1, 41.84) -- (49.45, 40.62) -- (50.75, 40.62) -- cycle;
  \node[anchor=west, font=\small, inner sep=1pt] at (53.6, 41.1) {{Raw logit difference}};

  \draw[cGreedy, line width=1.25pt, densely dashed] (47.5, 35.0) -- (52.7, 35.0);
  \filldraw[fill=cGreedy, draw=white, line width=0.5pt] (49.60, 34.50) rectangle (50.60, 35.50);
  \node[anchor=west, font=\small, inner sep=1pt] at (53.6, 35.0) {{Greedy response}};

  \node[anchor=south, font=\small] at ({0.5*(x0+x1):.3f}, 0.1) {{Evaluation temperature $T$}};
  \node[anchor=north, rotate=90, font=\small] at (0.3, {0.5*(y0+y1):.3f}) {{Readout relative to $T{{=}}1$}};
\end{{tikzpicture}}
\end{{document}}
"""


def _render_matplotlib_fallback(source: Path, target_pdf: Path, target_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temps, rel_post, rel_stored, post_upper, post_lower = _load_curves(source)
    plt.rcParams.update({"font.size": 9.0, "axes.spines.right": False, "axes.spines.top": False})
    fig, (flow, ax) = plt.subplots(
        2, 1, figsize=(3.311, 3.039), height_ratios=(1.15, 4.0), layout="constrained"
    )
    flow.set_axis_off()
    for x, lbl, ec, fc in [
        (0.16, "Frozen logits $z$", "#64748B", "#FFFFFF"),
        (0.50, "Scale $z/T$", "#C2410C", "#FFF7ED"),
        (0.84, "Softmax $p_T$", "#64748B", "#FFFFFF"),
    ]:
        flow.text(
            x, 0.72, lbl, transform=flow.transAxes, ha="center", va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": fc, "edgecolor": ec},
        )
    flow.text(
        0.28, 0.18, "Raw $z$ & Argmax (invariant)", transform=flow.transAxes, ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#ECFDF5", "edgecolor": "#0D6E57"},
    )
    flow.text(
        0.78, 0.18, "Post-softmax ($11.6\\times$)", transform=flow.transAxes, ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FDF2F0", "edgecolor": "#B8331A"},
    )
    ax.fill_between(temps, post_lower, post_upper, color="#B8331A", alpha=0.16)
    ax.plot(temps, rel_post, "o-", ms=4, lw=1.6, color="#B8331A", label="Post-softmax score")
    ax.plot(temps, rel_stored, "^-", ms=4.5, lw=1.4, mfc="white", color="#0D6E57", label="Raw logit difference")
    ax.plot(temps, [1.0] * len(temps), "s--", ms=3.5, lw=1.25, color="#1B4F8A", label="Greedy response")
    ax.set_ylim(0.0, 4.35)
    ax.set_xlabel("Evaluation temperature $T$")
    ax.set_ylabel("Readout relative to $T=1$")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    fig.savefig(target_pdf, facecolor="white")
    fig.savefig(target_png, dpi=600, facecolor="white")
    plt.close(fig)


def render(source: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_pdf = target_dir / "fig_mechanism.pdf"
    target_png = target_dir / "fig_mechanism.png"

    if shutil.which("pdflatex") is None:
        _render_matplotlib_fallback(source, target_pdf, target_png)
        return

    data = json.loads(source.read_text(encoding="utf-8"))
    tikz_code = build_tikz(data)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = _Path(tmpdir)
        (tmp / "fig_mechanism.tex").write_text(tikz_code, encoding="utf-8")
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_mechanism.tex"],
            cwd=tmp,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        shutil.copy2(tmp / "fig_mechanism.pdf", target_pdf)
        if shutil.which("pdftoppm") is not None:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "600", "-singlefile", str(target_pdf), str(tmp / "preview")],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            shutil.copy2(tmp / "preview.png", target_png)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    render(folder / "mechanism_data.json", folder / "figures")
