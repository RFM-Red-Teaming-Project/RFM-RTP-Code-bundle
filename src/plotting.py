"""Figure and table helpers (matplotlib). Serif font, grey bars with one accent colour for the proposed method."""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ACCENT, LIGHT, MID, DARK, INK = "#7C001A", "#D3D6DE", "#9CA3AF", "#6F7480", "#000000"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 15,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, path):
    """writes <path>.png (300 dpi) and <path>.pdf"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path + ".png", dpi=300)
    fig.savefig(path + ".pdf")
    plt.close(fig)
    print("saved", path + ".png / .pdf")


def hbar(path, rows, xlabel, xmax, fmt="%.1f%%", ticks=None, left=0.38, height=None):
    """horizontal bars, one per row = (label, value, colour); the value is written at the end of each bar"""
    n = len(rows)
    fig = plt.figure(figsize=(6.67, height or 0.42 * n + 0.75))
    ax = fig.add_axes([left, 0.75 / (0.42 * n + 0.75) if height is None else 0.75 / height, 0.55, 0.0])
    bottom = ax.get_position().y0
    ax.set_position([left, bottom, 0.55, 0.97 - bottom])
    ys = list(range(n))[::-1]
    for y, (label, value, colour) in zip(ys, rows):
        ax.barh(y, value, height=0.62, color=colour)
        ax.text(value + 0.015 * xmax, y, fmt % value, va="center", ha="left", fontweight="bold", fontsize=15, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, xmax)
    if ticks is not None:
        ax.set_xticks(ticks)
    ax.set_xlabel(xlabel)
    save(fig, path)


def vbar_panels(path, panels):
    """side-by-side panels of vertical bars; panel = dict(title, ylabel, ymax, ticks, fmt, bars=[(label, value, colour)])"""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.67, 2.6))
    fs = 12.5
    for ax, p in zip(axes, panels):
        for x, (label, value, colour) in enumerate(p["bars"]):
            ax.bar(x, value, width=0.55, color=colour)
            ax.text(x, value + 0.03 * p["ymax"], p["fmt"] % value, ha="center", va="bottom", fontweight="bold", fontsize=fs, color=INK)
        ax.set_xticks(range(len(p["bars"])))
        ax.set_xticklabels([b[0] for b in p["bars"]], fontsize=fs, linespacing=1.0)
        ax.tick_params(axis="y", labelsize=fs)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.35, len(p["bars"]) - 0.65)
        ax.set_ylim(0, p["ymax"])
        ax.set_yticks(p["ticks"])
        ax.set_ylabel(p["ylabel"], fontsize=fs)
        ax.set_title(p["title"], fontsize=fs, pad=12)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.24, top=0.86, wspace=0.46)
    save(fig, path)


def table(path, header, groups, aligns, widths, note=None, bold=(), rule_after_first_column=False, width=7.6):
    """A booktabs-style table as <path>.png/.pdf, <path>.csv and <path>.tex.

    header   column titles
    groups   [(group title or None, [row, ...])], row = list of cell strings
    aligns   "l" / "c" per column; widths = relative column widths
    bold     set of (group index, row index, column index) cells printed in bold
    note     text under the table (may contain line breaks); width = figure width in inches
    """
    n_rows = sum(len(rows) + (title is not None) for title, rows in groups)
    rh, fs = 0.27, 11.5
    W = width
    note_lines = note.split("\n") if note else []
    H = rh * (n_rows + 1) + 0.16 + 0.07 * (len(groups) - 1) + (0.12 + 0.2 * len(note_lines) if note else 0.0)
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, x1 = 0.08, W - 0.08
    total = float(sum(widths))
    edges = [x0]
    for w in widths:
        edges.append(edges[-1] + (x1 - x0) * w / total)

    def cell(col, y, s, weight="normal", indent=0.0):
        if aligns[col] == "l":
            ax.text(edges[col] + 0.06 + indent, y, s, ha="left", va="center", fontsize=fs, fontweight=weight, color=INK)
        else:
            ax.text((edges[col] + edges[col + 1]) / 2, y, s, ha="center", va="center", fontsize=fs, fontweight=weight, color=INK)

    def rule(y, lw):
        ax.plot([x0, x1], [y, y], color=INK, lw=lw, solid_capstyle="butt")

    y = H - 0.05
    rule(y, 1.3)
    top = y
    y -= rh / 2 + 0.02
    for c, h in enumerate(header):
        cell(c, y, h, "bold")
    y -= rh / 2 + 0.02
    rule(y, 0.8)
    for gi, (title, rows) in enumerate(groups):
        if gi:
            y -= 0.035
            rule(y, 0.5)
            y -= 0.035
        if title is not None:
            y -= rh / 2
            cell(0, y, title, "bold")
            y -= rh / 2
        for ri, row in enumerate(rows):
            y -= rh / 2
            for c, s in enumerate(row):
                if c and (gi, ri, c) in bold:                  # bold number, plain interval
                    num, _, rest = s.partition(" ")
                    t = ax.text((edges[c] + edges[c + 1]) / 2, y, s, ha="center", va="center", fontsize=fs, color=INK, alpha=0.0)
                    fig.canvas.draw()
                    bb = t.get_window_extent().transformed(ax.transData.inverted())
                    t.remove()
                    ax.text(bb.x0, y, num, ha="left", va="center", fontsize=fs, fontweight="bold", color=INK)
                    ax.text(bb.x1, y, rest, ha="right", va="center", fontsize=fs, color=INK)
                else:
                    cell(c, y, s, indent=0.16 if (c == 0 and title is not None) else 0.0)
            y -= rh / 2
    y -= 0.03
    rule(y, 1.3)
    if rule_after_first_column:
        ax.plot([edges[1], edges[1]], [y, top], color=INK, lw=0.6)
    for i, line in enumerate(note_lines):
        ax.text(x0, y - 0.17 - 0.2 * i, line, ha="left", va="center", fontsize=fs - 1.5, color=INK)
    save(fig, path)

    plain = [(title, [[s for s in row] for row in rows]) for title, rows in groups]
    with open(path + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group"] + list(header))
        for title, rows in plain:
            for row in rows:
                w.writerow([title or ""] + row)
    tex = lambda s: s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("ρ", r"$\rho$").replace("×", r"$\times$").replace("–", "--").replace("“", "``").replace("”", "''")
    lines = [r"\begin{tabular}{" + "".join(aligns) + "}", r"\toprule", " & ".join(r"\textbf{%s}" % tex(h) for h in header) + r" \\", r"\midrule"]
    for gi, (title, rows) in enumerate(plain):
        if gi:
            lines.append(r"\midrule")
        if title is not None:
            lines.append(r"\multicolumn{%d}{l}{\textbf{%s}} \\" % (len(header), tex(title)))
        for ri, row in enumerate(rows):
            cells = []
            for c, s in enumerate(row):
                s2 = tex(s)
                if c and (gi, ri, c) in bold:
                    num, _, rest = s2.partition(" ")
                    s2 = r"\textbf{%s} %s" % (num, rest)
                cells.append((r"\quad " if c == 0 and title is not None else "") + s2)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    lines += ["% " + line for line in note_lines]
    with open(path + ".tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", path + ".csv / .tex")
