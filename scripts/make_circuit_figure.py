"""Draw the VQC / re-uploading circuit and the QSVM fidelity-kernel circuit in the
house style of the notebooks (same palette, font and line weights as the result figures).

Colour code (as in notebooks 01-05):
  classical blue  #2a78d6 : classical data and the classical read-out (linear head, SVM)
  light blue      #cde2fb : data-encoding blocks (the z-score colour of the Bloch figure)
  quantum green   #1baf7a : trainable / quantum processing blocks
  ink #0b0b0b, muted #52514e, light lines #e6e5e0

Usage:  .venv/bin/python scripts/make_circuit_figure.py
Writes results/figures/circuits.{pdf,png}.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"

BLUE, BLUE_L, BLUE_D = "#2a78d6", "#cde2fb", "#0d366b"
GREEN = "#1baf7a"
INK, MUTED, LIGHT = "#0b0b0b", "#52514e", "#e6e5e0"
GREEN_FILL = (0x1b / 255, 0xaf / 255, 0x7a / 255, 0.10)
BLUE_FILL = (0xcd / 255, 0xe2 / 255, 0xfb / 255, 0.55)

N = 7
FEATS = ["hippocampus", "entorhinal", "lat. ventricles", "fusiform", "mid. temporal", "age", "sex"]
GW, GH = 0.62, 0.62          # gate width / height (data units; wire spacing = 1)


def y(i):                     # qubit i (0 = top) -> y coordinate
    return N - 1 - i


def wires(ax, x0, x1):
    for i in range(N):
        ax.plot([x0, x1], [y(i), y(i)], color=MUTED, lw=1.0, zorder=0)


def gate(ax, x, i, text, edge, w=GW, fs=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y(i) - GH / 2), w, GH, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor="white", edgecolor=edge, lw=1.3, zorder=3))
    ax.text(x, y(i), text, ha="center", va="center", fontsize=fs, color=INK, zorder=4)


def tall(ax, x, text, edge, w=0.9, fill="white", fs=9.5, tc=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y(N - 1) - GH / 2), w, (N - 1) + GH,
                                boxstyle="round,pad=0,rounding_size=0.08", facecolor=fill, edgecolor=edge,
                                lw=1.3, zorder=3))
    ax.text(x, (N - 1) / 2, text, ha="center", va="center", fontsize=fs, color=tc, rotation=90, zorder=4)


def group(ax, x0, x1, fill, edge, label, label_color):
    ax.add_patch(FancyBboxPatch((x0, -0.55), x1 - x0, N - 1 + 1.1, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor=fill, edgecolor=edge, lw=1.0, ls=(0, (4, 2.5)), zorder=1))
    ax.text((x0 + x1) / 2, N - 1 + 0.75, label, ha="center", va="bottom", fontsize=9.5, color=label_color)


def cnot(ax, x, c, t):
    ax.plot([x, x], [y(c), y(t)], color=INK, lw=1.1, zorder=2)
    ax.add_patch(Circle((x, y(c)), 0.09, color=INK, zorder=4))
    ax.add_patch(Circle((x, y(t)), 0.19, facecolor="white", edgecolor=INK, lw=1.1, zorder=4))
    ax.plot([x - 0.19, x + 0.19], [y(t), y(t)], color=INK, lw=1.1, zorder=5)
    ax.plot([x, x], [y(t) - 0.19, y(t) + 0.19], color=INK, lw=1.1, zorder=5)


def meter(ax, x, i):
    ax.add_patch(Rectangle((x - 0.28, y(i) - 0.26), 0.56, 0.52, facecolor="white", edgecolor=INK, lw=1.0, zorder=3))
    ax.add_patch(Arc((x, y(i) - 0.14), 0.36, 0.36, theta1=0, theta2=180, color=INK, lw=0.9, zorder=4))
    ax.annotate("", xy=(x + 0.17, y(i) + 0.17), xytext=(x, y(i) - 0.14),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=6), zorder=5)


def cwire(ax, x0, x1, i):
    for d in (-0.045, 0.045):
        ax.plot([x0, x1], [y(i) + d, y(i) + d], color=BLUE, lw=0.8, zorder=0)


def bracket(ax, x0, x1, yb, text):
    ax.plot([x0, x0, x1, x1], [yb + 0.15, yb, yb, yb + 0.15], color=MUTED, lw=1.0)
    ax.text((x0 + x1) / 2, yb - 0.18, text, ha="center", va="top", fontsize=8.5, color=MUTED, linespacing=1.35)


def panel_a(ax):
    xs = 0.0
    wires(ax, xs, 10.45)
    for i in range(N):
        ax.text(xs - 0.15, y(i), rf"$z_{i + 1}$  {FEATS[i]}   $|0\rangle$", ha="right", va="center", fontsize=8.5,
                color=MUTED)
    # encoding block S_l(z)
    group(ax, 0.3, 2.2, BLUE_FILL, BLUE, r"encoding $S_\ell(\mathbf{z})$", BLUE_D)
    for i in range(N):
        gate(ax, 1.25, i, r"$R_Y(\theta_\ell(z_{%d}))$" % (i + 1), BLUE, w=1.6, fs=7.5)
    # trainable layer U(w^l)
    group(ax, 2.4, 9.85, GREEN_FILL, GREEN, r"trainable layer $U(\mathbf{w}^{(\ell)})$", "#0e6b4a")
    for i in range(N):
        gate(ax, 3.2, i, r"Rot$(\mathbf{w}^{(\ell)}_{%d})$" % (i + 1), GREEN, w=1.45, fs=7.5)
    for i in range(N):                                    # CNOT ring, range r_l = 1 shown
        cnot(ax, 4.35 + 0.8 * i, i, (i + 1) % N)
    bracket(ax, 0.3, 9.85, -0.85,
            r"repeated for layers $\ell = 1, 2, 3$  (CNOT range $r_\ell = 1, 2, 3$; range 1 shown)" "\n"
            r"VQC: encode once ($\theta_1=\theta$);  re-uploading: $\theta_\ell=\theta$ (full) or $\theta/L$ (split)")
    for i in range(N):
        meter(ax, 10.55, i)
        cwire(ax, 10.85, 11.6, i)
    tall(ax, 12.0, "linear head", BLUE, w=0.85, fill=BLUE, tc="white")
    ax.text(11.25, N - 1 + 0.75, r"$\langle Z_i\rangle$", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.annotate("", xy=(13.45, (N - 1) / 2), xytext=(12.45, (N - 1) / 2),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color=BLUE))
    ax.text(13.6, (N - 1) / 2, r"$\hat{y}$", ha="left", va="center", fontsize=12, color=INK)
    ax.set_xlim(-3.9, 14.2)
    ax.set_title("(a) VQC and data re-uploading circuit (71 parameters)", fontsize=11, color=INK, pad=22)


def panel_b(ax):
    wires(ax, 0.0, 6.2)
    for i in range(N):
        ax.text(-0.15, y(i), rf"$x_{i + 1}$   $|0\rangle$", ha="right", va="center", fontsize=8.5, color=MUTED)
    group(ax, 0.3, 4.25, GREEN_FILL, GREEN, r"feature map $U_\Phi(\mathbf{x})$, $\times\, r$", "#0e6b4a")
    for i in range(N):
        gate(ax, 0.85, i, r"$H$", GREEN, w=0.55, fs=8.5)
        gate(ax, 2.0, i, r"$R_Z(2x_{%d})$" % (i + 1), GREEN, w=1.25, fs=7.5)
    tall(ax, 3.55, r"$U_{ZZ}(\mathbf{x})$", GREEN, w=0.85)
    tall(ax, 5.05, r"$U_\Phi^\dagger(\mathbf{x}')$", GREEN, w=0.85)
    for i in range(N):
        meter(ax, 6.2, i)
        cwire(ax, 6.5, 7.25, i)
    tall(ax, 7.6, "SVM", BLUE, w=0.75, fill=BLUE, tc="white")
    ax.text(6.9, N - 1 + 0.75, r"$k(\mathbf{x},\mathbf{x}')$", ha="center", va="bottom", fontsize=9.5, color=INK)
    bracket(ax, 0.3, 6.5, -0.85,
            r"$x_i=\gamma\,\phi(z_i)$, $\phi$: linear or arctan" "\n"
            r"$k(\mathbf{x},\mathbf{x}')=|\langle\Phi(\mathbf{x})|\Phi(\mathbf{x}')\rangle|^2$")
    ax.set_xlim(-1.4, 8.3)
    ax.set_title("(b) QSVM fidelity kernel", fontsize=11, color=INK, pad=22)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [18.1, 9.7], "wspace": 0.04})
    for ax in (a, b):
        ax.set_ylim(-2.25, N - 1 + 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
    panel_a(a)
    panel_b(b)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"circuits.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIG / "circuits.pdf")


if __name__ == "__main__":
    main()
