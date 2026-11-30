"""Vector schematics of the decoder and the detector projection."""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from style import DOUBLE, PALETTE, SINGLE, subplots


def canvas(ax, letter, title):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.text(0, 0.98, letter, weight="bold", size=8, va="top")
    ax.annotate(title, (0, 0.98), xytext=(12, 0), textcoords="offset points",
                weight="bold", va="top")


def block(ax, left, right, y, text, color="black", height=0.34):
    ax.add_patch(Rectangle((left, y-height/2), right-left, height, facecolor="white",
                           edgecolor=PALETTE[color], linewidth=0.75))
    ax.text((left+right)/2, y, text, ha="center", va="center", linespacing=1.4)


def arrow(ax, start, end, color="black"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.75, color=PALETTE[color],
                                 shrinkA=0, shrinkB=0))


def architecture():
    fig, (top, bottom) = subplots(DOUBLE, 91, 2, 1)
    canvas(top, "a", "Shared CrossMPT processes the measurement history")
    top.text(0.008, 0.74, "Detector features\nafter edge mixing", va="center")
    top.text(0.008, 0.39, "Recurrent\nstate update", va="center")
    top.text(0.008, 0.095, "Hidden states", va="center")
    for index, t in enumerate(("0", "1", "T")):
        left = (0.18, 0.43, 0.80)[index]
        right = left + 0.17
        center = (left+right)/2
        top.text(center, 0.76, rf"$\widetilde X_{t}\in\mathbb{{R}}^{{n\times 96}}$",
                 ha="center", va="center")
        arrow(top, (center, 0.69), (center, 0.55))
        block(top, left, right, 0.39, f"CrossMPT\n$\\mathcal{{T}}_\\theta$ + noise $p$", "blue", 0.32)
        arrow(top, (center, 0.23), (center, 0.15), "blue")
        top.text(center, 0.08, rf"$(V_{t}, C_{t})$", ha="center", va="center")
    arrow(top, (0.35, 0.39), (0.43, 0.39), "blue")
    arrow(top, (0.60, 0.39), (0.66, 0.39), "blue")
    top.text(0.70, 0.39, r"$\cdots$", ha="center", va="center")
    arrow(top, (0.74, 0.39), (0.80, 0.39), "blue")
    top.text(0.70, 0.76, "$T=6$ (BB72)\n$T=12$ (BB144)",
             ha="center", va="center", size=6)

    canvas(bottom, "b", "Parallel fault prediction and syndrome-constrained recovery")
    block(bottom, 0.01, 0.225, 0.50, "All $C_t$ + terminal $(V_T,C_T)$\nFault embedding, count, prior", "blue")
    block(bottom, 0.28, 0.46, 0.50, "Per-fault features\nFFN $50\\to32\\to1$", "blue")
    block(bottom, 0.515, 0.665, 0.50, "Fault logits $z_i$\nPrior + residual", "blue")
    block(bottom, 0.72, 0.84, 0.50, "CS8\n$|z_i|$ ordering")
    block(bottom, 0.89, 0.99, 0.50, "Recovery\n$H\\hat e=s$")
    for x, y in ((0.225, 0.28), (0.46, 0.515), (0.665, 0.72), (0.84, 0.89)):
        arrow(bottom, (x, 0.50), (y, 0.50))
    bottom.text(0.78, 0.82, "Selected syndrome $s$", ha="center")
    arrow(bottom, (0.78, 0.79), (0.78, 0.67))
    bottom.text(0.01, 0.13, "Masked cross-attention per frame: 4 blocks (BB72), 6 blocks (BB144), 4 heads per block.")
    fig.subplots_adjust(left=0.026, right=0.974, bottom=0.045, top=0.965, hspace=0.30)
    return fig


def matrix(ax, values, x, y, size, active):
    rows, cols = values.shape
    for row, col in active:
        ax.add_patch(Rectangle((x+col*size, y-(row+1)*size), size, size,
                               facecolor=PALETTE["sky"], alpha=0.30, linewidth=0))
    for edge, sign in ((x-0.015, 1), (x+cols*size+0.015, -1)):
        tip = edge+0.025*sign
        low = y-rows*size
        ax.plot([tip, edge, edge, tip], [y, y, low, low], color="black", linewidth=0.65)
    for (row, col), value in np.ndenumerate(values):
        ax.text(x+(col+0.5)*size, y-(row+0.5)*size, str(value), ha="center", va="center")


def dem_edges():
    fig, (left, right) = subplots(DOUBLE, 72, 1, 2)
    canvas(left, "a", "Fault incidence within one frame")
    canvas(right, "b", "Detector projection and aggregation")
    # Small schematic example, with one fault touching three detectors.
    incidence = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
    gram = incidence @ incidence.T
    np.fill_diagonal(gram, 0)
    shared = [(0, 1), (1, 1), (2, 1)]
    for j in range(3):
        left.text(0.285+0.13*j, 0.79, rf"$f_{j+1}$", ha="center")
        left.text(0.135, 0.655-0.13*j, rf"$d_{j+1}$", va="center", ha="right")
    matrix(left, incidence, 0.22, 0.72, 0.13, shared)
    left.text(0.70, 0.53, "$f_2$ can flip\nall three\ndetectors", va="center")
    left.text(0.02, 0.21, r"$D_t\in\{0,1\}^{n\times m_f}$",
              va="center")
    left.text(0.02, 0.09, "$n$ detectors per frame, $m_f$ full DEM fault mechanisms.",
              va="center")
    matrix(right, gram, 0.12, 0.77, 0.13, [(0, 1), (1, 0)])
    right.text(0.62, 0.64, r"$B_{t,ij}=\mathbf{1}[i\ne j]\sum_f D_{t,if}D_{t,jf}$",
               ha="left", va="center")
    right.text(0.62, 0.48, r"$B_{t,12}=1\ \Rightarrow\ A_{t,12}=1/2$", va="center")
    right.text(0.02, 0.25,
               r"$A_{t,ij}=B_{t,ij}/\max(1,\sum_k B_{t,ik})$"
               r"$\qquad\widetilde X_t=X_t+A_tX_tW$",
               va="center")
    right.text(0.02, 0.09,
               r"$A_t\in\mathbb{R}^{n\times n}$, $X_t\in\mathbb{R}^{n\times96}$, $W\in\mathbb{R}^{96\times96}$",
               va="center")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.96, bottom=0.07, wspace=0.13)
    return fig


def syndrome_history():
    fig, axes = subplots(SINGLE, 75, 2, 1)
    cases = [
        ("Data fault", (0, 0, 1, 1, 1), (0, 0, 1, 1, 1)),
        ("Readout fault", (0, 0, 0, 0, 0), (0, 0, 1, 0, 0)),
    ]
    for ax, letter, (title, true, readout) in zip(axes, "ab", cases):
        canvas(ax, letter, title)
        values = (true, readout, ("–", *(a ^ b for a, b in zip(readout[:-1], readout[1:]))))
        for t in range(5):
            ax.text(0.40+0.13*t, 0.67, rf"$t={t}$", ha="center")
        for i, (label, row) in enumerate(zip(("True parity", "Readout $m_t$", "Event $d_t$"), values)):
            y = 0.48-i*0.19
            ax.text(0.025, y, label, va="center")
            for j, value in enumerate(row):
                x = 0.40+0.13*j
                if i == 2 and value == 1:
                    ax.add_patch(Rectangle((x-0.044, y-0.068), 0.088, 0.136,
                                           facecolor=PALETTE["sky"], alpha=0.30, linewidth=0))
                ax.text(x, y, str(value), ha="center", va="center")
    fig.text(0.5, 0.035, r"$d_t=m_t\oplus m_{t-1}$", ha="center")
    fig.subplots_adjust(left=0.035, right=0.97, bottom=0.12, top=0.96, hspace=0.28)
    return fig
