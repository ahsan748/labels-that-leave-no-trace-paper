"""Graphical abstract (drawn with matplotlib; no image-generation model).
Usage (from the repository root): python figures_data/make_graphical_abstract.py [OUT_DIR=figures_data]
Writes graphical_abstract.pdf, .png and .tif (1560 x 600 px at 300 dpi; Elsevier minimum 1328 x 531 px)."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "figures_data")
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b8b8b0", "#222222", "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, body, ec, fc="white", tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.075, title, ha="center", va="top", fontsize=6.9, fontweight="bold", color=tc or ec)
    ax.text(x + w / 2, y + (h - 0.16) / 2 + 0.02, body, ha="center", va="center", fontsize=6.1, color=INK, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1.1))


fig = plt.figure(figsize=(5.2, 2.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.955, "Do the labels of a post-quantum TLS 1.3 benchmark match its records?", ha="center", va="top",
        fontsize=8.4, fontweight="bold", color=INK)

box(ax, 0.012, 0.16, 0.19, 0.66, "CIC-PQC_OAV v1",
    "40,010 TLS 1.3\nsessions\n\nrecall plateau\nnear 82%\nin earlier studies", BLUE)
box(ax, 0.235, 0.16, 0.235, 0.66, "Record-level audit",
    "hybrid PKI = RSA-only in\nevery released size and\nprotocol field\n\nno exfiltration session\nreaches a ServerHello\n\nboth carry over into\na published derivative", ORANGE)
box(ax, 0.503, 0.16, 0.245, 0.66, "Independent testbed",
    "OpenSSL 3.5 testbed with\ndrop counters: high-loss\nrecords imply ~0.7% loss\nif every session was hit\n\nbrowser-default\nX25519MLKEM768 traffic:\nall or none flagged\nper client stack", AQUA)
box(ax, 0.781, 0.16, 0.207, 0.66, "Take-away",
    "plateau = test share of\ntwo barely separable\nscenarios\n\nvalidate labels against\nobserved events:\npre-adoption checklist", INK)
for x1, x2 in [(0.202, 0.235), (0.47, 0.503), (0.748, 0.781)]:
    arrow(ax, x1, 0.49, x2, 0.49)
ax.text(0.5, 0.06, "Classifiers are measurement instruments only; no detector is proposed.", ha="center", va="center",
        fontsize=6.2, color=MUTED, style="italic")

for ext in ("pdf", "png", "tif"):
    kw = {"dpi": 300} if ext != "pdf" else {}
    if ext == "tif":
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(os.path.join(OUT, "graphical_abstract." + ext), **kw)
plt.close(fig)
from PIL import Image  # Elsevier prefers RGB TIFF without alpha
p = os.path.join(OUT, "graphical_abstract.tif")
Image.open(p).convert("RGB").save(p, compression="tiff_lzw", dpi=(300, 300))
print("written to", OUT)
