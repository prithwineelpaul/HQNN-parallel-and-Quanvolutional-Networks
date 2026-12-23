"""Matplotlib settings, colours and markers shared by the paper's figures."""
import matplotlib as mpl

# Settings the figures were drawn with (everything else is matplotlib's default).
RC = {
    "font.family": ["sans-serif"],
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.0,
    "axes.titlelocation": "left",
    "axes.linewidth": 0.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "patch.linewidth": 0.6,
    "savefig.bbox": "tight",
    "savefig.dpi": 400.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# One colour and one marker per circuit; a variant of a kernel takes those of the kernel it changes.
COL = {"C0": "#000000", "C1": "#B8860B", "C2": "#1F78B4", "C3": "#1B9E77", "C4": "#AA3377", "PAR": "#D55E00",
       "PAR-NN": "#F4A582", "QNV": "#6A3D9A", "QNV-F7": "#B9A3D6", "CNN": "#4D4D4D", "CNN4": "#4D4D4D", "CNN1": "#8A8A8A"}
MK = {"C0": "o", "C1": "s", "C2": "D", "C3": "^", "C4": "v", "PAR": "P", "PAR-NN": "h", "QNV": "X", "QNV-F7": "h",
      "CNN": "o", "CNN4": "o", "CNN1": "o"}

WIDTH = 6.5  # inches, the text width of the paper


def apply():
    """Start from matplotlib's defaults and apply the paper's settings."""
    mpl.rcdefaults()
    mpl.rcParams.update(RC)


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    """Bold panel letter outside the top-left corner of the axes."""
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams["font.size"] + 1, va="bottom", ha="left")
