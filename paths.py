from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import to_rgb


# ===============================================================================================
# Paths that work on a Mac and on a Windows PC
# ===============================================================================================
# NOTE: I re-used this piece of code from other project. It aims to make the data load reproducible,
# for the readers and my second windows pc. The latter I use to run models.


# ===============================================================================================
# 1. repoRoot: the repo folder on this pc, ending with /
# ===============================================================================================


def repoRoot():
    # This file is in the repo folder.
    root = Path(__file__).resolve().parents[0].as_posix() + "/"
    return root


# ===============================================================================================
# 2. Universal dataloader
# ===============================================================================================
# NOTE: The current preprocessing outputs are in data/models/.


def dataloader(filename):
    # A filename uses the preprocessing folder. An absolute path can point to results.
    path = Path(repoRoot()) / "data" / "models" / filename
    suffix = path.suffix

    # Read the file according to its extension.
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError("Double check on typo;s, or specify new file type!")

    return df


# ===============================================================================================
# 3. Colours and line styles
# ===============================================================================================
# The same group keeps the same colour across features.
# Pale lines also have different line styles, so they remain distinguishable.

colours = ["#000000", "#807A7A", "#A7A0A0", "#D1D1D4"]
purple = "#3E2555"
crimson = "#B80F0A"
band_colour = colours[3]
# For figures with more than four series, keep the extra shades lighter.
series_colours = colours + ["#DFDFE2", "#E7E7EA", "#ECECEF"]
line_styles = [
    "-", "--", "-.", ":", (0, (4, 1, 1, 1)),
    (0, (7, 2)), (0, (2, 1, 1, 1, 1, 1)),
]

# A4 is 21 cm wide. The figure fits between the two 4.2 cm margins in Word.
figure_width = 12.6 / 2.54


def contrastTextColour(background):

    # Use whichever text colour gives more contrast with the fill.
    linear_rgb = []
    for value in to_rgb(background):
        if value <= 0.04045:
            linear_rgb.append(value / 12.92)
        else:
            linear_rgb.append(((value + 0.055) / 1.055) ** 2.4)

    red, green, blue = linear_rgb
    brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "white" if brightness < 0.179 else colours[0]


# ===============================================================================================
# 4. setPlotStyle: use the same font and basic layout for every figure
# ===============================================================================================


def setPlotStyle():

    # Register Word's Garamond fonts on this Mac. Elsewhere, use installed Garamond.
    for font_name in ["GARA.ttf", "GARABD.ttf"]:
        font_file = Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts") / font_name
        if font_file.exists():
            font_manager.fontManager.addfont(str(font_file))

    # Check that Garamond is available before drawing the figures.
    font_manager.findfont("Garamond", fallback_to_default=False)

    # Apply these settings to every figure created after setPlotStyle().
    plt.rcParams.update({
        "font.family": "Garamond",
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": colours[0],
        "text.color": colours[0],
        "axes.labelcolor": colours[0],
        "xtick.color": colours[0],
        "ytick.color": colours[0],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })


# ===============================================================================================
# 5. styleAxes: quiet axes and grid, so the lines stand out
# ===============================================================================================


def styleAxes(ax):

    # Put the horizontal grid behind the data.
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=band_colour, alpha=0.6, linewidth=0.45)
    ax.tick_params(length=2.5, width=0.5)


# ===============================================================================================
# 6. addSeries: draw a line with the colour and style of its group
# ===============================================================================================


def addSeries(ax, x_values, y_values, index, label=None, markers=False):

    # Use the group index to select its colour and line style.
    colour = series_colours[index]
    marker = "o" if markers else None
    plotted_line, = ax.plot(
        x_values, y_values,
        color=colour, linewidth=1.3, linestyle=line_styles[index],
        label=label, marker=marker, markersize=2.8,
        markeredgecolor=colours[0], markeredgewidth=0.4,
    )

    # Give pale lines a thin grey edge so they remain visible on white.
    if index >= 2:
        plotted_line.set_path_effects([
            patheffects.Stroke(linewidth=1.9, foreground=colours[1]),
            patheffects.Normal(),
        ])

    return plotted_line


# ===============================================================================================
# 7. saveFigure: save the same figure as PNG and PDF
# ===============================================================================================


def saveFigure(fig, filename):

    # Create the figure folder if it does not exist yet.
    figure_file = Path(repoRoot()) / "figuren" / filename
    figure_file.parent.mkdir(parents=True, exist_ok=True)

    # Keep the canvas width fixed so Word does not rescale the text.
    for extension in ["png", "pdf"]:
        fig.savefig(figure_file.with_suffix("." + extension), dpi=360)
    # Close this figure before the next one is created.
    plt.close(fig)
