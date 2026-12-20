"""Count plotting without model execution, UI startup, or file writes."""

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

if __package__:
    from .presentation import CITIZEN_STATES, STYLES
else:
    # File-based offline renderers must not import the example's action registry.
    from pathlib import Path
    from runpy import run_path

    _presentation = run_path(str(Path(__file__).with_name("presentation.py")))
    CITIZEN_STATES, STYLES = (
        _presentation["CITIZEN_STATES"],
        _presentation["STYLES"],
    )

CITIZEN_COLORS = {state: STYLES[state]["color"] for state in CITIZEN_STATES}


def plot_citizen_counts(data, population, *, ax=None):
    """Plot collected counts by completed-step index and return the axes.

    ``data`` is a DataCollector DataFrame with quiet, active, and arrested
    columns. The initial row is step zero. Empty input creates an empty plot;
    coincident series use distinct line styles and open markers without offsets.
    Markers also show the initial counts before a line segment exists.
    """
    if ax is None:
        ax = Figure(figsize=(5.2, 4.2), dpi=200, layout="constrained").subplots()
    for state in CITIZEN_STATES:
        style = STYLES[state]
        ax.plot(
            data.index,
            data[state] if len(data) else [],
            label=state.title(),
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=style["markersize"],
            markerfacecolor=style["facecolor"],
            linewidth=1.5,
            clip_on=False,
        )
    ax.set(
        xlabel="Step",
        ylabel="Number of citizens",
        xlim=(0, max(1, max(data.index) if len(data) else 0)),
        ylim=(0, max(1, population)),
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.tick_params(labelsize=11)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=11)
    return ax
