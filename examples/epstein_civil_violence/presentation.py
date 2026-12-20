"""Shared display semantics, with no simulation or plotting dependencies."""

CITIZEN_STATES = ("quiet", "active", "arrested")
STYLES = {
    "quiet": {
        "color": "#8DA0CB",
        "marker": "o",
        "facecolor": "none",
        "linestyle": "-",
        "markersize": 7,
    },
    "active": {
        "color": "#66C2A5",
        "marker": "s",
        "facecolor": "none",
        "linestyle": "--",
        "markersize": 5,
    },
    "arrested": {
        "color": "#FC8D62",
        "marker": "x",
        "facecolor": "none",
        "linestyle": ":",
        "markersize": 6,
    },
    "cop": {
        "color": "#000000",
        "marker": "s",
        "facecolor": "#000000",
    },
}
