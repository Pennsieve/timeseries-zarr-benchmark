"""Figure 4: the resampling benchmark seconds per request against raw bytes under the window.

Reads `resampling-runs.csv` only. The figure draws the 1-user runs in one
panel per recording, one line per method, and a reference line for the time to
move the raw bytes over the link of a load generator.
"""

from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from plot.data import (
    NoDataError,
    Output,
    client_limited,
    client_limited_sentence,
    count_noun,
    failed_request_sentence,
    format_bytes,
    format_short,
    join_words,
    recording_order,
    select_runs,
    without_not_run,
)
from plot.style import (
    CLIENT_LIMITED_MARKER,
    FAILED_MARKER,
    LINE_WIDTH,
    METHOD_COLORS,
    METHOD_LABELS,
    new_figure,
    save_figure,
)
from resampling_benchmark.load.generator import LINK_BYTES_PER_S
from tszbench.minmax import COLUMNS
from tszbench.schemas import METHODS

USER_COUNTS = (1,)

PANEL_WIDTH = 2.0
"""Width of one panel, in inches."""

PANEL_HEIGHT = 2.6
"""Height of a panel, in inches."""

AXIS_ROOM = 0.6
"""Width of the y axis label and ticks, in inches."""

LEGEND_ROOM = 0.5
"""Height of the legend above the panels, in inches."""

METHOD_MARKERS = {"server": "o", "precomputed": "s"}
"""Marker of each method line."""

Y_MARGIN = 1.5
"""Factor between the extreme medians and the ends of the y axis."""

REFERENCE_COLOR = "#777777"
"""Color of the reference line and of the gray legend markers."""


def figure4_series(runs: Any) -> Any:
    """Return the runs at 1 user that Figure 4 draws.

    One row per method, recording, and window, chosen by
    `plot.data.select_runs` and sorted by method, recording, and raw bytes. A
    run that was not run is left out.

    Raises:
        NoDataError: No run has 1 user.
    """
    chosen = without_not_run(select_runs(runs))
    chosen = chosen[chosen["users"].isin(USER_COUNTS)]
    if chosen.empty:
        raise NoDataError("no resampling benchmark runs at 1 user")
    return chosen.sort_values(["method", "recording", "raw_bytes"]).reset_index(
        drop=True
    )


def _link_label() -> str:
    """Return the legend label of the reference line."""
    return f"raw bytes at {format_short(LINK_BYTES_PER_S * 8 / 1e9)} Gbps"


def figure4(runs: Any, out_dir: Path, stem: str = "fig4") -> Output:
    """Write Figure 4 as `<stem>.pdf` and `<stem>.png`.

    One panel per recording in recording order, titled with its name. The
    panels share a log x axis of the raw bytes under the window and
    a log y axis of the median seconds per request. Each method is one solid
    line through the windows of the recording in raw-byte order, with the
    color and marker of its method. A dotted gray line in every panel is the
    seconds to move the raw bytes over the link of a load generator. A run
    with a failure rate above 0 carries a distinct marker. A run that a load
    generator link may have limited has an open ring around its marker.

    Args:
        runs: Data frame of `resampling-runs.csv`.
        out_dir: Directory to write into.
        stem: File name without extension.

    Returns:
        The two files and the caption.

    Raises:
        NoDataError: See `figure4_series`.
    """
    series = figure4_series(runs)
    recordings = recording_order(series["recording"])
    figure = new_figure(
        PANEL_WIDTH * len(recordings) + AXIS_ROOM, PANEL_HEIGHT + LEGEND_ROOM
    )
    axes = figure.subplots(
        1, len(recordings), sharex=True, sharey=True, squeeze=False
    )[0]
    low = float(series["raw_bytes"].min())
    high = float(series["raw_bytes"].max())
    for axis, name in zip(axes, recordings, strict=True):
        _draw_recording(axis, series[series["recording"] == name])
        axis.plot(
            [low, high],
            [low / LINK_BYTES_PER_S, high / LINK_BYTES_PER_S],
            color=REFERENCE_COLOR,
            linestyle=":",
            linewidth=LINE_WIDTH,
        )
        axis.set_title(name)
        axis.grid(linewidth=0.3, alpha=0.5)
    first = axes[0]
    first.set_xscale("log")
    first.set_yscale("log")
    first.set_ylim(
        float(series["median_s"].min()) / Y_MARGIN,
        float(series["median_s"].max()) * Y_MARGIN,
    )
    first.xaxis.set_major_locator(LogLocator(base=1000.0, subs=(10.0,)))
    first.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,)))
    first.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_bytes(v)))
    first.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_short(v)))
    first.xaxis.set_minor_formatter(NullFormatter())
    first.yaxis.set_minor_formatter(NullFormatter())
    first.set_ylabel("median seconds per request")
    figure.supxlabel(
        "raw float32 bytes under the window",
        fontsize=first.yaxis.label.get_size(),
    )
    handles = _legend_handles(series)
    figure.legend(
        handles=handles,
        loc="outside upper center",
        ncols=len(handles),
        frameon=False,
    )
    paths = save_figure(figure, out_dir, stem)
    return Output(paths, _caption(runs, series, recordings))


def _draw_recording(axis: Any, rows: Any) -> None:
    """Draw the method lines and run markers of one recording on axis."""
    for method in METHODS:
        line = rows[rows["method"] == method]
        if line.empty:
            continue
        color = METHOD_COLORS[method]
        axis.plot(
            line["raw_bytes"],
            line["median_s"],
            color=color,
            linestyle="-",
            linewidth=LINE_WIDTH,
            marker=METHOD_MARKERS[method],
            markersize=4.5,
        )
        failed = line[_failed(line)]
        axis.plot(
            failed["raw_bytes"],
            failed["median_s"],
            color=color,
            linestyle="none",
            marker=FAILED_MARKER,
            markersize=8,
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=0.8,
        )
        limited = line[client_limited(line)]
        axis.plot(
            limited["raw_bytes"],
            limited["median_s"],
            linestyle="none",
            marker=CLIENT_LIMITED_MARKER,
            markersize=11,
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=0.8,
        )


def _legend_handles(series: Any) -> list[Any]:
    """Return the legend entries of the methods, the reference, and the marks."""
    handles = [
        Line2D(
            [],
            [],
            color=METHOD_COLORS[m],
            linewidth=LINE_WIDTH,
            marker=METHOD_MARKERS[m],
            markersize=4.5,
            label=METHOD_LABELS[m],
        )
        for m in METHODS
        if m in set(series["method"])
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=REFERENCE_COLOR,
            linestyle=":",
            linewidth=LINE_WIDTH,
            label=_link_label(),
        )
    )
    if _failed(series).any():
        handles.append(
            Line2D(
                [],
                [],
                color="grey",
                linestyle="none",
                marker=FAILED_MARKER,
                markerfacecolor="none",
                markeredgecolor="black",
                markersize=8,
                label="run with failures",
            )
        )
    if client_limited(series).any():
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=CLIENT_LIMITED_MARKER,
                markersize=11,
                markerfacecolor="none",
                markeredgecolor="black",
                label="client limited",
            )
        )
    return handles


def _failed(rows: Any) -> Any:
    """Return a boolean series that is true for the runs with a failure."""
    return rows["failure_rate"] > 0


def _caption(runs: Any, series: Any, recordings: list[str]) -> str:
    """Return the caption text of Figure 4 with its request count."""
    requests = count_noun(int(series["requests"].sum()), "request")
    cross = (
        " A cross marks a run with a failure rate above 0."
        if _failed(series).any()
        else ""
    )
    return (
        "Figure 4. Median seconds per request at 1 user against the raw "
        "float32 bytes of every channel under the window, for "
        + join_words(recordings)
        + ", on log axes. Each panel is one recording, and the "
        "panels share both axes. Each line is one "
        "method, with one point per window. A request returns the minimum and maximum of "
        f"every channel over the window in {COLUMNS:,} pixel columns. "
        "The dotted line is the seconds to move the raw bytes at "
        f"{format_short(LINK_BYTES_PER_S * 8 / 1e9)} Gbps.{cross} Both "
        "methods read from S3. The "
        f"runs hold {requests} at 1 user, warm-up requests left out."
        f"{failed_request_sentence(runs, percentiles=False)}"
        f"{client_limited_sentence(series)}"
    )
