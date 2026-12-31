"""Generate 2-page 8x10 portrait PDF summary reports from local aggregate CSVs.

Follows a consistent warm-editorial layout spec:
- 8.0 x 10.0 in (4:5 portrait, 576 x 720 pt) via matplotlib PdfPages
- DejaVu Sans (pdf.fonttype = 3), margins left = 0.075, right = 0.925
- Warm off-white canvas (#F7F5F0), white cards (#FFFFFF), slate blue (#2F5D7E),
  terracotta (#C76F52), dark charcoal (#263238), muted gray (#59656B),
  gridlines/borders (#E5E1DA), neutral connector gray (#B8C1C6)
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

_EDITORIAL_RC_PARAMS: dict[str, object] = {
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 3,
    "text.parse_math": False,
}

_FOCUS_MODEL_ORDER: tuple[str, ...] = ("m3", "m2a", "m1", "m0")
_FOCUS_MODEL_LABELS: dict[str, str] = {
    "m3": "M3 MiniLM",
    "m2a": "M2a TF-IDF",
    "m1": "M1 Tabular",
    "m0": "M0 LogReg",
}

# Unified warm-editorial layout constants (figure coordinates)
LEFT = 0.075
RIGHT = 0.925
CONTENT_W = RIGHT - LEFT

# Unified color palette
BG_CANVAS = "#F7F5F0"
BG_CARD = "#FFFFFF"
PRIMARY_BLUE = "#2F5D7E"
ACCENT_TERRA = "#C76F52"
INK_DARK = "#263238"
INK_MUTED = "#59656B"
BORDER_GRID = "#E5E1DA"
NEUTRAL_GRAY = "#B8C1C6"

# Very subtle editorial tints for table/diagram emphasis
SOFT_BLUE = "#EEF3F7"
SOFT_TERRA = "#FAF0EC"
SOFT_WARM = "#F2EFE8"


def _fmt_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _fmt_runtime(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f}m"


def _init_editorial_slide(
    *,
    title: str,
    eyebrow: str,
    page_label: str,
    subtitle: str,
) -> tuple[plt.Figure, plt.Axes]:
    """Create an 8x10 warm-editorial slide with standard chrome and typography."""
    fig = plt.figure(figsize=(8.0, 10.0), facecolor=BG_CANVAS)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        LEFT,
        0.940,
        title,
        fontsize=21.5,
        fontweight="bold",
        color=INK_DARK,
        va="center",
        ha="left",
    )
    # Eyebrow (left) + Page label (right)
    ax.text(
        LEFT,
        0.893,
        eyebrow.upper(),
        fontsize=10.5,
        fontweight="bold",
        color=ACCENT_TERRA,
        va="center",
        ha="left",
    )
    ax.text(
        RIGHT,
        0.893,
        page_label,
        fontsize=10.5,
        fontweight="normal",
        color=INK_MUTED,
        va="center",
        ha="right",
    )
    # Subtitle
    ax.text(
        LEFT,
        0.850,
        subtitle,
        fontsize=11.8,
        fontweight="normal",
        color=INK_MUTED,
        va="center",
        ha="left",
    )
    # Divider rule
    ax.plot(
        [LEFT, RIGHT],
        [0.822, 0.822],
        color=BORDER_GRID,
        linewidth=1.0,
        solid_capstyle="butt",
        zorder=2,
    )
    return fig, ax


def _add_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = BG_CARD,
    edgecolor: str = BORDER_GRID,
    linewidth: float = 1.1,
    radius: float = 0.018,
    zorder: int = 2,
) -> mpatches.FancyBboxPatch:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _add_callout_card(ax: plt.Axes, *, heading: str, body: str) -> None:
    """Standard rounded white callout card at y=0.145, height=0.118."""
    _add_card(
        ax,
        LEFT,
        0.145,
        CONTENT_W,
        0.118,
        facecolor=BG_CARD,
        edgecolor=BORDER_GRID,
        linewidth=1.1,
        radius=0.022,
        zorder=2,
    )
    ax.text(
        LEFT + 0.028,
        0.244,
        heading,
        fontsize=10.5,
        fontweight="bold",
        color=INK_DARK,
        va="top",
        ha="left",
        zorder=3,
    )
    wrapped = textwrap.fill(body, width=82)
    ax.text(
        LEFT + 0.028,
        0.215,
        wrapped,
        fontsize=9.3,
        fontweight="normal",
        color=INK_DARK,
        va="top",
        ha="left",
        linespacing=1.40,
        zorder=3,
    )


def _add_footer(ax: plt.Axes, text: str) -> None:
    """Standard footer text anchored at y=0.112."""
    ax.text(
        LEFT,
        0.112,
        text,
        fontsize=9.1,
        fontweight="normal",
        color=INK_MUTED,
        va="top",
        ha="left",
        linespacing=1.42,
    )


def _style_chart_axes(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    """White chart card surface with top/right spines hidden and subtle grid."""
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_GRID)
    ax.spines["bottom"].set_color(BORDER_GRID)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(length=0, colors=INK_MUTED, labelsize=8.8)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=BORDER_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _select_focus_model(df: pl.DataFrame) -> str | None:
    """Pick the highest-tier model present from ``('m3', 'm2a', 'm1', 'm0')``."""
    if df.is_empty() or "model" not in df.columns:
        return None
    present = set(df["model"].unique().to_list())
    for candidate in _FOCUS_MODEL_ORDER:
        if candidate in present:
            return candidate
    return str(df["model"][0])


def _derive_part3_metro_names(df: pl.DataFrame) -> tuple[str, str]:
    """Infer primary and holdout display names from ``split_label`` column when present."""
    primary_name = "Primary"
    holdout_name = "Holdout"
    if "split" not in df.columns or "split_label" not in df.columns:
        return primary_name, holdout_name

    test_a = df.filter(pl.col("split") == "test_a")
    if test_a.height > 0:
        lbl = str(test_a["split_label"][0])
        primary_name = lbl.split(" 2019", 1)[0].strip() or primary_name

    test_c = df.filter(pl.col("split") == "test_c")
    if test_c.height > 0:
        lbl = str(test_c["split_label"][0])
        holdout_name = lbl.split(" 2019", 1)[0].strip() or holdout_name

    return primary_name, holdout_name


def _save_pdf_and_previews(
    figs: list[plt.Figure],
    out_pdf: Path,
    preview_dir: Path | None,
    prefix: str,
) -> Path:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        for fig in figs:
            pdf.savefig(fig, facecolor=BG_CANVAS)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for idx, fig in enumerate(figs, start=1):
            fig.savefig(preview_dir / f"{prefix}_slide{idx}.png", dpi=160, facecolor=BG_CANVAS)
    for fig in figs:
        plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# PART 1: EDA & Relational Merge Walkthrough
# ---------------------------------------------------------------------------


def _render_part1_slide1(
    raw_profile: pl.DataFrame,
    split_summary: pl.DataFrame,
    snapshot_div: pl.DataFrame,
) -> plt.Figure:
    """Slide 1: 5-table relational merge & strict point-in-time boundary map."""
    raw_by_table = {row["table"]: row for row in raw_profile.to_dicts()}
    total_gb = sum(float(r["file_size_mb"]) for r in raw_by_table.values()) / 1024.0

    metros = split_summary["metro"].unique(maintain_order=True).to_list()
    primary_name = str(metros[0]) if metros else "Primary"
    holdout_name = str(metros[1]) if len(metros) > 1 else "Holdout"
    phl_total = int(split_summary.filter(pl.col("metro") == primary_name)["n_reviews"].sum())
    tpa_total = (
        int(split_summary.filter(pl.col("metro") == holdout_name)["n_reviews"].sum())
        if len(metros) > 1
        else 0
    )

    fig, ax = _init_editorial_slide(
        title="Five Tables, Zero Future Leakage",
        eyebrow="Yelp Tabular + Text Lab  ·  Part 1 of 3",
        page_label="01 / 02",
        subtitle=f"{total_gb:.2f} GB of nested JSON rebuilt strictly from prior events in Polars",
    )

    # Column labels
    ax.text(LEFT, 0.786, "RAW YELP TABLES", fontsize=8.4, fontweight="bold", color=INK_MUTED)
    ax.text(
        LEFT + 0.355,
        0.786,
        "POINT-IN-TIME RULE (ts < t)",
        fontsize=8.4,
        fontweight="bold",
        color=ACCENT_TERRA,
    )
    ax.text(
        LEFT + 0.595,
        0.786,
        "MODELING FRAME",
        fontsize=8.4,
        fontweight="bold",
        color=PRIMARY_BLUE,
    )

    # Five raw table cards on left
    table_specs = [
        ("business", "business.json", "attrs, hours, categories", "Exclude ~2022 stars"),
        ("review", "review.json", "1 row = anchor event", "y = stars <= 2"),
        ("user", "user.json", "yelping_since only", "Exclude ~2022 avg"),
        ("tip", "tip.json", "prior tips via as-of join", "Exclude compliments"),
        ("checkin", "checkin.json", "prior check-in timestamps", "90d & expanding"),
    ]
    box_w = 0.285
    box_h = 0.068
    y_positions = [0.695, 0.610, 0.525, 0.440, 0.355]

    for (key, label, sub, note), y0 in zip(table_specs, y_positions, strict=True):
        row = raw_by_table.get(key, {})
        rc = int(row.get("row_count", 0))
        mb = float(row.get("file_size_mb", 0.0))
        is_anchor = key == "review"
        _add_card(
            ax,
            LEFT,
            y0,
            box_w,
            box_h,
            facecolor=SOFT_BLUE if is_anchor else BG_CARD,
            edgecolor=PRIMARY_BLUE if is_anchor else BORDER_GRID,
            linewidth=1.3 if is_anchor else 1.0,
            radius=0.012,
        )
        ax.text(
            LEFT + 0.016,
            y0 + 0.044,
            f"{label}",
            fontsize=9.1,
            fontweight="bold",
            color=PRIMARY_BLUE if is_anchor else INK_DARK,
            va="center",
        )
        ax.text(
            LEFT + box_w - 0.014,
            y0 + 0.044,
            f"{_fmt_count(rc)}",
            fontsize=8.3,
            fontweight="bold",
            color=INK_MUTED,
            va="center",
            ha="right",
        )
        ax.text(
            LEFT + 0.016,
            y0 + 0.019,
            f"{sub}  ·  {mb:.0f} MB" if mb >= 100 else f"{sub} · {note}",
            fontsize=7.3,
            color=INK_MUTED,
            va="center",
        )

    # Vertical dashed PIT boundary wall
    wall_x = LEFT + 0.435
    ax.plot(
        [wall_x, wall_x],
        [0.348, 0.770],
        color=ACCENT_TERRA,
        linewidth=1.6,
        linestyle=(0, (4, 3)),
        zorder=3,
    )
    _add_card(
        ax,
        wall_x - 0.072,
        0.533,
        0.144,
        0.056,
        facecolor=SOFT_TERRA,
        edgecolor=ACCENT_TERRA,
        linewidth=1.0,
        radius=0.010,
        zorder=4,
    )
    ax.text(
        wall_x,
        0.568,
        "STRICT CUTOFF",
        fontsize=7.2,
        fontweight="bold",
        color=ACCENT_TERRA,
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        wall_x,
        0.548,
        "prior_ts < review_ts",
        fontsize=6.9,
        color=INK_DARK,
        ha="center",
        va="center",
        zorder=5,
    )

    # Connectors from raw tables to cutoff wall
    for y0 in y_positions:
        yc = y0 + box_h / 2
        ax.annotate(
            "",
            xy=(wall_x - 0.008, yc),
            xytext=(LEFT + box_w + 0.005, yc),
            arrowprops={"arrowstyle": "->", "color": NEUTRAL_GRAY, "lw": 1.1},
            zorder=2,
        )

    # Right-side output cards
    out_x = LEFT + 0.540
    out_w = RIGHT - out_x
    _add_card(
        ax,
        out_x,
        0.578,
        out_w,
        0.180,
        facecolor=BG_CARD,
        edgecolor=PRIMARY_BLUE,
        linewidth=1.2,
        radius=0.015,
    )
    ax.text(
        out_x + 0.020,
        0.733,
        "modeling_features.parquet",
        fontsize=9.3,
        fontweight="bold",
        color=PRIMARY_BLUE,
        va="center",
    )
    feat_bullets = [
        "1 row per review (zero fan-out)",
        "Business expanding + 90d lags",
        "User prior mean stars & neg rate",
        "Check-in, tip & category features",
        "Cold-start flags (biz & reviewer)",
    ]
    for idx, line in enumerate(feat_bullets):
        ax.text(
            out_x + 0.020,
            0.700 - idx * 0.024,
            f"·  {line}",
            fontsize=8.0,
            color=INK_DARK,
            va="center",
        )

    _add_card(
        ax,
        out_x,
        0.358,
        out_w,
        0.180,
        facecolor=BG_CARD,
        edgecolor=BORDER_GRID,
        linewidth=1.1,
        radius=0.015,
    )
    ax.text(
        out_x + 0.020,
        0.513,
        "prior_texts.parquet",
        fontsize=9.3,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    txt_bullets = [
        "Compact ID pointers (no RAM bloat)",
        "Last 20 prior business reviews",
        "Last 10 prior business tips",
        "Tier-1 text stats (length, caps, !)",
        "Current review text excluded",
    ]
    for idx, line in enumerate(txt_bullets):
        ax.text(
            out_x + 0.020,
            0.480 - idx * 0.024,
            f"·  {line}",
            fontsize=8.0,
            color=INK_DARK,
            va="center",
        )

    # Arrows from wall to output cards
    for target_y in (0.668, 0.448):
        ax.annotate(
            "",
            xy=(out_x - 0.006, target_y),
            xytext=(wall_x + 0.008, target_y),
            arrowprops={"arrowstyle": "->", "color": PRIMARY_BLUE, "lw": 1.3},
            zorder=2,
        )

    # Timeline split strip
    strip_y = 0.285
    strip_h = 0.048
    _add_card(
        ax,
        LEFT,
        strip_y,
        CONTENT_W,
        strip_h,
        facecolor=SOFT_WARM,
        edgecolor=BORDER_GRID,
        linewidth=1.0,
        radius=0.012,
    )
    primary_short = "Philly" if primary_name == "Philadelphia" else primary_name
    segments = [
        (0.18, "Warm-up\n< 2015", BG_CARD, INK_MUTED),
        (0.24, f"Train ({primary_short})\n2015-2017", PRIMARY_BLUE, "#FFFFFF"),
        (0.12, "Val\n2018", "#507B9B", "#FFFFFF"),
        (0.13, "Test A\n2019", "#749AB4", "#FFFFFF"),
        (0.16, "Test B (COVID)\n2020-2021", ACCENT_TERRA, "#FFFFFF"),
        (0.17, f"Test C ({holdout_name})\n2019 Transfer", "#D9957E", INK_DARK),
    ]
    cur_x = LEFT + 0.010
    inner_w = CONTENT_W - 0.020
    for frac, txt, fc, tc in segments:
        sw = inner_w * frac - 0.004
        rect = mpatches.FancyBboxPatch(
            (cur_x, strip_y + 0.007),
            sw,
            strip_h - 0.014,
            boxstyle="round,pad=0.0,rounding_size=0.006",
            facecolor=fc,
            edgecolor=BORDER_GRID if fc == BG_CARD else "none",
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(
            cur_x + sw / 2,
            strip_y + strip_h / 2,
            txt,
            fontsize=6.6,
            fontweight="bold" if fc != BG_CARD else "normal",
            color=tc,
            ha="center",
            va="center",
            zorder=4,
            linespacing=1.18,
        )
        cur_x += inner_w * frac

    # Callout card: snapshot leakage finding
    row_2015 = snapshot_div.filter(pl.col("year") == 2015)
    med_2015 = float(row_2015["median_future_reviews_leaked"][0]) if row_2015.height > 0 else 0.0
    mae_2015 = float(row_2015["mae_snapshot_vs_pit_stars"][0]) if row_2015.height > 0 else 0.0
    if row_2015.height > 0 and med_2015 > 0:
        leak_body = (
            f"Joining static ~2022 business ratings onto a 2015 {primary_name} review quietly "
            f"leaks a median of {med_2015:.0f} future reviews ({mae_2015:.2f} star MAE). "
            f"Polars streaming scans and backward as-of joins rebuild history cleanly."
        )
    else:
        leak_body = (
            "Joining static end-of-dataset business ratings onto historical reviews leaks "
            "future outcomes. Polars streaming scans and backward as-of joins rebuild history "
            "strictly from prior events."
        )
    _add_callout_card(
        ax,
        heading="Why snapshot leakage matters even in exploratory modeling",
        body=leak_body,
    )

    _add_footer(
        ax,
        f"Source: Yelp Open Dataset ({primary_name}: {_fmt_count(phl_total)} reviews; "
        f"{holdout_name}: {_fmt_count(tpa_total)} reviews).\n"
        f"Repo & reproducible notebooks: github.com/jasongoldfarb/yelp-tabular-text-lab",
    )
    return fig


def _render_part1_slide2(
    yearly_df: pl.DataFrame,
    cold_2x2: pl.DataFrame,
    cat_price: pl.DataFrame,
) -> plt.Figure:
    """Slide 2: Base-rate drift, two-sided cold start, and missing price tier."""
    metros = yearly_df["metro"].unique(maintain_order=True).to_list()
    primary_name = str(metros[0]) if metros else "Primary"
    holdout_name = str(metros[1]) if len(metros) > 1 else None

    fig, ax = _init_editorial_slide(
        title="What Stands Out Before Modeling",
        eyebrow="Yelp Tabular + Text Lab  ·  Part 1 of 3",
        page_label="02 / 02",
        subtitle=f"Three real-data patterns in {primary_name} that shape every downstream test",
    )

    # Top chart card: Yearly negative rate (2015-2021) + primary metro volume bars
    _add_card(ax, LEFT, 0.545, CONTENT_W, 0.255, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.779,
        "1. Negative Review Rate (1-2 stars) & Annual Volume",
        fontsize=10.3,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )

    ax_yr = fig.add_axes([LEFT + 0.068, 0.585, CONTENT_W - 0.135, 0.165])
    _style_chart_axes(ax_yr, grid_axis="y")
    phl_yr = yearly_df.filter(
        (pl.col("metro") == primary_name) & (pl.col("year").is_between(2015, 2021))
    ).sort("year")
    if phl_yr.height > 0:
        years = phl_yr["year"].to_list()
        neg_pct = [v * 100 for v in phl_yr["neg_rate"].to_list()]
        vols_k = [v / 1000.0 for v in phl_yr["n_reviews"].to_list()]

        ax_vol = ax_yr.twinx()
        ax_vol.spines["top"].set_visible(False)
        ax_vol.spines["left"].set_visible(False)
        ax_vol.spines["bottom"].set_visible(False)
        ax_vol.spines["right"].set_color(BORDER_GRID)
        ax_vol.bar(
            years,
            vols_k,
            width=0.58,
            color=BORDER_GRID,
            alpha=0.85,
            zorder=1,
            label=f"{primary_name} vol (K)",
        )
        ax_vol.set_ylim(0, max(vols_k) * 1.45 if max(vols_k) > 0 else 10)
        ax_vol.set_ylabel("Reviews (K)", fontsize=8.0, color=INK_MUTED)
        ax_vol.tick_params(length=0, colors=INK_MUTED, labelsize=8.0)

        ax_yr.set_zorder(ax_vol.get_zorder() + 1)
        ax_yr.patch.set_visible(False)
        ax_yr.plot(
            years,
            neg_pct,
            color=PRIMARY_BLUE,
            marker="o",
            markersize=5.5,
            linewidth=2.3,
            label=f"{primary_name} neg %",
            zorder=4,
        )
        for yr, pct in zip(years, neg_pct, strict=True):
            if yr in (2015, 2019, 2021):
                y_off = -2.2 if yr == 2015 else 0.9
                ax_yr.text(
                    yr,
                    pct + y_off,
                    f"{pct:.1f}%",
                    fontsize=7.6,
                    fontweight="bold",
                    color=PRIMARY_BLUE,
                    ha="center",
                    zorder=5,
                )
        if holdout_name:
            tpa_yr = yearly_df.filter(
                (pl.col("metro") == holdout_name) & (pl.col("year").is_between(2015, 2021))
            ).sort("year")
            if tpa_yr.height > 0:
                ty = tpa_yr["year"].to_list()
                tp = [v * 100 for v in tpa_yr["neg_rate"].to_list()]
                ax_yr.plot(
                    ty,
                    tp,
                    color=ACCENT_TERRA,
                    marker="s",
                    markersize=4.8,
                    linewidth=2.0,
                    linestyle=(0, (4, 2)),
                    label=f"{holdout_name} neg %",
                    zorder=4,
                )
                row_2019 = tpa_yr.filter(pl.col("year") == 2019)
                if row_2019.height > 0:
                    p19 = float(row_2019["neg_rate"][0]) * 100
                    ax_yr.text(
                        2019,
                        p19 + 0.95,
                        f"{p19:.1f}%",
                        fontsize=7.6,
                        fontweight="bold",
                        color=ACCENT_TERRA,
                        ha="center",
                        zorder=5,
                    )
        ax_yr.set_xticks(years)
        ax_yr.set_ylim(min(14.0, min(neg_pct) - 2), max(31.5, max(neg_pct) + 7))
        ax_yr.set_ylabel("Neg rate (%)", fontsize=8.0, color=INK_DARK)
        ax_yr.legend(
            loc="upper left",
            frameon=False,
            fontsize=7.6,
            ncol=2,
            handlelength=1.8,
        )

    # Bottom-left card: Cold-start 2x2 negative rate
    half_w = (CONTENT_W - 0.025) / 2
    _add_card(ax, LEFT, 0.285, half_w, 0.238, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.022,
        0.502,
        "2. Reviewer Cold Start (2015-21)",
        fontsize=9.9,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    ax_cs = fig.add_axes([LEFT + 0.100, 0.318, half_w - 0.118, 0.152])
    _style_chart_axes(ax_cs, grid_axis="x")
    phl_cs = cold_2x2.filter(pl.col("metro") == primary_name)
    cs_labels: list[str] = []
    cs_vals: list[float] = []
    cs_colors: list[str] = []
    cs_notes: list[str] = []
    for biz_b, usr_b, lbl, clr in [
        ("established_10_plus", "repeat_user_1_plus", "Estab. +\nrepeat", PRIMARY_BLUE),
        ("established_10_plus", "cold_user_0", "Estab. +\n1st-time", ACCENT_TERRA),
        ("cold_0", "repeat_user_1_plus", "New +\nrepeat", NEUTRAL_GRAY),
        ("cold_0", "cold_user_0", "New +\n1st-time", "#9C614D"),
    ]:
        sub = phl_cs.filter(
            (pl.col("biz_history_bucket") == biz_b) & (pl.col("user_history_bucket") == usr_b)
        )
        if sub.height > 0:
            cs_labels.append(lbl)
            cs_vals.append(float(sub["neg_rate"][0]) * 100)
            cs_colors.append(clr)
            cs_notes.append(f"{float(sub['share_of_window'][0]) * 100:.1f}%")
    if cs_vals:
        y_idx = np.arange(len(cs_vals))
        ax_cs.barh(y_idx, cs_vals, height=0.58, color=cs_colors, zorder=3)
        ax_cs.set_yticks(y_idx)
        ax_cs.set_yticklabels(cs_labels, fontsize=7.4, color=INK_DARK)
        ax_cs.set_xlim(0, max(cs_vals) * 1.56)
        ax_cs.set_xlabel("Negative review rate (%)", fontsize=7.6, color=INK_MUTED)
        for yi, val, note in zip(y_idx, cs_vals, cs_notes, strict=True):
            ax_cs.text(
                val + 0.8,
                yi,
                f"{val:.1f}% ({note})",
                fontsize=6.8,
                fontweight="bold" if val >= 28 else "normal",
                color=INK_DARK,
                va="center",
            )
    ax_cs.spines["left"].set_color(BORDER_GRID)
    ax_cs.spines["bottom"].set_visible(False)
    ax_cs.tick_params(axis="x", labelsize=7.5)

    # Bottom-right card: Missing price tier signal
    rx = LEFT + half_w + 0.025
    _add_card(ax, rx, 0.285, half_w, 0.238, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        rx + 0.022,
        0.502,
        "3. Neg Rate by Price Tier",
        fontsize=9.9,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    ax_pr = fig.add_axes([rx + 0.072, 0.318, half_w - 0.092, 0.152])
    _style_chart_axes(ax_pr, grid_axis="x")
    phl_pr = cat_price.filter(
        (pl.col("metro") == primary_name) & (pl.col("dimension") == "price_range")
    )
    tier_order = ["$$$$", "$$$", "$$", "$", "Missing"]
    pr_labels: list[str] = []
    pr_vals: list[float] = []
    pr_colors: list[str] = []
    for t in tier_order:
        sub = phl_pr.filter(pl.col("bucket") == t)
        if sub.height > 0:
            pr_labels.append(t)
            pr_vals.append(float(sub["neg_rate"][0]) * 100)
            pr_colors.append(ACCENT_TERRA if t == "Missing" else PRIMARY_BLUE)
    if pr_vals:
        y_idx = np.arange(len(pr_vals))
        ax_pr.barh(y_idx, pr_vals, height=0.58, color=pr_colors, zorder=3)
        ax_pr.set_yticks(y_idx)
        ax_pr.set_yticklabels(pr_labels, fontsize=8.0, color=INK_DARK)
        ax_pr.set_xlim(0, max(pr_vals) * 1.30)
        ax_pr.set_xlabel("Negative review rate (%)", fontsize=7.8, color=INK_MUTED)
        for yi, val, lbl in zip(y_idx, pr_vals, pr_labels, strict=True):
            ax_pr.text(
                val + 0.6,
                yi,
                f"{val:.1f}%",
                fontsize=7.6,
                fontweight="bold" if lbl == "Missing" else "normal",
                color=ACCENT_TERRA if lbl == "Missing" else INK_DARK,
                va="center",
            )
    ax_pr.spines["bottom"].set_visible(False)
    ax_pr.tick_params(axis="x", labelsize=7.5)

    est_cold = phl_cs.filter(
        (pl.col("biz_history_bucket") == "established_10_plus")
        & (pl.col("user_history_bucket") == "cold_user_0")
    )
    est_rep = phl_cs.filter(
        (pl.col("biz_history_bucket") == "established_10_plus")
        & (pl.col("user_history_bucket") == "repeat_user_1_plus")
    )
    miss_pr = phl_pr.filter(pl.col("bucket") == "Missing")
    if est_cold.height > 0 and est_rep.height > 0 and miss_pr.height > 0:
        cold_neg = float(est_cold["neg_rate"][0]) * 100
        rep_neg = float(est_rep["neg_rate"][0]) * 100
        miss_neg = float(miss_pr["neg_rate"][0]) * 100
        p1s2_body = (
            f"On established businesses, first-time reviewers are {cold_neg:.1f}% negative vs. "
            f"{rep_neg:.1f}% for repeat reviewers. Missing price tags reach {miss_neg:.1f}% "
            f"negative, highlighting informative structural missingness across categories."
        )
    else:
        p1s2_body = (
            "Compare negative-review rates across both business/reviewer cold-start buckets "
            "and price-tier missingness before training any model."
        )
    _add_callout_card(
        ax,
        heading="Missingness and cold start are informative, just not where you'd expect",
        body=p1s2_body,
    )

    _add_footer(
        ax,
        f"Source: results/part1/ aggregate EDA CSVs ({primary_name} 2015-2021"
        + (f"; {holdout_name} for context)." if holdout_name else ").")
        + "\nNext in Part 2: 4 ways to feed strictly prior customer text into LightGBM.",
    )
    return fig


def build_part1_carousel(
    results_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Render the 2-slide Part 1 EDA & relational merge PDF carousel."""
    p1 = results_dir / "part1"
    raw_profile = pl.read_csv(p1 / "raw_table_profile.csv")
    split_summary = pl.read_csv(p1 / "split_summary.csv")
    snapshot_div = pl.read_csv(p1 / "snapshot_vs_pit_divergence.csv")
    yearly_df = pl.read_csv(p1 / "yearly_base_rate_and_cold_start.csv")
    cold_2x2 = pl.read_csv(p1 / "cold_start_2x2_matrix.csv")
    cat_price = pl.read_csv(p1 / "category_and_price_breakdown.csv")

    with plt.rc_context(_EDITORIAL_RC_PARAMS):
        figs = [
            _render_part1_slide1(raw_profile, split_summary, snapshot_div),
            _render_part1_slide2(yearly_df, cold_2x2, cat_price),
        ]
        return _save_pdf_and_previews(figs, out_pdf, preview_dir, "part1")


# ---------------------------------------------------------------------------
# PART 2: 4 Ways to Put Text into LightGBM
# ---------------------------------------------------------------------------


def _render_part2_slide1(
    metrics_df: pl.DataFrame,
    primary_name: str | None = None,
) -> plt.Figure:
    """Slide 1: 4-tier text ladder comparing PR-AUC, ECE, Top-10% & runtime."""
    test_df = metrics_df.filter(pl.col("split") == "test_a")
    if test_df.height == 0:
        test_df = metrics_df

    n_rows = int(test_df["n_rows"][0]) if test_df.height > 0 else 0
    base_rate = float(test_df["base_rate"][0]) * 100 if test_df.height > 0 else 0.0
    metro_prefix = f"{primary_name} " if primary_name else "In-metro "

    fig, ax = _init_editorial_slide(
        title="Text vs. Tabular LightGBM",
        eyebrow="Yelp Tabular + Text Lab  ·  Part 2 of 3",
        page_label="01 / 02",
        subtitle=(
            f"{metro_prefix}2019 holdout ({_fmt_count(n_rows)} reviews, {base_rate:.1f}% negative)"
        ),
    )

    # Top chart card: PR-AUC horizontal bar chart
    _add_card(ax, LEFT, 0.525, CONTENT_W, 0.275, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.779,
        "PR-AUC Across the Controlled Text Ladder (higher is better)",
        fontsize=10.3,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    ax_bar = fig.add_axes([LEFT + 0.220, 0.558, CONTENT_W - 0.285, 0.198])
    _style_chart_axes(ax_bar, grid_axis="x")

    order = ["m0", "m1_plus", "m2b", "m1", "m2a", "m3", "m3_plus"]
    short_labels = {
        "m0": "M0: LogReg (No Text)",
        "m1": "M1: LightGBM (No Text)",
        "m1_plus": "M1+: + Text Stats",
        "m2b": "M2b: + TF-IDF SVD",
        "m2a": "M2a: + TF-IDF OOF",
        "m3": "M3: + MiniLM OOF",
        "m3_plus": "M3+: Combined",
    }
    by_m = {r["model"]: r for r in test_df.to_dicts()}
    present = [m for m in order if m in by_m]
    if not present:
        present = list(by_m.keys())

    m1_pr = float(by_m["m1"]["pr_auc"]) if "m1" in by_m else 0.59
    vals = [float(by_m[m]["pr_auc"]) for m in present]
    lbls = [short_labels.get(m, m) for m in present]
    colors = []
    for m in present:
        if m == "m3":
            colors.append(ACCENT_TERRA)
        elif m in ("m1", "m2a", "m3_plus"):
            colors.append(PRIMARY_BLUE)
        else:
            colors.append(NEUTRAL_GRAY)

    y_idx = np.arange(len(present))
    ax_bar.barh(y_idx, vals, height=0.60, color=colors, zorder=3)
    ax_bar.axvline(m1_pr, color=INK_DARK, linewidth=1.0, linestyle=(0, (3, 2)), zorder=4)
    ax_bar.set_yticks(y_idx)
    ax_bar.set_yticklabels(lbls, fontsize=8.3, color=INK_DARK)
    val_span = max(vals) - min(vals) if vals else 0.0
    lo = max(0.0, min(vals) - max(0.012, val_span * 0.08))
    hi = max(vals) + max(0.014, val_span * 0.32)
    ax_bar.set_xlim(lo, hi)
    ax_bar.tick_params(axis="x", labelsize=7.8)
    for yi, m, val in zip(y_idx, present, vals, strict=True):
        delta = val - m1_pr
        txt = f"{val:.4f}" if m == "m1" else f"{val:.4f}  ({delta:+.4f})"
        ax_bar.text(
            val + (hi - lo) * 0.015,
            yi,
            txt,
            fontsize=7.6,
            fontweight="bold" if m in ("m1", "m3", "m2a") else "normal",
            color=ACCENT_TERRA if m == "m3" else INK_DARK,
            va="center",
            bbox={"facecolor": BG_CARD, "edgecolor": "none", "pad": 1.0},
            zorder=5,
        )
    ax_bar.spines["bottom"].set_visible(False)

    # Bottom card: Compact benchmark table
    _add_card(ax, LEFT, 0.285, CONTENT_W, 0.218, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    cols = [
        ("Model", 0.022, "left"),
        ("ROC-AUC", 0.365, "right"),
        ("PR-AUC", 0.485, "right"),
        ("ECE ↓", 0.600, "right"),
        ("Top-10%", 0.725, "right"),
        ("Time", 0.828, "right"),
    ]
    hy = 0.478
    ax.add_patch(
        mpatches.Rectangle(
            (LEFT + 0.008, hy - 0.013),
            CONTENT_W - 0.016,
            0.026,
            facecolor=SOFT_WARM,
            edgecolor="none",
            zorder=2,
        )
    )
    for label, dx, ha in cols:
        ax.text(
            LEFT + dx,
            hy,
            label,
            fontsize=8.0,
            fontweight="bold",
            color=INK_DARK,
            ha=ha,
            va="center",
            zorder=3,
        )

    table_order = [m for m in ["m0", "m1", "m1_plus", "m2b", "m2a", "m3", "m3_plus"] if m in by_m]
    row_step = 0.0248
    start_y = 0.443
    for idx, m in enumerate(table_order):
        ry = start_y - idx * row_step
        r = by_m[m]
        if m == "m3":
            ax.add_patch(
                mpatches.Rectangle(
                    (LEFT + 0.008, ry - 0.011),
                    CONTENT_W - 0.016,
                    0.022,
                    facecolor=SOFT_TERRA,
                    edgecolor="none",
                    zorder=2,
                )
            )
        elif m == "m1":
            ax.add_patch(
                mpatches.Rectangle(
                    (LEFT + 0.008, ry - 0.011),
                    CONTENT_W - 0.016,
                    0.022,
                    facecolor=SOFT_BLUE,
                    edgecolor="none",
                    zorder=2,
                )
            )
        bold = m in ("m1", "m2a", "m3")
        clr = ACCENT_TERRA if m == "m3" else (PRIMARY_BLUE if m == "m1" else INK_DARK)
        ax.text(
            LEFT + 0.022,
            ry,
            short_labels.get(m, m),
            fontsize=7.9,
            fontweight="bold" if bold else "normal",
            color=clr,
            ha="left",
            va="center",
            zorder=3,
        )
        ax.text(
            LEFT + 0.365,
            ry,
            f"{float(r['roc_auc']):.4f}",
            fontsize=7.9,
            color=INK_DARK,
            ha="right",
            va="center",
            zorder=3,
        )
        ax.text(
            LEFT + 0.485,
            ry,
            f"{float(r['pr_auc']):.4f}",
            fontsize=7.9,
            fontweight="bold" if bold else "normal",
            color=INK_DARK,
            ha="right",
            va="center",
            zorder=3,
        )
        ax.text(
            LEFT + 0.600,
            ry,
            f"{float(r['ece_10bin']):.4f}",
            fontsize=7.9,
            fontweight="bold" if m == "m3" else "normal",
            color=ACCENT_TERRA if m == "m3" else INK_DARK,
            ha="right",
            va="center",
            zorder=3,
        )
        ax.text(
            LEFT + 0.725,
            ry,
            f"{float(r['top10_precision']) * 100:.1f}%",
            fontsize=7.9,
            color=INK_DARK,
            ha="right",
            va="center",
            zorder=3,
        )
        ax.text(
            LEFT + 0.828,
            ry,
            _fmt_runtime(float(r["total_seconds"])),
            fontsize=7.9,
            color=INK_MUTED,
            ha="right",
            va="center",
            zorder=3,
        )

    if "m1" in by_m and "m0" in by_m:
        m1_row = by_m["m1"]
        m0_row = by_m["m0"]
        m1_roc = float(m1_row["roc_auc"])
        m1_top10 = float(m1_row["top10_precision"]) * 100
        m1_sec = _fmt_runtime(float(m1_row["total_seconds"]))
        d_pr = float(m1_row["pr_auc"]) - float(m0_row["pr_auc"])
        p2s1_heading = f"No-text LightGBM (M1) trained in {m1_sec}"
        p2s1_body = (
            f"Prior tabular features alone reached {m1_roc:.3f} ROC-AUC and {m1_top10:.1f}% "
            f"top-10% precision ({d_pr:+.3f} PR-AUC vs. LogReg). Compare each isolated text "
            f"tier against M1 on ranking, calibration, and runtime."
        )
    else:
        p2s1_heading = "Always benchmark against a strong tabular baseline"
        p2s1_body = (
            "Evaluate each text representation as an isolated ablation on top of M1 "
            "(point-in-time LightGBM) across ranking, calibration, and total runtime."
        )
    _add_callout_card(ax, heading=p2s1_heading, body=p2s1_body)

    train_label = f"{primary_name} 2015-2017" if primary_name else "Primary 2015-2017"
    test_a_label = f"{primary_name} 2019" if primary_name else "2019 holdout"
    _add_footer(
        ax,
        f"Train: {train_label} · Early stop: 2018 · Test A: {test_a_label}.\n"
        "M2a & M3 use 5-fold GroupKFold(by=business_id) OOF stacking to prevent memorization.",
    )
    return fig


def _render_part2_slide2(boot_df: pl.DataFrame, importance_df: pl.DataFrame) -> plt.Figure:
    """Slide 2: 5,000 business-clustered bootstrap CIs & LightGBM split gain share."""
    target_model = "m3"
    imp_sub = importance_df.filter(pl.col("model") == "m3")
    if imp_sub.height == 0:
        for fallback in ("m2a", "m1"):
            cand = importance_df.filter(pl.col("model") == fallback)
            if cand.height > 0:
                imp_sub = cand
                target_model = fallback
                break
    model_title = {"m3": "M3", "m2a": "M2a", "m1": "M1"}.get(target_model, target_model.upper())

    fig, ax = _init_editorial_slide(
        title="Bootstrap Lift & Feature Gain",
        eyebrow="Yelp Tabular + Text Lab  ·  Part 2 of 3",
        page_label="02 / 02",
        subtitle=(
            f"5,000 business-clustered draws vs. M1 plus LightGBM split gain share ({model_title})"
        ),
    )

    # Top card: Paired/clustered bootstrap 95% CIs (Delta PR-AUC vs M1)
    _add_card(ax, LEFT, 0.545, CONTENT_W, 0.255, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.779,
        "Business-Clustered 95% CI: Delta PR-AUC vs. M1 Tabular LightGBM",
        fontsize=10.0,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    ax_ci = fig.add_axes([LEFT + 0.205, 0.580, CONTENT_W - 0.250, 0.168])
    _style_chart_axes(ax_ci, grid_axis="x")

    ci_sub = boot_df.filter(
        (pl.col("bootstrap_type") == "business_clustered")
        & (pl.col("metric") == "delta_pr_auc")
        & (pl.col("reference") == "m1")
    )
    if ci_sub.height == 0:
        ci_sub = boot_df.filter(pl.col("metric") == "delta_pr_auc")

    cand_order = ["m1_plus", "m2b", "m2a", "m3", "m3_plus"]
    cand_labels = {
        "m1_plus": "M1+: + Text Stats",
        "m2b": "M2b: + TF-IDF SVD",
        "m2a": "M2a: + TF-IDF OOF",
        "m3": "M3: + MiniLM OOF",
        "m3_plus": "M3+: Combined",
    }
    by_c = {r["candidate"]: r for r in ci_sub.to_dicts()}
    present = [c for c in cand_order if c in by_c] or list(by_c.keys())

    ax_ci.axvline(0.0, color=INK_DARK, linewidth=1.1, linestyle=(0, (3, 2)), zorder=2)
    y_idx = np.arange(len(present))
    all_x: list[float] = [0.0]
    for c in present:
        r = by_c[c]
        all_x.extend([float(r["ci95_low"]), float(r["ci95_high"])])
    span = max(all_x) - min(all_x) or 0.01
    label_pad = max(0.00025, span * 0.025)
    for yi, c in enumerate(present):
        r = by_c[c]
        pt = float(r["delta_point"])
        lo = float(r["ci95_low"])
        hi = float(r["ci95_high"])
        pv = float(r["p_two_sided"])
        sig = (lo > 0) or (hi < 0)
        clr = ACCENT_TERRA if c == "m3" else (PRIMARY_BLUE if sig else NEUTRAL_GRAY)
        ax_ci.plot([lo, hi], [yi, yi], color=clr, linewidth=2.6, solid_capstyle="round", zorder=3)
        ax_ci.scatter([pt], [yi], color=clr, s=55, zorder=4)
        p_txt = "p<0.001" if pv < 0.001 else f"p={pv:.3f}"
        ax_ci.text(
            hi + label_pad,
            yi,
            f"{pt:+.4f} ({p_txt})",
            fontsize=7.3,
            fontweight="bold" if sig else "normal",
            color=INK_DARK,
            va="center",
        )
    ax_ci.set_yticks(y_idx)
    ax_ci.set_yticklabels([cand_labels.get(c, c) for c in present], fontsize=8.3, color=INK_DARK)
    ax_ci.set_xlim(min(all_x) - span * 0.10, max(all_x) + span * 0.42)
    ax_ci.set_xlabel("Delta PR-AUC vs. M1 (zero = no improvement)", fontsize=7.9, color=INK_MUTED)
    ax_ci.spines["bottom"].set_visible(False)

    # Bottom card: LightGBM Split Gain Share (Tabular History vs. Text Signal)
    _add_card(ax, LEFT, 0.285, CONTENT_W, 0.238, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.502,
        f"Where {model_title} LightGBM Gets Its Split Gain (Tabular History vs. Text)",
        fontsize=10.0,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )

    label_map = {
        "biz_prior_mean_stars": "Business prior avg stars",
        "primary_category": "Business category",
        "biz_prior_neg_rate": "Business prior neg rate",
        "user_prior_neg_rate": "Reviewer prior neg rate",
        "user_days_since_prev_review": "Reviewer recency (days)",
        "user_prior_mean_stars": "Reviewer prior avg stars",
        "biz_90d_mean_stars": "Business 90-day stars",
        "biz_90d_neg_rate": "Business 90-day neg rate",
        "user_tenure_days": "Reviewer tenure",
        "user_prior_review_count": "Reviewer review count",
        "biz_days_since_prev_review": "Business recency (days)",
        "biz_prior_review_count": "Business review count",
    }
    text_feat_groups = {
        "m3": ({"minilm_oof_logit", "minilm_oof_prob"}, "Prior review text (MiniLM OOF)"),
        "m2a": ({"tfidf_oof_logit", "tfidf_oof_prob"}, "Prior review text (TF-IDF OOF)"),
    }
    text_cols, text_label = text_feat_groups.get(target_model, (set(), ""))

    agg_rows: list[tuple[str, float, bool]] = []
    text_share = 0.0
    for r in imp_sub.to_dicts():
        fname = str(r["feature"])
        share = float(r["gain_share"]) * 100.0
        if fname in text_cols:
            text_share += share
        else:
            agg_rows.append((label_map.get(fname, fname.replace("_", " ")), share, False))
    if text_cols and text_share > 0:
        agg_rows.append((text_label, text_share, True))

    agg_rows.sort(key=lambda item: item[1], reverse=True)
    top_rows = agg_rows[:7][::-1]

    ax_gain = fig.add_axes([LEFT + 0.258, 0.318, CONTENT_W - 0.318, 0.158])
    _style_chart_axes(ax_gain, grid_axis="x")
    if top_rows:
        g_labels = [row[0] for row in top_rows]
        g_vals = [row[1] for row in top_rows]
        g_colors = [ACCENT_TERRA if row[2] else PRIMARY_BLUE for row in top_rows]
        gy = np.arange(len(top_rows))
        ax_gain.barh(gy, g_vals, height=0.60, color=g_colors, zorder=3)
        ax_gain.set_yticks(gy)
        ax_gain.set_yticklabels(g_labels, fontsize=8.0, color=INK_DARK)
        max_g = max(g_vals)
        ax_gain.set_xlim(0, max_g * 1.24)
        ax_gain.set_xlabel("Share of total LightGBM split gain (%)", fontsize=7.8, color=INK_MUTED)
        for yi, val, (_, _, is_text) in zip(gy, g_vals, top_rows, strict=True):
            ax_gain.text(
                val + max_g * 0.02,
                yi,
                f"{val:.1f}%",
                fontsize=7.6,
                fontweight="bold" if is_text or val >= 15.0 else "normal",
                color=ACCENT_TERRA if is_text else INK_DARK,
                va="center",
            )
    ax_gain.spines["bottom"].set_visible(False)
    ax_gain.tick_params(axis="x", labelsize=7.5)

    if text_share > 0:
        p2s2_body = (
            f"Prior review text earned {text_share:.1f}% of {model_title}'s split gain, yet "
            f"historical star ratings and category still drove most splits. That explains why "
            f"marginal PR-AUC lift over M1 stays modest even when text carries real signal."
        )
    else:
        p2s2_body = (
            "Historical star ratings, category, and reviewer history drive the bulk of tree "
            "splits. Check how much gain text actually adds relative to tabular baselines."
        )
    _add_callout_card(
        ax,
        heading="Why strong tabular history leaves modest room for text lift",
        body=p2s2_body,
    )

    _add_footer(
        ax,
        "Source: Local Part 2 aggregate CSVs generated from your Yelp Open Dataset download.\n"
        "Repo: github.com/jasongoldfarb/yelp-tabular-text-lab",
    )
    return fig


def build_part2_carousel(
    results_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Render the 2-slide Part 2 text-in-tabular PDF carousel."""
    p2 = results_dir / "part2"
    metrics_df = pl.read_csv(p2 / "model_metrics_part2.csv")
    boot_df = pl.read_csv(p2 / "paired_bootstrap_deltas.csv")
    importance_df = pl.read_csv(p2 / "ablation_feature_importance.csv")

    primary_name: str | None = None
    split_summary_path = results_dir / "part1" / "split_summary.csv"
    if split_summary_path.exists():
        split_df = pl.read_csv(split_summary_path)
        if "metro" in split_df.columns and split_df.height > 0:
            primary_name = str(split_df["metro"][0])

    with plt.rc_context(_EDITORIAL_RC_PARAMS):
        figs = [
            _render_part2_slide1(metrics_df, primary_name=primary_name),
            _render_part2_slide2(boot_df, importance_df),
        ]
        return _save_pdf_and_previews(figs, out_pdf, preview_dir, "part2")


# ---------------------------------------------------------------------------
# PART 3: Zero-Retrain Generalization Stress Test
# ---------------------------------------------------------------------------


def _render_part3_slide1(metrics_df: pl.DataFrame, boot_df: pl.DataFrame) -> plt.Figure:
    """Slide 1: 3-axis generalization (PR-AUC & ECE calibration drift)."""
    primary_name, holdout_name = _derive_part3_metro_names(metrics_df)
    fig, ax = _init_editorial_slide(
        title="Zero-Retrain Stress Test",
        eyebrow="Yelp Tabular + Text Lab  ·  Part 3 of 3",
        page_label="01 / 02",
        subtitle=(
            f"Exact {primary_name} 2015-2017 models scored on 2020-21 shift "
            f"and unseen {holdout_name} 2019"
        ),
    )

    splits = [
        ("test_a", f"{primary_name} 2019\n(Baseline)"),
        ("test_b", "COVID 2020-21\n(Time Shift)"),
        ("test_c", f"{holdout_name} 2019\n(Unseen City)"),
    ]
    present_splits = [
        (s, lbl) for s, lbl in splits if metrics_df.filter(pl.col("split") == s).height > 0
    ]
    if not present_splits:
        present_splits = [(s, s) for s in metrics_df["split"].unique(maintain_order=True).to_list()]

    # Helper to fetch metric
    def _val(split_k: str, model_k: str, col: str) -> float:
        sub = metrics_df.filter((pl.col("split") == split_k) & (pl.col("model") == model_k))
        if sub.height == 0 or sub[col][0] is None:
            return float("nan")
        return float(sub[col][0])

    present_models = set(metrics_df["model"].unique().to_list())
    bar_models = [
        (m, lbl, clr)
        for m, lbl, clr in [
            ("m1", "M1: Tabular (No Text)", NEUTRAL_GRAY),
            ("m2a", "M2a: + TF-IDF OOF", PRIMARY_BLUE),
            ("m3", "M3: + MiniLM OOF", ACCENT_TERRA),
        ]
        if m in present_models
    ]
    if not bar_models:
        bar_models = [("m1", "M1: Tabular (No Text)", NEUTRAL_GRAY)]

    # Top card: PR-AUC across 3 holdouts
    _add_card(ax, LEFT, 0.548, CONTENT_W, 0.252, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.779,
        "1. Ranking Held Steady Across Both Time and Geography",
        fontsize=10.3,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )

    ax_pr = fig.add_axes([LEFT + 0.068, 0.585, CONTENT_W - 0.100, 0.165])
    _style_chart_axes(ax_pr, grid_axis="y")
    x = np.arange(len(present_splits))
    w = 0.23
    offsets = np.linspace(-w, w, len(bar_models)) if len(bar_models) > 1 else np.array([0.0])
    for offset, (m, lbl, clr) in zip(offsets, bar_models, strict=True):
        vals = [_val(s, m, "pr_auc") for s, _ in present_splits]
        ax_pr.bar(x + offset, vals, width=w * 0.90, color=clr, label=lbl, zorder=3)
        for xi, v in zip(x + offset, vals, strict=True):
            if np.isfinite(v):
                ax_pr.text(
                    xi,
                    v + 0.0025,
                    f"{v:.4f}",
                    fontsize=6.5,
                    fontweight="bold" if m == "m3" else "normal",
                    color=ACCENT_TERRA if m == "m3" else INK_DARK,
                    ha="center",
                    rotation=0,
                    zorder=4,
                )
    valid_vals = [
        _val(s, m, "pr_auc")
        for s, _ in present_splits
        for m, _, _ in bar_models
        if np.isfinite(_val(s, m, "pr_auc"))
    ]
    lo = max(0.0, min(valid_vals) - 0.018) if valid_vals else 0.55
    hi = min(1.05, max(valid_vals) + 0.018) if valid_vals else 0.68
    ax_pr.set_ylim(lo, hi)
    ax_pr.set_xticks(x)
    ax_pr.set_xticklabels([lbl for _, lbl in present_splits], fontsize=8.4, color=INK_DARK)
    ax_pr.set_ylabel("PR-AUC", fontsize=8.2, color=INK_DARK)
    ax_pr.legend(
        loc="upper left", frameon=False, fontsize=7.6, ncol=len(bar_models), handlelength=1.4
    )

    # Bottom card: ECE Calibration error (lower is better)
    _add_card(ax, LEFT, 0.285, CONTENT_W, 0.240, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.504,
        "2. Calibration Error (10-Bin ECE, lower is better)",
        fontsize=10.3,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )

    ax_ece = fig.add_axes([LEFT + 0.086, 0.322, CONTENT_W - 0.114, 0.155])
    _style_chart_axes(ax_ece, grid_axis="y")
    for offset, (m, lbl, clr) in zip(offsets, bar_models, strict=True):
        vals = [_val(s, m, "ece_10bin") for s, _ in present_splits]
        ax_ece.bar(x + offset, vals, width=w * 0.90, color=clr, label=lbl, zorder=3)
        for xi, v in zip(x + offset, vals, strict=True):
            if np.isfinite(v):
                ax_ece.text(
                    xi,
                    v + 0.00045,
                    f"{v:.4f}",
                    fontsize=7.0,
                    fontweight="bold" if m == "m3" else "normal",
                    color=ACCENT_TERRA if m == "m3" else INK_DARK,
                    ha="center",
                    zorder=4,
                )
    ece_vals = [
        _val(s, m, "ece_10bin")
        for s, _ in present_splits
        for m, _, _ in bar_models
        if np.isfinite(_val(s, m, "ece_10bin"))
    ]
    ax_ece.set_ylim(0, (max(ece_vals) * 1.32) if ece_vals else 0.02)
    ax_ece.set_xticks(x)
    ax_ece.set_xticklabels([lbl for _, lbl in present_splits], fontsize=8.4, color=INK_DARK)
    ax_ece.set_ylabel("ECE (lower = better)", fontsize=8.0, color=INK_DARK)
    ax_ece.legend(
        loc="upper left", frameon=False, fontsize=7.6, ncol=len(bar_models), handlelength=1.4
    )

    # Pull key bootstrap p-value note if available
    t_b = boot_df.filter(
        (pl.col("split") == "test_b")
        & (pl.col("candidate") == "m3")
        & (pl.col("reference") == "m2a")
        & (pl.col("bootstrap_type") == "business_clustered")
        & (pl.col("metric") == "delta_pr_auc")
    )
    t_c_tf = boot_df.filter(
        (pl.col("split") == "test_c")
        & (pl.col("candidate") == "m2a")
        & (pl.col("reference") == "m1")
        & (pl.col("bootstrap_type") == "business_clustered")
        & (pl.col("metric") == "delta_pr_auc")
    )
    tb_note = (
        f"p={float(t_b['p_two_sided'][0]):.3f}"
        if t_b.height > 0 and t_b["p_two_sided"][0] is not None
        else "n/a"
    )
    tc_note = (
        f"p={float(t_c_tf['p_two_sided'][0]):.3f}"
        if t_c_tf.height > 0 and t_c_tf["p_two_sided"][0] is not None
        else "n/a"
    )
    m1_ea = _val("test_a", "m1", "ece_10bin")
    m1_eb = _val("test_b", "m1", "ece_10bin")
    m1_ec = _val("test_c", "m1", "ece_10bin")
    m3_ec = _val("test_c", "m3", "ece_10bin")
    if all(np.isfinite(v) for v in (m1_ea, m1_eb, m1_ec, m3_ec)):
        p3s1_body = (
            f"M3 vs. M2a on Test B: {tb_note} (clustered PR-AUC). Tabular ECE moved from "
            f"{m1_ea:.4f} (Test A) to {m1_eb:.4f} (Test B). On Test C, M2a vs. M1 was {tc_note} "
            f"and M3 ECE was {m3_ec:.4f} vs. {m1_ec:.4f} for M1."
        )
    else:
        p3s1_body = (
            "Strong ranking can persist under base-rate or geographic shift while probability "
            "calibration decays. Track ECE alongside ROC-AUC and PR-AUC on every holdout."
        )

    _add_callout_card(
        ax,
        heading="Good ranking can mask drifted probabilities under shift",
        body=p3s1_body,
    )

    _add_footer(
        ax,
        "Source: Frozen Part 3 CSVs (results/part3/). 5,000 business-clustered bootstrap draws.\n"
        f"All models trained strictly on {primary_name} 2015-2017; zero retraining on Test B or C.",
    )
    return fig


def _render_part3_slide2(
    triage_df: pl.DataFrame,
    slices_df: pl.DataFrame,
    metrics_df: pl.DataFrame | None = None,
) -> plt.Figure:
    """Slide 2: Top-k% operational triage curves & two-sided cold-start slices."""
    label_source = metrics_df if metrics_df is not None else triage_df
    primary_name, holdout_name = _derive_part3_metro_names(label_source)

    triage_model = _select_focus_model(triage_df) or "m1"
    slice_model = _select_focus_model(slices_df) or triage_model
    triage_label = _FOCUS_MODEL_LABELS.get(triage_model, triage_model.upper())
    slice_label = _FOCUS_MODEL_LABELS.get(slice_model, slice_model.upper())

    # Dynamically compute per-split base rates from metrics_df (or frac==1.0 triage fallback)
    base_rates: dict[str, float] = {}
    for sp in ("test_a", "test_b", "test_c"):
        if metrics_df is not None and "base_rate" in metrics_df.columns:
            m_sub = metrics_df.filter(pl.col("split") == sp)
            if m_sub.height > 0 and m_sub["base_rate"][0] is not None:
                base_rates[sp] = float(m_sub["base_rate"][0]) * 100.0
                continue
        t_full = triage_df.filter(
            (pl.col("split") == sp)
            & (pl.col("model") == triage_model)
            & ((pl.col("frac") - 1.0).abs() < 1e-6)
        )
        if t_full.height > 0:
            base_rates[sp] = float(t_full["precision"][0]) * 100.0

    # Dynamically summarize top-10% lift across present splits for subtitle
    lifts_10: list[float] = []
    for sp in ("test_a", "test_b", "test_c"):
        p10 = triage_df.filter(
            (pl.col("split") == sp)
            & (pl.col("model") == triage_model)
            & ((pl.col("frac") - 0.10).abs() < 0.005)
        )
        if p10.height > 0 and p10["lift"][0] is not None:
            lifts_10.append(float(p10["lift"][0]))
    if lifts_10:
        lo_l, hi_l = min(lifts_10), max(lifts_10)
        if hi_l - lo_l < 0.35:
            subtitle = (
                f"Top-10% precision held near {float(np.mean(lifts_10)):.1f}x base rate; "
                "zero history on both sides dropped"
            )
        else:
            subtitle = (
                f"Top-10% lift ranged {lo_l:.1f}x-{hi_l:.1f}x base rate; "
                "zero history on both sides dropped"
            )
    else:
        subtitle = "Top-k% triage precision across holdouts and two-sided cold-start slices"

    fig, ax = _init_editorial_slide(
        title="Triage Curves & Cold-Start Edges",
        eyebrow="Yelp Tabular + Text Lab  ·  Part 3 of 3",
        page_label="02 / 02",
        subtitle=subtitle,
    )

    # Top card: Top-k% precision curve for the selected focus model across holdouts
    _add_card(ax, LEFT, 0.548, CONTENT_W, 0.252, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.779,
        f"1. {triage_label} Precision by Review Capacity Flagged (%)",
        fontsize=10.2,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    ax_tr = fig.add_axes([LEFT + 0.068, 0.585, CONTENT_W - 0.100, 0.165])
    _style_chart_axes(ax_tr, grid_axis="y")

    split_display = {
        "test_a": f"{primary_name} 2019",
        "test_b": "COVID 2020-21",
        "test_c": f"{holdout_name} 2019",
    }
    curve_specs = [
        ("test_a", PRIMARY_BLUE, "o", "-"),
        ("test_b", ACCENT_TERRA, "s", "-"),
        ("test_c", INK_DARK, "^", (0, (4, 2))),
    ]
    all_tr_y: list[float] = []
    for sp, clr, mk, ls in curve_specs:
        sub = triage_df.filter((pl.col("split") == sp) & (pl.col("model") == triage_model)).sort(
            "frac"
        )
        if sub.height > 0:
            br_str = f" ({base_rates[sp]:.1f}% base)" if sp in base_rates else ""
            lbl = f"{split_display[sp]}{br_str}"
            xs = [float(f) * 100 for f in sub["frac"].to_list()]
            ys = [float(p) * 100 for p in sub["precision"].to_list()]
            all_tr_y.extend(ys)
            ax_tr.plot(
                xs,
                ys,
                color=clr,
                marker=mk,
                markersize=4.8,
                linewidth=2.0,
                linestyle=ls,
                label=lbl,
                zorder=3,
            )
            p10 = sub.filter((pl.col("frac") - 0.10).abs() < 0.005)
            if p10.height > 0:
                v10 = float(p10["precision"][0]) * 100
                dy = 4.2 if sp == "test_b" else (-5.8 if sp == "test_a" else -1.5)
                if sp == "test_c":
                    ax_tr.text(
                        11.6,
                        v10 - 0.2,
                        f"{v10:.1f}%",
                        fontsize=7.0,
                        fontweight="bold",
                        color=clr,
                        va="center",
                    )
                else:
                    ax_tr.text(
                        10.0,
                        v10 + dy,
                        f"{v10:.1f}%",
                        fontsize=7.0,
                        fontweight="bold",
                        color=clr,
                        ha="center",
                    )
    ax_tr.axvline(10.0, color=NEUTRAL_GRAY, linewidth=1.1, linestyle=(0, (3, 2)), zorder=1)
    y_lo = min(20.0, max(0.0, min(all_tr_y) - 5.0)) if all_tr_y else 20.0
    y_hi = max(96.0, min(105.0, max(all_tr_y) + 8.0)) if all_tr_y else 96.0
    ax_tr.set_ylim(y_lo, y_hi)
    ax_tr.text(10.4, y_hi - 4.0, "Top-10% triage", fontsize=7.0, color=INK_MUTED, va="top")
    ax_tr.set_xlabel("Share of incoming reviews flagged (%)", fontsize=8.0, color=INK_MUTED)
    ax_tr.set_ylabel("Precision (%)", fontsize=8.0, color=INK_DARK)
    ax_tr.legend(loc="upper right", frameon=False, fontsize=7.2)

    # Bottom card: Two-sided cold-start AUC (focus model across holdouts)
    _add_card(ax, LEFT, 0.285, CONTENT_W, 0.240, facecolor=BG_CARD, edgecolor=BORDER_GRID)
    ax.text(
        LEFT + 0.024,
        0.504,
        f"2. ROC-AUC by History Availability ({slice_label})",
        fontsize=10.2,
        fontweight="bold",
        color=INK_DARK,
        va="center",
    )
    ax_cs = fig.add_axes([LEFT + 0.215, 0.318, CONTENT_W - 0.250, 0.146])
    _style_chart_axes(ax_cs, grid_axis="x")

    slice_defs = [
        ("cold_0", "cold_user_0", "New biz + 1st-time rev."),
        ("low_1_9", "cold_user_0", "Low-hist biz + 1st-time"),
        ("established_10_plus", "cold_user_0", "Estab. biz + 1st-time"),
        ("cold_0", "repeat_user_1_plus", "New biz + repeat rev."),
        ("established_10_plus", "repeat_user_1_plus", "Estab. biz + repeat rev."),
    ]
    available_splits = [
        (s, lbl, clr)
        for s, lbl, clr in [
            ("test_a", f"{primary_name} 2019", PRIMARY_BLUE),
            ("test_b", "COVID 20-21", ACCENT_TERRA),
            ("test_c", f"{holdout_name} 2019", NEUTRAL_GRAY),
        ]
        if slices_df.filter((pl.col("split") == s) & (pl.col("model") == slice_model)).height > 0
    ]
    if available_splits:
        y_base = np.arange(len(slice_defs))
        bar_h = 0.24
        offsets = (
            np.linspace(-bar_h, bar_h, len(available_splits))
            if len(available_splits) > 1
            else np.array([0.0])
        )
        all_aucs: list[float] = []
        for off, (sp, lbl, clr) in zip(offsets, available_splits, strict=True):
            vals: list[float] = []
            for bb, us, _ in slice_defs:
                sub = slices_df.filter(
                    (pl.col("split") == sp)
                    & (pl.col("biz_history_bucket") == bb)
                    & (pl.col("user_segment") == us)
                    & (pl.col("model") == slice_model)
                )
                raw_auc = sub["roc_auc"][0] if sub.height > 0 else None
                val = float(raw_auc) if raw_auc is not None and np.isfinite(float(raw_auc)) else 0.0
                if val > 0.0:
                    all_aucs.append(val)
                vals.append(val)
            ax_cs.barh(y_base + off, vals, height=bar_h * 0.90, color=clr, label=lbl, zorder=3)
        ax_cs.set_yticks(y_base)
        ax_cs.set_yticklabels([d[2] for d in slice_defs], fontsize=7.6, color=INK_DARK)
        x_lo = min(0.55, max(0.0, min(all_aucs) - 0.05)) if all_aucs else 0.55
        x_hi = max(0.90, min(1.02, max(all_aucs) + 0.05)) if all_aucs else 0.90
        ax_cs.set_xlim(x_lo, x_hi)
        ax_cs.set_xlabel("ROC-AUC (higher = better ranking)", fontsize=7.8, color=INK_MUTED)
        ax_cs.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            frameon=False,
            fontsize=7.2,
            ncol=len(available_splits),
            handlelength=1.4,
        )
        ax_cs.spines["bottom"].set_visible(False)

    _add_callout_card(
        ax,
        heading="How to choose a model for your workflow",
        body=(
            "Use no-text LightGBM (M1) as your fast, interpretable baseline for driver analysis. "
            "Test cached embeddings (M3) when scoring across shifts or unseen cities, and test "
            "sparse TF-IDF (M2a) per city because local terms may not transfer."
        ),
    )

    _add_footer(
        ax,
        "Source: Local Part 3 aggregate CSVs generated from your Yelp Open Dataset download.\n"
        "Repo: github.com/jasongoldfarb/yelp-tabular-text-lab",
    )
    return fig


def build_part3_carousel(
    results_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Render the 2-slide Part 3 zero-retrain generalization PDF carousel."""
    p3 = results_dir / "part3"
    metrics_df = pl.read_csv(p3 / "generalization_metrics_part3.csv")
    boot_df = pl.read_csv(p3 / "generalization_bootstraps_part3.csv")
    triage_df = pl.read_csv(p3 / "triage_curves_part3.csv")
    slices_df = pl.read_csv(p3 / "cold_start_slices_part3.csv")

    with plt.rc_context(_EDITORIAL_RC_PARAMS):
        figs = [
            _render_part3_slide1(metrics_df, boot_df),
            _render_part3_slide2(triage_df, slices_df, metrics_df=metrics_df),
        ]
        return _save_pdf_and_previews(figs, out_pdf, preview_dir, "part3")
