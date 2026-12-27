"""Generate 2-slide 8x10 portrait PDF carousels from frozen aggregate CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

# Consistent palette across all 3 parts
BG_CANVAS = "#F8FAFC"
BG_CARD = "#FFFFFF"
BORDER_SUBTLE = "#CBD5E1"
INK_DARK = "#0F172A"
INK_MUTED = "#475569"
ACCENT_TEAL = "#0D9488"
ACCENT_BLUE = "#2563EB"
ACCENT_CORAL = "#E11D48"
ACCENT_AMBER = "#D97706"
SOFT_TEAL = "#F0FDFA"
SOFT_ROSE = "#FFF1F2"
SOFT_BLUE = "#EFF6FF"
SOFT_AMBER = "#FFFBEB"


def _fmt_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _add_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = BG_CARD,
    edgecolor: str = BORDER_SUBTLE,
    linewidth: float = 1.2,
    radius: float = 0.015,
) -> mpatches.FancyBboxPatch:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(patch)
    return patch


def _render_part1_slide1(
    raw_profile: pl.DataFrame,
    split_summary: pl.DataFrame,
    snapshot_div: pl.DataFrame,
) -> plt.Figure:
    """Slide 1: 5-table relational merge & point-in-time boundary map."""
    fig = plt.figure(figsize=(8, 10), facecolor=BG_CANVAS)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    raw_by_table = {row["table"]: row for row in raw_profile.to_dicts()}
    total_gb = sum(float(r["file_size_mb"]) for r in raw_by_table.values()) / 1024.0

    phl_splits = split_summary.filter(pl.col("metro") == split_summary["metro"][0])
    holdout_metro = [
        m for m in split_summary["metro"].unique().to_list() if m != phl_splits["metro"][0]
    ]
    primary_name = str(phl_splits["metro"][0])
    holdout_name = str(holdout_metro[0]) if holdout_metro else "Holdout"
    phl_total = int(phl_splits["n_reviews"].sum())
    holdout_total = (
        int(split_summary.filter(pl.col("metro") == holdout_name)["n_reviews"].sum())
        if holdout_metro
        else 0
    )

    # Top header banner
    ax.add_patch(
        mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=INK_DARK, edgecolor="none", zorder=1)
    )
    ax.text(
        0.045,
        0.968,
        "YELP TABULAR + TEXT LAB   |   PART 1 OF 3",
        color="#5EEAD4",
        fontsize=9.5,
        fontweight="bold",
        family="sans-serif",
        va="center",
    )
    ax.text(
        0.045,
        0.930,
        "5 Raw JSON Tables -> 1 Leakage-Free Modeling Frame",
        color="#FFFFFF",
        fontsize=16.5,
        fontweight="bold",
        family="sans-serif",
        va="center",
    )

    # Subtitle strip
    ax.text(
        0.045,
        0.878,
        (
            f"{total_gb:.2f} GB raw Yelp Open Dataset  |  "
            f"{phl_total:,} {primary_name} + {holdout_total:,} {holdout_name} reviews  |  "
            "Polars streaming ETL"
        ),
        color=INK_MUTED,
        fontsize=9.5,
        va="center",
    )

    # Left column: 4 supporting raw tables
    left_tables = [
        (
            "business",
            "business.json",
            "1:N via business_id",
            ACCENT_BLUE,
            SOFT_BLUE,
            "KEEP: parsed attributes, hours, categories, postal density",
            "DROP: static ~2022 stars & review_count",
        ),
        (
            "user",
            "user.json",
            "1:N via user_id",
            ACCENT_BLUE,
            SOFT_BLUE,
            "KEEP: yelping_since only (reconstruct user history)",
            "DROP: average_stars, review_count, friends, elite, votes",
        ),
        (
            "tip",
            "tip.json",
            "M:N -> join_asof (ts < t)",
            ACCENT_TEAL,
            SOFT_TEAL,
            "KEEP: strictly prior tip count, 90d count, prior tip text",
            "DROP: end-of-dataset compliment_count",
        ),
        (
            "checkin",
            "checkin.json",
            "1 row/biz -> explode -> join_asof",
            ACCENT_TEAL,
            SOFT_TEAL,
            "KEEP: explode CSV timestamps -> prior & 90d counts",
            "GUARD: allow_exact_matches=False (strict ts < t)",
        ),
    ]

    card_x = 0.045
    card_w = 0.51
    card_h = 0.125
    top_y = 0.725
    gap = 0.145

    for idx, (tbl_key, label, card_badge, accent, badge_bg, keep_txt, drop_txt) in enumerate(
        left_tables
    ):
        y = top_y - idx * gap
        info = raw_by_table[tbl_key]
        _add_card(ax, card_x, y, card_w, card_h, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
        # Left accent bar
        ax.add_patch(
            mpatches.Rectangle(
                (card_x, y), 0.008, card_h, facecolor=accent, edgecolor="none", zorder=3
            )
        )
        # Table name & size
        extra_note = ""
        if tbl_key == "checkin" and int(info["row_count"]) >= 1000:
            extra_note = " -> 13.4M events"
        ax.text(
            card_x + 0.02,
            y + card_h - 0.025,
            (
                f"{label}  ({_fmt_count(int(info['row_count']))} rows{extra_note}, "
                f"{float(info['file_size_mb']):.0f} MB)"
            ),
            color=INK_DARK,
            fontsize=9.3,
            fontweight="bold",
            va="center",
            zorder=4,
        )
        # Cardinality badge
        _add_card(
            ax,
            card_x + 0.02,
            y + card_h - 0.058,
            0.29,
            0.022,
            facecolor=badge_bg,
            edgecolor="none",
            radius=0.006,
        )
        ax.text(
            card_x + 0.028,
            y + card_h - 0.047,
            card_badge,
            color=accent,
            fontsize=8.0,
            fontweight="bold",
            va="center",
            zorder=4,
        )
        ax.text(
            card_x + 0.02,
            y + 0.043,
            keep_txt,
            color=INK_DARK,
            fontsize=8.0,
            va="center",
            zorder=4,
        )
        ax.text(
            card_x + 0.02,
            y + 0.017,
            drop_txt,
            color=ACCENT_CORAL,
            fontsize=7.9,
            fontweight="bold",
            va="center",
            zorder=4,
        )

        # Arrow from left card to right anchor hub
        ax.annotate(
            "",
            xy=(0.605, 0.545),
            xytext=(card_x + card_w + 0.006, y + card_h / 2),
            arrowprops={
                "arrowstyle": "-|>",
                "color": accent,
                "lw": 1.6,
                "connectionstyle": "arc3,rad=0.0",
            },
            zorder=3,
        )

    # Right column: Anchor hub (review.json -> 1 row per review)
    rev_info = raw_by_table["review"]
    hub_x, hub_y, hub_w, hub_h = 0.61, 0.365, 0.345, 0.485
    _add_card(
        ax,
        hub_x,
        hub_y,
        hub_w,
        hub_h,
        facecolor=BG_CARD,
        edgecolor=INK_DARK,
        linewidth=1.8,
    )
    ax.add_patch(
        mpatches.Rectangle(
            (hub_x, hub_y + hub_h - 0.055),
            hub_w,
            0.055,
            facecolor=INK_DARK,
            edgecolor="none",
            zorder=3,
        )
    )
    ax.text(
        hub_x + 0.018,
        hub_y + hub_h - 0.027,
        "ANCHOR GRAIN: 1 Row / Review",
        color="#FFFFFF",
        fontsize=9.8,
        fontweight="bold",
        va="center",
        zorder=4,
    )

    hub_lines = [
        (
            f"review.json ({_fmt_count(int(rev_info['row_count']))} rows, "
            f"{float(rev_info['file_size_mb']) / 1024:.2f} GB)",
            INK_DARK,
            8.7,
            "bold",
        ),
        ("Target: y = 1 if stars <= 2 else 0", ACCENT_TEAL, 8.6, "bold"),
        ("Boundary: strictly prior_ts < t_anchor", INK_DARK, 8.3, "bold"),
        ("Timestamp ties excluded via grouped shift", INK_MUTED, 7.6, "normal"),
        ("", INK_MUTED, 5.0, "normal"),
        ("Engineered Point-in-Time Blocks:", INK_DARK, 8.6, "bold"),
        ("  - Biz expanding & rolling 90d history", INK_MUTED, 8.0, "normal"),
        ("  - User expanding history & tenure", INK_MUTED, 8.0, "normal"),
        ("  - Prior & 90d check-ins and tips", INK_MUTED, 8.0, "normal"),
        ("  - Last 20 prior biz review/tip texts", INK_MUTED, 8.0, "normal"),
        ("  - Two-sided cold-start indicators", INK_MUTED, 8.0, "normal"),
        ("", INK_MUTED, 5.0, "normal"),
        ("Dropped at Read Time:", ACCENT_CORAL, 8.6, "bold"),
        ("  - Current review text, useful/funny/cool", ACCENT_CORAL, 7.9, "normal"),
        ("  - Raw geography / IDs from model features", ACCENT_CORAL, 7.9, "normal"),
        ("", INK_MUTED, 5.0, "normal"),
        ("Splits (Chronological + Cross-City):", INK_DARK, 8.5, "bold"),
        ("  Warm-up (<2015) | Train (15-17) | Val (18)", INK_MUTED, 7.6, "normal"),
        (f"  Test A (19) | Test B (20-21) | Test C ({holdout_name} 19)", INK_MUTED, 7.5, "normal"),
    ]
    cur_y = hub_y + hub_h - 0.082
    for text_line, color, size, weight in hub_lines:
        if text_line:
            ax.text(
                hub_x + 0.018,
                cur_y,
                text_line,
                color=color,
                fontsize=size,
                fontweight=weight,
                va="center",
                zorder=4,
            )
            cur_y -= 0.0225
        else:
            cur_y -= 0.010

    # Bottom banner: Quantifying Snapshot Leakage on Real Philly Data
    div_2015 = snapshot_div.filter(pl.col("year") == 2015)
    div_2019 = snapshot_div.filter(pl.col("year") == 2019)
    leak_2015 = float(div_2015["median_future_reviews_leaked"][0]) if div_2015.height else 0.0
    mae_2015 = float(div_2015["mae_snapshot_vs_pit_stars"][0]) if div_2015.height else 0.0
    leak_2019 = float(div_2019["median_future_reviews_leaked"][0]) if div_2019.height else 0.0
    corr_snap_19 = (
        abs(float(div_2019["corr_snapshot_stars_with_neg"][0])) if div_2019.height else 0.0
    )
    corr_pit_19 = abs(float(div_2019["corr_pit_stars_with_neg"][0])) if div_2019.height else 0.0

    _add_card(
        ax,
        0.045,
        0.075,
        0.91,
        0.195,
        facecolor=SOFT_ROSE,
        edgecolor=ACCENT_CORAL,
        linewidth=1.3,
    )
    ax.text(
        0.065,
        0.242,
        f"WHY POINT-IN-TIME HYGIENE MATTERS  ({primary_name.upper()} AUDIT)",
        color=ACCENT_CORAL,
        fontsize=9.3,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    ax.text(
        0.065,
        0.214,
        (
            "Joining static business.stars (~2022 snapshot) onto historical reviews "
            "silently leaks years of future outcomes:"
        ),
        color=INK_DARK,
        fontsize=8.6,
        va="center",
        zorder=4,
    )

    kpis = [
        (f"{leak_2015:.0f}", "median future reviews\nleaked into a 2015 row"),
        (f"{leak_2019:.0f}", "future reviews still\nleaked into a 2019 row"),
        (f"{mae_2015:.2f} stars", "MAE between static\n& true 2015 PIT rating"),
        (
            f"+{corr_snap_19 - corr_pit_19:.3f}",
            f"artificial |corr| boost\n({corr_pit_19:.3f} -> {corr_snap_19:.3f} in 2019)",
        ),
    ]
    kpi_w = 0.205
    for i, (big_val, caption) in enumerate(kpis):
        kx = 0.065 + i * 0.22
        _add_card(ax, kx, 0.095, kpi_w, 0.098, facecolor=BG_CARD, edgecolor="#FECDD3", radius=0.01)
        ax.text(
            kx + kpi_w / 2,
            0.160,
            big_val,
            color=ACCENT_CORAL,
            fontsize=13.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(
            kx + kpi_w / 2,
            0.118,
            caption,
            color=INK_MUTED,
            fontsize=7.6,
            ha="center",
            va="center",
            zorder=4,
        )

    # Footer
    ax.text(
        0.045,
        0.032,
        "Verified by bitwise point-in-time invariance tests in CI",
        color=INK_MUTED,
        fontsize=8.0,
        va="center",
    )
    ax.text(
        0.955,
        0.032,
        "Swipe for real-data EDA findings ->   1 / 2",
        color=INK_DARK,
        fontsize=8.4,
        fontweight="bold",
        ha="right",
        va="center",
    )
    return fig


def _render_part1_slide2(
    yearly: pl.DataFrame,
    cold_mat: pl.DataFrame,
    cat_price: pl.DataFrame,
    split_summary: pl.DataFrame,
) -> plt.Figure:
    """Slide 2: 3 headline EDA findings from real Philadelphia & Tampa data."""
    fig = plt.figure(figsize=(8, 10), facecolor=BG_CANVAS)

    # Full-canvas overlay axis for header, cards, and footer
    bg_ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    metros = split_summary["metro"].unique(maintain_order=True).to_list()
    primary_name = str(metros[0])
    holdout_name = str(metros[1]) if len(metros) > 1 else "Holdout"

    # Top banner
    bg_ax.add_patch(
        mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=INK_DARK, edgecolor="none", zorder=1)
    )
    bg_ax.text(
        0.045,
        0.968,
        "YELP TABULAR + TEXT LAB   |   PART 1 OF 3",
        color="#5EEAD4",
        fontsize=9.5,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.930,
        "3 Real-Data Signals Before Training a Single Model",
        color="#FFFFFF",
        fontsize=16.5,
        fontweight="bold",
        va="center",
    )

    phl_study_n = int(
        split_summary.filter(
            (pl.col("metro") == primary_name)
            & pl.col("split").is_in(["train", "val", "test_a", "test_b"])
        )["n_reviews"].sum()
    )
    tpa_test_c_n = int(
        split_summary.filter((pl.col("metro") == holdout_name) & (pl.col("split") == "test_c"))[
            "n_reviews"
        ].sum()
    )
    bg_ax.text(
        0.045,
        0.878,
        (
            f"{primary_name} ({phl_study_n:,} reviews, 2015-2021) vs. "
            f"{holdout_name} Holdout ({tpa_test_c_n:,} reviews, 2019)"
        ),
        color=INK_MUTED,
        fontsize=9.4,
        va="center",
    )

    # Panel A card: Base-rate drift over time & city
    _add_card(bg_ax, 0.045, 0.505, 0.91, 0.350, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.832,
        "1. BASE-RATE DRIFT ACROSS TIME & CITY  (Negative Review Rate: stars <= 2)",
        color=INK_DARK,
        fontsize=9.4,
        fontweight="bold",
        va="center",
        zorder=4,
    )

    ax1 = fig.add_axes([0.105, 0.555, 0.81, 0.245], facecolor=BG_CARD)
    ax1.set_zorder(5)
    phl_yr = yearly.filter((pl.col("metro") == primary_name) & (pl.col("year") >= 2010))
    tpa_yr = yearly.filter((pl.col("metro") == holdout_name) & (pl.col("year") >= 2010))

    # Shaded split bands
    ax1.axvspan(2015, 2017.5, color="#E2E8F0", alpha=0.45, zorder=1)
    ax1.axvspan(2019.5, 2021.3, color="#FFE4E6", alpha=0.55, zorder=1)
    ax1.text(
        2016.25, 0.145, "Train\n15-17", color=INK_MUTED, fontsize=7.5, ha="center", va="bottom"
    )
    ax1.text(
        2020.4, 0.145, "COVID\nTest B", color=ACCENT_CORAL, fontsize=7.5, ha="center", va="bottom"
    )

    ax1.plot(
        phl_yr["year"].to_list(),
        phl_yr["neg_rate"].to_list(),
        color=ACCENT_TEAL,
        linewidth=2.4,
        marker="o",
        markersize=4.5,
        label=primary_name,
        zorder=4,
    )
    ax1.plot(
        tpa_yr["year"].to_list(),
        tpa_yr["neg_rate"].to_list(),
        color=ACCENT_CORAL,
        linewidth=2.2,
        linestyle="--",
        marker="s",
        markersize=4.0,
        label=f"{holdout_name} (Holdout)",
        zorder=4,
    )

    # Annotate key points cleanly
    phl_map = dict(zip(phl_yr["year"].to_list(), phl_yr["neg_rate"].to_list(), strict=True))
    tpa_map = dict(zip(tpa_yr["year"].to_list(), tpa_yr["neg_rate"].to_list(), strict=True))
    if 2019 in phl_map:
        ax1.annotate(
            f"{primary_name} '19: {phl_map[2019]:.1%}",
            xy=(2019, phl_map[2019]),
            xytext=(2017.1, 0.180),
            fontsize=8.0,
            fontweight="bold",
            color=ACCENT_TEAL,
            arrowprops={"arrowstyle": "->", "color": ACCENT_TEAL, "lw": 1.0},
        )
    if 2021 in phl_map:
        ax1.annotate(
            f"'21: {phl_map[2021]:.1%}",
            xy=(2021, phl_map[2021]),
            xytext=(2019.65, 0.198),
            fontsize=8.0,
            fontweight="bold",
            color=ACCENT_TEAL,
            arrowprops={"arrowstyle": "->", "color": ACCENT_TEAL, "lw": 1.0},
        )
    if 2019 in tpa_map:
        ax1.annotate(
            f"{holdout_name} '19: {tpa_map[2019]:.1%}",
            xy=(2019, tpa_map[2019]),
            xytext=(2016.8, 0.268),
            fontsize=8.0,
            fontweight="bold",
            color=ACCENT_CORAL,
            arrowprops={"arrowstyle": "->", "color": ACCENT_CORAL, "lw": 1.0},
        )

    ax1.set_ylim(0.14, 0.305)
    ax1.set_xlim(2009.7, 2021.4)
    ax1.set_xticks(list(range(2010, 2022)))
    ax1.set_xticklabels([f"'{str(y)[2:]}" for y in range(2010, 2022)], fontsize=8.0)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax1.tick_params(axis="y", labelsize=8.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel B (Bottom-Left): Asymmetric Cold Start
    _add_card(bg_ax, 0.045, 0.075, 0.44, 0.405, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.062,
        0.456,
        "2. ASYMMETRIC COLD START",
        color=INK_DARK,
        fontsize=9.3,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.062,
        0.432,
        "<1% cold businesses (99.4% have prior text),\nbut 32% cold users, who are ~2x as negative",
        color=INK_MUTED,
        fontsize=7.9,
        va="center",
        zorder=4,
    )

    ax2 = fig.add_axes([0.175, 0.115, 0.285, 0.245], facecolor=BG_CARD)
    ax2.set_zorder(5)
    phl_cold = cold_mat.filter(pl.col("metro") == primary_name)
    cold_lookup = {
        (r["biz_history_bucket"], r["user_history_bucket"]): float(r["neg_rate"])
        for r in phl_cold.to_dicts()
    }
    buckets = [
        ("Established\n(10+ biz rev)", "established_10_plus"),
        ("Low History\n(1-9 biz rev)", "low_1_9"),
        ("Cold Biz\n(0 biz rev)", "cold_0"),
    ]
    y_pos = [2, 1, 0]
    repeat_vals = [cold_lookup.get((key, "repeat_user_1_plus"), 0.0) for _, key in buckets]
    cold_vals = [cold_lookup.get((key, "cold_user_0"), 0.0) for _, key in buckets]

    bar_h = 0.34
    ax2.barh(
        [p + bar_h / 2 for p in y_pos],
        repeat_vals,
        height=bar_h,
        color=ACCENT_TEAL,
        label="Repeat user",
    )
    ax2.barh(
        [p - bar_h / 2 for p in y_pos],
        cold_vals,
        height=bar_h,
        color=ACCENT_CORAL,
        label="Cold-start user (0 prior)",
    )
    for p, rv, cv in zip(y_pos, repeat_vals, cold_vals, strict=True):
        ax2.text(rv + 0.008, p + bar_h / 2, f"{rv:.1%}", va="center", fontsize=7.6, color=INK_DARK)
        ax2.text(
            cv + 0.008,
            p - bar_h / 2,
            f"{cv:.1%}",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=ACCENT_CORAL,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _ in buckets], fontsize=7.8)
    ax2.set_xlim(0, 0.44)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax2.legend(
        loc="lower left",
        bbox_to_anchor=(-0.28, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.9,
        handlelength=1.4,
    )

    # Panel C (Bottom-Right): Category & Missing Price Spread
    _add_card(bg_ax, 0.515, 0.075, 0.44, 0.405, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.532,
        0.456,
        "3. CATEGORY & MISSING-PRICE SIGNAL",
        color=INK_DARK,
        fontsize=9.3,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.532,
        0.432,
        "$-$$$$ covers dining & retail; big-ticket\nservices land in Missing & drive ~3x spread",
        color=INK_MUTED,
        fontsize=7.9,
        va="center",
        zorder=4,
    )

    ax3 = fig.add_axes([0.655, 0.115, 0.275, 0.270], facecolor=BG_CARD)
    ax3.set_zorder(5)
    phl_cp = cat_price.filter(pl.col("metro") == primary_name)
    cp_lookup = {(r["dimension"], r["bucket"]): float(r["neg_rate"]) for r in phl_cp.to_dicts()}

    highlight_items = [
        ("Automotive", cp_lookup.get(("category", "Automotive"), 0.0), ACCENT_CORAL),
        ("Home Services", cp_lookup.get(("category", "Home Services"), 0.0), ACCENT_CORAL),
        ("Health & Med", cp_lookup.get(("category", "Health & Medical"), 0.0), ACCENT_AMBER),
        ("Price: Missing", cp_lookup.get(("price_range", "Missing"), 0.0), ACCENT_AMBER),
        ("Restaurants", cp_lookup.get(("category", "Restaurants"), 0.0), ACCENT_TEAL),
        ("Food", cp_lookup.get(("category", "Food"), 0.0), ACCENT_TEAL),
        ("Price: $$$$", cp_lookup.get(("price_range", "$$$$"), 0.0), ACCENT_BLUE),
    ]
    highlight_items = [item for item in highlight_items if item[1] > 0]
    y3 = list(range(len(highlight_items) - 1, -1, -1))
    ax3.barh(
        y3,
        [val for _, val, _ in highlight_items],
        color=[col for _, _, col in highlight_items],
        height=0.62,
    )
    for yp, (_, val, col) in zip(y3, highlight_items, strict=True):
        ax3.text(
            val + 0.008,
            yp,
            f"{val:.1%}",
            va="center",
            fontsize=7.7,
            fontweight="bold" if col == ACCENT_CORAL else "normal",
            color=INK_DARK,
        )
    ax3.set_yticks(y3)
    ax3.set_yticklabels([lbl for lbl, _, _ in highlight_items], fontsize=7.8)
    ax3.set_xlim(0, 0.49)
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax3.tick_params(axis="x", labelsize=7.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")

    # Footer
    bg_ax.text(
        0.045,
        0.032,
        "Part 2 next: 4 ways to put prior customer text into LightGBM (from zero NLP to MiniLM)",
        color=INK_MUTED,
        fontsize=8.1,
        va="center",
    )
    bg_ax.text(
        0.955,
        0.032,
        "2 / 2",
        color=INK_DARK,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="center",
    )
    return fig


def build_part1_carousel(
    *,
    results_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Build the 2-slide 8x10 portrait Part 1 PDF carousel from frozen aggregate CSVs."""
    part1_dir = results_dir / "part1"
    raw_profile = pl.read_csv(part1_dir / "raw_table_profile.csv")
    split_summary = pl.read_csv(part1_dir / "split_summary.csv")
    yearly = pl.read_csv(part1_dir / "yearly_base_rate_and_cold_start.csv")
    cold_mat = pl.read_csv(part1_dir / "cold_start_2x2_matrix.csv")
    cat_price = pl.read_csv(part1_dir / "category_and_price_breakdown.csv")
    snapshot_div = pl.read_csv(part1_dir / "snapshot_vs_pit_divergence.csv")

    fig1 = _render_part1_slide1(raw_profile, split_summary, snapshot_div)
    fig2 = _render_part1_slide2(yearly, cold_mat, cat_price, split_summary)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig1, dpi=200)
        pdf.savefig(fig2, dpi=200)

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig1.savefig(preview_dir / "part1_slide1.png", dpi=180)
        fig2.savefig(preview_dir / "part1_slide2.png", dpi=180)

    plt.close(fig1)
    plt.close(fig2)
    return out_pdf


def _fmt_runtime(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 60:.0f}m"
    if seconds >= 60:
        return f"{seconds / 60:.1f}m"
    return f"{seconds:.0f}s"


def _render_part2_slide1(metrics_df: pl.DataFrame) -> plt.Figure:
    """Slide 1: 4-tier text ladder metrics table & Lift vs. Compute plot."""
    fig = plt.figure(figsize=(8, 10), facecolor=BG_CANVAS)
    bg_ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    test_a = metrics_df.filter(pl.col("split") == "test_a")
    if test_a.is_empty():
        test_a = metrics_df
    n_rows = int(test_a["n_rows"][0]) if test_a.height else 0
    base_rate = float(test_a["base_rate"][0]) if test_a.height else 0.0

    # Top header banner
    bg_ax.add_patch(
        mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=INK_DARK, edgecolor="none", zorder=1)
    )
    bg_ax.text(
        0.045,
        0.968,
        "YELP TABULAR + TEXT LAB   |   PART 2 OF 3",
        color="#5EEAD4",
        fontsize=9.5,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.930,
        "4 Ways to Put Prior Text Into LightGBM",
        color="#FFFFFF",
        fontsize=17.0,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.878,
        (
            f"Philadelphia Test A (2019, n = {n_rows:,}, {base_rate:.1%} negative)  |  "
            "GroupKFold OOF stacking prevents business leakage"
        ),
        color=INK_MUTED,
        fontsize=9.2,
        va="center",
    )

    # Top Card: Clean benchmark ladder table
    _add_card(bg_ax, 0.045, 0.495, 0.91, 0.362, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.835,
        "1. BENCHMARK LADDER  (Strict Prior Text: ts < review.date  |  Early-Stopped on Val 2018)",
        color=INK_DARK,
        fontsize=8.8,
        fontweight="bold",
        va="center",
        zorder=4,
    )

    order = ["m0", "m1", "m1_plus", "m2b", "m2a", "m3", "m3_plus"]
    short_labels = {
        "m0": "M0: LogReg (Tabular)",
        "m1": "M1: LightGBM (Baseline)",
        "m1_plus": "M1+: + Text Stats (0 NLP)",
        "m2b": "M2b: + TF-IDF SVD (skrub)",
        "m2a": "M2a: + TF-IDF OOF Stack",
        "m3": "M3: + MiniLM OOF Stack",
        "m3_plus": "M3+: Combined Text",
    }
    by_model = {r["model"]: r for r in test_a.to_dicts()}
    m1_row = by_model.get("m1")
    m1_roc = float(m1_row["roc_auc"]) if m1_row else 0.0
    m1_pr = float(m1_row["pr_auc"]) if m1_row else 0.0

    # Table header row
    hdr_y = 0.785
    bg_ax.add_patch(
        mpatches.Rectangle((0.062, hdr_y - 0.018), 0.876, 0.036, facecolor="#F1F5F9", zorder=3)
    )
    cols = [
        (0.070, "Model Tier", "left"),
        (0.395, "ROC-AUC", "right"),
        (0.495, "PR-AUC", "right"),
        (0.600, "dPR vs M1", "right"),
        (0.700, "Brier", "right"),
        (0.785, "ECE", "right"),
        (0.865, "Top10%", "right"),
        (0.930, "Time", "right"),
    ]
    for cx, cname, ha in cols:
        bg_ax.text(
            cx,
            hdr_y,
            cname,
            color=INK_MUTED,
            fontsize=7.9,
            fontweight="bold",
            ha=ha,
            va="center",
            zorder=4,
        )

    present_models = [m for m in order if m in by_model]
    row_y = 0.739
    row_step = 0.0385
    for m_key in present_models:
        r = by_model[m_key]
        roc = float(r["roc_auc"])
        pr = float(r["pr_auc"])
        dpr = pr - m1_pr
        brier = float(r["brier"])
        ece = float(r["ece_10bin"])
        top10 = float(r["top10_precision"])
        tot_sec = float(r["total_seconds"])

        if m_key == "m1":
            bg_ax.add_patch(
                mpatches.Rectangle(
                    (0.062, row_y - 0.017), 0.876, 0.034, facecolor=SOFT_BLUE, zorder=2.5
                )
            )
        elif m_key in {"m3", "m3_plus"}:
            bg_ax.add_patch(
                mpatches.Rectangle(
                    (0.062, row_y - 0.017), 0.876, 0.034, facecolor=SOFT_TEAL, zorder=2.5
                )
            )

        bg_ax.text(
            0.070,
            row_y,
            short_labels.get(m_key, m_key),
            color=INK_DARK,
            fontsize=8.2,
            fontweight="bold" if m_key in {"m1", "m2a", "m3", "m3_plus"} else "normal",
            ha="left",
            va="center",
            zorder=4,
        )
        bg_ax.text(
            0.395,
            row_y,
            f"{roc:.4f}",
            color=INK_DARK,
            fontsize=8.1,
            ha="right",
            va="center",
            zorder=4,
        )
        bg_ax.text(
            0.495,
            row_y,
            f"{pr:.4f}",
            color=INK_DARK,
            fontsize=8.1,
            ha="right",
            va="center",
            zorder=4,
        )
        if m_key == "m1":
            dpr_str, dpr_col = "baseline", ACCENT_BLUE
        elif m_key == "m0":
            dpr_str, dpr_col = f"{dpr:+.4f}", INK_MUTED
        else:
            dpr_str = f"{dpr:+.4f}"
            dpr_col = ACCENT_TEAL if dpr >= 0.001 else (ACCENT_CORAL if dpr < 0 else INK_MUTED)
        bg_ax.text(
            0.600,
            row_y,
            dpr_str,
            color=dpr_col,
            fontsize=8.1,
            fontweight="bold" if m_key in {"m1", "m2a", "m3", "m3_plus"} else "normal",
            ha="right",
            va="center",
            zorder=4,
        )
        bg_ax.text(
            0.700,
            row_y,
            f"{brier:.4f}",
            color=INK_DARK,
            fontsize=8.0,
            ha="right",
            va="center",
            zorder=4,
        )
        bg_ax.text(
            0.785,
            row_y,
            f"{ece:.4f}",
            color=ACCENT_TEAL if m_key == "m3" else INK_DARK,
            fontsize=8.0,
            fontweight="bold" if m_key == "m3" else "normal",
            ha="right",
            va="center",
            zorder=4,
        )
        bg_ax.text(
            0.865,
            row_y,
            f"{top10:.1%}",
            color=INK_DARK,
            fontsize=8.0,
            ha="right",
            va="center",
            zorder=4,
        )
        bg_ax.text(
            0.930,
            row_y,
            _fmt_runtime(tot_sec),
            color=INK_MUTED,
            fontsize=8.0,
            ha="right",
            va="center",
            zorder=4,
        )
        row_y -= row_step

    # Bottom Card: Lift vs Runtime (log scale)
    _add_card(bg_ax, 0.045, 0.075, 0.91, 0.395, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.445,
        "2. PR-AUC LIFT OVER TABULAR LIGHTGBM (M1)  vs.  END-TO-END RUNTIME (LOG SCALE)",
        color=INK_DARK,
        fontsize=8.8,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.065,
        0.420,
        (
            "M2a ties M3 on ROC-AUC for ~8x less compute; "
            "naive text (M1+, M2b) adds noise over strong tabular history"
        ),
        color=INK_MUTED,
        fontsize=7.9,
        va="center",
        zorder=4,
    )

    ax = fig.add_axes([0.135, 0.135, 0.78, 0.255], facecolor=BG_CARD)
    ax.set_zorder(5)
    ax.axhline(0.0, color=ACCENT_BLUE, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

    plot_specs = {
        "m1": ("M1 (Baseline)", ACCENT_BLUE, "D", (8, 8)),
        "m1_plus": ("M1+ (Text Stats)", ACCENT_CORAL, "o", (10, -14)),
        "m2b": ("M2b (skrub SVD)", ACCENT_AMBER, "s", (10, 10)),
        "m2a": ("M2a (TF-IDF OOF)", ACCENT_TEAL, "^", (-62, 10)),
        "m3": ("M3 (MiniLM OOF)", "#0F766E", "o", (-72, -16)),
        "m3_plus": ("M3+ (Combined)", INK_DARK, "P", (-74, 10)),
    }
    xs: list[float] = []
    ys: list[float] = []
    for m_key, (lbl, col, mk, offset) in plot_specs.items():
        if m_key not in by_model:
            continue
        r = by_model[m_key]
        x_val = max(float(r["total_seconds"]), 1.0)
        y_val = (float(r["pr_auc"]) - m1_pr) * 1000.0  # milli-PR-AUC for clean axis
        xs.append(x_val)
        ys.append(y_val)
        ax.scatter(
            [x_val], [y_val], s=110, color=col, marker=mk, edgecolor="#FFFFFF", lw=1.2, zorder=5
        )
        ax.annotate(
            f"{lbl}\n({y_val:+.1f} mPR)",
            xy=(x_val, y_val),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold" if m_key in {"m1", "m2a", "m3", "m3_plus"} else "normal",
            color=col,
            ha="left" if offset[0] >= 0 else "left",
            va="center",
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(4.0, max(xs, default=6000.0) * 2.4)
    y_min = min(ys, default=-1.5) - 0.9
    y_max = max(ys, default=3.5) + 1.1
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([10, 60, 300, 600, 3600, 7200])
    ax.set_xticklabels(["10s", "1m", "5m", "10m", "60m", "120m"], fontsize=8.0)
    ax.set_xlabel(
        "Total feature build + LightGBM train time (Apple Silicon, log scale)", fontsize=8.2
    )
    ax.set_ylabel("PR-AUC lift vs. M1 (x 1e-3)", fontsize=8.2)
    ax.tick_params(axis="y", labelsize=8.0)
    ax.grid(True, which="major", linestyle=":", alpha=0.45, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Footer
    roc_jump = (m1_roc - float(by_model["m0"]["roc_auc"])) if "m0" in by_model else 0.0
    bg_ax.text(
        0.045,
        0.032,
        f"M0 -> M1 tabular jump alone: +{roc_jump:.4f} ROC-AUC",
        color=INK_MUTED,
        fontsize=8.0,
        va="center",
    )
    bg_ax.text(
        0.955,
        0.032,
        "Swipe for CIs & TF-IDF signals ->   1 / 2",
        color=INK_DARK,
        fontsize=8.4,
        fontweight="bold",
        ha="right",
        va="center",
    )
    return fig


def _render_part2_slide2(boot_df: pl.DataFrame, terms_df: pl.DataFrame) -> plt.Figure:
    """Slide 2: 5,000 paired/clustered bootstrap CIs + top TF-IDF complaint/praise signals."""
    fig = plt.figure(figsize=(8, 10), facecolor=BG_CANVAS)
    bg_ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    n_draws = int(boot_df["n_draws"][0]) if boot_df.height else 0

    # Top header banner
    bg_ax.add_patch(
        mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=INK_DARK, edgecolor="none", zorder=1)
    )
    bg_ax.text(
        0.045,
        0.968,
        "YELP TABULAR + TEXT LAB   |   PART 2 OF 3",
        color="#5EEAD4",
        fontsize=9.5,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.930,
        "Do Text Gains Clear Noise? CIs & Learned Signals",
        color="#FFFFFF",
        fontsize=16.0,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.878,
        (
            f"Philadelphia Test A (2019)  |  {n_draws:,} paired & business-clustered "
            "bootstrap draws  |  M2a TF-IDF top n-grams"
        ),
        color=INK_MUTED,
        fontsize=9.1,
        va="center",
    )

    # Top Card: Forest plot of delta PR-AUC with row-paired vs business-clustered 95% CIs
    _add_card(bg_ax, 0.045, 0.505, 0.91, 0.352, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.834,
        "1. PAIRED BOOTSTRAP 95% CIs  (Delta PR-AUC vs. M1 Tabular LightGBM)",
        color=INK_DARK,
        fontsize=9.1,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.065,
        0.808,
        (
            "Business-clustered CIs widen slightly vs. row-level, confirming stacked text lift "
            "(M2a, M3, M3+) stays above zero"
        ),
        color=INK_MUTED,
        fontsize=7.7,
        va="center",
        zorder=4,
    )

    ax1 = fig.add_axes([0.215, 0.555, 0.70, 0.225], facecolor=BG_CARD)
    ax1.set_zorder(5)
    ax1.axvline(0.0, color=INK_DARK, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    comp_specs = [
        ("m3_plus - m1", "M3+ Combined - M1"),
        ("m3 - m1", "M3 MiniLM - M1"),
        ("m2a - m1", "M2a TF-IDF - M1"),
        ("m2b - m1", "M2b SVD - M1"),
        ("m1_plus - m1", "M1+ Stats - M1"),
        ("m3 - m2a", "M3 MiniLM - M2a"),
    ]
    pr_boot = boot_df.filter(pl.col("metric") == "delta_pr_auc")
    lookup = {(r["comparison"], r["bootstrap_type"]): r for r in pr_boot.to_dicts()}
    present = [(k, lbl) for k, lbl in comp_specs if (k, "row_paired") in lookup]

    y_vals = list(range(len(present) - 1, -1, -1))
    all_x: list[float] = [0.0]
    for yp, (comp_key, _) in zip(y_vals, present, strict=True):
        row_r = lookup[(comp_key, "row_paired")]
        clu_r = lookup.get((comp_key, "business_clustered"))

        pt = float(row_r["delta_point"]) * 1000.0
        r_lo = float(row_r["ci95_low"]) * 1000.0
        r_hi = float(row_r["ci95_high"]) * 1000.0
        all_x.extend([r_lo, r_hi])

        ax1.errorbar(
            [pt],
            [yp + 0.14],
            xerr=[[pt - r_lo], [r_hi - pt]],
            fmt="o",
            color=ACCENT_TEAL,
            ecolor=ACCENT_TEAL,
            elinewidth=2.0,
            capsize=3.0,
            markersize=5.5,
            label="Row-paired 95% CI" if yp == y_vals[0] else None,
            zorder=4,
        )
        if clu_r is not None:
            c_lo = float(clu_r["ci95_low"]) * 1000.0
            c_hi = float(clu_r["ci95_high"]) * 1000.0
            all_x.extend([c_lo, c_hi])
            ax1.errorbar(
                [pt],
                [yp - 0.14],
                xerr=[[pt - c_lo], [c_hi - pt]],
                fmt="s",
                color=ACCENT_BLUE,
                ecolor=ACCENT_BLUE,
                elinewidth=2.0,
                capsize=3.0,
                markersize=5.0,
                label="Business-clustered 95% CI" if yp == y_vals[0] else None,
                zorder=4,
            )
            ax1.text(
                max(r_hi, c_hi) + 0.15,
                yp,
                f"{pt:+.2f}",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color=INK_DARK,
            )

    span = max(all_x) - min(all_x)
    ax1.set_xlim(min(all_x) - 0.08 * span, max(all_x) + 0.18 * span)
    ax1.set_yticks(y_vals)
    ax1.set_yticklabels([lbl for _, lbl in present], fontsize=8.0, fontweight="bold")
    ax1.set_xlabel("Delta PR-AUC vs. reference (x 1e-3, positive favors candidate)", fontsize=8.0)
    ax1.tick_params(axis="x", labelsize=7.8)
    ax1.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE, fontsize=7.6
    )

    # Bottom cards: Top TF-IDF Negative & Positive terms (highlighting Philly proper nouns!)
    philly_local_terms = {"ppa", "amish", "rocky"}

    neg_terms = (
        terms_df.filter(pl.col("direction") == "negative_review_driver")
        .sort("rank")
        .head(10)
        .to_dicts()
    )
    pos_terms = (
        terms_df.filter(pl.col("direction") == "positive_review_driver")
        .sort("rank")
        .head(10)
        .to_dicts()
    )

    # Bottom-Left Card: Negative Drivers
    _add_card(bg_ax, 0.045, 0.075, 0.44, 0.405, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.062,
        0.456,
        "2. TOP COMPLAINT SIGNALS (M2a)",
        color=INK_DARK,
        fontsize=9.1,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.062,
        0.432,
        (
            "Amber = Philly civic token (ppa = Philly Parking\n"
            "Authority); slang & named brands filtered"
        ),
        color=INK_MUTED,
        fontsize=7.6,
        va="center",
        zorder=4,
    )
    ax2 = fig.add_axes([0.165, 0.115, 0.295, 0.280], facecolor=BG_CARD)
    ax2.set_zorder(5)
    y2 = list(range(len(neg_terms) - 1, -1, -1))
    ax2.barh(
        y2,
        [float(r["coef"]) for r in neg_terms],
        color=[
            ACCENT_AMBER if str(r["term"]).lower() in philly_local_terms else ACCENT_CORAL
            for r in neg_terms
        ],
        height=0.66,
    )
    for yp, r in zip(y2, neg_terms, strict=True):
        ax2.text(
            float(r["coef"]) + 0.05,
            yp,
            f"{float(r['coef']):.2f}",
            va="center",
            fontsize=7.3,
            color=INK_DARK,
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels([str(r["term"]) for r in neg_terms], fontsize=7.8)
    ax2.set_xlim(0, max([float(r["coef"]) for r in neg_terms], default=2.5) * 1.24)
    ax2.tick_params(axis="x", labelsize=7.4)
    ax2.set_xlabel("LogReg coef (+ drives neg)", fontsize=7.6)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Bottom-Right Card: Positive Drivers
    _add_card(bg_ax, 0.515, 0.075, 0.44, 0.405, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.532,
        0.456,
        "3. TOP PRAISE SIGNALS (M2a)",
        color=INK_DARK,
        fontsize=9.1,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.532,
        0.432,
        "Will Philly tokens (ppa, amish, rocky)\ntransfer to Tampa in Part 3?",
        color=INK_MUTED,
        fontsize=7.6,
        va="center",
        zorder=4,
    )
    ax3 = fig.add_axes([0.678, 0.115, 0.252, 0.280], facecolor=BG_CARD)
    ax3.set_zorder(5)
    y3 = list(range(len(pos_terms) - 1, -1, -1))
    ax3.barh(
        y3,
        [abs(float(r["coef"])) for r in pos_terms],
        color=[
            ACCENT_AMBER if str(r["term"]).lower() in philly_local_terms else ACCENT_TEAL
            for r in pos_terms
        ],
        height=0.66,
    )
    for yp, r in zip(y3, pos_terms, strict=True):
        val = abs(float(r["coef"]))
        ax3.text(
            val + 0.05, yp, f"{float(r['coef']):.2f}", va="center", fontsize=7.3, color=INK_DARK
        )
    ax3.set_yticks(y3)
    ax3.set_yticklabels([str(r["term"]) for r in pos_terms], fontsize=7.8)
    ax3.set_xlim(0, max([abs(float(r["coef"])) for r in pos_terms], default=2.2) * 1.26)
    ax3.tick_params(axis="x", labelsize=7.4)
    ax3.set_xlabel("|LogReg coef| (- drives pos)", fontsize=7.6)
    ax3.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Footer
    bg_ax.text(
        0.045,
        0.032,
        "Part 3 next: Same Philly models, zero retraining -> COVID 2020-21 & Tampa 2019",
        color=INK_MUTED,
        fontsize=8.0,
        va="center",
    )
    bg_ax.text(
        0.955,
        0.032,
        "2 / 2",
        color=INK_DARK,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="center",
    )
    return fig


def build_part2_carousel(
    *,
    results_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Build the 2-slide 8x10 portrait Part 2 PDF carousel from frozen aggregate CSVs."""
    part2_dir = results_dir / "part2"
    metrics_df = pl.read_csv(part2_dir / "model_metrics_part2.csv")
    boot_df = pl.read_csv(part2_dir / "paired_bootstrap_deltas.csv")
    terms_df = pl.read_csv(part2_dir / "top_text_signals.csv")

    fig1 = _render_part2_slide1(metrics_df)
    fig2 = _render_part2_slide2(boot_df, terms_df)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig1, dpi=200)
        pdf.savefig(fig2, dpi=200)

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig1.savefig(preview_dir / "part2_slide1.png", dpi=180)
        fig2.savefig(preview_dir / "part2_slide2.png", dpi=180)

    plt.close(fig1)
    plt.close(fig2)
    return out_pdf


def _render_part3_slide1(metrics_df: pl.DataFrame, boot_df: pl.DataFrame) -> plt.Figure:
    """Slide 1: 3-axis generalization — Δ PR-AUC vs. M1 & ECE calibration decay."""
    fig = plt.figure(figsize=(8, 10), facecolor=BG_CANVAS)
    bg_ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    # Top header banner
    bg_ax.add_patch(
        mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=INK_DARK, edgecolor="none", zorder=1)
    )
    bg_ax.text(
        0.045,
        0.968,
        "YELP TABULAR + TEXT LAB   |   PART 3 OF 3",
        color="#5EEAD4",
        fontsize=9.5,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.930,
        "Same Model, Next Year, Different City",
        color="#FFFFFF",
        fontsize=17.0,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.878,
        (
            "Zero retraining: Philly 2015-17 models scored on 2019 (Test A), "
            "COVID 2020-21 (Test B), & Tampa 2019 (Test C)"
        ),
        color=INK_MUTED,
        fontsize=9.0,
        va="center",
    )

    lookup = {(r["split"], r["model"]): r for r in metrics_df.to_dicts()}
    splits = [
        ("test_a", "Philly '19\n(Test A)"),
        ("test_b", "COVID '20-'21\n(Test B)"),
        ("test_c", "Tampa '19\n(Test C)"),
    ]

    # Top Card: Delta PR-AUC vs M1 across the 3 holdouts
    _add_card(bg_ax, 0.045, 0.500, 0.91, 0.355, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.832,
        "1. DOES TEXT LIFT TRAVEL?  (Delta PR-AUC vs. M1 Tabular LightGBM, x 1e-3)",
        color=INK_DARK,
        fontsize=8.9,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.065,
        0.806,
        (
            "MiniLM pulls clearly ahead of TF-IDF during COVID shift; "
            "naive text (M1+, M2b) lags across all 3 holdouts"
        ),
        color=INK_MUTED,
        fontsize=7.8,
        va="center",
        zorder=4,
    )

    ax1 = fig.add_axes([0.115, 0.548, 0.80, 0.232], facecolor=BG_CARD)
    ax1.set_zorder(5)
    ax1.axhline(0.0, color=INK_DARK, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    bar_models = [
        ("m1_plus", "M1+ Stats", "#94A3B8"),
        ("m2b", "M2b SVD", ACCENT_AMBER),
        ("m2a", "M2a TF-IDF", ACCENT_BLUE),
        ("m3", "M3 MiniLM", ACCENT_TEAL),
        ("m3_plus", "M3+ Combined", INK_DARK),
    ]
    present_bars = [
        (m, lbl, c) for m, lbl, c in bar_models if any((s, m) in lookup for s, _ in splits)
    ]
    n_b = max(len(present_bars), 1)
    width = 0.72 / n_b
    x_centers = list(range(len(splits)))
    all_vals = [0.0]

    for idx, (m_key, lbl, col) in enumerate(present_bars):
        offset = (idx - (n_b - 1) / 2.0) * width
        vals = [
            float(lookup[(s, m_key)]["delta_pr_vs_m1"] or 0.0) * 1000.0
            if (s, m_key) in lookup
            else 0.0
            for s, _ in splits
        ]
        all_vals.extend(vals)
        xs = [xc + offset for xc in x_centers]
        ax1.bar(xs, vals, width=width * 0.92, color=col, label=lbl, zorder=3)
        for xp, v in zip(xs, vals, strict=True):
            va = "bottom" if v >= 0 else "top"
            dy = 0.08 if v >= 0 else -0.08
            if m_key in {"m2a", "m3", "m3_plus"}:
                ax1.text(
                    xp,
                    v + dy,
                    f"{v:+.1f}",
                    ha="center",
                    va=va,
                    fontsize=6.9,
                    fontweight="bold",
                    color=col,
                    zorder=5,
                )

    span = max(all_vals) - min(all_vals)
    y_lo = min(all_vals) - 0.18 * max(span, 1.0)
    y_hi = max(all_vals) + 0.25 * max(span, 1.0)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xticks(x_centers)
    ax1.set_xticklabels([lbl for _, lbl in splits], fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("Delta PR-AUC vs. M1 (x 1e-3)", fontsize=8.1)
    ax1.tick_params(axis="y", labelsize=7.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper left",
        ncol=5,
        frameon=False,
        fontsize=7.3,
        columnspacing=0.8,
        handlelength=1.2,
    )

    # Bottom Card: ECE Calibration Comparison (highlighting COVID decay & MiniLM win!)
    _add_card(bg_ax, 0.045, 0.075, 0.91, 0.398, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.448,
        "2. CALIBRATION DECAY vs. RANKING STABILITY  (10-bin ECE, Lower Is Better)",
        color=INK_DARK,
        fontsize=8.9,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.065,
        0.422,
        (
            "COVID shifts the base rate (+1.7 pp) so ECE doubles for M1, "
            "while MiniLM delivers the best calibration in all 3 holdouts"
        ),
        color=INK_MUTED,
        fontsize=7.8,
        va="center",
        zorder=4,
    )

    ax2 = fig.add_axes([0.115, 0.142, 0.80, 0.245], facecolor=BG_CARD)
    ax2.set_zorder(5)
    ece_models = [
        ("m0", "M0 LogReg", "#94A3B8"),
        ("m1", "M1 Tabular", ACCENT_BLUE),
        ("m2a", "M2a TF-IDF", ACCENT_AMBER),
        ("m3", "M3 MiniLM", ACCENT_TEAL),
    ]
    present_ece = [
        (m, lbl, c) for m, lbl, c in ece_models if any((s, m) in lookup for s, _ in splits)
    ]
    n_e = max(len(present_ece), 1)
    ew = 0.70 / n_e
    max_ece = 0.0
    for idx, (m_key, lbl, col) in enumerate(present_ece):
        offset = (idx - (n_e - 1) / 2.0) * ew
        vals = [
            float(lookup[(s, m_key)]["ece_10bin"]) if (s, m_key) in lookup else 0.0
            for s, _ in splits
        ]
        max_ece = max(max_ece, max(vals, default=0.0))
        xs = [xc + offset for xc in x_centers]
        ax2.bar(xs, vals, width=ew * 0.90, color=col, label=lbl, zorder=3)
        for xp, v in zip(xs, vals, strict=True):
            ax2.text(
                xp,
                v + 0.0005,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if m_key == "m3" else "normal",
                color=ACCENT_TEAL if m_key == "m3" else INK_DARK,
                zorder=5,
            )

    ax2.set_ylim(0.0, max_ece * 1.24 if max_ece > 0 else 0.03)
    ax2.set_xticks(x_centers)
    ax2.set_xticklabels([lbl for _, lbl in splits], fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("Expected Calibration Error (ECE)", fontsize=8.1)
    ax2.tick_params(axis="y", labelsize=7.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=4, frameon=False, fontsize=7.6, columnspacing=1.0)

    # Inline note inside Card 2 for M3 vs M2a COVID CI if available
    if boot_df.height:
        b_row = boot_df.filter(
            (pl.col("split") == "test_b")
            & (pl.col("comparison") == "m3 - m2a")
            & (pl.col("metric") == "delta_pr_auc")
            & (pl.col("bootstrap_type") == "business_clustered")
        )
        if b_row.height:
            pt = float(b_row["delta_point"][0]) * 1000.0
            pv = float(b_row["p_two_sided"][0])
            note_txt = f"COVID Test B M3 - M2a (clustered): {pt:+.2f} mPR (p={pv:.4f})"
        else:
            note_txt = "Ranking stays strong: ROC-AUC 0.819 (A), 0.833 (B), 0.819 (C)"
    else:
        note_txt = "Ranking stays strong: ROC-AUC 0.819 (A), 0.833 (B), 0.819 (C)"

    # Footer
    bg_ax.text(0.045, 0.032, note_txt, color=INK_MUTED, fontsize=8.0, va="center")
    bg_ax.text(
        0.955,
        0.032,
        "Swipe for cold-start & triage ->   1 / 2",
        color=INK_DARK,
        fontsize=8.4,
        fontweight="bold",
        ha="right",
        va="center",
    )
    return fig


def _render_part3_slide2(triage_df: pl.DataFrame, slices_df: pl.DataFrame) -> plt.Figure:
    """Slide 2: Top-k% operational triage curves & two-sided cold-start slices."""
    fig = plt.figure(figsize=(8, 10), facecolor=BG_CANVAS)
    bg_ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_CANVAS)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    # Top header banner
    bg_ax.add_patch(
        mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=INK_DARK, edgecolor="none", zorder=1)
    )
    bg_ax.text(
        0.045,
        0.968,
        "YELP TABULAR + TEXT LAB   |   PART 3 OF 3",
        color="#5EEAD4",
        fontsize=9.5,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.930,
        "Operational Triage & Two-Sided Cold Start",
        color="#FFFFFF",
        fontsize=16.5,
        fontweight="bold",
        va="center",
    )
    bg_ax.text(
        0.045,
        0.878,
        (
            "Top-10% triage catches ~1 in 3 negative reviews in every regime  |  "
            "Try your city via --holdout-metro"
        ),
        color=INK_MUTED,
        fontsize=8.7,
        va="center",
    )

    # Top Card: Top-k% Precision curve across Test A, Test B, Test C (M3 MiniLM)
    _add_card(bg_ax, 0.045, 0.505, 0.91, 0.350, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.832,
        "1. TOP-k% OPERATIONAL TRIAGE CURVE  (Precision by Review Capacity, M3 MiniLM)",
        color=INK_DARK,
        fontsize=8.9,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.065,
        0.806,
        (
            "No arbitrary cost weights required: compare how precision holds up "
            "as triage capacity grows from 1% to 50%"
        ),
        color=INK_MUTED,
        fontsize=7.7,
        va="center",
        zorder=4,
    )

    ax1 = fig.add_axes([0.115, 0.552, 0.80, 0.228], facecolor=BG_CARD)
    ax1.set_zorder(5)
    triage_model = "m3" if "m3" in triage_df["model"].unique().to_list() else "m1"
    split_styles = [
        ("test_a", "Philly 2019 (Test A)", ACCENT_BLUE, "o", "-"),
        ("test_b", "COVID 2020-21 (Test B)", ACCENT_TEAL, "s", "-"),
        ("test_c", "Tampa 2019 (Test C)", ACCENT_CORAL, "^", "--"),
    ]
    for s_key, lbl, col, mk, ls in split_styles:
        sub = triage_df.filter((pl.col("split") == s_key) & (pl.col("model") == triage_model)).sort(
            "frac"
        )
        if sub.is_empty():
            continue
        sub = sub.filter(pl.col("frac") <= 0.50)
        xs = [float(f) * 100.0 for f in sub["frac"].to_list()]
        ys = [float(p) for p in sub["precision"].to_list()]
        ax1.plot(xs, ys, color=col, marker=mk, linestyle=ls, lw=2.2, markersize=5.0, label=lbl)
        row10 = sub.filter(pl.col("frac") == 0.10)
        if row10.height:
            p10 = float(row10["precision"][0])
            offsets = {
                "test_a": (4.0, p10 - 0.068),
                "test_b": (11.5, p10 + 0.048),
                "test_c": (11.5, p10 - 0.008),
            }
            tx, ty = offsets.get(s_key, (12.0, p10))
            ax1.annotate(
                f"{p10:.1%}",
                xy=(10.0, p10),
                xytext=(tx, ty),
                fontsize=7.3,
                fontweight="bold",
                color=col,
            )

    ax1.axvline(10.0, color=INK_MUTED, linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(10.6, 0.90, "10% triage\ncapacity", color=INK_MUTED, fontsize=7.0, va="top")
    ax1.set_xlim(0.0, 52.0)
    ax1.set_ylim(0.30, 0.95)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax1.set_xlabel("Share of incoming reviews flagged for triage", fontsize=8.0)
    ax1.set_ylabel("Precision (stars <= 2)", fontsize=8.0)
    ax1.tick_params(labelsize=7.7)
    ax1.grid(axis="both", linestyle=":", alpha=0.45, color="#94A3B8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE, fontsize=7.6
    )

    # Bottom Card: Two-sided cold-start ROC-AUC (M3 MiniLM) across Test A vs Test C
    _add_card(bg_ax, 0.045, 0.075, 0.91, 0.402, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE)
    bg_ax.text(
        0.065,
        0.452,
        "2. TWO-SIDED COLD-START PERFORMANCE  (ROC-AUC, M3 MiniLM)",
        color=INK_DARK,
        fontsize=8.9,
        fontweight="bold",
        va="center",
        zorder=4,
    )
    bg_ax.text(
        0.065,
        0.426,
        (
            "Repeat users rank highest (0.82-0.84 AUC); "
            "double cold-start (0 biz + 0 user) drops to 0.67-0.74"
        ),
        color=INK_MUTED,
        fontsize=7.7,
        va="center",
        zorder=4,
    )

    ax2 = fig.add_axes([0.115, 0.145, 0.80, 0.250], facecolor=BG_CARD)
    ax2.set_zorder(5)
    slice_order = [
        ("established_10_plus", "repeat_user_1_plus", "Established +\nRepeat User"),
        ("established_10_plus", "cold_user_0", "Established +\nCold User"),
        ("low_1_9", "repeat_user_1_plus", "Low-Hist (1-9) +\nRepeat User"),
        ("low_1_9", "cold_user_0", "Low-Hist (1-9) +\nCold User"),
        ("cold_0", "repeat_user_1_plus", "Cold Biz (0) +\nRepeat User"),
        ("cold_0", "cold_user_0", "Cold Biz (0) +\nCold User"),
    ]
    sl_lookup = {
        (r["split"], r["biz_history_bucket"], r["user_segment"]): r
        for r in slices_df.filter(pl.col("model") == triage_model).to_dicts()
    }

    w = 0.25
    xs_base = list(range(len(slice_order)))
    for s_idx, (s_key, lbl, col) in enumerate(
        [
            ("test_a", "Philly '19 (Test A)", ACCENT_BLUE),
            ("test_b", "COVID '20-'21 (Test B)", ACCENT_TEAL),
            ("test_c", "Tampa '19 (Test C)", ACCENT_CORAL),
        ]
    ):
        offset = (s_idx - 1) * w
        vals = []
        for bb, us, _ in slice_order:
            rec = sl_lookup.get((s_key, bb, us))
            vals.append(float(rec["roc_auc"]) if rec and rec["roc_auc"] is not None else 0.0)
        xs = [x + offset for x in xs_base]
        ax2.bar(xs, vals, width=w * 0.90, color=col, label=lbl, zorder=3)
        for xp, v in zip(xs, vals, strict=True):
            if v > 0 and s_key == "test_c":
                ax2.text(
                    xp,
                    v + 0.010,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color=col,
                    rotation=0,
                )

    ax2.set_ylim(0.55, 0.90)
    ax2.set_xticks(xs_base)
    ax2.set_xticklabels([lbl for _, _, lbl in slice_order], fontsize=7.0)
    ax2.set_ylabel("ROC-AUC", fontsize=8.0)
    ax2.tick_params(axis="y", labelsize=7.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", ncol=3, frameon=False, fontsize=7.3, columnspacing=0.9)

    # Footer
    bg_ax.text(
        0.045,
        0.032,
        (
            "End of 3-part series  |  Reproduce with your own Yelp metro: "
            "yelp-lab build --holdout-metro <city>"
        ),
        color=INK_MUTED,
        fontsize=7.6,
        va="center",
    )
    bg_ax.text(
        0.955,
        0.032,
        "2 / 2",
        color=INK_DARK,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="center",
    )
    return fig


def build_part3_carousel(
    *,
    results_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Build the 2-slide 8x10 portrait Part 3 PDF carousel from frozen aggregate CSVs."""
    part3_dir = results_dir / "part3"
    metrics_df = pl.read_csv(part3_dir / "generalization_metrics_part3.csv")
    triage_df = pl.read_csv(part3_dir / "triage_curves_part3.csv")
    slices_df = pl.read_csv(part3_dir / "cold_start_slices_part3.csv")
    boot_path = part3_dir / "generalization_bootstraps_part3.csv"
    boot_df = pl.read_csv(boot_path) if boot_path.exists() else pl.DataFrame()

    fig1 = _render_part3_slide1(metrics_df, boot_df)
    fig2 = _render_part3_slide2(triage_df, slices_df)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig1, dpi=200)
        pdf.savefig(fig2, dpi=200)

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig1.savefig(preview_dir / "part3_slide1.png", dpi=180)
        fig2.savefig(preview_dir / "part3_slide2.png", dpi=180)

    plt.close(fig1)
    plt.close(fig2)
    return out_pdf
