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
        "Missing price_range is NOT random: non-food\nservices drive nearly 3x complaint spread",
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
