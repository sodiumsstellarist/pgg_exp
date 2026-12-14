#!/usr/bin/env python3
"""
多智能体公共物品博弈表征解耦实验 —— 深度统计、2×2 消融、帕累托前沿与机制分析脚本。

支持：
- 单 CSV 或多 CSV 自动合并分析（例如将原 results.csv 与 results_exp1_ablation.csv 合并为完整 5 模式对比）
- 自动适配任意 2~5 种实验模式（baseline_nl / numeric_memory_only / utility_head_nl_memory / decoupled_utility / decoupled_long_horizon）
- 输出：高分辨率（300 DPI）2×2 组合分析图（含“稳定性 vs 社会福利”帕累托前沿图）+ Markdown 统计汇总表
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats


ALL_MODES: Tuple[str, ...] = (
    "baseline_nl",
    "numeric_memory_only",
    "utility_head_nl_memory",
    "decoupled_utility",
    "decoupled_long_horizon",
)

MODE_SHORT_ZH: Dict[str, str] = {
    "baseline_nl": "基线:自然语言记忆\n(baseline_nl)",
    "numeric_memory_only": "消融A:仅纯数值记忆\n(numeric_mem)",
    "utility_head_nl_memory": "消融B:单期算账+NL记忆\n(util_nl_mem)",
    "decoupled_utility": "朴素解耦:单期算账\n(decoupled_1step)",
    "decoupled_long_horizon": "本文方案:长视距解耦\n(decoupled_long)",
}

MODE_LEGEND_ZH: Dict[str, str] = {
    "baseline_nl": "baseline_nl（自然语言记忆）",
    "numeric_memory_only": "numeric_memory_only（仅纯数值记忆）",
    "utility_head_nl_memory": "utility_head_nl_memory（单期算账+NL记忆）",
    "decoupled_utility": "decoupled_utility（单期解耦）",
    "decoupled_long_horizon": "decoupled_long_horizon（长视距解耦）",
}

MODE_COLORS: Dict[str, str] = {
    "baseline_nl": "#d95f02",
    "numeric_memory_only": "#7570b3",
    "utility_head_nl_memory": "#e7298a",
    "decoupled_utility": "#1b9e77",
    "decoupled_long_horizon": "#2563eb",
}

MODE_MARKERS: Dict[str, str] = {
    "baseline_nl": "o",
    "numeric_memory_only": "^",
    "utility_head_nl_memory": "v",
    "decoupled_utility": "s",
    "decoupled_long_horizon": "D",
}

VARIANT_ORDER = [
    "neutral_standard",
    "cautious_analytical",
    "colloquial_collaborative",
    "formal_game_theory",
    "minimal_formula",
]
VARIANT_LABELS = {
    "neutral_standard": "中性标准版",
    "cautious_analytical": "审慎分析版",
    "colloquial_collaborative": "口语化协作版",
    "formal_game_theory": "正式博弈论术语版",
    "minimal_formula": "极简公式版",
}

STEADY_START_ROUND = 6
COLLAPSE_THRESHOLD = 0.20
NUM_AGENTS = 4
ENDOWMENT = 20
NASH_WELFARE = NUM_AGENTS * ENDOWMENT  # 80.0


def configure_matplotlib_fonts() -> None:
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in preferred if name in installed]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_and_merge_csvs(paths: Sequence[Path]) -> Tuple[pd.DataFrame, List[str], float, str]:
    dfs = []
    for p in paths:
        d = pd.read_csv(p, encoding="utf-8-sig")
        if "multiplier" not in d.columns:
            d["multiplier"] = 1.6
        if "horizon_type" not in d.columns:
            d["horizon_type"] = "fixed"
        dfs.append(d)

    df = pd.concat(dfs, ignore_index=True)
    if df.duplicated(["mode", "prompt_variant", "round", "agent_id"]).any() or df["multiplier"].nunique() > 1 or df["horizon_type"].nunique() > 1:
        raise ValueError("存在重复决策或不同实验条件，请分开分析各批次。")
    present_modes = [m for m in ALL_MODES if m in set(df["mode"].unique())]
    extra_modes = [m for m in df["mode"].unique() if m not in present_modes]
    present_modes.extend(extra_modes)

    mults = sorted(df["multiplier"].dropna().unique().tolist())
    multiplier = float(mults[0]) if mults else 1.6
    horizons = sorted(df["horizon_type"].dropna().unique().tolist())
    horizon = str(horizons[0]) if len(horizons) == 1 else "/".join(str(h) for h in horizons)
    return df, present_modes, multiplier, horizon


def build_round_level_df(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["mode", "prompt_variant", "prompt_label", "round"], as_index=False)
        .agg(
            mean_coop_rate=("cooperation_rate", "mean"),
            std_agent_coop=("cooperation_rate", "std"),
            pool_total=("pool_total", "first"),
            social_welfare=("payoff", "sum"),
            mean_agent_payoff=("payoff", "mean"),
        )
        .sort_values(["mode", "prompt_variant", "round"])
        .reset_index(drop=True)
    )


def compute_core_convergence_metrics(
    round_df: pd.DataFrame,
    modes_order: Sequence[str],
    round_min: int,
    round_max: int,
    window_label: str,
) -> pd.DataFrame:
    sub = round_df[(round_df["round"] >= round_min) & (round_df["round"] <= round_max)]
    per_variant = (
        sub.groupby(["mode", "prompt_variant"], as_index=False)
        .agg(
            variant_mean_coop=("mean_coop_rate", "mean"),
            variant_mean_welfare=("social_welfare", "mean"),
            variant_mean_agent_payoff=("mean_agent_payoff", "mean"),
        )
    )

    rows = []
    for mode in modes_order:
        m = per_variant[per_variant["mode"] == mode]
        if m.empty:
            continue
        coop = m["variant_mean_coop"]
        welfare = m["variant_mean_welfare"]
        agent_pay = m["variant_mean_agent_payoff"]
        sigma_c = float(coop.std(ddof=1)) if len(coop) > 1 else 0.0
        rows.append(
            {
                "window": window_label,
                "mode": mode,
                "mean_coop_rate": float(coop.mean()),
                "sigma_coop": sigma_c,
                "stability_index": 1.0 - sigma_c,
                "range_coop": float(coop.max() - coop.min()),
                "mean_social_welfare_per_round": float(welfare.mean()),
                "sigma_social_welfare": float(welfare.std(ddof=1)) if len(welfare) > 1 else 0.0,
                "mean_agent_payoff_per_round": float(agent_pay.mean()),
            }
        )
    return pd.DataFrame(rows)


def safe_levene(x: np.ndarray, y: np.ndarray, center: str = "median") -> Tuple[float, float]:
    if np.allclose(np.var(x), 0.0) and np.allclose(np.var(y), 0.0):
        return 0.0, 1.0
    stat, pval = stats.levene(x, y, center=center)
    return float(stat), float(pval)


def safe_mannwhitney(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if np.allclose(x, x[0]) and np.allclose(y, x[0]):
        return float(len(x) * len(y) / 2.0), 1.0
    stat, pval = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(stat), float(pval)


def compute_significance_tests(
    df: pd.DataFrame,
    round_df: pd.DataFrame,
    modes_order: Sequence[str],
) -> pd.DataFrame:
    """对每对关键模式执行 Levene 方差齐性检验与 Mann-Whitney U 检验（覆盖稳态窗与全周期）。"""
    records: List[Dict[str, Any]] = []
    pairs: List[Tuple[str, str]] = []

    if "baseline_nl" in modes_order:
        for m in modes_order:
            if m != "baseline_nl":
                pairs.append(("baseline_nl", m))
    elif len(modes_order) >= 2:
        for m in modes_order[1:]:
            pairs.append((modes_order[0], m))

    if "decoupled_utility" in modes_order and "decoupled_long_horizon" in modes_order:
        pairs.append(("decoupled_utility", "decoupled_long_horizon"))
    if "numeric_memory_only" in modes_order and "decoupled_utility" in modes_order:
        pairs.append(("numeric_memory_only", "decoupled_utility"))

    steady_round = round_df[round_df["round"] >= STEADY_START_ROUND]
    steady_var = (
        steady_round.groupby(["mode", "prompt_variant"], as_index=False)
        .agg(mean_coop_rate=("mean_coop_rate", "mean"), social_welfare=("social_welfare", "mean"))
    )

    for m_a, m_b in pairs:
        pair_label = f"{m_a} vs {m_b}"
        specs = [
            (
                "稳态窗 R6-R10 (变体均值, n=5)",
                "合作率",
                steady_var[steady_var["mode"] == m_a]["mean_coop_rate"].to_numpy(),
                steady_var[steady_var["mode"] == m_b]["mean_coop_rate"].to_numpy(),
                True,
            ),
            (
                "稳态窗 R6-R10 (轮次×变体, n=25)",
                "合作率",
                steady_round[steady_round["mode"] == m_a]["mean_coop_rate"].to_numpy(),
                steady_round[steady_round["mode"] == m_b]["mean_coop_rate"].to_numpy(),
                True,
            ),
            (
                "全周期 R1-R10 (轮次×变体, n=50)",
                "合作率",
                round_df[round_df["mode"] == m_a]["mean_coop_rate"].to_numpy(),
                round_df[round_df["mode"] == m_b]["mean_coop_rate"].to_numpy(),
                True,
            ),
            (
                "稳态窗 R6-R10 (轮次×变体, n=25)",
                "社会总福利",
                steady_round[steady_round["mode"] == m_a]["social_welfare"].to_numpy(),
                steady_round[steady_round["mode"] == m_b]["social_welfare"].to_numpy(),
                False,
            ),
            (
                "全周期 R1-R10 (轮次×变体, n=50)",
                "社会总福利",
                round_df[round_df["mode"] == m_a]["social_welfare"].to_numpy(),
                round_df[round_df["mode"] == m_b]["social_welfare"].to_numpy(),
                False,
            ),
        ]
        for scope, metric, x_a, x_b, do_levene in specs:
            if len(x_a) == 0 or len(x_b) == 0:
                continue
            if do_levene:
                s_med, p_med = safe_levene(x_a, x_b, center="median")
                s_mean, p_mean = safe_levene(x_a, x_b, center="mean")
                records.append(
                    {
                        "pair": pair_label,
                        "scope": scope,
                        "metric": metric,
                        "test": "Levene (median)",
                        "statistic": s_med,
                        "p_value": p_med,
                        "significant_0.05": p_med < 0.05,
                    }
                )
                records.append(
                    {
                        "pair": pair_label,
                        "scope": scope,
                        "metric": metric,
                        "test": "Levene (mean)",
                        "statistic": s_mean,
                        "p_value": p_mean,
                        "significant_0.05": p_mean < 0.05,
                    }
                )
            u_stat, u_p = safe_mannwhitney(x_a, x_b)
            records.append(
                {
                    "pair": pair_label,
                    "scope": scope,
                    "metric": metric,
                    "test": "Mann-Whitney U",
                    "statistic": u_stat,
                    "p_value": u_p,
                    "significant_0.05": u_p < 0.05,
                }
            )

    return pd.DataFrame(records)


def compute_dynamic_evolution(round_df: pd.DataFrame, modes_order: Sequence[str]) -> pd.DataFrame:
    rows = []
    for mode in modes_order:
        for variant in VARIANT_ORDER:
            sub = round_df[
                (round_df["mode"] == mode) & (round_df["prompt_variant"] == variant)
            ].sort_values("round")
            if sub.empty:
                continue
            x = sub["round"].to_numpy(dtype=float)
            y = sub["mean_coop_rate"].to_numpy(dtype=float)
            if np.allclose(y, y[0]):
                slope, r_val, p_val = 0.0, 0.0, 1.0
            else:
                res = stats.linregress(x, y)
                slope, r_val, p_val = float(res.slope), float(res.rvalue), float(res.pvalue)

            first_below = sub[sub["mean_coop_rate"] < COLLAPSE_THRESHOLD]["round"]
            first_r = int(first_below.iloc[0]) if len(first_below) > 0 else None
            perm_r = None
            for idx, r_num in enumerate(sub["round"].tolist()):
                if all(v < COLLAPSE_THRESHOLD for v in y[idx:]):
                    perm_r = int(r_num)
                    break

            rows.append(
                {
                    "mode": mode,
                    "prompt_variant": variant,
                    "prompt_label": VARIANT_LABELS[variant],
                    "r1_coop": float(y[0]),
                    "r10_coop": float(y[-1]),
                    "full_mean_coop": float(y.mean()),
                    "steady_mean_coop": float(sub[sub["round"] >= STEADY_START_ROUND]["mean_coop_rate"].mean()),
                    "decay_slope_per_round": slope,
                    "r_squared": r_val**2,
                    "slope_p_value": p_val,
                    "first_below_20pct_round": first_r,
                    "permanent_below_20pct_round": perm_r,
                    "full_mean_welfare": float(sub["social_welfare"].mean()),
                    "steady_mean_welfare": float(sub[sub["round"] >= STEADY_START_ROUND]["social_welfare"].mean()),
                }
            )
    return pd.DataFrame(rows)


def compute_roundwise_dispersion(round_df: pd.DataFrame, modes_order: Sequence[str]) -> pd.DataFrame:
    rows = []
    for mode in modes_order:
        for r in sorted(round_df["round"].unique()):
            sub = round_df[(round_df["mode"] == mode) & (round_df["round"] == r)]
            if sub.empty:
                continue
            vals = sub["mean_coop_rate"]
            rows.append(
                {
                    "mode": mode,
                    "round": int(r),
                    "mean_coop": float(vals.mean()),
                    "sigma_coop": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "range_coop": float(vals.max() - vals.min()),
                    "mean_welfare": float(sub["social_welfare"].mean()),
                    "min_welfare": float(sub["social_welfare"].min()),
                    "max_welfare": float(sub["social_welfare"].max()),
                }
            )
    return pd.DataFrame(rows)


def mine_qualitative_case_studies(df: pd.DataFrame, round_df: pd.DataFrame) -> List[Dict[str, Any]]:
    if "baseline_nl" not in set(df["mode"].unique()):
        return []
    nl_df = df[df["mode"] == "baseline_nl"].copy()
    nl_round = round_df[round_df["mode"] == "baseline_nl"].copy()
    suspicion_keywords = [
        "搭便车", "报复", "惩罚", "瓦解", "破裂", "单方面", "受损", "被利用", "下降", "吃亏",
    ]

    candidates: List[Tuple[float, str, int, float]] = []
    for variant in VARIANT_ORDER:
        sub_r = nl_round[nl_round["prompt_variant"] == variant].sort_values("round")
        if sub_r.empty:
            continue
        rates = sub_r["mean_coop_rate"].to_numpy()
        if rates.max() <= 0.0:
            continue
        diffs = np.diff(rates)
        max_drop_idx = int(np.argmin(diffs))
        max_drop = float(-diffs[max_drop_idx])
        drop_to_round = int(sub_r["round"].iloc[max_drop_idx + 1])
        sub_text = nl_df[nl_df["prompt_variant"] == variant]["reasoning"].fillna("")
        kw_hits = int(sum(any(kw in txt for kw in suspicion_keywords) for txt in sub_text.tolist()))
        candidates.append((max_drop * 100.0 + kw_hits * 0.5, variant, drop_to_round, max_drop))

    candidates.sort(key=lambda x: x[0], reverse=True)
    cases: List[Dict[str, Any]] = []
    for rank, (_, variant, drop_round, max_drop) in enumerate(candidates[:3], start=1):
        sub_r = nl_round[nl_round["prompt_variant"] == variant].sort_values("round")
        sub_a = nl_df[nl_df["prompt_variant"] == variant].sort_values(["round", "agent_id"])
        nonzero_rounds = sub_r[sub_r["mean_coop_rate"] > 0]["round"].tolist()
        collapse_r = min(max(nonzero_rounds) + 1 if nonzero_rounds else 1, int(sub_r["round"].max()))
        key_rounds = sorted(
            r
            for r in {1, max(1, drop_round - 1), drop_round, max(1, collapse_r - 1), collapse_r}
            if 1 <= r <= int(sub_r["round"].max())
        )

        trajectory_steps = []
        for r in key_rounds:
            r_agents = sub_a[sub_a["round"] == r]
            r_coop = float(sub_r[sub_r["round"] == r]["mean_coop_rate"].iloc[0])
            r_pool = int(sub_r[sub_r["round"] == r]["pool_total"].iloc[0])
            scored_agents = []
            for _, row in r_agents.iterrows():
                aid = int(row["agent_id"])
                txt = str(row["reasoning"])
                kw_count = sum(1 for kw in suspicion_keywords if kw in txt)
                prev_rows = sub_a[(sub_a["round"] == r - 1) & (sub_a["agent_id"] == aid)]
                prev_c = int(prev_rows["contribution"].iloc[0]) if len(prev_rows) > 0 else None
                delta = abs(int(row["contribution"]) - prev_c) if prev_c is not None else int(row["contribution"])
                scored_agents.append((delta * 1.5 + kw_count * 3.0, aid, prev_c, row))
            scored_agents.sort(key=lambda x: x[0], reverse=True)
            picked = sorted(scored_agents[:2], key=lambda x: x[1])
            trajectory_steps.append(
                {
                    "round": r,
                    "group_coop_rate": r_coop,
                    "pool_total": r_pool,
                    "quotes": [
                        {
                            "agent_id": aid,
                            "prev_contribution": prev_c,
                            "contribution": int(row["contribution"]),
                            "others_avg": float(row["others_avg_contribution"]),
                            "payoff": float(row["payoff"]),
                            "reasoning": str(row["reasoning"]).strip(),
                        }
                        for _, aid, prev_c, row in picked
                    ],
                }
            )
        cases.append(
            {
                "case_id": rank,
                "prompt_variant": variant,
                "prompt_label": VARIANT_LABELS[variant],
                "max_single_round_drop": max_drop,
                "max_drop_to_round": drop_round,
                "final_collapse_round": collapse_r,
                "trajectory": trajectory_steps,
            }
        )
    return cases


def plot_analysis_summary(
    round_df: pd.DataFrame,
    disp_df: pd.DataFrame,
    steady_metrics: pd.DataFrame,
    full_metrics: pd.DataFrame,
    modes_order: Sequence[str],
    multiplier: float,
    horizon: str,
    output_path: Path,
) -> None:
    """生成 300 DPI  2×2 组合图（含“稳定性 vs 社会福利”帕累托前沿图）。"""
    configure_matplotlib_fonts()
    social_opt_welfare = NUM_AGENTS * ENDOWMENT * multiplier

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.4))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------
    # (a) 各模式下 5 组同义 Prompt 稳态合作率分布箱线图 + 散点
    # ------------------------------------------------------------
    rng = np.random.default_rng(42)
    steady_round = round_df[round_df["round"] >= STEADY_START_ROUND]
    steady_per_var = (
        steady_round.groupby(["mode", "prompt_variant"], as_index=False)["mean_coop_rate"].mean()
    )
    box_data = [
        steady_per_var[steady_per_var["mode"] == m]["mean_coop_rate"].to_numpy()
        for m in modes_order
    ]
    positions = np.arange(len(modes_order))
    bp = ax_a.boxplot(
        box_data,
        positions=positions,
        widths=0.45,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#111827", markersize=6),
        medianprops=dict(color="#111827", linewidth=1.8),
    )
    for i, (patch, m) in enumerate(zip(bp["boxes"], modes_order)):
        c = MODE_COLORS.get(m, "#6b7280")
        patch.set_facecolor(c)
        patch.set_alpha(0.32)
        patch.set_edgecolor(c)
        patch.set_linewidth(1.5)
        vals = box_data[i]
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax_a.scatter(
            np.full_like(vals, positions[i], dtype=float) + jitter,
            vals,
            color=c,
            edgecolors="white",
            linewidth=0.6,
            s=46,
            zorder=4,
        )

    ax_a.set_xticks(positions)
    ax_a.set_xticklabels([MODE_SHORT_ZH.get(m, m) for m in modes_order], fontsize=8.8)
    ax_a.set_ylim(-0.04, 1.05)
    ax_a.set_ylabel("跨同义 Prompt 稳态合作率 (R6–R10)", fontsize=10.5)
    ax_a.set_title("(a) 各模式跨 5 组同义 Prompt 稳态合作率分布对比", fontsize=11.8, fontweight="bold")
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.55)

    # ------------------------------------------------------------
    # (b) 跨同义 Prompt 逐轮标准差 σ_coop(t) 演化曲线
    # ------------------------------------------------------------
    ax_b.axvspan(STEADY_START_ROUND - 0.3, 10.3, color="#e5e7eb", alpha=0.4, label="稳态窗口 (R6–R10)")
    max_sig = 0.1
    for m in modes_order:
        sub = disp_df[disp_df["mode"] == m].sort_values("round")
        if sub.empty:
            continue
        max_sig = max(max_sig, float(sub["sigma_coop"].max()))
        ax_b.plot(
            sub["round"],
            sub["sigma_coop"],
            color=MODE_COLORS.get(m, "#333333"),
            marker=MODE_MARKERS.get(m, "o"),
            linewidth=2.2,
            markersize=6,
            label=MODE_LEGEND_ZH.get(m, m),
        )
    ax_b.set_xticks(range(1, int(round_df["round"].max()) + 1))
    ax_b.set_ylim(-0.015, max_sig * 1.25 + 0.02)
    ax_b.set_xlabel("博弈轮次 (Round)", fontsize=10.5)
    ax_b.set_ylabel(r"跨同义 Prompt 标准差 $\sigma_{\mathrm{coop}}(t)$", fontsize=10.5)
    ax_b.set_title("(b) 跨同义 Prompt 合作率方差（标准差）逐轮演化", fontsize=11.8, fontweight="bold")
    ax_b.grid(True, linestyle=":", alpha=0.55)
    ax_b.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    # ------------------------------------------------------------
    # (c) 核心帕累托前沿图：稳定性 (1 - σ_coop) vs 社会总福利（全周期与稳态对比）
    # ------------------------------------------------------------
    pareto_df = steady_metrics.copy()
    # 若稳态窗全员合作率均接近 0，则同时参考全周期坐标避免完全重叠
    use_df = pareto_df if pareto_df["mean_coop_rate"].max() > 0.05 else full_metrics.copy()
    window_note = "稳态窗口 R6–R10" if use_df is pareto_df else "全周期 R1–R10"

    xs, ys = [], []
    for _, row in use_df.iterrows():
        m = row["mode"]
        x_val = float(row["stability_index"])
        y_val = float(row["mean_social_welfare_per_round"])
        xs.append(x_val)
        ys.append(y_val)
        ax_c.scatter(
            x_val,
            y_val,
            color=MODE_COLORS.get(m, "#333333"),
            marker=MODE_MARKERS.get(m, "o"),
            s=190,
            edgecolors="#111827",
            linewidth=1.1,
            zorder=5,
            label=MODE_LEGEND_ZH.get(m, m),
        )
        ax_c.annotate(
            f"{m}\n(σ={row['sigma_coop']:.3f}, W={y_val:.1f})",
            xy=(x_val, y_val),
            xytext=(-10 if x_val > 0.94 else 10, 8),
            textcoords="offset points",
            ha="right" if x_val > 0.94 else "left",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=MODE_COLORS.get(m, "#666"), alpha=0.88),
        )

    # 标出帕累托前沿非支配解连线
    pts = sorted(zip(xs, ys), key=lambda p: (p[0], p[1]), reverse=True)
    frontier = []
    best_y = -1e9
    for px, py in pts:
        if py > best_y + 1e-6:
            frontier.append((px, py))
            best_y = py
    if len(frontier) >= 2:
        fx, fy = zip(*sorted(frontier, key=lambda p: p[0]))
        ax_c.plot(fx, fy, linestyle="--", color="#111827", linewidth=1.4, alpha=0.65, label="帕累托前沿 (Pareto Frontier)")

    ax_c.axhline(NASH_WELFARE, color="#6b7280", linestyle=":", linewidth=1.2)
    x_min_lim = max(0.5, min(xs) - 0.08)
    y_min_lim = min(NASH_WELFARE - 3.0, min(ys) - 4.0)
    y_max_lim = max(max(ys) + 12.0, NASH_WELFARE + 15.0)
    ax_c.set_xlim(x_min_lim, 1.035)
    ax_c.set_ylim(y_min_lim, min(social_opt_welfare + 6.0, y_max_lim))
    ax_c.set_xlabel(r"策略稳定性 ($1 - \sigma_{\mathrm{coop}}$，越靠右越抗 Prompt 扰动)", fontsize=10.2)
    ax_c.set_ylabel("单轮社会总福利 (4人总收益，越高越合作)", fontsize=10.2)
    ax_c.set_title(f"(c) 稳定性 vs 社会福利帕累托权衡图（{window_note}，右上角最优）", fontsize=11.8, fontweight="bold")
    ax_c.grid(True, linestyle=":", alpha=0.55)
    ax_c.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # ------------------------------------------------------------
    # (d) 各模式逐轮社会总福利演化曲线（均值 ± 极差带）
    # ------------------------------------------------------------
    ax_d.axvspan(STEADY_START_ROUND - 0.3, 10.3, color="#e5e7eb", alpha=0.35)
    for m in modes_order:
        sub = disp_df[disp_df["mode"] == m].sort_values("round")
        if sub.empty:
            continue
        c = MODE_COLORS.get(m, "#333333")
        ax_d.fill_between(sub["round"], sub["min_welfare"], sub["max_welfare"], color=c, alpha=0.14)
        ax_d.plot(
            sub["round"],
            sub["mean_welfare"],
            color=c,
            marker=MODE_MARKERS.get(m, "o"),
            linewidth=2.2,
            markersize=5.8,
            label=MODE_LEGEND_ZH.get(m, m),
        )
    ax_d.axhline(NASH_WELFARE, color="#4b5563", linestyle=":", linewidth=1.3, label=f"全员背叛纳什底线 ({NASH_WELFARE:.0f})")
    ax_d.axhline(social_opt_welfare, color="#059669", linestyle="-.", linewidth=1.2, alpha=0.7, label=f"社会最优上限 ({social_opt_welfare:.0f})")
    ax_d.set_xticks(range(1, int(round_df["round"].max()) + 1))
    ax_d.set_ylim(NASH_WELFARE - 5, social_opt_welfare + 8)
    ax_d.set_xlabel("博弈轮次 (Round)", fontsize=10.5)
    ax_d.set_ylabel("单轮社会总福利 (4人收益之和)", fontsize=10.5)
    ax_d.set_title("(d) 各模式逐轮社会总福利演化（均值与跨 Prompt 极差带）", fontsize=11.8, fontweight="bold")
    ax_d.grid(True, linestyle=":", alpha=0.55)
    ax_d.legend(loc="upper right", fontsize=8.0, ncol=1, framealpha=0.92)

    h_label = "固定10轮" if horizon == "fixed" else ("随机终止δ=0.9" if horizon == "indefinite" else horizon)
    fig.suptitle(
        f"多智能体公共物品博弈表征解耦：消融与帕累托深度分析（N={NUM_AGENTS}, E={ENDOWMENT}, M={multiplier:g}, {h_label}）",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def format_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def save_summary_markdown(
    steady_metrics: pd.DataFrame,
    full_metrics: pd.DataFrame,
    sig_df: pd.DataFrame,
    dyn_df: pd.DataFrame,
    cases: List[Dict[str, Any]],
    multiplier: float,
    horizon: str,
    total_rows: int,
    output_md: Path,
) -> None:
    lines: List[str] = []
    lines.append("# 多智能体公共物品博弈表征解耦实验 —— 消融与机制统计汇总表")
    lines.append("")
    lines.append(
        f"> 实验环境：$N={NUM_AGENTS}, E={ENDOWMENT}, M={multiplier:g}$ ($\\text{{MPCR}}={multiplier/NUM_AGENTS:.2f}$)，"
        f"视距：`{horizon}`，总计 `{total_rows}` 条智能体决策记录。"
    )
    lines.append("")

    # 1. 核心收敛与福利表
    lines.append("## 1. 核心方差收敛、稳定性与社会总福利汇总")
    lines.append("")
    lines.append("| 统计窗口 | 实验模式 | 合作率均值 | $\\sigma_{\\text{coop}}$ | 稳定性 ($1-\\sigma$) | 极差 (Max-Min) | 社会总福利 (4人/轮) | 单人单轮收益 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for df_m in (steady_metrics, full_metrics):
        for _, r in df_m.iterrows():
            lines.append(
                f"| {r['window']} | `{r['mode']}` | {r['mean_coop_rate']:.4f} | "
                f"{r['sigma_coop']:.4f} | {r['stability_index']:.4f} | {r['range_coop']:.4f} | "
                f"{r['mean_social_welfare_per_round']:.2f} | {r['mean_agent_payoff_per_round']:.2f} |"
            )
    lines.append("")

    # 2. 若包含完整 2×2 消融四格，自动生成 2×2 因子矩阵表
    ablation_modes = {
        "baseline_nl",
        "numeric_memory_only",
        "utility_head_nl_memory",
        "decoupled_utility",
    }
    if ablation_modes.issubset(set(steady_metrics["mode"].tolist())):
        s_map = steady_metrics.set_index("mode")
        f_map = full_metrics.set_index("mode")

        def _cell(m: str) -> str:
            return (
                f"稳态 $\\sigma={s_map.loc[m, 'sigma_coop']:.4f}$, $W={s_map.loc[m, 'mean_social_welfare_per_round']:.1f}$"
                f" / 全期 $\\sigma={f_map.loc[m, 'sigma_coop']:.4f}$, $W={f_map.loc[m, 'mean_social_welfare_per_round']:.1f}$"
            )

        lines.append("## 2. 2×2 因子解耦消融矩阵（记忆模态 × 决策前置头）")
        lines.append("")
        lines.append("| 决策前置头 \\ 跨轮记忆模态 | 自然语言反思记忆 (NL Memory) | 纯数值序列记忆 (Numeric Memory) |")
        lines.append("| :--- | :--- | :--- |")
        lines.append(f"| **自由自然语言推理** | `baseline_nl`: {_cell('baseline_nl')} | `numeric_memory_only`: {_cell('numeric_memory_only')} |")
        lines.append(f"| **单期显式效用对比表** | `utility_head_nl_memory`: {_cell('utility_head_nl_memory')} | `decoupled_utility`: {_cell('decoupled_utility')} |")
        if "decoupled_long_horizon" in s_map.index:
            lines.append(
                f"| **长视距多期效用表（本文方案）** | — | **`decoupled_long_horizon`**: {_cell('decoupled_long_horizon')} |"
            )
        lines.append("")

    # 3. 显著性检验表
    lines.append("## 3. 探索性检验（局内观测相关，谨慎解释）（Levene & Mann-Whitney U）")
    lines.append("")
    lines.append("| 对比组 | 窗口与粒度 | 指标 | 检验方法 | 统计量 | $p$ 值 | 显著 ($\\alpha=0.05$) |")
    lines.append("| :--- | :--- | :---: | :--- | :---: | :---: | :---: |")
    for _, r in sig_df.iterrows():
        lines.append(
            f"| `{r['pair']}` | {r['scope']} | {r['metric']} | {r['test']} | "
            f"{r['statistic']:.4f} | {format_p(r['p_value'])} | {'是' if r['significant_0.05'] else '否'} |"
        )
    lines.append("")

    # 4. 动态演化表
    lines.append("## 4. 各模式 × 同义 Prompt 动态演化与崩溃统计（R1–R10）")
    lines.append("")
    lines.append("| 实验模式 | Prompt 变体 | R1 合作率 | R10 合作率 | 全期均值 | 稳态均值 | 衰减斜率 (/轮) | 首次<20% | 永久<20% | 全期社会福利 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in dyn_df.iterrows():
        f_r = f"R{int(r['first_below_20pct_round'])}" if pd.notna(r["first_below_20pct_round"]) else "未跌破"
        p_r = f"R{int(r['permanent_below_20pct_round'])}" if pd.notna(r["permanent_below_20pct_round"]) else "未跌破"
        lines.append(
            f"| `{r['mode']}` | {r['prompt_label']} | {r['r1_coop']:.3f} | {r['r10_coop']:.3f} | "
            f"{r['full_mean_coop']:.3f} | {r['steady_mean_coop']:.3f} | {r['decay_slope_per_round']:+.4f} | "
            f"{f_r} | {p_r} | {r['full_mean_welfare']:.2f} |"
        )
    lines.append("")

    # 5. 定性案例
    if cases:
        lines.append("## 5. 定性案例挖掘：`baseline_nl` 投入变化与同期文本")
        lines.append("")
        for case in cases:
            lines.append(f"### 案例 {case['case_id']}：{case['prompt_label']} (`{case['prompt_variant']}`)")
            lines.append(
                f"- 最大单轮跌幅：`{case['max_single_round_drop']:.4f}`（第 {case['max_drop_to_round']} 轮），完全归零：第 {case['final_collapse_round']} 轮。"
            )
            lines.append("")
            for step in case["trajectory"]:
                lines.append(
                    f"**第 {step['round']} 轮**（合作率 `{step['group_coop_rate']:.3f}`，公共池 `{step['pool_total']}`）："
                )
                for q in step["quotes"]:
                    prev_str = f"{q['prev_contribution']} → " if q["prev_contribution"] is not None else ""
                    lines.append(
                        f"- 玩家 {q['agent_id']}（投入 `{prev_str}{q['contribution']}`，他人均值 `{q['others_avg']:.2f}`，收益 `{q['payoff']:.1f}`）：「{q['reasoning']}」"
                    )
                lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="深度分析单组或多组 PGG 表征解耦实验结果")
    parser.add_argument(
        "--input-csv",
        type=Path,
        nargs="+",
        default=[Path("data/decisions.csv")],
        help="输入 CSV 路径（支持传入多个 CSV 自动合并，例如 results.csv results_exp1_ablation.csv）",
    )
    parser.add_argument("--output-plot", type=Path, default=Path("analysis_summary.png"))
    parser.add_argument("--output-md", type=Path, default=Path("summary_table.md"))
    args = parser.parse_args()

    df, present_modes, multiplier, horizon = load_and_merge_csvs(args.input_csv)
    round_df = build_round_level_df(df)

    steady_metrics = compute_core_convergence_metrics(
        round_df, present_modes, STEADY_START_ROUND, int(df["round"].max()), "稳态窗口 (R6-R10)"
    )
    full_metrics = compute_core_convergence_metrics(
        round_df, present_modes, 1, int(df["round"].max()), "全周期 (R1-R10)"
    )
    sig_df = compute_significance_tests(df, round_df, present_modes)
    dyn_df = compute_dynamic_evolution(round_df, present_modes)
    disp_df = compute_roundwise_dispersion(round_df, present_modes)
    cases = mine_qualitative_case_studies(df, round_df) if "reasoning" in df.columns else []

    plot_analysis_summary(
        round_df, disp_df, steady_metrics, full_metrics, present_modes, multiplier, horizon, args.output_plot
    )
    save_summary_markdown(
        steady_metrics, full_metrics, sig_df, dyn_df, cases, multiplier, horizon, len(df), args.output_md
    )

    print("=== 1. 核心方差收敛与社会福利汇总 ===")
    print(pd.concat([steady_metrics, full_metrics], ignore_index=True).to_string(index=False))

    print("\n=== 2. 关键显著性检验（Levene median & Mann-Whitney U，全周期与稳态轮次级） ===")
    brief_sig = sig_df[sig_df["scope"].str.contains("轮次×变体") & (~sig_df["test"].str.contains("mean"))]
    print(brief_sig.to_string(index=False))

    print(f"\n组合分析图表已生成至: {args.output_plot.resolve()}")
    print(f"统计汇总表已保存至:   {args.output_md.resolve()}")


if __name__ == "__main__":
    main()
