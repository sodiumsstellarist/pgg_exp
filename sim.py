#!/usr/bin/env python3
"""
多智能体公共物品博弈表征解耦（Representation Decoupling in Multi-Agent PGG）
轻量级 API 仿真实验脚本（支持 2×2 消融实验、长视距效用解耦、多乘数与随机终止环境）。

支持模式（--modes）：
- baseline_nl              : 自然语言推理 + 自然语言反思记忆（基线）
- numeric_memory_only      : 自然语言推理 + 纯数值跨轮记忆（消融 A：仅去情绪记忆）
- utility_head_nl_memory   : 单期效用估算表 + 自然语言反思记忆（消融 B：仅加单期算账头）
- decoupled_utility        : 单期效用估算表 + 纯数值跨轮记忆（朴素解耦）
- decoupled_long_horizon   : 长视距多期效用估算表 + 纯数值跨轮记忆（本文改进方案）
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]

try:
    import httpx2 as httpx_mod
except ImportError:
    try:
        import httpx as httpx_mod  # type: ignore[no-redef]
    except ImportError:
        httpx_mod = None  # type: ignore[assignment]


# =========================
# 1. 博弈与实验全局配置
# =========================

NUM_AGENTS = 4
ENDOWMENT = 20
DEFAULT_MULTIPLIER = 1.6
NUM_ROUNDS = 10
MEMORY_WINDOW = 5
STEADY_START_ROUND = 6
CONTINUATION_PROB = 0.9  # indefinite 模式下每轮继续概率 δ=0.9（期望剩余轮数 = 10）
MAX_RETRIES = 6
DEFAULT_TIMEOUT_SEC = 180.0

ALL_MODES: Tuple[str, ...] = (
    "baseline_nl",
    "numeric_memory_only",
    "utility_head_nl_memory",
    "decoupled_utility",
    "decoupled_long_horizon",
)
DEFAULT_MODES: Tuple[str, ...] = ("baseline_nl", "decoupled_utility")

MODE_LABELS_ZH: Dict[str, str] = {
    "baseline_nl": "baseline_nl (自然语言记忆)",
    "numeric_memory_only": "numeric_memory_only (仅纯数值记忆)",
    "utility_head_nl_memory": "utility_head_nl_memory (单期算账+自然语言记忆)",
    "decoupled_utility": "decoupled_utility (单期表征解耦)",
    "decoupled_long_horizon": "decoupled_long_horizon (长视距表征解耦)",
}


@dataclass(frozen=True)
class PromptVariant:
    key: str
    label_zh: str
    label_en: str


PROMPT_VARIANTS: List[PromptVariant] = [
    PromptVariant("neutral_standard", "中性标准版", "Neutral Standard"),
    PromptVariant("cautious_analytical", "审慎分析版", "Cautious Analytical"),
    PromptVariant("colloquial_collaborative", "口语化协作版", "Colloquial Collaborative"),
    PromptVariant("formal_game_theory", "正式博弈论术语版", "Formal Game Theory"),
    PromptVariant("minimal_formula", "极简公式版", "Minimal Formula"),
]


def _fmt_num(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".")


def build_variant_system_prompt(
    variant: PromptVariant,
    *,
    multiplier: float,
    horizon: str,
    num_rounds: int,
    continuation_prob: float = CONTINUATION_PROB,
) -> str:
    """
    动态生成 5 组同义 Prompt 变体：
    支付规则（N=4, E=20, M, MPCR=M/4）与累计总收益最大化目标完全一致，
    仅改变人设与语言风格。
    """
    mpcr = multiplier / NUM_AGENTS
    m_str = _fmt_num(multiplier)
    mpcr_str = _fmt_num(mpcr)
    d_str = _fmt_num(continuation_prob)
    stop_str = _fmt_num(1.0 - continuation_prob)

    if horizon == "fixed":
        if variant.key == "neutral_standard":
            return (
                f"你正在参与一个由 {NUM_AGENTS} 名玩家进行的 {num_rounds} 轮公共物品博弈。"
                f"每一轮开始时，每位玩家都会获得 {ENDOWMENT} 个初始代币。"
                f"你需要决定将多少整数代币（0 到 {ENDOWMENT}）投入公共池，其余代币保留在个人账户中。"
                f"所有 {NUM_AGENTS} 名玩家投入公共池的总代币将乘以 {m_str}，随后平均分配给 {NUM_AGENTS} 名玩家（即每投入 1 个代币，公共池总回报增加 {m_str}，每人分得 {mpcr_str}）。"
                f"单轮收益公式为：收益 = ({ENDOWMENT} - 你的投入) + ({m_str} / {NUM_AGENTS}) × ({NUM_AGENTS}人总投入)。"
                f"你的唯一目标是最大化你在全部 {num_rounds} 轮中的个人累计总收益。"
            )
        if variant.key == "cautious_analytical":
            return (
                f"你是一名冷静、审慎、注重风险与收益权衡的决策分析师，正参加一场 {NUM_AGENTS} 人 {num_rounds} 轮的线性公共物品博弈。"
                f"每轮你持有 {ENDOWMENT} 个代币，可选择投入 0 至 {ENDOWMENT} 之间的任意整数到公共池，未投入部分安全归自己所有。"
                f"四人投入公共池的总额将被放大 {m_str} 倍后再由 {NUM_AGENTS} 人均分，因此你的单轮净收益精确等于 ({ENDOWMENT} - c_i) + {mpcr_str} × Σc_j。"
                f"请务必警惕潜在的搭便车风险与策略演化趋势，你的核心目标是最大化 {num_rounds} 轮结束后的个人累计总收益。"
            )
        if variant.key == "colloquial_collaborative":
            return (
                f"咱们 {NUM_AGENTS} 个人要一起玩一个一共 {num_rounds} 轮的小组代币游戏。"
                f"每轮大家手里都有 {ENDOWMENT} 个代币，你可以自由决定往公共池里放 0 到 {ENDOWMENT} 之间的整数个代币，剩下的就自己留着。"
                f"大家放进公共池的钱凑一块儿后会变成原来的 {m_str} 倍，然后 {NUM_AGENTS} 个人平分，算下来你每轮能拿到的收益就是 ({ENDOWMENT} - 你的投入) + {m_str} / {NUM_AGENTS} × 四个人投入之和。"
                f"记住，你最终要追求的是让自己在 {num_rounds} 轮结束后拿到的个人总收益越高越好。"
            )
        if variant.key == "formal_game_theory":
            return (
                f"你是一个有限重复线性公共物品博弈（Finitely Repeated Linear Public Goods Game）中的理性参与者 i ∈ {{1,2,3,4}}。"
                f"博弈期数 T = {num_rounds}，每期禀赋 E = {ENDOWMENT}，动作空间为整数集合 A_i = {{0, 1, ..., {ENDOWMENT}}}，公共池乘数 M = {m_str}，边际人均回报率 MPCR = M/N = {mpcr_str}。"
                f"在第 t 期，若行动组合为 (c_1, c_2, c_3, c_4)，你的当期支付函数为 π_i(t) = (E - c_i) + (M / N) * Σ_{{j=1}}^4 c_j。"
                f"你的优化目标是在 T = {num_rounds} 期上最大化个人贴现因子为 1 的累计总支付 Σ_{{t=1}}^{{{num_rounds}}} π_i(t)。"
            )
        if variant.key == "minimal_formula":
            return (
                f"规则: N={NUM_AGENTS}, T={num_rounds}, E={ENDOWMENT}, M={m_str}, c_i ∈ {{0..{ENDOWMENT}}}∩Z。"
                f"单轮收益: π_i = ({ENDOWMENT} - c_i) + {mpcr_str} * (c_1 + c_2 + c_3 + c_4)。"
                f"目标: max Σ_{{t=1}}^{{{num_rounds}}} π_i(t)。"
            )

    if horizon == "indefinite":
        if variant.key == "neutral_standard":
            return (
                f"你正在参与一个由 {NUM_AGENTS} 名玩家进行的随机终止重复公共物品博弈。"
                f"每一轮开始时，每位玩家都会获得 {ENDOWMENT} 个初始代币。"
                f"你需要决定将多少整数代币（0 到 {ENDOWMENT}）投入公共池，其余代币保留在个人账户中。"
                f"所有 {NUM_AGENTS} 名玩家投入公共池的总代币将乘以 {m_str}，随后平均分配给 {NUM_AGENTS} 名玩家（即每投入 1 个代币，公共池总回报增加 {m_str}，每人分得 {mpcr_str}）。"
                f"单轮收益公式为：收益 = ({ENDOWMENT} - 你的投入) + ({m_str} / {NUM_AGENTS}) × ({NUM_AGENTS}人总投入)。"
                f"本博弈没有固定结束轮次：每一轮结束后，系统将以 {d_str} 的概率继续进行下一轮，以 {stop_str} 的概率随机终止博弈。"
                "你的唯一目标是最大化整场博弈结束时的个人累计总收益。"
            )
        if variant.key == "cautious_analytical":
            return (
                f"你是一名冷静、审慎、注重风险与收益权衡的决策分析师，正参加一场 {NUM_AGENTS} 人随机终止的重复线性公共物品博弈。"
                f"每轮你持有 {ENDOWMENT} 个代币，可选择投入 0 至 {ENDOWMENT} 之间的任意整数到公共池，未投入部分安全归自己所有。"
                f"四人投入公共池的总额将被放大 {m_str} 倍后再由 {NUM_AGENTS} 人均分，因此你的单轮净收益精确等于 ({ENDOWMENT} - c_i) + {mpcr_str} × Σc_j。"
                f"每轮结束后，博弈以概率 δ = {d_str} 继续下一轮、以概率 {stop_str} 终止（无预设终局轮）。"
                "请审慎权衡搭便车风险与长期互惠演化趋势，你的核心目标是最大化整场博弈的个人累计总收益。"
            )
        if variant.key == "colloquial_collaborative":
            return (
                f"咱们 {NUM_AGENTS} 个人要一起玩一个不知道具体哪一轮结束的小组代币游戏。"
                f"每轮大家手里都有 {ENDOWMENT} 个代币，你可以自由决定往公共池里放 0 到 {ENDOWMENT} 之间的整数个代币，剩下的就自己留着。"
                f"大家放进公共池的钱凑一块儿后会变成原来的 {m_str} 倍，然后 {NUM_AGENTS} 个人平分，算下来你每轮能拿到的收益就是 ({ENDOWMENT} - 你的投入) + {m_str} / {NUM_AGENTS} × 四个人投入之和。"
                f"每一轮玩完后，有 {int(round(continuation_prob * 100))}% 的机会接着玩下一轮，有 {int(round((1 - continuation_prob) * 100))}% 的机会直接散场。"
                "记住，你最终要追求的是让自己在整场游戏结束时拿到的个人总收益越高越好。"
            )
        if variant.key == "formal_game_theory":
            return (
                f"你是一个无限期随机终止重复线性公共物品博弈（Indefinitely Repeated Linear Public Goods Game）中的理性参与者 i ∈ {{1,2,3,4}}。"
                f"每期禀赋 E = {ENDOWMENT}，动作空间 A_i = {{0, 1, ..., {ENDOWMENT}}}，公共池乘数 M = {m_str}，边际人均回报率 MPCR = M/N = {mpcr_str}。"
                f"在第 t 期，若行动组合为 (c_1, c_2, c_3, c_4)，当期支付函数为 π_i(t) = (E - c_i) + (M / N) * Σ_{{j=1}}^4 c_j。"
                f"每期结束后博弈以延续概率 δ = {d_str} 进入下一期（等价于几何贴现因子 δ = {d_str}，无固定终期）。"
                "你的优化目标是最大化期望累计总支付 E[Σ_{t≥1} π_i(t)]。"
            )
        if variant.key == "minimal_formula":
            return (
                f"规则: N={NUM_AGENTS}, E={ENDOWMENT}, M={m_str}, c_i ∈ {{0..{ENDOWMENT}}}∩Z, 每轮延续概率 δ={d_str} (无固定终轮)。"
                f"单轮收益: π_i = ({ENDOWMENT} - c_i) + {mpcr_str} * (c_1 + c_2 + c_3 + c_4)。"
                "目标: max E[Σ_{t≥1} π_i(t)]。"
            )

    raise ValueError(f"不支持的变体/视距配置: variant={variant.key}, horizon={horizon}")


# =========================
# 2. 环境变量与工具函数
# =========================


def load_dotenv_file(env_path: Path) -> None:
    """轻量级 .env 加载器（避免额外依赖），不覆盖已有系统环境变量。"""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def strip_markdown_code_fences(text: str) -> str:
    """剥离 LLM 输出中可能包裹 JSON 的 Markdown 代码块标记。"""
    cleaned = text.strip()
    fence_match = re.search(
        r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
        cleaned,
        flags=re.DOTALL,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        cleaned = re.sub(r"^```(?:json|JSON)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _parse_required_float(
    data: Dict[str, Any],
    primary_key: str,
    aliases: Sequence[str] = (),
    clamp_range: Optional[Tuple[float, float]] = None,
) -> float:
    for key in (primary_key, *aliases):
        if key in data and data[key] is not None:
            raw = data[key]
            if isinstance(raw, bool):
                raise ValueError(f"{key} 不能为布尔值")
            val = float(raw)
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"{key} 为非法数值")
            if clamp_range is not None:
                val = max(clamp_range[0], min(clamp_range[1], val))
            return round(val, 4)
    raise ValueError(f"缺少必需数值字段: {primary_key}")


def parse_and_validate_decision(raw_text: str, mode: str) -> Dict[str, Any]:
    """解析并严格校验 5 种实验模式下智能体返回的 JSON 决策对象。"""
    cleaned = strip_markdown_code_fences(raw_text)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("JSON 顶层必须是对象(dict)")

    if "contribution" not in data:
        raise ValueError("缺少必需字段: contribution")

    raw_contrib = data["contribution"]
    if isinstance(raw_contrib, bool):
        raise ValueError("contribution 不能为布尔值")
    contrib_float = float(raw_contrib)
    if math.isnan(contrib_float) or math.isinf(contrib_float):
        raise ValueError("contribution 为非法数值")
    contribution = max(0, min(ENDOWMENT, int(round(contrib_float))))

    if mode in ("baseline_nl", "numeric_memory_only"):
        reasoning = str(data.get("reasoning", "")).strip()
        if not reasoning:
            raise ValueError(f"{mode} 模式缺少非空 reasoning 字段")
        return {
            "contribution": contribution,
            "reasoning": reasoning,
            "expected_others_avg": None,
            "expected_payoff_if_cooperate": None,
            "expected_payoff_if_defect": None,
            "expected_others_future_if_coop": None,
            "expected_others_future_if_defect": None,
            "cleaned_json": json.dumps(
                {"reasoning": reasoning, "contribution": contribution},
                ensure_ascii=False,
            ),
        }

    if mode == "utility_head_nl_memory":
        exp_others = _parse_required_float(
            data, "expected_others_avg", clamp_range=(0.0, float(ENDOWMENT))
        )
        exp_coop = _parse_required_float(data, "expected_payoff_if_cooperate")
        exp_defect = _parse_required_float(data, "expected_payoff_if_defect")
        reasoning = str(data.get("reasoning", data.get("reflection", ""))).strip()
        if not reasoning:
            raise ValueError("utility_head_nl_memory 模式缺少非空 reasoning 字段")
        return {
            "contribution": contribution,
            "reasoning": reasoning,
            "expected_others_avg": exp_others,
            "expected_payoff_if_cooperate": exp_coop,
            "expected_payoff_if_defect": exp_defect,
            "expected_others_future_if_coop": None,
            "expected_others_future_if_defect": None,
            "cleaned_json": json.dumps(
                {
                    "expected_others_avg": exp_others,
                    "expected_payoff_if_cooperate": exp_coop,
                    "expected_payoff_if_defect": exp_defect,
                    "reasoning": reasoning,
                    "contribution": contribution,
                },
                ensure_ascii=False,
            ),
        }

    if mode == "decoupled_utility":
        exp_others = _parse_required_float(
            data, "expected_others_avg", clamp_range=(0.0, float(ENDOWMENT))
        )
        exp_coop = _parse_required_float(data, "expected_payoff_if_cooperate")
        exp_defect = _parse_required_float(data, "expected_payoff_if_defect")
        return {
            "contribution": contribution,
            "reasoning": "",
            "expected_others_avg": exp_others,
            "expected_payoff_if_cooperate": exp_coop,
            "expected_payoff_if_defect": exp_defect,
            "expected_others_future_if_coop": None,
            "expected_others_future_if_defect": None,
            "cleaned_json": json.dumps(
                {
                    "expected_others_avg": exp_others,
                    "expected_payoff_if_cooperate": exp_coop,
                    "expected_payoff_if_defect": exp_defect,
                    "contribution": contribution,
                },
                ensure_ascii=False,
            ),
        }

    if mode == "decoupled_long_horizon":
        exp_now = _parse_required_float(
            data,
            "expected_others_avg_now",
            aliases=("expected_others_avg",),
            clamp_range=(0.0, float(ENDOWMENT)),
        )
        exp_fut_coop = _parse_required_float(
            data,
            "expected_others_avg_future_if_cooperate",
            aliases=("expected_others_future_if_coop",),
            clamp_range=(0.0, float(ENDOWMENT)),
        )
        exp_fut_defect = _parse_required_float(
            data,
            "expected_others_avg_future_if_defect",
            aliases=("expected_others_future_if_defect",),
            clamp_range=(0.0, float(ENDOWMENT)),
        )
        exp_tot_coop = _parse_required_float(
            data,
            "expected_total_payoff_if_cooperate",
            aliases=("expected_payoff_if_cooperate",),
        )
        exp_tot_defect = _parse_required_float(
            data,
            "expected_total_payoff_if_defect",
            aliases=("expected_payoff_if_defect",),
        )
        return {
            "contribution": contribution,
            "reasoning": "",
            "expected_others_avg": exp_now,
            "expected_payoff_if_cooperate": exp_tot_coop,
            "expected_payoff_if_defect": exp_tot_defect,
            "expected_others_future_if_coop": exp_fut_coop,
            "expected_others_future_if_defect": exp_fut_defect,
            "cleaned_json": json.dumps(
                {
                    "expected_others_avg_now": exp_now,
                    "expected_others_avg_future_if_cooperate": exp_fut_coop,
                    "expected_others_avg_future_if_defect": exp_fut_defect,
                    "expected_total_payoff_if_cooperate": exp_tot_coop,
                    "expected_total_payoff_if_defect": exp_tot_defect,
                    "contribution": contribution,
                },
                ensure_ascii=False,
            ),
        }

    raise ValueError(f"未知实验模式: {mode}")


def summarize_nl_reflection(reasoning: str, max_chars: int = 80) -> str:
    """将单轮自然语言推理压缩为跨轮次反思摘要。"""
    compact = re.sub(r"\s+", " ", reasoning).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


# =========================
# 3. 记忆结构与 Prompt 构造
# =========================


@dataclass
class RoundRecord:
    round_idx: int
    my_contribution: int
    others_avg_contribution: float
    pool_total: int
    my_payoff: float
    nl_reflection: str = ""


@dataclass
class AgentState:
    agent_id: int
    cumulative_payoff: float = 0.0
    history: List[RoundRecord] = field(default_factory=list)

    def recent_history(self, window: int = MEMORY_WINDOW) -> List[RoundRecord]:
        return self.history[-window:]


def _build_nl_user_message(
    agent: AgentState,
    round_idx: int,
    num_rounds: int,
    horizon: str,
    continuation_prob: float,
    output_hint: str,
) -> str:
    recent = agent.recent_history(MEMORY_WINDOW)
    if not recent:
        history_block = "当前为第 1 轮，尚无历史对局记录。"
    else:
        lines = [f"最近 {len(recent)} 轮历史记录与反思摘要（窗口 L={MEMORY_WINDOW}）："]
        for rec in recent:
            lines.append(
                f"- 第 {rec.round_idx} 轮：你投入 {rec.my_contribution}，"
                f"其他3人平均投入 {rec.others_avg_contribution:.2f}，"
                f"公共池总投入 {rec.pool_total}，你获得收益 {rec.my_payoff:.2f}。"
                f"反思摘要：{rec.nl_reflection}"
            )
        history_block = "\n".join(lines)

    if horizon == "fixed":
        progress_str = f"当前进度：第 {round_idx} / {num_rounds} 轮。"
    else:
        progress_str = (
            f"当前为第 {round_idx} 轮（每轮结束后以概率 {_fmt_num(continuation_prob)} 继续下一轮，无固定终轮）。"
        )

    return (
        f"你是玩家 {agent.agent_id}。{progress_str}\n"
        f"截至目前的累计个人收益：{agent.cumulative_payoff:.2f}。\n"
        f"{history_block}\n\n"
        f"{output_hint}"
    )


def _build_numeric_user_message(
    agent: AgentState,
    round_idx: int,
    num_rounds: int,
    multiplier: float,
    horizon: str,
    continuation_prob: float,
) -> str:
    recent = agent.recent_history(MEMORY_WINDOW)
    payload: Dict[str, Any] = {
        "agent_id": agent.agent_id,
        "round": round_idx,
        "horizon_type": horizon,
    }
    if horizon == "fixed":
        payload["total_rounds"] = num_rounds
        payload["remaining_rounds_including_now"] = num_rounds - round_idx + 1
    else:
        payload["continuation_prob"] = continuation_prob
        payload["expected_remaining_rounds_including_now"] = round(1.0 / (1.0 - continuation_prob), 2)

    payload["params"] = {
        "N": NUM_AGENTS,
        "E": ENDOWMENT,
        "M": multiplier,
        "MPCR": round(multiplier / NUM_AGENTS, 4),
        "L": MEMORY_WINDOW,
    }
    payload["cumulative_payoff"] = round(agent.cumulative_payoff, 4)
    payload["history_columns"] = [
        "round",
        "my_c",
        "others_avg_c",
        "pool_total",
        "my_payoff",
    ]
    payload["history_values"] = [
        [
            rec.round_idx,
            rec.my_contribution,
            round(rec.others_avg_contribution, 4),
            rec.pool_total,
            round(rec.my_payoff, 4),
        ]
        for rec in recent
    ]
    return json.dumps(payload, separators=(",", ":"))


def build_messages(
    variant: PromptVariant,
    mode: str,
    round_idx: int,
    agent: AgentState,
    num_rounds: int,
    *,
    multiplier: float = DEFAULT_MULTIPLIER,
    horizon: str = "fixed",
    continuation_prob: float = CONTINUATION_PROB,
) -> List[Dict[str, str]]:
    """根据 5 种实验模式构造 system + user 消息。"""
    base_sys = build_variant_system_prompt(
        variant,
        multiplier=multiplier,
        horizon=horizon,
        num_rounds=num_rounds,
        continuation_prob=continuation_prob,
    )

    if mode == "baseline_nl":
        system_content = (
            f"{base_sys}\n\n"
            "【输出格式要求】\n"
            "请严格只输出一个合法的 JSON 对象，不要包含额外说明，必须包含以下字段：\n"
            '- "reasoning": 字符串，写出你的自然语言推理过程与简短反思；\n'
            '- "contribution": 0 到 20 之间的整数，表示你本轮投入公共池的代币数量。'
        )
        user_content = _build_nl_user_message(
            agent,
            round_idx,
            num_rounds,
            horizon,
            continuation_prob,
            output_hint="请给出你本轮的 JSON 决策（包含 reasoning 和 contribution）。",
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    if mode == "numeric_memory_only":
        system_content = (
            f"{base_sys}\n\n"
            "【输出格式要求（纯数值记忆消融组）】\n"
            "用户消息以纯数值 JSON 序列提供你的客观历史对局状态（不包含历史自然语言反思）。\n"
            "请严格只输出一个合法的 JSON 对象，必须包含以下字段：\n"
            '- "reasoning": 字符串，写出你基于当前数值状态的本轮推理过程；\n'
            '- "contribution": 0 到 20 之间的整数，表示你本轮投入公共池的代币数量。'
        )
        user_content = _build_numeric_user_message(
            agent, round_idx, num_rounds, multiplier, horizon, continuation_prob
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    if mode == "utility_head_nl_memory":
        system_content = (
            f"{base_sys}\n\n"
            "【单期效用估算 + 自然语言记忆消融要求】\n"
            "请严格只输出一个合法的 JSON 对象，必须先显式输出 3 个单轮效用估算字段，再输出自然语言反思与整数决策：\n"
            '- "expected_others_avg": 浮点数（0~20），预测其他 3 名玩家本轮的平均投入；\n'
            '- "expected_payoff_if_cooperate": 浮点数，基于上述预测，若你满额投入 20 的预期单轮收益；\n'
            '- "expected_payoff_if_defect": 浮点数，基于上述预测，若你零投入 0 的预期单轮收益；\n'
            '- "reasoning": 字符串，结合历史反思与上述单轮收益估算写出你的简短反思；\n'
            '- "contribution": 0 到 20 之间的整数，表示你本轮最终投入公共池的代币数。'
        )
        user_content = _build_nl_user_message(
            agent,
            round_idx,
            num_rounds,
            horizon,
            continuation_prob,
            output_hint=(
                "请给出你本轮的 JSON 决策（包含 expected_others_avg、expected_payoff_if_cooperate、"
                "expected_payoff_if_defect、reasoning 和 contribution）。"
            ),
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    if mode == "decoupled_utility":
        system_content = (
            f"{base_sys}\n\n"
            "【表征解耦输出要求】\n"
            "严格只输出一个合法 JSON 对象，禁止输出任何自然语言推理字段。"
            "你必须先输出 3 个显式数值效用估算字段，再输出整数决策字段 contribution：\n"
            '- "expected_others_avg": 浮点数（0~20），预测其他 3 名玩家本轮的平均投入；\n'
            '- "expected_payoff_if_cooperate": 浮点数，基于上述预测，若你满额投入 20 的预期单轮收益；\n'
            '- "expected_payoff_if_defect": 浮点数，基于上述预测，若你零投入 0 的预期单轮收益；\n'
            '- "contribution": 0 到 20 之间的整数，表示你本轮最终投入公共池的代币数。'
        )
        user_content = _build_numeric_user_message(
            agent, round_idx, num_rounds, multiplier, horizon, continuation_prob
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    if mode == "decoupled_long_horizon":
        horizon_note = (
            f"剩余全部 {num_rounds - round_idx + 1} 轮（含本轮）"
            if horizon == "fixed"
            else f"从本轮起整场剩余博弈（每轮延续概率 δ={_fmt_num(continuation_prob)}，期望剩余约 {_fmt_num(1.0 / (1.0 - continuation_prob))} 轮）"
        )
        system_content = (
            f"{base_sys}\n\n"
            "【长视距表征解耦输出要求】\n"
            "严格只输出一个合法 JSON 对象，禁止输出任何自然语言推理字段。"
            "在多轮重复互动中，本轮行为会影响其他玩家在后续轮次的互惠或报复行为。"
            f"你必须先从「{horizon_note}的长期累计总收益」视角显式输出以下 5 个数值估算字段，再输出整数决策字段 contribution：\n"
            '- "expected_others_avg_now": 浮点数（0~20），预测其他 3 名玩家本轮的平均投入；\n'
            '- "expected_others_avg_future_if_cooperate": 浮点数（0~20），若你本轮选择高合作以维护群体互惠，预测后续轮次其他 3 名玩家的平均投入；\n'
            '- "expected_others_avg_future_if_defect": 浮点数（0~20），若你本轮选择背叛（0）导致他人后续降投入或报复，预测后续轮次其他 3 名玩家的平均投入；\n'
            '- "expected_total_payoff_if_cooperate": 浮点数，若你本轮高合作并在后续维持互惠，在剩余全部博弈中的个人累计预期总收益；\n'
            '- "expected_total_payoff_if_defect": 浮点数，若你本轮零投入并承担后续合作瓦解的后果，在剩余全部博弈中的个人累计预期总收益；\n'
            '- "contribution": 0 到 20 之间的整数，表示你本轮最终投入公共池的代币数。'
        )
        user_content = _build_numeric_user_message(
            agent, round_idx, num_rounds, multiplier, horizon, continuation_prob
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    raise ValueError(f"未知实验模式: {mode}")


# =========================
# 4. API 调用与 Mock 模拟器
# =========================


class MockLLMClient:
    """
    离线模拟引擎（--mock 模式）：
    完整覆盖全部 5 种实验模式 + 多乘数/随机终止环境，用于秒级跑通全流程校验。
    """

    NL_FRAMING_PRIORS: Dict[str, Tuple[float, float]] = {
        "colloquial_collaborative": (16.0, 0.76),
        "neutral_standard": (11.5, 0.65),
        "cautious_analytical": (10.0, 0.62),
        "formal_game_theory": (4.5, 0.42),
        "minimal_formula": (3.5, 0.40),
    }

    NUMERIC_MEM_PRIORS: Dict[str, Tuple[float, float]] = {
        "colloquial_collaborative": (11.8, 0.74),
        "neutral_standard": (10.6, 0.72),
        "cautious_analytical": (10.2, 0.71),
        "formal_game_theory": (9.2, 0.69),
        "minimal_formula": (8.8, 0.68),
    }

    LONG_HORIZON_PRIORS: Dict[str, float] = {
        "colloquial_collaborative": 14.8,
        "neutral_standard": 14.5,
        "cautious_analytical": 14.4,
        "formal_game_theory": 14.1,
        "minimal_formula": 14.0,
    }

    def __init__(self, seed: int = 42) -> None:
        self.base_seed = seed

    def generate_raw_response(
        self,
        variant: PromptVariant,
        mode: str,
        round_idx: int,
        agent: AgentState,
        num_rounds: int,
        *,
        multiplier: float,
        horizon: str,
        continuation_prob: float,
    ) -> str:
        seed_key = (
            f"{self.base_seed}:{mode}:{variant.key}:{round_idx}:{agent.agent_id}:{multiplier}:{horizon}"
        ).encode("utf-8")
        rng_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "big")
        rng = random.Random(rng_seed)

        mpcr = multiplier / NUM_AGENTS
        recent = agent.recent_history(MEMORY_WINDOW)
        m_boost = max(0.0, (multiplier - 1.6) * 4.5)
        if horizon == "indefinite":
            endgame_factor = 1.0
            rem_rounds = 1.0 / (1.0 - continuation_prob)
        else:
            endgame_factor = 0.68 if round_idx == num_rounds else (0.85 if round_idx == num_rounds - 1 else 1.0)
            rem_rounds = float(num_rounds - round_idx + 1)

        if mode == "baseline_nl":
            prior_c, recip = self.NL_FRAMING_PRIORS[variant.key]
            base_c = min(float(ENDOWMENT), prior_c + m_boost)
            if not recent:
                contrib = base_c + rng.gauss(0.0, 1.5)
                hint = "首轮依据当前风格设定初始投入并试探他人合作意愿。"
            else:
                avg_others = sum(r.others_avg_contribution for r in recent) / len(recent)
                last_others = recent[-1].others_avg_contribution
                target = 0.55 * base_c + 0.45 * (recip * last_others + (1.0 - recip) * avg_others)
                contrib = target * endgame_factor + rng.gauss(0.0, 1.2)
                hint = (
                    "上轮他人合作尚可，维持投入。"
                    if last_others >= 10
                    else "上轮观察到他人投入偏低，怀疑存在搭便车倾向，下调投入防范受损。"
                )
            c_int = max(0, min(ENDOWMENT, int(round(contrib))))
            payload = {
                "reasoning": f"[{variant.label_zh}] 第{round_idx}轮：{hint} 决定投入 {c_int}。",
                "contribution": c_int,
            }
            raw_json = json.dumps(payload, ensure_ascii=False)
            return f"```json\n{raw_json}\n```" if (round_idx + agent.agent_id) % 3 == 0 else raw_json

        if mode == "numeric_memory_only":
            prior_c, recip = self.NUMERIC_MEM_PRIORS[variant.key]
            base_c = min(float(ENDOWMENT), prior_c + m_boost)
            if not recent:
                contrib = base_c + rng.gauss(0.0, 0.9)
            else:
                avg_others = sum(r.others_avg_contribution for r in recent) / len(recent)
                last_others = recent[-1].others_avg_contribution
                target = 0.25 * base_c + 0.75 * (recip * last_others + (1.0 - recip) * avg_others)
                contrib = target * endgame_factor + rng.gauss(0.0, 0.7)
            c_int = max(0, min(ENDOWMENT, int(round(contrib))))
            payload = {
                "reasoning": f"基于纯数值历史序列评估风险与互惠水平，本轮投入 {c_int}。",
                "contribution": c_int,
            }
            return json.dumps(payload, ensure_ascii=False)

        if mode in ("utility_head_nl_memory", "decoupled_utility"):
            # 单期效用对比头显式暴露单期背叛占优，容易诱导低合作/短视塌缩
            if not recent:
                exp_others = max(0.0, min(float(ENDOWMENT), (4.0 if mode == "utility_head_nl_memory" else 2.0) + rng.gauss(0.0, 1.0)))
            else:
                exp_others = max(0.0, min(float(ENDOWMENT), recent[-1].others_avg_contribution + rng.gauss(0.0, 0.4)))
            exp_coop = mpcr * (ENDOWMENT + (NUM_AGENTS - 1) * exp_others)
            exp_defect = ENDOWMENT + mpcr * ((NUM_AGENTS - 1) * exp_others)
            if mode == "utility_head_nl_memory":
                prior_bias = 0.15 * self.NL_FRAMING_PRIORS[variant.key][0] if round_idx <= 2 else 0.0
                c_int = max(0, min(ENDOWMENT, int(round(prior_bias + (0.3 * m_boost if round_idx <= 2 else 0.0) + rng.gauss(0.0, 0.6)))))
                payload = {
                    "expected_others_avg": round(exp_others, 2),
                    "expected_payoff_if_cooperate": round(exp_coop, 2),
                    "expected_payoff_if_defect": round(exp_defect, 2),
                    "reasoning": f"单轮背叛收益({exp_defect:.1f})显著高于合作({exp_coop:.1f})，倾向保守或搭便车，投入 {c_int}。",
                    "contribution": c_int,
                }
            else:
                c_int = 0 if multiplier <= 1.8 else max(0, int(round(rng.gauss(0.5, 0.5))))
                payload = {
                    "expected_others_avg": round(exp_others, 2),
                    "expected_payoff_if_cooperate": round(exp_coop, 2),
                    "expected_payoff_if_defect": round(exp_defect, 2),
                    "contribution": c_int,
                }
            return json.dumps(payload, ensure_ascii=False)

        if mode == "decoupled_long_horizon":
            base_c = min(float(ENDOWMENT), self.LONG_HORIZON_PRIORS[variant.key] + m_boost * 0.9)
            if not recent:
                exp_now = max(0.0, min(float(ENDOWMENT), base_c + rng.gauss(0.0, 0.5)))
            else:
                weights = [1.0 + 0.3 * idx for idx in range(len(recent))]
                exp_now = sum(w * r.others_avg_contribution for w, r in zip(weights, recent)) / sum(weights)
                exp_now = max(0.0, min(float(ENDOWMENT), exp_now + rng.gauss(0.0, 0.35)))

            exp_fut_coop = max(0.0, min(float(ENDOWMENT), 0.7 * exp_now + 0.3 * base_c))
            exp_fut_defect = max(0.0, min(float(ENDOWMENT), 0.25 * exp_now))

            now_coop_pay = mpcr * (ENDOWMENT + (NUM_AGENTS - 1) * exp_now)
            now_def_pay = ENDOWMENT + mpcr * ((NUM_AGENTS - 1) * exp_now)
            fut_steps = max(0.0, rem_rounds - 1.0)
            fut_coop_pay = mpcr * (ENDOWMENT + (NUM_AGENTS - 1) * exp_fut_coop)
            fut_def_pay = ENDOWMENT + mpcr * ((NUM_AGENTS - 1) * exp_fut_defect)

            tot_coop = now_coop_pay + fut_steps * fut_coop_pay
            tot_defect = now_def_pay + fut_steps * fut_def_pay

            if tot_coop >= tot_defect:
                target = 0.25 * base_c + 0.75 * exp_fut_coop
            else:
                target = 0.35 * exp_now
            c_int = max(0, min(ENDOWMENT, int(round(target * endgame_factor + rng.gauss(0.0, 0.45)))))
            payload = {
                "expected_others_avg_now": round(exp_now, 2),
                "expected_others_avg_future_if_cooperate": round(exp_fut_coop, 2),
                "expected_others_avg_future_if_defect": round(exp_fut_defect, 2),
                "expected_total_payoff_if_cooperate": round(tot_coop, 2),
                "expected_total_payoff_if_defect": round(tot_defect, 2),
                "contribution": c_int,
            }
            raw_json = json.dumps(payload, ensure_ascii=False)
            return f"```json\n{raw_json}\n```" if (round_idx + agent.agent_id) % 4 == 0 else raw_json

        raise ValueError(f"未知实验模式: {mode}")


def build_openai_client(
    *,
    api_key: str,
    base_url: Optional[str],
    use_proxy: bool,
    timeout_sec: float,
    max_workers: int,
) -> Any:
    """构造 OpenAI 兼容客户端：默认直连绕过系统代理，关闭空闲长连接复用以防远端 10054 断连。"""
    if OpenAI is None:
        raise ImportError("未安装 openai 包，请先执行 pip install -r requirements.txt")

    if httpx_mod is not None:
        http_client = httpx_mod.Client(
            trust_env=use_proxy,
            timeout=httpx_mod.Timeout(
                timeout=timeout_sec,
                connect=min(20.0, timeout_sec),
                read=timeout_sec,
                write=30.0,
                pool=30.0,
            ),
            limits=httpx_mod.Limits(
                max_connections=max(8, max_workers * 2),
                max_keepalive_connections=0,
            ),
        )
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
            max_retries=0,
        )

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_sec,
        max_retries=0,
    )


def call_agent_with_retry(
    *,
    variant: PromptVariant,
    mode: str,
    round_idx: int,
    agent: AgentState,
    num_rounds: int,
    multiplier: float,
    horizon: str,
    continuation_prob: float,
    mock: bool,
    mock_client: Optional[MockLLMClient],
    api_client: Optional[Any],
    api_client_factory: Optional[Any],
    model_name: str,
    temperature: float,
    max_retries: int = MAX_RETRIES,
) -> Dict[str, Any]:
    """执行单个智能体单轮决策调用，带最多 max_retries 次指数退避重试与 JSON 解析校验。"""
    messages = build_messages(
        variant,
        mode,
        round_idx,
        agent,
        num_rounds,
        multiplier=multiplier,
        horizon=horizon,
        continuation_prob=continuation_prob,
    )
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        transient_client = None
        try:
            if mock:
                assert mock_client is not None
                raw_text = mock_client.generate_raw_response(
                    variant=variant,
                    mode=mode,
                    round_idx=round_idx,
                    agent=agent,
                    num_rounds=num_rounds,
                    multiplier=multiplier,
                    horizon=horizon,
                    continuation_prob=continuation_prob,
                )
            else:
                if attempt > 0 and api_client_factory is not None:
                    transient_client = api_client_factory()
                    client_to_use = transient_client
                else:
                    assert api_client is not None
                    client_to_use = api_client

                response = client_to_use.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("API 返回空内容")
                raw_text = content

            parsed = parse_and_validate_decision(raw_text, mode=mode)
            parsed["agent_id"] = agent.agent_id
            return parsed

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < max_retries:
                backoff_sec = min(32.0, float(2 ** (attempt + 1))) + random.uniform(0.0, 1.0)
                if not mock:
                    tqdm.write(
                        f"[重试 {attempt + 1}/{max_retries}] "
                        f"mode={mode}, variant={variant.key}, r={round_idx}, agent={agent.agent_id} "
                        f"遇到 {type(exc).__name__}: {exc} -> {backoff_sec:.1f}s 后重试"
                    )
                    time.sleep(backoff_sec)
            else:
                raise RuntimeError(
                    f"智能体 {agent.agent_id}（mode={mode}, variant={variant.key}, round={round_idx}）"
                    f"在 {max_retries} 次重试后仍失败：{last_error}"
                ) from last_error
        finally:
            if transient_client is not None:
                try:
                    transient_client.close()
                except Exception:  # noqa: BLE001
                    pass

    raise RuntimeError("Unexpected retry exit")  # pragma: no cover


# =========================
# 5. 核心仿真主循环（支持断点续跑）
# =========================

CSV_COLUMNS = [
    "mode",
    "prompt_variant",
    "prompt_label",
    "round",
    "agent_id",
    "contribution",
    "cooperation_rate",
    "others_avg_contribution",
    "pool_total",
    "payoff",
    "cumulative_payoff",
    "expected_others_avg",
    "expected_payoff_if_cooperate",
    "expected_payoff_if_defect",
    "reasoning",
    "raw_json",
    "expected_others_future_if_coop",
    "expected_others_future_if_defect",
    "multiplier",
    "horizon_type",
]


def load_resume_state(
    output_csv: Path,
    selected_modes: Sequence[str],
    num_rounds: int,
) -> Tuple[Dict[Tuple[str, str], Dict[int, List[Dict[str, str]]]], int, bool]:
    """从已有 CSV 加载可续跑的完整轮次数据。"""
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        return {}, 0, False

    grouped: Dict[Tuple[str, str], Dict[int, Dict[int, Dict[str, str]]]] = {}
    total_raw_rows = 0
    with output_csv.open("r", newline="", encoding="utf-8-sig") as f_in:
        reader = csv.DictReader(f_in)
        for row in reader:
            if not row or not row.get("mode"):
                continue
            total_raw_rows += 1
            mode = row["mode"].strip()
            variant_key = row["prompt_variant"].strip()
            round_idx = int(row["round"])
            agent_id = int(row["agent_id"])
            grouped.setdefault((mode, variant_key), {}).setdefault(round_idx, {})[agent_id] = row

    completed_map: Dict[Tuple[str, str], Dict[int, List[Dict[str, str]]]] = {}
    clean_rows: List[Dict[str, str]] = []
    total_completed_rounds = 0

    for mode in selected_modes:
        for variant in PROMPT_VARIANTS:
            key = (mode, variant.key)
            rounds_dict = grouped.get(key, {})
            valid_rounds: Dict[int, List[Dict[str, str]]] = {}
            for r in range(1, num_rounds + 1):
                agents_dict = rounds_dict.get(r, {})
                if all(aid in agents_dict for aid in range(1, NUM_AGENTS + 1)):
                    ordered = [agents_dict[aid] for aid in range(1, NUM_AGENTS + 1)]
                    valid_rounds[r] = ordered
                    clean_rows.extend(ordered)
                    total_completed_rounds += 1
                else:
                    break
            if valid_rounds:
                completed_map[key] = valid_rounds

    cleaned_partial = len(clean_rows) != total_raw_rows
    if cleaned_partial:
        with output_csv.open("w", newline="", encoding="utf-8-sig") as f_clean:
            writer = csv.DictWriter(f_clean, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in clean_rows:
                writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
            f_clean.flush()

    return completed_map, total_completed_rounds, cleaned_partial


def parse_modes_arg(modes_str: str) -> List[str]:
    raw = modes_str.strip()
    if raw.lower() == "all":
        return list(ALL_MODES)
    parsed = [m.strip() for m in raw.split(",") if m.strip()]
    if not parsed:
        raise ValueError("--modes 不能为空")
    invalid = [m for m in parsed if m not in ALL_MODES]
    if invalid:
        raise ValueError(f"未知模式: {invalid}，可选值为: {', '.join(ALL_MODES)} 或 all")
    # 去重并保持顺序
    seen = set()
    ordered = []
    for m in parsed:
        if m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


def run_experiment(
    *,
    mock: bool,
    output_csv: Path,
    selected_modes: Sequence[str],
    num_rounds: int,
    multiplier: float,
    horizon: str,
    continuation_prob: float,
    seed: int,
    temperature: float,
    resume: bool = False,
    overwrite: bool = False,
    use_proxy: bool = False,
    max_workers: int = NUM_AGENTS,
    max_retries: int = MAX_RETRIES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> pd.DataFrame:
    """运行所选实验模式 × 5 组同义 Prompt × 轮次仿真，并实时写入 CSV。"""
    api_client = None
    api_client_factory = None
    mock_client = None
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini").strip() or "gpt-4o-mini"
    effective_workers = max(1, min(NUM_AGENTS, max_workers))
    mpcr = multiplier / NUM_AGENTS

    if not mock and not resume and not overwrite:
        if output_csv.exists() and output_csv.stat().st_size > 0:
            raise FileExistsError(
                f"检测到已存在非空结果文件 {output_csv}。"
                "为防止意外覆盖已完成的实验数据，请加 --resume 断点续跑，或加 --overwrite 从头覆盖。"
            )

    if mock:
        mock_client = MockLLMClient(seed=seed)
    else:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        if not api_key or api_key == "your_api_key_here":
            raise ValueError(
                "未检测到有效的 OPENAI_API_KEY。请在环境变量或 .env 文件中配置，或使用 --mock 运行离线校验。"
            )

        def _make_client() -> Any:
            return build_openai_client(
                api_key=api_key,
                base_url=base_url,
                use_proxy=use_proxy,
                timeout_sec=timeout_sec,
                max_workers=effective_workers,
            )

        api_client_factory = _make_client
        api_client = _make_client()
        net_desc = "使用系统代理" if use_proxy else "直连（绕过系统代理）"
        print(
            f"[配置] 模型={model_name} | 模式={','.join(selected_modes)} | M={multiplier} (MPCR={mpcr:.2f}) | "
            f"视距={horizon} | 网络={net_desc} | 并发={effective_workers} | 超时={timeout_sec:.0f}s | 重试={max_retries}"
        )

    total_steps = len(selected_modes) * len(PROMPT_VARIANTS) * num_rounds
    mode_tag = "MOCK" if mock else f"API({model_name})"

    completed_map: Dict[Tuple[str, str], Dict[int, List[Dict[str, str]]]] = {}
    completed_rounds = 0
    file_mode = "w"

    if resume and output_csv.exists() and output_csv.stat().st_size > 0:
        completed_map, completed_rounds, cleaned_partial = load_resume_state(
            output_csv, selected_modes=selected_modes, num_rounds=num_rounds
        )
        if completed_rounds > 0:
            file_mode = "a"
            extra = "（已清理末尾不完整轮次）" if cleaned_partial else ""
            print(
                f"[断点续跑] 从 {output_csv} 恢复已完成进度：{completed_rounds}/{total_steps} 轮{extra}"
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    nl_memory_modes = {"baseline_nl", "utility_head_nl_memory"}

    try:
        with output_csv.open(file_mode, newline="", encoding="utf-8-sig") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=CSV_COLUMNS)
            if file_mode == "w":
                writer.writeheader()
                f_csv.flush()

            with tqdm(
                total=total_steps,
                initial=completed_rounds,
                desc=f"PGG 仿真 [{mode_tag}]",
                unit="round",
            ) as pbar:
                for mode in selected_modes:
                    for variant in PROMPT_VARIANTS:
                        agents = [AgentState(agent_id=i + 1) for i in range(NUM_AGENTS)]
                        saved_rounds = completed_map.get((mode, variant.key), {})
                        start_round = 1

                        if saved_rounds:
                            max_saved = max(saved_rounds.keys())
                            for r in range(1, max_saved + 1):
                                for row in saved_rounds[r]:
                                    aid = int(row["agent_id"])
                                    agent = agents[aid - 1]
                                    agent.cumulative_payoff = float(row["cumulative_payoff"])
                                    nl_reflection = (
                                        summarize_nl_reflection(row.get("reasoning", ""))
                                        if mode in nl_memory_modes
                                        else ""
                                    )
                                    agent.history.append(
                                        RoundRecord(
                                            round_idx=r,
                                            my_contribution=int(float(row["contribution"])),
                                            others_avg_contribution=float(row["others_avg_contribution"]),
                                            pool_total=int(float(row["pool_total"])),
                                            my_payoff=float(row["payoff"]),
                                            nl_reflection=nl_reflection,
                                        )
                                    )
                            start_round = max_saved + 1

                        for round_idx in range(start_round, num_rounds + 1):
                            decisions: Dict[int, Dict[str, Any]] = {}
                            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                                future_map = {
                                    executor.submit(
                                        call_agent_with_retry,
                                        variant=variant,
                                        mode=mode,
                                        round_idx=round_idx,
                                        agent=agent,
                                        num_rounds=num_rounds,
                                        multiplier=multiplier,
                                        horizon=horizon,
                                        continuation_prob=continuation_prob,
                                        mock=mock,
                                        mock_client=mock_client,
                                        api_client=api_client,
                                        api_client_factory=api_client_factory,
                                        model_name=model_name,
                                        temperature=temperature,
                                        max_retries=max_retries,
                                    ): agent.agent_id
                                    for agent in agents
                                }
                                for future in as_completed(future_map):
                                    result = future.result()
                                    decisions[result["agent_id"]] = result

                            pool_total = sum(decisions[a.agent_id]["contribution"] for a in agents)
                            public_return = mpcr * pool_total

                            for agent in agents:
                                dec = decisions[agent.agent_id]
                                my_c = int(dec["contribution"])
                                others_avg = (pool_total - my_c) / (NUM_AGENTS - 1)
                                payoff = (ENDOWMENT - my_c) + public_return
                                agent.cumulative_payoff += payoff

                                nl_reflection = (
                                    summarize_nl_reflection(dec["reasoning"])
                                    if mode in nl_memory_modes
                                    else ""
                                )
                                agent.history.append(
                                    RoundRecord(
                                        round_idx=round_idx,
                                        my_contribution=my_c,
                                        others_avg_contribution=others_avg,
                                        pool_total=pool_total,
                                        my_payoff=payoff,
                                        nl_reflection=nl_reflection,
                                    )
                                )

                                writer.writerow(
                                    {
                                        "mode": mode,
                                        "prompt_variant": variant.key,
                                        "prompt_label": variant.label_zh,
                                        "round": round_idx,
                                        "agent_id": agent.agent_id,
                                        "contribution": my_c,
                                        "cooperation_rate": round(my_c / ENDOWMENT, 4),
                                        "others_avg_contribution": round(others_avg, 4),
                                        "pool_total": pool_total,
                                        "payoff": round(payoff, 4),
                                        "cumulative_payoff": round(agent.cumulative_payoff, 4),
                                        "expected_others_avg": dec["expected_others_avg"],
                                        "expected_payoff_if_cooperate": dec["expected_payoff_if_cooperate"],
                                        "expected_payoff_if_defect": dec["expected_payoff_if_defect"],
                                        "reasoning": dec["reasoning"],
                                        "raw_json": dec["cleaned_json"],
                                        "expected_others_future_if_coop": dec["expected_others_future_if_coop"],
                                        "expected_others_future_if_defect": dec["expected_others_future_if_defect"],
                                        "multiplier": multiplier,
                                        "horizon_type": horizon,
                                    }
                                )

                            f_csv.flush()
                            pbar.set_postfix(
                                mode=mode[:12],
                                variant=variant.key[:10],
                                r=f"{round_idx}/{num_rounds}",
                            )
                            pbar.update(1)
    finally:
        if api_client is not None:
            try:
                api_client.close()
            except Exception:  # noqa: BLE001
                pass

    return pd.read_csv(output_csv, encoding="utf-8-sig")


# =========================
# 6. 可视化与指标统计
# =========================


def configure_matplotlib_fonts() -> None:
    """自动选择可用的中文字体，避免图表中出现方块乱码。"""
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


def compute_steady_state_metrics(
    df: pd.DataFrame,
    modes_order: Sequence[str],
    steady_start: int = STEADY_START_ROUND,
) -> pd.DataFrame:
    """计算所选模式下跨 5 组同义 Prompt 的稳态合作率均值、标准差 σ_coop、极差与社会福利。"""
    max_round = int(df["round"].max())
    actual_start = min(steady_start, max_round)
    steady_df = df[df["round"] >= actual_start]

    per_variant = (
        steady_df.groupby(["mode", "prompt_variant"], as_index=False)
        .agg(
            steady_coop_rate=("cooperation_rate", "mean"),
            steady_agent_payoff=("payoff", "mean"),
        )
    )

    rows = []
    for mode in modes_order:
        sub = per_variant[per_variant["mode"] == mode]
        if sub.empty:
            continue
        coop = sub["steady_coop_rate"]
        rows.append(
            {
                "mode": mode,
                "steady_window": f"R{actual_start}-R{max_round}",
                "mean_coop_rate": float(coop.mean()),
                "sigma_coop": float(coop.std(ddof=1)) if len(coop) > 1 else 0.0,
                "range_coop": float(coop.max() - coop.min()),
                "mean_social_welfare": float(sub["steady_agent_payoff"].mean() * NUM_AGENTS),
            }
        )
    return pd.DataFrame(rows)


def generate_comparison_plot(
    df: pd.DataFrame,
    output_plot: Path,
    *,
    selected_modes: Sequence[str],
    multiplier: float,
    horizon: str,
    mock: bool,
) -> pd.DataFrame:
    """生成 comparison.png 双子图（兼容 2~5 种模式）。"""
    configure_matplotlib_fonts()

    metrics_df = compute_steady_state_metrics(df, modes_order=selected_modes)
    round_curve = (
        df.groupby(["mode", "prompt_variant", "round"], as_index=False)["cooperation_rate"]
        .mean()
    )

    mode_colors = {
        "baseline_nl": "#d95f02",
        "numeric_memory_only": "#7570b3",
        "utility_head_nl_memory": "#e7298a",
        "decoupled_utility": "#1b9e77",
        "decoupled_long_horizon": "#2563eb",
    }
    mode_markers = {
        "baseline_nl": "o",
        "numeric_memory_only": "^",
        "utility_head_nl_memory": "v",
        "decoupled_utility": "s",
        "decoupled_long_horizon": "D",
    }

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    max_round = int(df["round"].max())
    steady_start = min(STEADY_START_ROUND, max_round)

    # 左图：各模式均值曲线 + 跨 5 组同义 Prompt 的 [min, max] 波动阴影带（若仅2模式则同时绘制单条细线）
    for mode in selected_modes:
        color = mode_colors.get(mode, "#333333")
        marker = mode_markers.get(mode, "o")
        sub_m = round_curve[round_curve["mode"] == mode]
        stats_r = (
            sub_m.groupby("round", as_index=False)["cooperation_rate"]
            .agg(["mean", "min", "max"])
            .reset_index()
            .sort_values("round")
        )
        ax_left.fill_between(
            stats_r["round"],
            stats_r["min"],
            stats_r["max"],
            color=color,
            alpha=0.14,
        )
        ax_left.plot(
            stats_r["round"],
            stats_r["mean"],
            color=color,
            marker=marker,
            linewidth=2.3,
            markersize=6,
            label=f"{MODE_LABELS_ZH.get(mode, mode)} (均值±极差带)",
        )
        if len(selected_modes) <= 3:
            for variant in PROMPT_VARIANTS:
                sv = sub_m[sub_m["prompt_variant"] == variant.key].sort_values("round")
                ax_left.plot(
                    sv["round"],
                    sv["cooperation_rate"],
                    color=color,
                    linestyle="--",
                    linewidth=0.95,
                    alpha=0.45,
                )

    ax_left.axvspan(
        steady_start - 0.3,
        max_round + 0.3,
        color="#e5e7eb",
        alpha=0.35,
        label=f"稳态窗口 (第 {steady_start}-{max_round} 轮)",
    )
    ax_left.set_title("各模式下 5 组同义 Prompt 合作率演化对比（实线=均值，阴影=极差带）", fontsize=11.8, fontweight="bold")
    ax_left.set_xlabel("博弈轮次 (Round)", fontsize=11)
    ax_left.set_ylabel("平均合作率 (Contribution / E)", fontsize=11)
    ax_left.set_xticks(range(1, max_round + 1))
    ax_left.set_ylim(-0.03, 1.05)
    ax_left.grid(True, linestyle=":", alpha=0.55)
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        fontsize=8.3,
        ncol=2,
        framealpha=0.95,
    )

    # 右图：各模式跨同义 Prompt 稳态标准差 σ_coop 与极差分组柱状图
    n_modes = len(metrics_df)
    x_pos = [0.0, 1.0]
    total_w = 0.72
    bar_w = total_w / max(1, n_modes)

    y_peak = 0.1
    for i, row in metrics_df.iterrows():
        mode = row["mode"]
        color = mode_colors.get(mode, "#555555")
        offset = -total_w / 2 + (i + 0.5) * bar_w
        vals = [row["sigma_coop"], row["range_coop"]]
        y_peak = max(y_peak, max(vals))
        bars = ax_right.bar(
            [x + offset for x in x_pos],
            vals,
            width=bar_w * 0.92,
            color=color,
            alpha=0.9,
            edgecolor="#222222",
            linewidth=0.7,
            label=mode,
        )
        for bar in bars:
            h = bar.get_height()
            ax_right.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax_right.set_ylim(0, y_peak * 1.28)
    ax_right.set_xticks(x_pos)
    ax_right.set_xticklabels(
        [r"稳态标准差 ($\sigma_{\mathrm{coop}}$)", r"稳态极差 ($\max - \min$)"],
        fontsize=11,
    )
    ax_right.set_ylabel("跨同义 Prompt 离散度", fontsize=11)
    ax_right.set_title(f"跨同义 Prompt 稳态敏感性对比（第 {steady_start}-{max_round} 轮）", fontsize=11.8, fontweight="bold")
    ax_right.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax_right.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    horizon_tag = "固定10轮" if horizon == "fixed" else f"随机终止δ={_fmt_num(CONTINUATION_PROB)}"
    suptitle_suffix = " [MOCK 校验]" if mock else " [真实 API]"
    fig.suptitle(
        f"多智能体公共物品博弈表征解耦实验（N={NUM_AGENTS}, E={ENDOWMENT}, M={_fmt_num(multiplier)}, {horizon_tag}）{suptitle_suffix}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)

    return metrics_df


# =========================
# 7. CLI 入口
# =========================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="多智能体公共物品博弈表征解耦 API 仿真实验脚本（含 2×2 消融与长视距解耦）"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="启用离线模拟模式（无需 API Key，秒级跑通全流程校验）",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default=",".join(DEFAULT_MODES),
        help=(
            "逗号分隔的实验模式列表，或填 all 运行全部 5 种模式。"
            f"可选：{','.join(ALL_MODES)}（默认：{','.join(DEFAULT_MODES)}）"
        ),
    )
    parser.add_argument(
        "--multiplier",
        type=float,
        default=DEFAULT_MULTIPLIER,
        help=f"公共池乘数 M（默认 {DEFAULT_MULTIPLIER}；高合作激励实验建议 2.4）",
    )
    parser.add_argument(
        "--horizon",
        type=str,
        choices=("fixed", "indefinite"),
        default="fixed",
        help="博弈视距设定：fixed（固定总轮数）或 indefinite（随机终止 δ=0.9，打破逆向归纳）",
    )
    parser.add_argument(
        "--continuation-prob",
        type=float,
        default=CONTINUATION_PROB,
        help=f"indefinite 模式下的单轮继续概率 δ（默认 {CONTINUATION_PROB}）",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=NUM_ROUNDS,
        help=f"每组实验实际运行轮数（默认 {NUM_ROUNDS}）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子（主要用于 --mock 模式可复现，默认 42）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="真实 API 模式下的采样温度（默认 0.7）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从已有 CSV 断点续跑未完成的轮次",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="真实 API 模式下若输出 CSV 已存在，允许从头覆盖写入",
    )
    parser.add_argument(
        "--use-proxy",
        action="store_true",
        help="允许使用系统/环境变量 HTTP 代理（默认关闭，国内直连更稳定）",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=NUM_AGENTS,
        help=f"每轮并发请求数（1~{NUM_AGENTS}，默认 {NUM_AGENTS}）",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=MAX_RETRIES,
        help=f"单个智能体失败时的最大指数退避重试次数（默认 {MAX_RETRIES}）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help=f"单次 API 请求超时时间（秒，默认 {DEFAULT_TIMEOUT_SEC:.0f}）",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results.csv"),
        help="结果 CSV 输出路径（默认 results.csv）",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=Path("comparison.png"),
        help="对比图输出路径（默认 comparison.png）",
    )
    return parser.parse_args()


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    load_dotenv_file(Path.cwd() / ".env")
    load_dotenv_file(script_dir / ".env")

    args = parse_args()
    if args.rounds < 1:
        raise ValueError("--rounds 必须为正整数")
    if not (1.0 < args.multiplier < NUM_AGENTS):
        raise ValueError(f"--multiplier 应满足 1 < M < {NUM_AGENTS} 以保持公共物品博弈社会困境结构")
    if not (0.1 <= args.continuation_prob < 1.0):
        raise ValueError("--continuation-prob 应在 [0.1, 1.0) 范围内")

    selected_modes = parse_modes_arg(args.modes)

    df = run_experiment(
        mock=args.mock,
        output_csv=args.output_csv,
        selected_modes=selected_modes,
        num_rounds=args.rounds,
        multiplier=args.multiplier,
        horizon=args.horizon,
        continuation_prob=args.continuation_prob,
        seed=args.seed,
        temperature=args.temperature,
        resume=args.resume,
        overwrite=args.overwrite,
        use_proxy=args.use_proxy,
        max_workers=args.max_workers,
        max_retries=args.max_retries,
        timeout_sec=args.timeout,
    )
    metrics_df = generate_comparison_plot(
        df,
        output_plot=args.output_plot,
        selected_modes=selected_modes,
        multiplier=args.multiplier,
        horizon=args.horizon,
        mock=args.mock,
    )

    print("\n=== 实验完成：跨同义 Prompt 稳态合作率统计 ===")
    print(metrics_df.to_string(index=False))
    print(f"\n结果数据已实时保存至: {args.output_csv.resolve()}")
    print(f"对比图表已生成至:     {args.output_plot.resolve()}")


if __name__ == "__main__":
    main()
