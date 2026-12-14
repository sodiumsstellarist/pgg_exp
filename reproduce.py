"""复核公开数据并生成汇报图。请在项目根目录运行。"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import configure_matplotlib_fonts

df = pd.read_csv("data/decisions.csv", encoding="utf-8-sig")
keys = ["mode", "prompt_variant", "round", "agent_id"]
df = df.sort_values(keys)
modes = ["baseline_nl", "decoupled_utility"]
variants = df.prompt_variant.unique()
expected = pd.MultiIndex.from_product([modes, variants, range(1, 11), range(1, 5)])
assert len(variants) == 5 and len(df) == 400
assert expected.difference(pd.MultiIndex.from_frame(df[keys])).empty
c = df.contribution
assert c.isin(range(21)).all()
pool = df.groupby(keys[:3]).contribution.transform("sum")
np.testing.assert_allclose(pool, df.pool_total)
np.testing.assert_allclose(c / 20, df.cooperation_rate)
np.testing.assert_allclose((pool - c) / 3, df.others_avg_contribution, atol=0.00005)
np.testing.assert_allclose(20 - c + 0.4 * pool, df.payoff)
total = df.groupby(["mode", "prompt_variant", "agent_id"]).payoff.cumsum()
np.testing.assert_allclose(total, df.cumulative_payoff)
u = df[df["mode"] == modes[1]]
for field, base in [("expected_payoff_if_cooperate", 8), ("expected_payoff_if_defect", 20)]:
    bad = u[~np.isclose(u[field], base + 1.2 * u.expected_others_avg, atol=0.005)]
    print(field, "与公式不符的记录数", len(bad))
    if not bad.empty:
        print(bad[keys + ["expected_others_avg", field]].to_string(index=False))

configure_matplotlib_fonts()
rates = df.groupby(["round", "mode"]).cooperation_rate.mean() * 100
fig, ax = plt.subplots(figsize=(12, 6.75))
fig.subplots_adjust(left=.095, right=.95, top=.76, bottom=.19)
ink, blue, orange = "#132F44", "#176590", "#C24D18"
fig.text(.064, .876, "单期解耦组从首轮起就没有投入", fontsize=25, weight="bold", color=ink)
fig.text(.066, .804, "每轮平均投入占初始代币的比例    /    每组每轮汇总 5 种提示词 × 4 名智能体", fontsize=13, color="#475F70")
for mode, color, label, marker in zip(modes, [blue, orange], ["自然语言基线", "单期解耦"], ["o", "s"]):
    y = rates.unstack()[mode]
    ax.plot(y.index, y, marker=marker, label=label, lw=3, color=color,
            markersize=11 if mode == modes[0] else 6, markerfacecolor="white" if mode == modes[0] else color)
ax.set(xticks=range(1, 11), xlim=(.7, 10.35), ylim=(-1.7, 22), yticks=range(0, 21, 5))
ax.yaxis.set_major_formatter("{x:.0f}%")
ax.tick_params(length=0, labelsize=12, colors=ink, pad=8)
ax.spines[:].set_visible(False)
ax.grid(axis="y", color="#DAE2E8")
ax.legend(loc="upper right", frameon=False, fontsize=14)
ax.text(7, 3.4, "第 7 轮起，两组均为零", color=ink, fontsize=14)
ax.set_xlabel("轮次", fontsize=12, color=ink)
fig.text(.066, .035, "每人每轮 20 代币，公共池乘数 1.6。每种提示词在各组仅有一局记录。", fontsize=11, color="#475F70")
fig.savefig("figures/cooperation.png", dpi=180)
