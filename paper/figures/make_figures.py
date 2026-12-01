# -*- coding: utf-8 -*-
"""生成论文中的英文图（FiNER 结果、AppWorld 结果）。

用法：
    python -I make_figures.py --results <仓库 results 目录> --out <输出目录> [--preview <PNG 预览目录>]

只读取 results/ 下的 CSV/JSON，不调用任何模型。所有数字在绘图前与论文表格中的
数值逐一断言比对，数据或口径变化时脚本会直接报错而不是静默出图。
"""
import argparse
import csv
import io
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

# ---------- 视觉参数（dataviz 参考调色板，白色纸面） ----------
SURFACE = "#ffffff"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
COLOR = {
    "baseline": "#898781",  # 对照组：中性灰
    "ace": "#2a78d6",  # 分类色 1：蓝
    "mce": "#eb6834",  # 分类色 2：橙
}
MINUS = "−"
DAGGER = "†"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,  # 嵌入 TrueType，避免 Type 3 字体
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


# ---------- 数据读取 ----------
def read_csv(path):
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_finer(results):
    scores = {r["method"]: 100 * float(r["supplemental_score"])
              for r in read_csv(os.path.join(results, "finer", "scores.csv"))
              if r["dataset"] == "finer"}
    pairs = [r for r in read_csv(os.path.join(results, "finer", "paired_comparisons.csv"))
             if r["dataset"] == "finer"]

    def diff(candidate, reference):
        """返回 candidate − reference 的差值与区间（CSV 中 delta = candidate − reference）。"""
        for r in pairs:
            d, lo, hi = float(r["delta_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"])
            if (r["candidate"], r["reference"]) == (candidate, reference):
                return round(d, 6), round(lo, 6), round(hi, 6)
            if (r["candidate"], r["reference"]) == (reference, candidate):
                return round(-d, 6), round(-hi, 6), round(-lo, 6)
        raise KeyError((candidate, reference))

    diffs = {
        "ace-baseline": diff("ace", "baseline"),
        "mce-baseline": diff("mce", "baseline"),
        "ace_no_reflection-ace": diff("ace_no_reflection", "ace"),
        "ace_rewrite-ace": diff("ace_rewrite", "ace"),
        "mce_fixed_skill-mce": diff("mce_fixed_skill", "mce"),
    }
    # 与论文表 tab:finer-results / tab:ablation 对账
    expected_scores = {"baseline": 34, "ace": 60, "mce": 58, "ace_no_reflection": 66,
                       "ace_rewrite": 57, "mce_fixed_skill": 58}
    for k, v in expected_scores.items():
        assert abs(scores[k] - v) < 1e-9, (k, scores[k], v)
    expected_diffs = {"ace-baseline": (26, 16, 37), "mce-baseline": (24, 14, 34),
                      "ace_no_reflection-ace": (6, -2, 14), "ace_rewrite-ace": (-3, -12, 5),
                      "mce_fixed_skill-mce": (0, 0, 0)}
    for k, v in expected_diffs.items():
        assert all(abs(a - b) < 1e-6 for a, b in zip(diffs[k], v)), (k, diffs[k], v)
    return scores, diffs


def load_appworld(results):
    rows = read_csv(os.path.join(results, "appworld", "paired_test_tasks.csv"))
    methods = ("baseline", "ace", "mce")
    splits = ("test_normal", "test_challenge")
    tgc, sgc, timeouts = {}, {}, {}
    for m in methods:
        for s in splits + ("combined",):
            sub = [r for r in rows if s == "combined" or r["split"] == s]
            tgc[m, s] = 100 * sum(int(r[m + "_score"]) for r in sub) / len(sub)
            scen = defaultdict(list)
            for r in sub:
                # task_id 形如 3d9a636_1：下划线前为场景 ID，每个场景 3 题
                scen[(r["split"], r["task_id"].rsplit("_", 1)[0])].append(int(r[m + "_score"]))
            assert all(len(v) == 3 for v in scen.values())
            sgc[m, s] = 100 * sum(all(v) for v in scen.values()) / len(scen)
            timeouts[m, s] = sum(int(r[m + "_steps"]) >= 40 for r in sub)

    # 与官方汇总 final_summary.json 对账
    with io.open(os.path.join(results, "appworld", "final_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    for m in methods:
        for s in splits:
            ref = summary["stage2_test"][m][s]
            assert abs(tgc[m, s] - ref["TGC_percent"]) < 0.06, (m, s, tgc[m, s], ref)
            assert abs(sgc[m, s] - ref["SGC_percent"]) < 0.06, (m, s, sgc[m, s], ref)
        ref = summary["stage2_combined_150"][m]
        assert abs(tgc[m, "combined"] - ref["TGC_percent"]) < 1e-6
        assert abs(sgc[m, "combined"] - ref["SGC_percent"]) < 1e-6
    # 与论文表 tab:appworld-results 的超时列对账
    expected_to = {("baseline", "test_normal"): 20, ("baseline", "test_challenge"): 22,
                   ("ace", "test_normal"): 12, ("ace", "test_challenge"): 19,
                   ("mce", "test_normal"): 20, ("mce", "test_challenge"): 27}
    for k, v in expected_to.items():
        assert timeouts[k] == v, (k, timeouts[k], v)
    return tgc, sgc, timeouts


# ---------- 绘图辅助 ----------
def style_axes(ax, grid_axis):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(length=0, colors=INK_SECONDARY, pad=3)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)


def rounded_bar(ax, x, width, height, color, radius_pt=1.6):
    """柱顶 1.6pt 圆角、底部保持直角（直接立在基线上）。须在坐标范围固定后调用。"""
    fig = ax.figure
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_per_pt = (x1 - x0) / (bbox.width * 72)
    y_per_pt = (y1 - y0) / (bbox.height * 72)
    r = min(radius_pt * x_per_pt, width / 2)
    if height <= 0:
        return
    aspect = y_per_pt / x_per_pt
    r_eff = min(r, height / aspect / 2)
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, height,
                                boxstyle=f"round,pad=0,rounding_size={r_eff}",
                                mutation_aspect=aspect, facecolor=color, edgecolor="none",
                                linewidth=0))
    # 用直角矩形盖住底部两个圆角
    ax.add_patch(Rectangle((x - width / 2, 0), width, min(height, r_eff * aspect),
                           facecolor=color, edgecolor="none", linewidth=0))


def legend_handles(keys, labels):
    return [plt.Line2D([0], [0], marker="s", linestyle="none", markersize=6,
                       markerfacecolor=COLOR[k], markeredgecolor="none") for k in keys], labels


def fmt_signed(v):
    v = int(round(v))
    return ("+" if v > 0 else (MINUS if v < 0 else "")) + str(abs(v))


def fmt_num(v):
    v = int(round(v))
    return (MINUS if v < 0 else "") + str(abs(v))


def fmt_ci(lo, hi):
    return f"[{fmt_num(lo)}, {fmt_num(hi)}]"


# ---------- 图 1：FiNER ----------
def figure_finer(scores, diffs, out, preview):
    fig = plt.figure(figsize=(7.0, 2.35))
    # 右侧留出约 0.85in 放数值列，避免文字压在区间线上
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.42,
                          left=0.055, right=0.875, top=0.80, bottom=0.17)

    # (a) 测试准确率
    ax = fig.add_subplot(gs[0, 0])
    conds = [("baseline", "Baseline", "baseline"),
             ("ace", "ACE", "ace"),
             ("ace_no_reflection", f"No\nrefl.{DAGGER}", "ace"),
             ("ace_rewrite", "Whole\nrewrite", "ace"),
             ("mce", "MCE", "mce"),
             ("mce_fixed_skill", "Fixed\nskill", "mce")]
    xs = [0, 1.15, 2.15, 3.15, 4.3, 5.3]  # 按方法族分组留空
    ax.set_xlim(-0.6, 5.9)
    ax.set_ylim(0, 80)
    style_axes(ax, "y")
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0", "20", "40", "60", "80%"])
    for x, (key, _, fam) in zip(xs, conds):
        rounded_bar(ax, x, 0.5, scores[key], COLOR[fam])
        ax.text(x, scores[key] + 1.8, f"{scores[key]:.0f}", ha="center", va="bottom",
                color=INK_PRIMARY, fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([c[1] for c in conds], color=INK_SECONDARY)
    ax.set_title("(a) Test accuracy, 100 items", loc="left", color=INK_PRIMARY, pad=6)

    # (b) 配对差值与 95% 区间
    bx = fig.add_subplot(gs[0, 1])
    rows = [("ace-baseline", f"ACE {MINUS} Baseline", "ace"),
            ("mce-baseline", f"MCE {MINUS} Baseline", "mce"),
            None,
            ("ace_no_reflection-ace", f"No reflection{DAGGER} {MINUS} ACE", "ace"),
            ("ace_rewrite-ace", f"Whole rewrite {MINUS} ACE", "ace"),
            ("mce_fixed_skill-mce", f"Fixed skill {MINUS} MCE", "mce")]
    ys = [4.6, 3.8, None, 2.0, 1.2, 0.4]
    bx.set_xlim(-16, 42)
    bx.set_ylim(-0.1, 5.4)
    style_axes(bx, "x")
    bx.set_xticks([-10, 0, 10, 20, 30, 40])
    bx.set_xticklabels([f"{MINUS}10", "0", "+10", "+20", "+30", "+40 pp"])
    bx.axvline(0, color=INK_MUTED, linewidth=0.7, zorder=1)
    labels, label_y = [], []
    for y, row in zip(ys, rows):
        if row is None:
            continue
        key, label, fam = row
        d, lo, hi = diffs[key]
        if hi > lo:
            bx.plot([lo, hi], [y, y], color=COLOR[fam], linewidth=1.2,
                    solid_capstyle="round", zorder=2)
        bx.plot([d], [y], marker="o", markersize=5, color=COLOR[fam],
                markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
        text = "0 (identical)" if (d, lo, hi) == (0, 0, 0) else f"{fmt_signed(d)}  {fmt_ci(lo, hi)}"
        # 数值列放在坐标区右侧（轴坐标 x>1），与图形区完全分开
        bx.text(1.03, y, text, transform=bx.get_yaxis_transform(), ha="left", va="center",
                color=INK_SECONDARY, fontsize=6.8, clip_on=False)
        labels.append(label)
        label_y.append(y)
    bx.set_yticks(label_y)
    bx.set_yticklabels(labels, color=INK_SECONDARY)
    trans = bx.get_yaxis_transform()
    bx.text(1.03, 5.05, "Δ  [95% CI]", transform=trans, ha="left", va="bottom",
            color=INK_MUTED, fontsize=6.8, clip_on=False)
    bx.text(0.0, 5.05, "vs. baseline", transform=trans, ha="left", va="bottom",
            color=INK_MUTED, fontsize=6.8)
    bx.text(0.0, 2.45, "ablation vs. complete system", transform=trans, ha="left",
            va="bottom", color=INK_MUTED, fontsize=6.8)
    bx.set_title("(b) Paired difference, 95% bootstrap CI", loc="left", color=INK_PRIMARY, pad=8)

    handles, names = legend_handles(["baseline", "ace", "mce"],
                                    ["Baseline", "ACE family", "MCE family"])
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.045, 1.0), ncol=3,
               frameon=False, handletextpad=0.3, columnspacing=1.2, labelcolor=INK_SECONDARY)
    save(fig, "finer_results", out, preview)


# ---------- 图 2：AppWorld ----------
def figure_appworld(tgc, sgc, timeouts, out, preview):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0),
                             gridspec_kw=dict(wspace=0.28, left=0.045, right=0.99,
                                              top=0.77, bottom=0.14))
    groups = [("test_normal", "Normal"), ("test_challenge", "Challenge"), ("combined", "Combined")]
    methods = ["baseline", "ace", "mce"]
    panels = [(tgc, "(a) Task goal completion (TGC)", [0, 10, 20, 30, 40], "%"),
              (sgc, "(b) Scenario goal completion (SGC)", [0, 10, 20, 30, 40], "%"),
              (timeouts, "(c) Tasks hitting the 40-step cap", [0, 10, 20, 30, 40, 50], "")]
    width, step = 0.24, 0.27
    for ax, (data, title, ticks, unit) in zip(axes, panels):
        ax.set_xlim(-0.55, len(groups) - 0.45)
        ax.set_ylim(0, ticks[-1])
        style_axes(ax, "y")
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks[:-1]] + [f"{ticks[-1]}{unit}"])
        for gi, (split, _) in enumerate(groups):
            for mi, m in enumerate(methods):
                key = (m, split)
                value = data[key] if split != "combined" or data is not timeouts else \
                    data[m, "test_normal"] + data[m, "test_challenge"]
                x = gi + (mi - 1) * step
                rounded_bar(ax, x, width, value, COLOR[m])
                if value == 0:
                    # 零值画不出柱子，标出 0，避免被误读为缺失
                    ax.text(x, ticks[-1] * 0.015, "0", ha="center", va="bottom",
                            color=INK_SECONDARY, fontsize=6.8)
        ax.set_xticks(range(len(groups)))
        labels = [g[1] for g in groups]
        if data is timeouts:
            labels[-1] = "Total"
        ax.set_xticklabels(labels, color=INK_SECONDARY)
        ax.set_title(title, loc="left", color=INK_PRIMARY, pad=6)

    handles, names = legend_handles(methods, ["Baseline (ReAct)", "ACE", "MCE"])
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.035, 1.0), ncol=3,
               frameon=False, handletextpad=0.3, columnspacing=1.2, labelcolor=INK_SECONDARY)
    save(fig, "appworld_results", out, preview)


def save(fig, name, out, preview):
    fig.savefig(os.path.join(out, name + ".pdf"))
    if preview:
        fig.savefig(os.path.join(preview, name + ".png"), dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--preview")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
    scores, diffs = load_finer(a.results)
    tgc, sgc, timeouts = load_appworld(a.results)
    figure_finer(scores, diffs, a.out, a.preview)
    figure_appworld(tgc, sgc, timeouts, a.out, a.preview)
    print("ok")


if __name__ == "__main__":
    main()
