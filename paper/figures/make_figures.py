# -*- coding: utf-8 -*-
"""生成论文中的英文图（FiNER 结果、AppWorld 结果、RV-ACE 预登记检验）。

用法：
    python -I make_figures.py --results <仓库 results 目录> --out <输出目录> [--preview <PNG 预览目录>]

只读取 results/ 下的 CSV/JSON（含 results/rv_ace/），不调用任何模型。所有数字在绘图前与论文表格中的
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
    "rv_ace": "#1baf7a",  # 分类色 3：青绿（对白底不足 3:1，论文中由表 tab:rv-ci 提供数值）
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


# 与论文表 tab:rv-finer 对账：准确率（%），(test, test_ext, pooled)
RV_EXPECTED_ACCURACY = {
    "rv_ace": (62.0, 69.5, 66.9), "rv_no_regression": (65.0, 73.3, 70.4),
    "rv_no_retry": (58.0, 66.3, 63.4), "rv_no_filter": (62.0, 70.6, 67.6),
    "rv_random": (61.0, 66.3, 64.5), "baseline": (34.0, 47.6, 42.9), "ace": (60.0, 69.0, 65.9),
    "mce": (58.0, 64.2, 62.0), "ace_no_reflection": (66.0, 72.7, 70.4),
    "ace_rewrite": (57.0, 59.4, 58.5), "mce_fixed_skill": (58.0, 64.2, 62.0),
}
# 与论文表 tab:rv-ci 对账：(reference, candidate) -> 每个划分的 (Δ, 下界, 上界)，单位 pp
RV_EXPECTED_DIFFS = {
    ("ace", "rv_ace"): [(2.0, -7.0, 11.0), (0.5, -5.3, 6.4), (1.0, -3.8, 5.9)],
    ("rv_random", "rv_ace"): [(1.0, -5.0, 8.0), (3.2, -2.1, 8.6), (2.4, -1.7, 6.6)],
    ("rv_no_regression", "rv_ace"): [(-3.0, -9.0, 3.0), (-3.7, -9.1, 1.1), (-3.5, -7.3, 0.3)],
    ("rv_no_retry", "rv_ace"): [(4.0, -1.0, 10.0), (3.2, -1.1, 7.5), (3.5, 0.0, 7.0)],
    ("rv_no_filter", "rv_ace"): [(0.0, -5.0, 6.0), (-1.1, -5.3, 3.2), (-0.7, -4.2, 2.4)],
    ("mce", "rv_ace"): [(4.0, -3.0, 11.0), (5.3, 0.5, 10.2), (4.9, 1.0, 8.7)],
    ("baseline", "rv_ace"): [(28.0, 17.0, 39.0), (21.9, 15.0, 28.9), (24.0, 18.1, 30.0)],
    ("baseline", "ace"): [(26.0, 16.0, 37.0), (21.4, 13.9, 28.9), (23.0, 16.4, 29.3)],
    ("baseline", "mce"): [(24.0, 14.0, 34.0), (16.6, 10.2, 23.5), (19.2, 13.2, 24.7)],
    ("ace", "mce"): [(-2.0, -11.0, 7.0), (-4.8, -11.2, 1.6), (-3.8, -9.4, 1.4)],
    ("ace", "ace_no_reflection"): [(6.0, -2.0, 14.0), (3.7, -1.6, 9.1), (4.5, 0.0, 9.1)],
    ("ace", "ace_rewrite"): [(-3.0, -12.0, 5.0), (-9.6, -15.5, -3.7), (-7.3, -12.2, -2.4)],
}
# 与论文表 tab:rv-appworld 对账：split -> (TGC, SGC, 超时, ΔTGC, ΔTGC 区间, ΔSGC, ΔSGC 区间)
RV_EXPECTED_APPWORLD = {
    "test_normal": (34.7, 20.0, 10, 6.7, (-2.7, 17.3), 0.0, (-12.0, 12.0)),
    "test_challenge": (8.0, 4.0, 18, -6.7, (-16.0, 0.0), -4.0, (-12.0, 0.0)),
    "combined": (21.3, 12.0, 28, 0.0, (-7.3, 6.7), -2.0, (-10.0, 4.0)),
}
RV_SPLITS = ("test", "test_ext", "combined")


def _close(a, b):
    # b 是 a 保留一位小数的正确写法，当且仅当二者相差不超过 0.05（-0.0 与 0.0 视为相同）
    return abs(a - b) <= 0.05 + 1e-9


def load_rv(results):
    """读取 RV-ACE 预登记研究的分析结果，并与论文中的三张 RV-ACE 表逐项对账。"""
    with io.open(os.path.join(results, "rv_ace", "finer", "analysis.json"), encoding="utf-8") as f:
        finer = json.load(f)
    for arm, values in RV_EXPECTED_ACCURACY.items():
        got = [100 * finer["accuracy"][arm][s]["accuracy"] for s in RV_SPLITS]
        assert all(_close(g, v) for g, v in zip(got, values)), (arm, got, values)
    diffs = {}
    for row in finer["comparisons"]:
        key = (row["reference"], row["candidate"])
        if key in RV_EXPECTED_DIFFS:
            diffs[key, row["split"]] = (row["delta_pp"], row["ci_low_pp"], row["ci_high_pp"])
    for key, rows in RV_EXPECTED_DIFFS.items():
        for split, expected in zip(RV_SPLITS, rows):
            got = diffs[key, split]
            assert all(_close(g, e) for g, e in zip(got, expected)), (key, split, got, expected)

    with io.open(os.path.join(results, "rv_ace", "appworld", "analysis.json"), encoding="utf-8") as f:
        appworld = json.load(f)
    for split, (tgc, sgc, to, dt, dt_ci, ds, ds_ci) in RV_EXPECTED_APPWORLD.items():
        m = appworld["metrics"][split]["rv_ace"]
        assert _close(m["TGC"], tgc) and _close(m["SGC"], sgc) and m["timeouts"] == to, (split, m)
        row = next(r for r in appworld["comparisons"]
                   if (r["reference"], r["candidate"], r["split"]) == ("ace", "rv_ace", split))
        # 区间字段是两个列表（先 TGC 后 SGC），按出现顺序读取，避免依赖字段名
        tgc_ci, sgc_ci = [v for v in row.values() if isinstance(v, list)]
        assert _close(row["tgc_diff_pp"], dt) and all(_close(a, b) for a, b in zip(tgc_ci, dt_ci)), (split, row)
        assert _close(row["sgc_diff_pp"], ds) and all(_close(a, b) for a, b in zip(sgc_ci, ds_ci)), (split, row)
    return diffs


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


# ---------- 图 3：RV-ACE 预登记检验（FiNER） ----------
def figure_rv(diffs, out, preview):
    """三个小多图（官方 test / test_ext / 合并），每行一个 RV-ACE − 参照 的配对差值与 95% 区间。

    单一系列（RV-ACE），不需要图例；每个数值都在论文表 tab:rv-ci 中，作为该图的表格视图。
    """
    from matplotlib.transforms import blended_transform_factory

    groups = [
        ("Registered hypotheses", [(("ace", "rv_ace"), "H1: vs ACE"),
                                   (("rv_random", "rv_ace"), "H2: vs matched random")]),
        (f"Ablations: RV-ACE {MINUS} arm without", [(("rv_no_regression", "rv_ace"), "Regression check"),
                                                     (("rv_no_retry", "rv_ace"), "Curator retry"),
                                                     (("rv_no_filter", "rv_ace"), "Anti-memorisation filter")]),
        ("Context", [(("mce", "rv_ace"), "vs MCE")]),
    ]
    # 自上而下排布：组内行距 1，组间多留 0.6 给组标题
    rows, headers, y = [], [], 0.0
    for header, members in groups:
        headers.append((header, y + 0.78))
        for key, label in members:
            rows.append((y, key, label))
            y -= 1.0
        y -= 0.6
    y_min = rows[-1][0] - 0.6

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True,
                             gridspec_kw=dict(wspace=0.10, left=0.215, right=0.985,
                                              top=0.86, bottom=0.14))
    panels = [("test", "(a) Official test, 100 items"),
              ("test_ext", "(b) test_ext, 187 items"),
              ("combined", "(c) Pooled, 287 items")]
    color = COLOR["rv_ace"]
    for ax, (split, title) in zip(axes, panels):
        ax.set_xlim(-12, 12)
        ax.set_ylim(y_min, headers[0][1] + 0.45)
        style_axes(ax, "x")
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xticklabels([f"{MINUS}10", f"{MINUS}5", "0", "+5", "+10 pp"])
        ax.axvline(0, color=INK_MUTED, linewidth=0.7, zorder=1)
        for yy, key, _ in rows:
            d, lo, hi = diffs[key, split]
            ax.plot([lo, hi], [yy, yy], color=color, linewidth=1.3, solid_capstyle="round", zorder=2)
            ax.plot([d], [yy], marker="o", markersize=5, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
        ax.set_title(title, loc="left", color=INK_PRIMARY, pad=5)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
    axes[0].set_yticks([r[0] for r in rows])
    axes[0].set_yticklabels([r[2] for r in rows], color=INK_SECONDARY)
    # 组标题放在左侧标签区，与数据区分开
    trans = blended_transform_factory(fig.transFigure, axes[0].transData)
    for header, hy in headers:
        fig.text(0.012, hy, header, transform=trans, ha="left", va="center",
                 color=INK_MUTED, fontsize=6.8)
    save(fig, "rv_ace_results", out, preview)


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
    rv_diffs = load_rv(a.results)
    figure_finer(scores, diffs, a.out, a.preview)
    figure_appworld(tgc, sgc, timeouts, a.out, a.preview)
    figure_rv(rv_diffs, a.out, a.preview)
    print("ok")


if __name__ == "__main__":
    main()
