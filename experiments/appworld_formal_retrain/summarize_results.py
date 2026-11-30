"""Aggregate Stage 1 + Stage 2 results, paired comparisons, bootstrap CIs, and cost."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "plan.json").read_text(encoding="utf-8"))
RUNS_DIR = BASE / "runs"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scenario_bootstrap_ci(scores_a: dict[str, float], scores_b: dict[str, float],
                          task_ids: list[str], *, n_boot: int = 20000, seed: int = 20261123) -> dict:
    groups: dict[str, list[str]] = {}
    for tid in task_ids:
        groups.setdefault(tid.rsplit("_", 1)[0], []).append(tid)
    scen_keys = sorted(groups)
    n_scen = len(scen_keys)
    # Precompute per-scenario TGC/SGC diffs (B - A)
    tgc_diffs = []
    sgc_diffs = []
    for key in scen_keys:
        tids = groups[key]
        t_a = sum(scores_a[t] for t in tids) / len(tids) * 100.0
        t_b = sum(scores_b[t] for t in tids) / len(tids) * 100.0
        s_a = 100.0 if all(scores_a[t] > 0.5 for t in tids) else 0.0
        s_b = 100.0 if all(scores_b[t] > 0.5 for t in tids) else 0.0
        tgc_diffs.append(t_b - t_a)
        sgc_diffs.append(s_b - s_a)

    rng = random.Random(seed)
    tgc_samples = []
    sgc_samples = []
    for _ in range(n_boot):
        idx = [rng.randrange(n_scen) for _ in range(n_scen)]
        tgc_samples.append(sum(tgc_diffs[i] for i in idx) / n_scen)
        sgc_samples.append(sum(sgc_diffs[i] for i in idx) / n_scen)
    tgc_samples.sort()
    sgc_samples.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    improved = [t for t in task_ids if scores_b[t] > scores_a[t]]
    regressed = [t for t in task_ids if scores_b[t] < scores_a[t]]
    return {
        "improved": len(improved),
        "regressed": len(regressed),
        "net_tasks": len(improved) - len(regressed),
        "tgc_diff_pp": sum(tgc_diffs) / n_scen,
        "tgc_95ci_pp": [tgc_samples[lo], tgc_samples[hi]],
        "sgc_diff_pp": sum(sgc_diffs) / n_scen,
        "sgc_95ci_pp": [sgc_samples[lo], sgc_samples[hi]],
        "improved_task_ids": improved,
        "regressed_task_ids": regressed,
    }


def ledger_totals(ledger: dict | None) -> tuple[int, int]:
    if not ledger:
        return 0, 0
    reqs = int(ledger.get("requests", 0))
    toks = int((ledger.get("token_usage") or {}).get("total_tokens") or 0)
    return reqs, toks


def main() -> None:
    arms = PLAN["arms"]
    splits = ("test_normal", "test_challenge")

    stage1 = {}
    stage2 = {arm: {} for arm in arms}
    score_maps: dict[str, dict[str, dict[str, float]]] = {sp: {} for sp in splits}
    step_maps: dict[str, dict[str, dict[str, int]]] = {sp: {} for sp in splits}
    total_reqs = 0
    total_tokens = 0

    for arm in arms:
        r1 = read_json(RUNS_DIR / arm / "result.json")
        reqs, toks = ledger_totals(r1.get("ledger_snapshot"))
        total_reqs += reqs
        total_tokens += toks
        stage1[arm] = {
            "val_tgc_percent": r1["score"] * 100.0,
            "best_epoch": r1.get("best_epoch"),
            "best_iteration": r1.get("best_iteration"),
            "bullets": r1.get("bullets"),
            "rendered_bytes": r1.get("rendered_bytes"),
            "files": r1.get("files"),
            "actual_generations": reqs,
            "total_tokens": toks,
        }
        for sp in splits:
            ev = read_json(RUNS_DIR / arm / f"evaluation_{sp}.json")
            s_reqs = 0
            s_toks = 0
            for ldg in ev.get("shard_ledgers", {}).values():
                r, t = ledger_totals(ldg)
                s_reqs += r
                s_toks += t
            total_reqs += s_reqs
            total_tokens += s_toks
            score_maps[sp][arm] = {row["id"]: float(row["score"]) for row in ev["per_example_scores"]}
            step_maps[sp][arm] = {row["id"]: int(row["steps"]) for row in ev["per_example_scores"]}
            stage2[arm][sp] = {
                "tasks": ev["count"],
                "successes": int(sum(1 for row in ev["per_example_scores"] if row["score"] > 0.5)),
                "TGC_percent": ev["metrics"]["task_goal_completion"],
                "SGC_percent": ev["metrics"]["scenario_goal_completion"],
                "total_steps": sum(int(row["steps"]) for row in ev["per_example_scores"]),
                "actual_generations": s_reqs,
                "total_tokens": s_toks,
            }

    # Combined 150-task view per arm
    combined = {}
    all_test_ids = PLAN["test_ids"]["test_normal"] + PLAN["test_ids"]["test_challenge"]
    combined_scores = {}
    for arm in arms:
        combined_scores[arm] = {**score_maps["test_normal"][arm], **score_maps["test_challenge"][arm]}
        ok = int(sum(1 for v in combined_scores[arm].values() if v > 0.5))
        groups = {}
        for tid in all_test_ids:
            groups.setdefault(tid.rsplit("_", 1)[0], []).append(tid)
        scen_ok = sum(1 for tids in groups.values() if all(combined_scores[arm][t] > 0.5 for t in tids))
        combined[arm] = {
            "tasks": len(all_test_ids),
            "successes": ok,
            "TGC_percent": ok / len(all_test_ids) * 100.0,
            "scenarios": len(groups),
            "successful_scenarios": scen_ok,
            "SGC_percent": scen_ok / len(groups) * 100.0,
        }

    comparisons = {}
    for sp in ("test_normal", "test_challenge", "combined_150"):
        comparisons[sp] = {}
        ids = all_test_ids if sp == "combined_150" else PLAN["test_ids"][sp]
        smap = combined_scores if sp == "combined_150" else score_maps[sp]
        for a, b in (("baseline", "ace"), ("baseline", "mce"), ("ace", "mce")):
            comparisons[sp][f"{b}_minus_{a}"] = scenario_bootstrap_ci(smap[a], smap[b], ids)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": PLAN["experiment_id"],
        "stage1_dev_30": stage1,
        "stage2_test": stage2,
        "stage2_combined_150": combined,
        "paired_comparisons": comparisons,
        "total_actual_generations": total_reqs,
        "total_tokens": total_tokens,
        "historical_overlap": PLAN["historical_test_overlap"],
    }
    (BASE / "final_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write paired CSV
    with (BASE / "paired_test_tasks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "task_id", "baseline_score", "ace_score", "mce_score",
                    "baseline_steps", "ace_steps", "mce_steps"])
        for sp in splits:
            for tid in PLAN["test_ids"][sp]:
                w.writerow([
                    sp, tid,
                    int(score_maps[sp]["baseline"][tid]),
                    int(score_maps[sp]["ace"][tid]),
                    int(score_maps[sp]["mce"][tid]),
                    step_maps[sp]["baseline"][tid],
                    step_maps[sp]["ace"][tid],
                    step_maps[sp]["mce"][tid],
                ])

    # Write clean Chinese Markdown report
    md = [
        "# AppWorld 新一轮正式重训与对照评测汇总",
        "",
        f"生成时间（UTC）：`{summary['generated_utc']}`  |  模型：本地冻结 `Qwen3-14B`（BF16 / greedy / non-thinking / 40K）",
        "",
        "## 1. 阶段一：从空库重训与 30 题 Dev 选库结果",
        "",
        "| 方法 | Dev TGC (30题) | 选中轮次 | 产物概览 | 真实生成次数 | 总 Tokens |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for arm in arms:
        s1 = stage1[arm]
        sel = "空库" if arm == "baseline" else (f"epoch {s1['best_epoch']}" if arm == "ace" else f"iter {s1['best_iteration']}")
        art = "empty" if arm == "baseline" else (
            f"{s1['bullets']} bullets / {s1['rendered_bytes']} B" if arm == "ace" else f"{s1['files']}"
        )
        md.append(f"| {arm} | {s1['val_tgc_percent']:.2f}% | {sel} | {art} | {s1['actual_generations']} | {s1['total_tokens']:,} |")

    md += [
        "",
        "## 2. 阶段二：冻结产物测试成绩（Normal 75 题 + Challenge 75 题 = 150 题/方法）",
        "",
        "| 方法 | Normal TGC (75题) | Normal SGC (25场景) | Challenge TGC (75题) | Challenge SGC (25场景) | 合并 TGC (150题) | 合并 SGC (50场景) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        n = stage2[arm]["test_normal"]
        c = stage2[arm]["test_challenge"]
        cb = combined[arm]
        md.append(
            f"| {arm} | {n['TGC_percent']:.2f}% ({n['successes']}/75) | {n['SGC_percent']:.2f}% | "
            f"{c['TGC_percent']:.2f}% ({c['successes']}/75) | {c['SGC_percent']:.2f}% | "
            f"{cb['TGC_percent']:.2f}% ({cb['successes']}/150) | {cb['SGC_percent']:.2f}% ({cb['successful_scenarios']}/50) |"
        )

    md += [
        "",
        "## 3. 配对比较与场景级 Bootstrap 95% 区间（20,000 次重采样）",
        "",
        "| 切分 | 比较 | TGC 差值 (pp) | TGC 95% CI | SGC 差值 (pp) | 改善 / 退步 (净变化) |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for sp in ("test_normal", "test_challenge", "combined_150"):
        for name, c in comparisons[sp].items():
            ci = f"[{c['tgc_95ci_pp'][0]:+.2f}, {c['tgc_95ci_pp'][1]:+.2f}]"
            md.append(
                f"| {sp} | {name} | {c['tgc_diff_pp']:+.2f} | {ci} | {c['sgc_diff_pp']:+.2f} | "
                f"+{c['improved']} / -{c['regressed']} ({c['net_tasks']:+d}) |"
            )

    md += [
        "",
        "## 4. 成本与科学披露",
        f"- 本轮总真实生成次数：**{total_reqs:,}**，总 Tokens：**{total_tokens:,}**（本地无 API 收费，硬件/电费未估算）。",
        f"- 历史重叠披露：本轮 25+25 场景测试集按 `seed=20261123` 抽取，包含历史正式报告中已测过的 3+3=18 题作为前缀（`test_normal` 重叠 {PLAN['historical_test_overlap']['test_normal_overlap_count']} 题，`test_challenge` 重叠 {PLAN['historical_test_overlap']['test_challenge_overlap_count']} 题）；同时这 50 个场景是官方完整 56+139 场景测试集的精确前缀，若后续扩跑全量（选项 A）可直接无缝复用本轮已保存的 450 份 episode 缓存。",
        "- 单训练子集（4 场景 12 题）与单随机种子（seed=42），配对区间反映测试集抽样不确定性，不含换训练种子方差。",
    ]
    (BASE / "FINAL_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Summary written to {BASE / 'FINAL_SUMMARY.md'}")


if __name__ == "__main__":
    main()