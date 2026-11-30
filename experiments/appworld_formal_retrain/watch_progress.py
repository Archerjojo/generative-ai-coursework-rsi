"""Read-only live progress viewer. Press Ctrl+C anytime without affecting background runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "plan.json").read_text(encoding="utf-8"))
STATUS_DIR = BASE / "status"
RUNS_DIR = BASE / "runs"


def read_opt(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt_ledger(ledger: dict | None) -> str:
    if not ledger:
        return "reqs=0, tokens=0"
    reqs = ledger.get("requests", 0)
    toks = (ledger.get("token_usage") or {}).get("total_tokens") or 0
    return f"reqs={reqs}, tokens={toks:,}"


def render() -> str:
    lines: list[str] = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    orch = read_opt(STATUS_DIR / "orchestrator.json") or {}
    lines.append("=" * 84)
    lines.append(f"AppWorld Formal Retrain (Dual-GPU) Progress   |   {now_str}")
    lines.append(f"Orchestrator: stage={orch.get('stage', '-')}  state={orch.get('state', 'not_started')}  pid={orch.get('pid', '-')}")
    if orch.get("error"):
        lines.append(f"  ERROR: {orch.get('error_class')}: {orch.get('error')}")
    lines.append("=" * 84)

    # Stage 1
    lines.append("\n[Stage 1: Train (12 tasks) + Dev Selection (30 tasks) + Freeze]")
    frozen = (BASE / "all_frozen.json").exists()
    lines.append(f"Global Freeze Gate: {'FROZEN (ready for Stage 2)' if frozen else 'OPEN / IN PROGRESS'}")
    for arm in PLAN["arms"]:
        st = read_opt(STATUS_DIR / f"stage1_{arm}.json")
        res = read_opt(RUNS_DIR / arm / "result.json")
        if res and res.get("status") == "complete":
            score = f"{res['score']*100:.2f}%"
            extra = ""
            if arm == "ace":
                extra = f" (best_epoch={res.get('best_epoch')}, {res.get('bullets')} bullets, {res.get('rendered_bytes')} B)"
            elif arm == "mce":
                extra = f" (best_iter={res.get('best_iteration')}, files={res.get('files')})"
            lines.append(f"  {arm:8s} | COMPLETE | dev TGC={score}{extra} | {fmt_ledger(res.get('ledger_snapshot'))}")
        elif st:
            cur = f"{st.get('current_task')} (step {st.get('current_step')}/40)" if st.get("current_task") else "-"
            lines.append(
                f"  {arm:8s} | {st.get('state', '-').upper():8s} | {st.get('gpu', '-')} | "
                f"rollouts={st.get('completed_rollouts', 0)} (train={st.get('completed_train_rollouts', 0)}, val={st.get('completed_val_rollouts', 0)}) | "
                f"cur={cur} | {fmt_ledger(st.get('ledger'))} | upd={st.get('updated_utc', '')}"
            )
        else:
            lines.append(f"  {arm:8s} | PENDING")

    # Stage 2
    lines.append("\n[Stage 2: Frozen Test (25 normal = 75 + 25 challenge = 75 -> 150 tasks/arm, 450 total)]")
    grand_done = 0
    grand_total = len(PLAN["arms"]) * 150
    for arm in PLAN["arms"]:
        for split in ("test_normal", "test_challenge"):
            merged = read_opt(RUNS_DIR / arm / f"evaluation_{split}.json")
            if merged:
                grand_done += merged["count"]
                m = merged["metrics"]
                lines.append(
                    f"  {arm:8s} / {split:14s} | COMPLETE | {merged['count']}/75 | "
                    f"TGC={m['task_goal_completion']:.2f}%  SGC={m['scenario_goal_completion']:.2f}%"
                )
            else:
                parts = []
                done_sum = 0
                ok_sum = 0
                for gpu in ("gpu0", "gpu1"):
                    st = read_opt(STATUS_DIR / f"stage2_{arm}_{split}_{gpu}.json")
                    if st:
                        c = st.get("completed", 0)
                        t = st.get("total", 0)
                        done_sum += c
                        ok_sum += st.get("successes", 0)
                        cur = f"{st['current_task']}@{st['current_step']}" if st.get("current_task") else st.get("state", "-")
                        parts.append(f"{gpu}:{c}/{t}({cur})")
                    else:
                        parts.append(f"{gpu}:pending")
                grand_done += done_sum
                tag = "RUNNING" if any("pending" not in p for p in parts) else "PENDING"
                pass_str = f"ok={ok_sum}/{done_sum}" if done_sum else "ok=0/0"
                lines.append(f"  {arm:8s} / {split:14s} | {tag:8s} | {done_sum:2d}/75 ({pass_str}) | {'  '.join(parts)}")

    pct = (grand_done / grand_total * 100.0) if grand_total else 0.0
    bar_len = 30
    filled = int(bar_len * grand_done / grand_total) if grand_total else 0
    bar = "#" * filled + "-" * (bar_len - filled)
    lines.append(f"\nStage 2 Total: [{bar}] {grand_done}/{grand_total} ({pct:.1f}%)")
    if (BASE / "FINAL_SUMMARY.md").exists():
        lines.append(f"Final summary ready: {BASE / 'FINAL_SUMMARY.md'}")
    lines.append("\n(Ctrl+C exits this viewer only; the background tmux experiment keeps running.)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print once and exit")
    parser.add_argument("--interval", type=int, default=5, help="Refresh seconds in watch mode")
    args = parser.parse_args()
    if args.once:
        print(render())
        return
    try:
        while True:
            os.system("clear")
            print(render(), flush=True)
            time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        print("\nViewer stopped (background experiment untouched).")


if __name__ == "__main__":
    main()