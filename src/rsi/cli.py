from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import canonical, read_json
from .runner import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ACE/MCE project experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Read preparation status; sends no model request")
    run = commands.add_parser("run", help="Run one method with a shared hard budget")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--provider", type=Path, default=ROOT / "configs" / "relay.pending.json")
    run.add_argument("--method", choices=["baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill"])
    run.add_argument("--workspace", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    freeze = commands.add_parser("freeze", help="Lock a completed formal run before test")
    freeze.add_argument("--workspace", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate a saved learning artifact")
    evaluate.add_argument("--workspace", type=Path, required=True)
    evaluate.add_argument("--split", choices=["train", "val", "test", "test_normal", "test_challenge"], required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        output = {"api_probe": read_json(ROOT / "runs" / "relay_probe.json") if (ROOT / "runs" / "relay_probe.json").exists() else None,
                  "finer_ready": (ROOT / "data" / "finer" / "manifest.json").exists(),
                  "appworld_ready": (ROOT / ".appworld" / "ADAPTER_SMOKE.json").exists(),
                  "prices_known": False,
                  "experimental_results_exist": any((ROOT / "runs").glob("*/result.json"))}
    elif args.command == "freeze":
        from .protocol import freeze_run
        output = freeze_run(args.workspace)
    elif args.command == "evaluate":
        from .runner import evaluate_saved
        output = evaluate_saved(args.workspace, args.split)
    else:
        from .runner import run_experiment
        protocol = read_json(args.protocol)
        if args.method: protocol["method"] = args.method
        output = run_experiment(protocol, args.provider, args.workspace, resume=args.resume)
    print(json.dumps(json.loads(canonical(output)), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
