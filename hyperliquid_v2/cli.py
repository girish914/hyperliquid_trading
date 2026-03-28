from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config, load_sweep_config
from .event_engine import (
    load_event_engine_config,
    run_event_engine_case,
    write_event_engine_artifacts,
)
from .paper import load_paper_config, run_paper_trader, show_paper_status, tail_paper_status
from .runner import run_research_case, write_case_artifacts
from .sweep import run_sweep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research-first Hyperliquid walk-forward backtester."
    )
    parser.add_argument(
        "--config",
        help="Path to a JSON config file. Defaults to built-in research settings.",
    )
    parser.add_argument(
        "--sweep-config",
        help="Path to a JSON sweep config file. If set, runs a parameter sweep.",
    )
    parser.add_argument(
        "--paper-config",
        help="Path to a JSON paper-trading config file. If set, runs the multi-candidate paper trader.",
    )
    parser.add_argument(
        "--paper-session-dir",
        help="Existing paper session folder to inspect in terminal monitor mode.",
    )
    parser.add_argument(
        "--paper-status",
        action="store_true",
        help="Print the latest paper-trading snapshot to the terminal and exit.",
    )
    parser.add_argument(
        "--paper-tail",
        action="store_true",
        help="Continuously refresh the paper-trading snapshot in the terminal.",
    )
    parser.add_argument(
        "--paper-tail-seconds",
        type=int,
        default=10,
        help="Refresh frequency for --paper-tail. Default is 10 seconds.",
    )
    parser.add_argument(
        "--paper-tail-limit",
        type=int,
        default=8,
        help="How many recent journal rows to show in terminal monitor mode. Default is 8.",
    )
    parser.add_argument(
        "--paper-tail-iterations",
        type=int,
        help="Optional number of refreshes to run in --paper-tail mode before exiting.",
    )
    parser.add_argument(
        "--paper-loop",
        action="store_true",
        help="Keep the paper trader running instead of doing a single cycle.",
    )
    parser.add_argument(
        "--paper-iterations",
        type=int,
        default=1,
        help="Number of paper cycles to run when not using --paper-loop. Default is 1.",
    )
    parser.add_argument(
        "--paper-sleep-seconds",
        type=int,
        help="Optional override for paper-trading poll frequency.",
    )
    parser.add_argument(
        "--event-config",
        help="Path to a JSON event-engine replay config file.",
    )
    return parser


def _resolve_paper_session_dir(args: argparse.Namespace) -> Path:
    if args.paper_session_dir:
        return Path(args.paper_session_dir)
    if args.paper_config:
        cfg = load_paper_config(args.paper_config)
        return Path(cfg.out_dir) / cfg.session_name
    return Path("hyperliquid_v2/paper_output/top_4h_candidates")


def main() -> None:
    args = build_parser().parse_args()

    if args.paper_status or args.paper_tail:
        session_dir = _resolve_paper_session_dir(args)
        if args.paper_tail:
            tail_paper_status(
                session_dir,
                refresh_seconds=max(1, args.paper_tail_seconds),
                recent_limit=max(1, args.paper_tail_limit),
                iterations=args.paper_tail_iterations,
            )
        else:
            print(show_paper_status(session_dir, recent_limit=max(1, args.paper_tail_limit)))
        return

    if args.paper_config:
        cfg = load_paper_config(args.paper_config)
        session_dir = run_paper_trader(
            cfg,
            iterations=max(1, args.paper_iterations),
            run_forever=args.paper_loop,
            poll_seconds_override=args.paper_sleep_seconds,
        )
        print(f"Saved paper-trading artifacts to: {session_dir}")
        return

    if args.event_config:
        cfg = load_event_engine_config(args.event_config)
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = out_dir / f"{cfg.session_name}_{run_stamp}"
        result = run_event_engine_case(cfg)
        write_event_engine_artifacts(run_dir, cfg, result)
        print(f"Saved event-engine artifacts to: {run_dir}")
        for key, value in result["metrics"].items():
            print(f"{key}: {value}")
        return

    if args.sweep_config:
        cfg = load_sweep_config(args.sweep_config)
        run_dir, leaderboard = run_sweep(cfg)
        print(f"Saved sweep artifacts to: {run_dir}")
        print(leaderboard.head(min(len(leaderboard), cfg.top_n_markdown)).to_string(index=False))
        return

    cfg = load_config(args.config)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_dir / f"{cfg.strategy.coin}_{cfg.strategy.interval}_{run_stamp}"
    result = run_research_case(cfg)
    write_case_artifacts(run_dir, cfg, result)

    print(f"Saved research artifacts to: {run_dir}")
    for key, value in result["metrics"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
