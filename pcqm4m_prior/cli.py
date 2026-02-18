from __future__ import annotations

import argparse
from pathlib import Path

from pcqm4m_prior.data.pipeline import prepare_data
from pcqm4m_prior.eval import aggregate_results
from pcqm4m_prior.report import render_report_markdown
from pcqm4m_prior.train import train_all
from pcqm4m_prior.utils.config import load_yaml
from pcqm4m_prior.utils.io import read_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCQM4Mv2 prior distillation workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ["data", "train", "eval", "report"]:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="Path to YAML config")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    artifacts_dir = Path(cfg["artifacts"]["dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "data":
        prepare_data(cfg)
    elif args.command == "train":
        train_all(cfg)
    elif args.command == "eval":
        results = aggregate_results(cfg)
        write_json(artifacts_dir / "results.json", results)
        (artifacts_dir / "report.md").write_text(
            render_report_markdown(results),
            encoding="utf-8",
        )
    elif args.command == "report":
        results = read_json(artifacts_dir / "results.json")
        (artifacts_dir / "report.md").write_text(
            render_report_markdown(results),
            encoding="utf-8",
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
