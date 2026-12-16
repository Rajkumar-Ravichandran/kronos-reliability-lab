"""Command-line interface for the offline benchmark."""
import argparse
import json
from pathlib import Path
from .benchmark import run_benchmark
from .report import render_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="kronos-lab")
    parser.add_argument("command", choices=["run-synthetic"])
    parser.add_argument("--out", default="artifacts/run")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = run_benchmark()
    (out / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out / "report.html").write_text(render_report(result))
    print(f"Wrote {out / 'results.json'} and {out / 'report.html'}")
    print(f"protocol_sha256={result['protocol_sha256']}")


if __name__ == "__main__":
    main()
