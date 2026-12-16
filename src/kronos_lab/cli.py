"""Command-line interface for offline and explicit local-model runs."""
import argparse
import json
from pathlib import Path
from .benchmark import run_benchmark
from .report import render_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="kronos-lab")
    parser.add_argument("command", choices=["run-synthetic", "run-kronos"])
    parser.add_argument("--out", default="artifacts/run")
    parser.add_argument("--upstream-dir", help="Path to a local clone of shiyu-coder/Kronos")
    parser.add_argument("--model-id", default="NeoQuasar/Kronos-mini")
    parser.add_argument("--model-revision", default="f4e68697d9d5aed55cef5c96aabc3376bcad9f81")
    parser.add_argument("--tokenizer-id", default="NeoQuasar/Kronos-Tokenizer-2k")
    parser.add_argument("--tokenizer-revision", default="26966d0035065a0cae0ebad7af8ece35bc1fb51c")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda:0"])
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    forecaster = None
    if args.command == "run-kronos":
        if not args.upstream_dir:
            parser.error("run-kronos requires --upstream-dir")
        from .kronos_adapter import load_kronos
        forecaster = load_kronos(upstream_dir=args.upstream_dir, model_id=args.model_id, model_revision=args.model_revision, tokenizer_id=args.tokenizer_id, tokenizer_revision=args.tokenizer_revision, device=args.device)
    result = run_benchmark(forecaster=forecaster)
    (out / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out / "report.html").write_text(render_report(result))
    print(f"Wrote {out / 'results.json'} and {out / 'report.html'}")
    print(f"protocol_sha256={result['protocol_sha256']}")
    print(f"model_status={result['model_status']}")


if __name__ == "__main__":
    main()
