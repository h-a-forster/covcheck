"""Command-line interface for covcheck: verify, study, report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy
import scipy
import sklearn
import statsmodels

from covcheck.audit import run_full_audit
from covcheck.report import build_report_from_dir
from covcheck.study import run_full_study


def _collect_versions() -> dict[str, str]:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return {
        "python": py_ver,
        "numpy": str(numpy.__version__),
        "scipy": str(scipy.__version__),
        "scikit-learn": str(sklearn.__version__),
        "statsmodels": str(statsmodels.__version__),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _update_metadata(results_dir: Path, updates: dict[str, Any]) -> None:
    meta_path = results_dir / "metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["versions"] = _collect_versions()
    meta.update(updates)
    _write_json(meta_path, meta)


def cmd_verify(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    audit = run_full_audit()
    _write_json(results_dir / "audit.json", audit)
    _update_metadata(results_dir, {"audit_completed": True})

    base = audit["exact_baseline"]
    w = audit["oas_whitened_explosion"]
    p2 = next(r for r in audit["oas_formula_divergence"]["by_dimension"] if r["p"] == 2)
    print(
        f"[verify] Baseline max rel err: emp={base['max_empirical_ddof0_rel_frob_err']:.2e}, "
        f"lw={base['max_ledoit_wolf_cov_rel_frob_err']:.2e}, "
        f"oas(sk)={base['max_oas_sklearn_formula_cov_rel_frob_err']:.2e}"
    )
    neg_cnt = w["sklearn_oas_negative_shrinkage_count"]
    indef_cnt = w["sklearn_oas_indefinite_cov_count"]
    worst_eig = w["sklearn_oas_worst_min_eig"]
    print(
        f"[verify] OAS whitened explosion: {neg_cnt}/{w['n_trials']} negative shrinkage, "
        f"{indef_cnt}/{w['n_trials']} indefinite (worst min_eig={worst_eig:.3f})"
    )
    print(
        f"[verify] OAS Chen2010 vs sklearn at p=2: "
        f"+{p2['mean_rel_inflation_pct']:.1f}% shrinkage inflation"
    )
    print(f"[verify] Wrote {results_dir / 'audit.json'}")
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    study = run_full_study(
        replicates=args.replicates,
        n_boot=args.n_boot,
        base_seed=args.seed,
    )
    _write_json(results_dir / "study.json", study)
    _update_metadata(
        results_dir,
        {
            "study_completed": True,
            "study_config": study["config"],
        },
    )
    cfg = study["config"]
    print(
        f"[study] Completed R={cfg['replicates']} replicates/cell (n_boot={cfg['n_boot']}) "
        f"in {cfg['runtime_seconds']:.1f}s"
    )
    print(f"[study] Wrote {results_dir / 'study.json'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    build_report_from_dir(results_dir, output_path)
    print(f"[report] Wrote {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="covcheck",
        description="Exact-arithmetic reference and differential audit of covariance estimators.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify", help="Run exact rational differential audit and edge cases."
    )
    p_verify.add_argument("--results-dir", default="results", help="Directory for JSON outputs.")
    p_verify.set_defaults(func=cmd_verify)

    p_study = sub.add_parser("study", help="Run Monte Carlo benchmark study across all regimes.")
    p_study.add_argument("--results-dir", default="results", help="Directory for JSON outputs.")
    p_study.add_argument("--replicates", type=int, default=500, help="MC replicates per cell.")
    p_study.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for CIs.")
    p_study.add_argument("--seed", type=int, default=202600, help="Base deterministic seed.")
    p_study.set_defaults(func=cmd_study)

    p_report = sub.add_parser("report", help="Generate REPORT.md deterministically from results/.")
    p_report.add_argument("--results-dir", default="results", help="Directory with JSON inputs.")
    p_report.add_argument("--output", default="REPORT.md", help="Output Markdown path.")
    p_report.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
