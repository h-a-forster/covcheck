"""Verify EVERY numerical figure in REPORT.md against persisted results/*.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from covcheck.report import render_report

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
REPORT_PATH = ROOT / "REPORT.md"


def _load_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    audit = json.loads((RESULTS_DIR / "audit.json").read_text(encoding="utf-8"))
    study = json.loads((RESULTS_DIR / "study.json").read_text(encoding="utf-8"))
    metadata = json.loads((RESULTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    return audit, study, metadata, report_text


def test_report_matches_renderer_byte_for_byte() -> None:
    """REPORT.md must be byte-for-byte identical to deterministic render_report(results/*.json)."""
    audit, study, metadata, report_text = _load_artifacts()
    expected = render_report(audit, study, metadata)
    assert report_text == expected, (
        "REPORT.md is out of sync with results/*.json; run `covcheck report`"
    )


def test_report_replicates_and_versions_match_metadata() -> None:
    _, study, metadata, report_text = _load_artifacts()
    versions = metadata["versions"]
    for pkg in ("python", "numpy", "scipy", "scikit-learn", "statsmodels"):
        assert versions[pkg] in report_text
    assert study["config"]["replicates"] >= 500
    assert f"R = {study['config']['replicates']}" in report_text


def test_report_audit_numbers_independently_verified() -> None:
    audit, _, _, report_text = _load_artifacts()

    base = audit["exact_baseline"]
    assert f"{base['max_empirical_ddof0_rel_frob_err']:.2e}" in report_text
    assert f"{base['max_numpy_ddof1_rel_frob_err']:.2e}" in report_text
    assert f"{base['max_ledoit_wolf_alpha_abs_err']:.2e}" in report_text
    assert f"{base['max_ledoit_wolf_cov_rel_frob_err']:.2e}" in report_text
    assert f"{base['max_oas_sklearn_formula_alpha_abs_err']:.2e}" in report_text

    w = audit["oas_whitened_explosion"]
    assert f"{w['sklearn_oas_negative_shrinkage_count']}/{w['n_trials']}" in report_text
    assert f"{w['sklearn_oas_negative_shrinkage_rate_pct']:.1f}%" in report_text
    assert f"{w['sklearn_oas_indefinite_cov_count']}/{w['n_trials']}" in report_text
    assert f"{w['sklearn_oas_indefinite_cov_rate_pct']:.1f}%" in report_text
    assert f"{w['sklearn_oas_worst_min_eig']:.3f}" in report_text

    for row in audit["oas_formula_divergence"]["by_dimension"]:
        assert f"{row['mean_alpha_chen2010']:.4f}" in report_text
        assert f"{row['mean_alpha_sklearn']:.4f}" in report_text
        assert f"+{row['mean_rel_inflation_pct']:.2f}%" in report_text

    for row in audit["extreme_scales"]["scales"]:
        assert f"{row['safe_lw_alpha_err']:.2e}" in report_text
        assert f"{row['safe_oas_chen_alpha_err']:.2e}" in report_text

    for row in audit["edge_cases"]["non_psd_nearest_distortion"]:
        assert f"{row['higham_frob_dist']:.4f}" in report_text
        assert f"{row['sm_clipped_frob_dist']:.3f}" in report_text
        assert f"{row['sm_nearest_frob_dist']:.3f}" in report_text

    for row in audit["edge_cases"]["ill_conditioned_exact_gmv"]:
        assert f"{row['exact_risk_ratio']:.12f}" in report_text
        assert f"{row['float64_risk_ratio']:.12f}" in report_text


def test_report_all_study_tables_verified_against_json() -> None:
    _, study, _, report_text = _load_artifacts()

    def _assert_ci_present(block: dict[str, Any], digits: int, suffix: str = "") -> None:
        est = block["estimate"]
        lo = block["ci_low"]
        hi = block["ci_high"]
        if est is None:
            return
        expected = f"{est:.{digits}f}{suffix} [{lo:.{digits}f}, {hi:.{digits}f}]"
        assert expected in report_text, f"Missing expected CI string {expected!r} in REPORT.md"

    # Panel A
    for cell in study["panel_a_high_dim"]:
        for est_key in (
            "sample_ddof1",
            "sample_ddof0",
            "sklearn_lw",
            "sklearn_oas",
            "nonlinear_lw2020",
            "mp_clip",
        ):
            e = cell["estimators"][est_key]
            _assert_ci_present(e["prial_pct"], 1, "%")
            _assert_ci_present(e["stein_loss"], 2)
            _assert_ci_present(e["gmv_risk_ratio"], 3)

    # Panel B
    for cell in study["panel_b_heavy_tails"]:
        for est_key in (
            "oracle_linear",
            "sklearn_lw",
            "sklearn_oas",
            "oas_chen2010",
            "nonlinear_lw2020",
            "mp_clip",
        ):
            e = cell["estimators"][est_key]
            if "shrinkage" in e:
                _assert_ci_present(e["shrinkage"], 3)
            _assert_ci_present(e["prial_pct"], 1, "%")
            _assert_ci_present(e["stein_loss"], 2)
            _assert_ci_present(e["gmv_risk_ratio"], 3)

    # Panel C
    for cell in study["panel_c_structured_illcond"]:
        for est_key in ("sample_ddof1", "sklearn_lw", "sklearn_oas", "nonlinear_lw2020", "mp_clip"):
            e = cell["estimators"][est_key]
            _assert_ci_present(e["prial_pct"], 1, "%")
            _assert_ci_present(e["stein_loss"], 2)
            _assert_ci_present(e["gmv_risk_ratio"], 3)

    # Panel D
    for cell in study["panel_d_small_p_oas"]:
        _assert_ci_present(cell["estimators"]["oas_chen2010"]["prial_pct"], 2, "%")
        _assert_ci_present(cell["estimators"]["sklearn_oas"]["prial_pct"], 2, "%")
        _assert_ci_present(cell["paired_oas_chen_minus_sklearn_prial_pct"], 2, "%")
        _assert_ci_present(cell["estimators"]["sklearn_lw"]["prial_pct"], 2, "%")

    # Panel E
    for cell in study["panel_e_robust_mcd"]:
        for est_key in (
            "sample_ddof1",
            "sklearn_lw",
            "sklearn_oas",
            "nonlinear_lw2020",
            "sklearn_mcd",
        ):
            e = cell["estimators"][est_key]
            _assert_ci_present(e["prial_pct"], 1, "%")
            _assert_ci_present(e["stein_loss"], 2)
            _assert_ci_present(e["gmv_risk_ratio"], 3)


def test_no_personal_paths_or_attribution_in_tracked_docs_and_results() -> None:
    forbidden_patterns = [
        re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
        re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
        re.compile(r"/Users/[a-zA-Z0-9._-]+/"),
        re.compile(r"/home/[a-zA-Z0-9._-]+/"),
        re.compile(r"Co-Authored-By", re.IGNORECASE),
        re.compile(r"Generated with", re.IGNORECASE),
    ]
    files_to_scan = [
        ROOT / "README.md",
        ROOT / "REPORT.md",
        ROOT / "AGENTS.md",
        RESULTS_DIR / "audit.json",
        RESULTS_DIR / "study.json",
        RESULTS_DIR / "metadata.json",
    ]
    for path in files_to_scan:
        text = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert pat.search(text) is None, (
                f"Forbidden pattern {pat.pattern!r} found in {path.name}"
            )
