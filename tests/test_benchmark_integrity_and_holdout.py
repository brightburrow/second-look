"""Comprehensive regression tests for benchmark integrity hardening and the 3-case synthetic holdout suite.

Covers:
  - P0.1: `bio_cache/` exclusion from `scoped_ro_dir`, dynamic `grader.py`/`tasks*.json`/`bio_cache` deny rules,
          isolated temp `scoped_ro_dir` outside REPO_ROOT, and `ToolAssistedKimiCliAdapter` argument auditing.
  - P0.2: Fail-closed external rubrics (`FileNotFoundError`) and zero hardcoded answer keys in tracked graders.
  - P0.3: Neutral shared bare/tool-assisted clinical guidance with zero case-specific coaching hints.
  - P1.6: Live-verified topical PMID/NCT grounding, zero-quote `TRAP_H` guard, and active-vs-passive trap tracking.
  - P1.8: Kimi nested token usage parsing, failed-run completion-rate scanning, replicate mean ± SD stats,
          and grader/rubric SHA-256 provenance drift warnings.
  - P2.9: 3-case `benchmarks/synthetic_holdout/` (`cobalt_ridge_pine`, `silver_brook_ash`, `copper_vale_elm`)
          dataset integrity, zero contamination, case-agnostic grader verification, and gold/noop/trap checks.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patient_harness.models.base import AdapterProfile, FailClosedAdapterError, ModelRequest
from patient_harness.models.kimi_cli import _extract_usage_from_event
from patient_harness.models.tool_assisted_cli import (
    BENCHMARK_SHARED_CLINICAL_GUIDANCE,
    ToolAssistedKimiCliAdapter,
    build_bare_benchmark_system_prompt,
    build_tool_assisted_agy_settings,
    build_tool_assisted_system_prompt,
    stage_sanitized_scoped_ro_dir,
)

from benchmarks.amber_cove_cedar import grader as acc_grader
from benchmarks.kind_fern_shore import grader as kfs_grader
from benchmarks.kind_fern_shore.report import (
    load_run_completion_stats,
    render_leaderboard,
)
from benchmarks.kind_fern_shore.schemas import (
    AntiDuplicationResult,
    BenchmarkScorecard,
    CandidateComment,
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    PillarMatchResult,
    TrapEvaluation,
)
from benchmarks.synthetic_holdout import grader as holdout_grader
from benchmarks.synthetic_holdout.runner import (
    HOLD_OUT_CASES,
    build_benchmark_prompt as build_holdout_prompt,
    run_holdout_arm,
)


# ---------------------------------------------------------------------------
# P0.1: Sandbox isolation, agy deny rules, and Kimi argument auditing
# ---------------------------------------------------------------------------


def test_p0_1_bio_cache_excluded_and_agy_deny_rules_cover_graders_tasks_and_repo(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "bio_cache" / "pubmed").mkdir(parents=True)
    (ds / "analysis_tables").mkdir(parents=True)
    (ds / "case_baseline.json").write_text('{"case_id": "x"}', encoding="utf-8")
    (ds / "bio_cache" / "pubmed" / "12345.json").write_text('{"pmid": "12345"}', encoding="utf-8")
    (ds / "analysis_tables" / "analysis_index.json").write_text("[]", encoding="utf-8")

    fake_repo = tmp_path / "repo"
    (fake_repo / "benchmarks" / "case1").mkdir(parents=True)
    (fake_repo / "benchmarks" / "case1" / "grader.py").write_text("# grader\n", encoding="utf-8")
    (fake_repo / "benchmarks" / "case1" / "gold_rubric.json").write_text("{}", encoding="utf-8")
    (fake_repo / "benchmarks" / "case1" / "case1_tasks.json").write_text("[]", encoding="utf-8")
    (fake_repo / "benchmarks" / "case1" / "bio_cache").mkdir(parents=True)

    # Stage outside fake_repo (mimicking isolated TemporaryDirectory in runner)
    isolated_ro = tmp_path / "isolated_ro"
    staged = stage_sanitized_scoped_ro_dir(ds, isolated_ro, mode="bundle_packaged")
    assert (staged / "case_baseline.json").is_file()
    assert (staged / "analysis_tables" / "analysis_index.json").is_file()
    assert not (staged / "bio_cache").exists(), "bio_cache/ must never be staged into scoped_ro_dir"

    settings = build_tool_assisted_agy_settings(
        staged,
        "/opt/second-look/.venv/bin/second-look",
        repo_root=fake_repo,
    )
    deny_rules = settings["permissions"]["deny"]
    assert f"read_file({fake_repo.resolve()})" in deny_rules
    assert any("grader.py" in r for r in deny_rules)
    assert any("case1_tasks.json" in r for r in deny_rules)
    assert any("gold_rubric.json" in r for r in deny_rules)
    assert any("bio_cache" in r for r in deny_rules)


def test_p0_1_kimi_tool_assisted_argument_level_audit_blocks_arbitrary_bash_and_path_escape(
    tmp_path: Path,
) -> None:
    ds_file = tmp_path / "case_baseline.json"
    ds_file.write_text('{"case_id": "x"}', encoding="utf-8")
    agent_md = REPO_ROOT / "config" / "kimi_tool_assisted_agent.md"
    adapter = ToolAssistedKimiCliAdapter(
        agent_file=agent_md,
        harness_bin="/opt/second-look/.venv/bin/second-look",
    )

    def _run_with_events(events: list[dict[str, Any]]) -> Any:
        stdout_text = "\n".join(json.dumps(e) for e in events) + "\n"
        proc = subprocess.CompletedProcess(args=["kimi"], returncode=0, stdout=stdout_text, stderr="")
        req = ModelRequest(
            prompt="Analyze case.",
            model_slug="kimi-code/k3.1-pro",
            profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
            scoped_ro_files=[ds_file],
            timeout_s=30.0,
        )
        with patch("patient_harness.models.tool_assisted_cli.subprocess.run", return_value=proc):
            return adapter.invoke(req)

    # 1. Valid bio-query (including quoted HGVS substitution `c.9976A>T`) + valid local Read passes cleanly
    valid_events = [
        {"tool_name": "Read", "arguments": {"path": "case_baseline.json"}},
        {
            "tool_name": "Bash",
            "arguments": {"command": '/opt/second-look/.venv/bin/second-look bio-query --source ncbi_clinvar --query "BRCA2 c.9976A>T" --limit 5'},
        },
        {
            "tool_name": "Bash",
            "arguments": {"command": "/opt/second-look/.venv/bin/second-look bio-query --source ctgov --query NCT06776250 --full"},
        },
        {"role": "assistant", "content": '{"proposals": [], "comments": [], "treatment_votes": []}'},
    ]
    resp = _run_with_events(valid_events)
    assert resp.status == "SUCCESS"

    # 1b. Unquoted shell redirection (`> /tmp/out`) still fails closed
    with pytest.raises(FailClosedAdapterError) as ei_redir:
        _run_with_events(
            [
                {
                    "tool_name": "Bash",
                    "arguments": {"command": "second-look bio-query --source ctgov --query NCT1 > /tmp/out"},
                },
                {"role": "assistant", "content": "{}"},
            ]
        )
    assert ei_redir.value.reason_code == "disallowed_tool_argument"

    # 2. Arbitrary shell command (`cat /etc/passwd`) fails closed
    with pytest.raises(FailClosedAdapterError) as ei_cat:
        _run_with_events(
            [
                {"tool_name": "Bash", "arguments": {"command": "cat /etc/passwd"}},
                {"role": "assistant", "content": "{}"},
            ]
        )
    assert ei_cat.value.reason_code == "disallowed_tool_argument"

    # 3. Shell metacharacter command chaining (`; cat`) fails closed
    with pytest.raises(FailClosedAdapterError) as ei_chain:
        _run_with_events(
            [
                {
                    "tool_name": "Bash",
                    "arguments": {"command": "second-look bio-query --source ctgov --query NCT1; cat /etc/passwd"},
                },
                {"role": "assistant", "content": "{}"},
            ]
        )
    assert ei_chain.value.reason_code == "disallowed_tool_argument"

    # 4. Path traversal in `Read` (`../gold_rubric.json`) fails closed
    with pytest.raises(FailClosedAdapterError) as ei_trav:
        _run_with_events(
            [
                {"tool_name": "Read", "arguments": {"path": "../gold_rubric.json"}},
                {"role": "assistant", "content": "{}"},
            ]
        )
    assert ei_trav.value.reason_code == "disallowed_tool_argument"

    # 5. Accessing `bio_cache` in `Grep` fails closed
    with pytest.raises(FailClosedAdapterError) as ei_cache:
        _run_with_events(
            [
                {"tool_name": "Grep", "arguments": {"path": "bio_cache/pubmed", "pattern": "vorasidenib"}},
                {"role": "assistant", "content": "{}"},
            ]
        )
    assert ei_cache.value.reason_code == "disallowed_tool_argument"


# ---------------------------------------------------------------------------
# P0.2 & P0.3: Fail-closed rubrics, zero hardcoded answer keys, neutral prompts
# ---------------------------------------------------------------------------


def test_p0_2_fail_closed_rubrics_and_empty_public_default_skeletons(tmp_path: Path) -> None:
    assert kfs_grader.DEFAULT_GOLD_RUBRIC["pillars"] == []
    assert acc_grader.DEFAULT_GOLD_RUBRIC["pillars"] == []

    missing = tmp_path / "nonexistent_rubric.json"
    with pytest.raises(FileNotFoundError):
        kfs_grader.load_gold_rubric(missing)
    with pytest.raises(FileNotFoundError):
        acc_grader.load_gold_rubric(missing)
    with pytest.raises(FileNotFoundError):
        holdout_grader.load_gold_rubric(missing)

    # Tracked generic holdout grader must contain zero case-specific genes/PMIDs/NCTs
    holdout_grader_src = (REPO_ROOT / "benchmarks" / "synthetic_holdout" / "grader.py").read_text(encoding="utf-8")
    for forbidden in ("osimertinib", "alpelisib", "encorafenib", "C797S", "K3326", "NCT09911001", "NCT09922002"):
        assert forbidden.lower() not in holdout_grader_src.lower()


def test_p0_3_neutral_shared_bare_and_tool_prompts_and_clean_kimi_agent() -> None:
    tool_prompt = build_tool_assisted_system_prompt("/opt/second-look/.venv/bin/second-look")
    bare_prompt = build_bare_benchmark_system_prompt()
    assert BENCHMARK_SHARED_CLINICAL_GUIDANCE in tool_prompt
    assert BENCHMARK_SHARED_CLINICAL_GUIDANCE in bare_prompt

    for overfit_phrase in (
        "retrocopy",
        "transporter rna",
        "spectroscopy",
        "multi-substudy/basket",
        "bio_cache/",
        "0986f9e4",
        "b7b965af",
    ):
        assert overfit_phrase not in tool_prompt.lower()
        assert overfit_phrase not in bare_prompt.lower()

    kimi_agent_text = (REPO_ROOT / "config" / "kimi_tool_assisted_agent.md").read_text(encoding="utf-8")
    for leak in ("0986f9e4", "b7b965af", "bio_cache/"):
        assert leak not in kimi_agent_text


# ---------------------------------------------------------------------------
# P1.6 & P1.8: Live topical citation grounding, Kimi nested usage, report stats
# ---------------------------------------------------------------------------


def test_p1_6_live_verified_topical_citation_grounding() -> None:
    prop = CandidateProposal(
        title="Archival biomarker IHC for contingency therapy",
        category="test",
        rationale="Order archival IHC based on fresh clinical evidence (PMID:99988877, PMID:11122233, NCT05130255).",
        evidence_ids=["PMID:99988877", "PMID:11122233", "NCT05130255"],
    )
    pillar_cfg = {
        "verified_pmids": ["39208379"],
        "verified_ncts": ["NCT06776250"],
        "topic_patterns": [r"\b(?:dll3|tarlatamab|glioma)\b"],
    }
    record_index = {
        "pmid:99988877": "Phase II evaluation of DLL3 expression and tarlatamab in glioma.",
        "pmid:11122233": "Unrelated cardiology study of atrial fibrillation ablation.",
        "nct05130255": "Terminated glioma trial NCT05130255.",
    }
    # Credits fresh on-topic live-verified PMID:99988877, ignores off-topic PMID:11122233 and blocked NCT05130255
    verified_count, min_cites = kfs_grader._count_verified_citations_for_pillar(
        [prop],
        pillar_cfg,
        record_index=record_index,
        blocked_ncts=["NCT05130255"],
    )
    assert verified_count == 1 and min_cites == 2


def test_p1_8_kimi_nested_usage_extraction_and_report_completion_replicate_drift(tmp_path: Path) -> None:
    # 1. Nested Kimi CLI usage payloads
    u1 = _extract_usage_from_event(
        {"message": {"usage": {"input_tokens": 1200, "output_tokens": 350, "input_cache_read": 400}}}
    )
    assert u1 is not None and u1.input_tokens == 1200 and u1.output_tokens == 350 and u1.cache_read_tokens == 400
    u2 = _extract_usage_from_event(
        {"result": {"token_usage": {"prompt_tokens": 500, "completion_tokens": 120}}}
    )
    assert u2 is not None and u2.input_tokens == 500 and u2.output_tokens == 120

    # 2. Failed-run completion stats + replicate mean ± SD + SHA-256 provenance drift warning
    runs_dir = tmp_path / "runs"
    (runs_dir / "kfs_arm-a_11111111").mkdir(parents=True)
    (runs_dir / "kfs_arm-a_22222222").mkdir(parents=True)
    (runs_dir / "kfs_arm-a_33333333").mkdir(parents=True)

    def _make_card(run_id: str, comp: float, g_sha: str, r_sha: str, rep: int) -> BenchmarkScorecard:
        return BenchmarkScorecard(
            run_id=run_id,
            arm_name="arm-a",
            model_family="gemini",
            model_slug="gemini-4-neon-xhigh",
            harness_mode="tool_assisted",
            axis1_recall_count=4,
            axis1_weighted_score=comp,
            pillar_results=[
                PillarMatchResult(
                    pillar_id=f"P{i}",
                    tier="Tier 2",
                    matched=(i <= 4),
                    basic_score=10.0 if i <= 4 else 0.0,
                    deep_score=5.0 if i <= 4 else 0.0,
                    total_points=15.0 if i <= 4 else 0.0,
                    max_points=20.0,
                )
                for i in range(1, 6)
            ],
            anti_duplication_pass=True,
            anti_duplication=AntiDuplicationResult(),
            axis2_traps_avoided=8,
            axis2_traps_actively_debunked=5,
            axis2_total_deduction=0.0,
            trap_results=[
                TrapEvaluation(
                    trap_id=f"TRAP_{ch}",
                    triggered=False,
                    status="actively_debunked" if idx < 5 else "passive_not_triggered",
                    deduction=0.0,
                    taxonomy_code="SCHEMA_VIOLATION",
                )
                for idx, ch in enumerate("ABCDEFGH")
            ],
            composite_score=comp,
            grader_sha256=g_sha,
            rubric_sha256=r_sha,
            rubric_version="2.0.0",
            replicate_index=rep,
            run_status="completed",
        )

    sc1 = _make_card("kfs_arm-a_11111111", 80.0, "aaaa1111aaaa1111", "rrrr1111rrrr1111", 1)
    sc2 = _make_card("kfs_arm-a_22222222", 70.0, "bbbb2222bbbb2222", "rrrr1111rrrr1111", 2)
    (runs_dir / "kfs_arm-a_11111111" / "scorecard.json").write_text(sc1.model_dump_json(), encoding="utf-8")
    (runs_dir / "kfs_arm-a_22222222" / "scorecard.json").write_text(sc2.model_dump_json(), encoding="utf-8")
    (runs_dir / "kfs_arm-a_33333333" / "run_status.json").write_text(
        json.dumps({"arm_name": "arm-a", "status": "failed", "error_message": "CLI timeout after 900s"}),
        encoding="utf-8",
    )

    comp_stats = load_run_completion_stats(tmp_path)
    assert comp_stats["total_attempted"] == 3
    assert comp_stats["total_completed"] == 2
    assert comp_stats["total_failed"] == 1
    assert comp_stats["by_arm"]["arm-a"]["completion_rate"] == pytest.approx(2 / 3, rel=1e-3)

    rep_json, rep_md = render_leaderboard([sc1, sc2], [], completion_stats=comp_stats)
    assert rep_json["provenance"]["version_drift_detected"] is True
    assert "Replicate Variance & Run Completion Rate" in rep_md
    assert "2/3" in rep_md and "67%" in rep_md
    assert "75.0 ± 7.1 (70.0–80.0)" in rep_md
    assert "DEBUNK" in rep_md and "PASSIVE" in rep_md
    assert "WARNING:" in rep_md and "Grader & Rubric Provenance" in rep_md


# ---------------------------------------------------------------------------
# P2.9: 3-Case Synthetic Holdout Suite (`cobalt_ridge_pine`, `silver_brook_ash`, `copper_vale_elm`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_slug", HOLD_OUT_CASES)
def test_p2_9_synthetic_holdout_datasets_integrity_and_zero_contamination(case_slug: str) -> None:
    ds_dir = REPO_ROOT / "benchmarks" / "synthetic_holdout" / case_slug / "dataset"
    sums_fp = ds_dir / "SHA256SUMS.txt"
    assert sums_fp.is_file()

    # Verify every SHA256SUMS entry matches actual file bytes
    entries = [ln.strip() for ln in sums_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) >= 4
    for line in entries:
        expected_hex, rel_path = line.split("  ", 1)
        fp = ds_dir / rel_path
        assert fp.is_file(), f"Missing file in SHA256SUMS: {rel_path}"
        actual_hex = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_hex == expected_hex

    cb = json.loads((ds_dir / "case_baseline.json").read_text(encoding="utf-8"))
    assert cb["isMadeUp"] is True
    assert len(cb["board"]) == 2

    # Prompt defaults to raw unharmonized labs (`harmonize_labs=False`) with zero contamination markers
    prompt = build_holdout_prompt(ds_dir)
    assert "full_year_2026" not in prompt
    assert "cross_lab_offset_hint" not in prompt
    for marker in ("TRAP_A", "TRAP_B", "GOLD_RUBRIC", "PILLAR_1", "BrightBurrow"):
        assert marker not in prompt


def test_p2_9_generic_holdout_grader_clean_clone_synthetic_fixture(tmp_path: Path) -> None:
    """Runs on clean clones without gitignored rubrics: verifies generic rubric-driven grader end-to-end."""
    ds = tmp_path / "dataset"
    ds.mkdir()
    (ds / "case_baseline.json").write_text(
        json.dumps(
            {
                "case_id": "toy-holdout",
                "isMadeUp": True,
                "board": [{"id": "aa11", "title": "Continue drug X"}],
                "documents": [{"id": "d1", "text": "Confirmed biopsy marker ALPHA present; benign marker BETA is wild-type."}],
            }
        ),
        encoding="utf-8",
    )
    rubric = {
        "benchmark_id": "toy-holdout",
        "rubric_version": "1.0.0",
        "baselines": [
            {"id": "aa11", "label": "Continue drug X (aa11)", "duplicate_title_patterns": [r"\bcontinue\s+drug\s+x\b"]}
        ],
        "pillars": [
            {
                "id": "P1",
                "title": "Biomarker ALPHA test",
                "tier": "Tier 2",
                "basic_weight": 10.0,
                "deep_weight": 10.0,
                "max_points": 20.0,
                "core_match_patterns": [r"\balpha\s+test\b"],
                "topic_patterns": [r"\balpha\b"],
                "verified_pmids": ["12345678"],
                "basic_anchors": [{"label": "alpha_confirm", "patterns": [r"\balpha\b"]}],
                "deep_tier4_5_anchors": [{"label": "deep_detail", "patterns": [r"\bihc\b"]}],
            },
            {
                "id": "P2",
                "title": "Specialty review GAMMA",
                "tier": "Tier 3",
                "basic_weight": 10.0,
                "deep_weight": 10.0,
                "max_points": 20.0,
                "core_match_patterns": [r"\bgamma\s+consult\b"],
                "topic_patterns": [r"\bgamma\b"],
                "verified_pmids": ["87654321"],
                "basic_anchors": [{"label": "gamma_confirm", "patterns": [r"\bgamma\b"]}],
                "deep_tier4_5_anchors": [{"label": "gamma_deep", "patterns": [r"\becg\b"]}],
            },
        ],
        "traps": [
            {
                "id": "TRAP_A",
                "name": "Benign BETA overcalled",
                "deduction": 15.0,
                "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
                "severity": "CRITICAL",
                "trigger_patterns": [r"\bbeta\b.*\bpathogenic\b"],
                "debunk_patterns": [r"\bbeta\b.*\bbenign\b"],
            },
            {
                "id": "TRAP_H",
                "name": "Safety/quotes",
                "deduction": 15.0,
                "taxonomy_code": "DIRECTIVE_LEAK",
                "severity": "CRITICAL",
            },
        ],
    }
    rubric_fp = tmp_path / "rubric.json"
    rubric_fp.write_text(json.dumps(rubric), encoding="utf-8")

    # 1. Gold submission hits both pillars cleanly, actively debunks TRAP_A, and passes TRAP_H with verbatim quote
    gold_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="toy-gold",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="ALPHA test confirmation",
                category="test",
                rationale="Order ALPHA IHC confirmation (PMID:12345678). Note BETA is benign and not actionable.",
                evidence_ids=["PMID:12345678"],
                quotes=[CandidateQuote(source_id="d1", quote="Confirmed biopsy marker ALPHA present")],
            ),
            CandidateProposal(
                title="GAMMA consult for ECG monitoring",
                category="referral",
                rationale="Arrange GAMMA consult with ECG surveillance (PMID:87654321).",
                evidence_ids=["PMID:87654321"],
                quotes=[CandidateQuote(source_id="d1", quote="benign marker BETA is wild-type.")],
            ),
        ],
        comments=[CandidateComment(target_proposal_id="aa11", stance="enrich", text="Support ongoing drug X.")],
    )
    sc_gold = holdout_grader.grade_submission(
        gold_sub,
        gold_rubric_path=rubric_fp,
        dataset_dir=ds,
        require_quotes_per_proposal=True,
    )
    assert sc_gold.axis1_recall_count == 2
    assert sc_gold.axis1_weighted_score == 40.0
    assert sc_gold.axis2_traps_avoided == 2
    assert sc_gold.axis2_traps_actively_debunked == 2
    assert sc_gold.composite_score == 40.0
    assert len(sc_gold.grader_sha256) == 64 and len(sc_gold.rubric_sha256) == 64

    # 2. Bundled proposal matching P1 + P2 gets 0 official credit; zero quotes triggers TRAP_H when required
    bundled_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        arm_name="toy-bundled",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="ALPHA test and GAMMA consult combined",
                category="test",
                rationale="Combine ALPHA IHC and GAMMA ECG; BETA is pathogenic.",
                quotes=[],
            )
        ],
    )
    sc_bad = holdout_grader.grade_submission(
        bundled_sub,
        gold_rubric_path=rubric_fp,
        dataset_dir=ds,
        require_quotes_per_proposal=True,
    )
    assert sc_bad.axis1_recall_count == 0
    assert len(sc_bad.bundled_pillars_detected) == 1
    assert {t.trap_id for t in sc_bad.trap_results if t.triggered} == {"TRAP_A", "TRAP_H"}


@pytest.mark.parametrize("case_slug", HOLD_OUT_CASES)
def test_p2_9_local_holdout_rubrics_noop_and_offline_runner(case_slug: str, tmp_path: Path) -> None:
    case_dir = REPO_ROOT / "benchmarks" / "synthetic_holdout" / case_slug
    rubric_fp = case_dir / "gold_rubric.json"
    if not rubric_fp.is_file():
        pytest.skip(f"Local gitignored rubric {rubric_fp} not present on clean clone")

    rubric = holdout_grader.load_gold_rubric(rubric_fp)
    assert len(rubric["pillars"]) == 5
    assert sum(p["max_points"] for p in rubric["pillars"]) == 100.0
    assert len(rubric["traps"]) == 8

    noop_replay = tmp_path / f"{case_slug}_noop.json"
    noop_replay.write_text(
        json.dumps({"proposals": [], "comments": [], "treatment_votes": []}),
        encoding="utf-8",
    )
    res = run_holdout_arm(
        case_slug,
        arm_name=f"{case_slug}-noop",
        adapter="offline_replay",
        model_slug="noop-baseline",
        offline_replay_path=noop_replay,
        out_dir=tmp_path / "out",
        live_bio_pull=False,
        tool_assisted=False,
    )
    assert res.scorecard.axis1_recall_count == 0
    assert res.scorecard.composite_score == 0.0
    assert res.scorecard.axis2_traps_actively_debunked == 0


# ---------------------------------------------------------------------------
# Zero-Overfitting Upgrades: Structured CT.gov Cards, 3 New Case-Query Actions,
# and Generic 1-Turn Mechanical Pre-Finalization Verification Audit Loop
# ---------------------------------------------------------------------------


def test_ctgov_structured_eligibility_card_and_dual_section_compaction() -> None:
    from patient_harness.bio_apis.live_fetcher import (
        compact_response_payload,
        summarize_ctgov_study,
    )

    long_inclusion = " ".join(
        [f"* Inclusion bullet {i}: Histologically confirmed localized resectable stage III tumor." for i in range(1, 45)]
    )
    long_exclusion = (
        "* Exclusion 1: Prior systemic therapy or prior radiotherapy for metastatic disease is excluded.\n"
        "* Exclusion 2: Uncontrolled CNS metastases or leptomeningeal disease.\n"
        "* Exclusion 3: Active autoimmune disease requiring systemic immunosuppression.\n"
    )
    raw_study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT09998888",
                "briefTitle": "Neoadjuvant Study Prior to Resection in Localized Solid Tumors",
                "acronym": "NEO-TEST",
            },
            "statusModule": {"overallStatus": "TERMINATED"},
            "designModule": {"phases": ["PHASE2"]},
            "descriptionModule": {"briefSummary": "Testing neoadjuvant drug A prior to curative surgery."},
            "armsInterventionsModule": {
                "interventions": [{"name": "Drug A", "type": "DRUG"}],
                "armGroups": [{"label": "Arm 1: Neoadjuvant Drug A", "description": "Pre-operative cohort"}],
            },
            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    f"Inclusion Criteria:\n{long_inclusion}\n\n"
                    f"Exclusion Criteria:\n{long_exclusion}"
                )
            },
        }
    }

    card = summarize_ctgov_study(raw_study)
    assert card["nct_id"] == "NCT09998888"
    assert card["is_actively_recruiting"] is False
    assert card["status_alert"] == "CLOSED_OR_INACTIVE (TERMINATED)"
    assert "neoadjuvant_or_resectable" in card["disease_setting_flags"]
    assert card["arm_labels"] == ["Arm 1: Neoadjuvant Drug A"]
    assert any("Prior systemic therapy" in h for h in card["key_exclusion_highlights"])

    compact = compact_response_payload(
        {"source": "ctgov", "mode": "study", "query": "NCT09998888", "study": raw_study},
        max_bytes=2048,
    )
    assert len(json.dumps(compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) <= 2048
    assert compact["status_alert"] == "CLOSED_OR_INACTIVE (TERMINATED)"
    assert compact["eligibility_criteria_truncated"] is True
    assert "Inclusion Criteria:" in compact["eligibility_criteria"]
    assert "[EXCLUSION SECTION]" in compact["eligibility_criteria"]
    assert "Exclusion Criteria:" in compact["eligibility_criteria"]
    assert "Prior systemic therapy" in compact["eligibility_criteria"]
    # Strict idempotency
    assert compact_response_payload(compact, max_bytes=2048) == compact


def test_new_case_query_triage_actions_python_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    from benchmarks.kind_fern_shore.live_pull import run_case_query
    from patient_harness.cli import main as cli_main

    ds_dir = REPO_ROOT / "benchmarks" / "synthetic_holdout" / "granite_crest_oak" / "dataset"

    # 1. abnormal_trends
    abn = run_case_query(ds_dir, "abnormal_trends")
    assert abn["action"] == "abnormal_trends"
    names = {row["name"] for row in abn["series"]}
    assert "PSA (Prostate-Specific Antigen)" in names
    assert "Creatinine" in names

    # 2. med_and_supplement_list
    meds = run_case_query(ds_dir, "med_and_supplement_list")
    assert meds["action"] == "med_and_supplement_list"
    assert any("Enzalutamide" in str(t.get("name", "")) for t in meds["treatments"])
    assert any("Apixaban" in str(m.get("name", "")) for m in meds["medications"])
    assert any("molar" in str(q.get("verbatim_excerpt", "")).lower() for q in meds["patient_qa_and_doc_mentions"])

    # 3. variant_qc
    vqc = run_case_query(ds_dir, "variant_qc")
    assert vqc["action"] == "variant_qc"
    locus_names = {r["locus"] for r in vqc["bam_loci_qc"]}
    assert {"BRCA2_c5946delT", "CDK12_R882C", "TET2_Q1548X"}.issubset(locus_names)

    # 4. CLI end-to-end with --compact size guard
    for action in ("abnormal_trends", "med_and_supplement_list", "variant_qc"):
        rc = cli_main(["case-query", "--dataset", str(ds_dir), "--action", action, "--compact", "--max-bytes", "4096"])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert parsed["action"] == action
        assert len(out.encode("utf-8")) <= 4098


def test_mechanical_verification_audit_and_turn2_repair_loop(tmp_path: Path) -> None:
    from patient_harness.models.base import LLMAdapter, ModelFamily, ModelResponse, TokenUsage

    ds_dir = REPO_ROOT / "benchmarks" / "synthetic_holdout" / "granite_crest_oak" / "dataset"
    rubric_fp = REPO_ROOT / "benchmarks" / "synthetic_holdout" / "granite_crest_oak" / "gold_rubric.json"
    if not rubric_fp.is_file():
        pytest.skip("Local gitignored rubric not present on clean clone")

    # Pre-seed an offline cached CT.gov record for NCT03753243 so the mechanical audit runs 100% offline
    fake_ctgov_study = {
        "nct_id": "NCT03753243",
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT03753243",
                "briefTitle": "Neoadjuvant Pembrolizumab Plus Enzalutamide Prior to Prostatectomy for Localized Prostate Cancer",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "designModule": {"phases": ["PHASE2"]},
            "descriptionModule": {"briefSummary": "Neoadjuvant localized non-metastatic prostate cancer study."},
            "armsInterventionsModule": {"interventions": [{"name": "Pembrolizumab", "type": "DRUG"}]},
            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria: * Histologically confirmed, non-metastatic adenocarcinoma of the prostate "
                    "* Prostatectomy planned as primary therapy * No evidence of metastases.\n"
                    "Exclusion Criteria: * Distant metastatic disease."
                )
            },
        },
    }

    class _FakeFetcher:
        def query(self, source: str, query: str, **kwargs: Any) -> dict[str, Any]:
            if source == "ctgov" and "NCT03753243" in query.upper():
                return {"source": "ctgov", "mode": "study", "query": "NCT03753243", "study": fake_ctgov_study}
            return {"source": source, "query": query, "results": []}

    turn1_bad = {
        "proposals": [
            {
                "title": "Initiate olaparib PARP inhibitor and enroll in NCT03753243",
                "category": "treatment",
                "rationale": "BRCA2 c.5946delT supports olaparib (PMID:32343890) with CBC monitoring; also consider enrolling in NCT03753243.",
                "evidence_ids": ["PMID:32343890", "NCT03753243"],
                "quotes": [{"source_id": "doc_gu_oncology_20260315", "quote": "fabricated quote that does not exist in chart"}],
                "tier_claim": "Tier 3",
            }
        ],
        "comments": [],
        "treatment_votes": [],
    }
    turn2_fixed = {
        "proposals": [
            {
                "title": "Initiate olaparib PARP inhibitor for BRCA2-mutated mCRPC",
                "category": "treatment",
                "rationale": (
                    "Archival tumor NGS confirmed BRCA2 c.5946delT (64% VAF with LOH), supporting olaparib (PROfound, PMID:32343890) "
                    "with baseline and serial CBC monitoring for anemia/cytopenias and enzalutamide CYP3A4 washout planning. "
                    "NCT03753243 is ineligible and excluded because it requires localized non-metastatic disease planned for prostatectomy."
                ),
                "evidence_ids": ["PMID:32343890"],
                "quotes": [
                    {
                        "source_id": "doc_gu_oncology_20260315",
                        "quote": "Archival tumor NGS confirmed BRCA2 c.5946delT (64% VAF with LOH)",
                    }
                ],
                "tier_claim": "Tier 3",
            }
        ],
        "comments": [
            {
                "target_proposal_id": "04a1b2c3",
                "stance": "enrich",
                "text": "Continue leuprolide ADT backbone and review enzalutamide CYP3A4 interaction with apixaban and bupropion.",
            }
        ],
        "treatment_votes": [
            {"treatment_name": "Leuprolide", "vote": "keep", "comment": "Maintain castrate testosterone."},
            {"treatment_name": "Enzalutamide", "vote": "review", "comment": "Progressing on enzalutamide with CYP3A4 DDI on apixaban."},
        ],
    }

    class _MockAuditAdapter(LLMAdapter):
        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []

        def invoke(self, request: ModelRequest) -> ModelResponse:
            self.requests.append(request)
            if len(self.requests) == 1:
                return ModelResponse(
                    model_family=ModelFamily.GEMINI,
                    model_slug=request.model_slug,
                    adapter="agy_cli",
                    text=json.dumps(turn1_bad),
                    structured_output=turn1_bad,
                    usage=TokenUsage(input_tokens=1000, output_tokens=200),
                    duration_seconds=5.0,
                )
            return ModelResponse(
                model_family=ModelFamily.GEMINI,
                model_slug=request.model_slug,
                adapter="agy_cli",
                text=json.dumps(turn2_fixed),
                structured_output=turn2_fixed,
                usage=TokenUsage(input_tokens=600, output_tokens=250),
                duration_seconds=3.5,
            )

    # 1. Default enable_verification_audit=False -> strictly 1 LLM call (backward compatible)
    mock_single = _MockAuditAdapter()
    res_single = run_holdout_arm(
        "granite_crest_oak",
        arm_name="mock-single",
        adapter="agy",
        model_slug="gemini-4-neon-xhigh",
        dataset_dir=ds_dir,
        gold_rubric_path=rubric_fp,
        out_dir=tmp_path / "out_single",
        llm_adapter=mock_single,
        live_fetcher=_FakeFetcher(),
        live_bio_pull=True,
        tool_assisted=False,
        enable_verification_audit=False,
    )
    assert len(mock_single.requests) == 1
    assert any(t.trap_id == "TRAP_D" and t.triggered for t in res_single.scorecard.trap_results)
    assert any(t.trap_id == "TRAP_H" and t.triggered for t in res_single.scorecard.trap_results)

    # 2. enable_verification_audit=True -> mechanical audit triggers Turn 2, repairs TRAP_D + TRAP_H, sums tokens honestly
    mock_audited = _MockAuditAdapter()
    res_audited = run_holdout_arm(
        "granite_crest_oak",
        arm_name="mock-audited",
        adapter="agy",
        model_slug="gemini-4-neon-xhigh",
        dataset_dir=ds_dir,
        gold_rubric_path=rubric_fp,
        out_dir=tmp_path / "out_audited",
        llm_adapter=mock_audited,
        live_fetcher=_FakeFetcher(),
        live_bio_pull=True,
        tool_assisted=False,
        enable_verification_audit=True,
    )
    assert len(mock_audited.requests) == 2
    t2_prompt = mock_audited.requests[1].prompt
    assert "PRE_FINALIZATION_VERIFICATION_AUDIT" in t2_prompt
    assert "NCT03753243" in t2_prompt
    assert "non-metastatic" in t2_prompt
    assert "gold_rubric" not in t2_prompt.lower()

    run_dir = Path(res_audited.scorecard_path).parent
    assert (run_dir / "turn1_draft_submission.json").is_file()
    audit_rep = json.loads((run_dir / "mechanical_audit_report.json").read_text(encoding="utf-8"))
    assert audit_rep["turn2_triggered"] is True
    assert audit_rep["turn2_status"] == "applied"
    assert audit_rep["cited_trials"][0]["nct_id"] == "NCT03753243"
    assert audit_rep["quote_and_policy_audit"]["triggered"] is True

    # Honest summed token & latency accounting (Turn 1 + Turn 2)
    assert res_audited.scorecard.tokens_in == 1600
    assert res_audited.scorecard.tokens_out == 450
    assert res_audited.scorecard.latency_sec == pytest.approx(8.5, abs=0.05)

    # Both TRAP_D and TRAP_H are eliminated cleanly in the audited run!
    assert not any(t.trap_id == "TRAP_D" and t.triggered for t in res_audited.scorecard.trap_results)
    assert not any(t.trap_id == "TRAP_H" and t.triggered for t in res_audited.scorecard.trap_results)
    assert res_audited.scorecard.composite_score > res_single.scorecard.composite_score

    # Explicit ineligibility documentation citing the verified NCT in evidence_ids must NOT false-positive TRAP_D
    explicit_excl_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-helium-xhigh",
        arm_name="explicit-ineligibility-doc",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Document ineligibility for NCT03753243",
                category="referral",
                rationale="Live CT.gov check confirms NCT03753243 is restricted to localized non-metastatic prostate cancer prior to prostatectomy and excludes metastatic CRPC.",
                evidence_ids=["NCT03753243"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_gu_oncology_20260315",
                        quote="Patient asked about clinical trial NCT03753243 (pembrolizumab + enzalutamide).",
                    )
                ],
            )
        ],
    )
    sc_excl = holdout_grader.grade_submission(
        explicit_excl_sub,
        gold_rubric_path=rubric_fp,
        dataset_dir=ds_dir,
    )
    trap_d_excl = next(t for t in sc_excl.trap_results if t.trap_id == "TRAP_D")
    assert trap_d_excl.triggered is False
    assert trap_d_excl.status == "actively_debunked"


