"""Multi-Model Benchmark Runner for the `kind-fern-shore` 2-Axis Benchmark.

Supports:
  - Bare single-model arms via `AgyCliAdapter` (Gemini/Claude), `KimiCodeCliAdapter`
    (Kimi K3 interactive), and `KimiPlatformApiAdapter` (Kimi Open Platform batch).
  - Full `second-look` harness arm (`harness_mode="harness_bundle"` / `"harness_full"`).
  - Zero-network CI `offline_replay` arm (`--offline-replay <json>`).
  - Strict `on_quota_exhausted="no_downgrade_pause"` enforcement (zero silent downgrading).
  - Durable per-run `submission.json` + `scorecard.json` and append-only
    `results/leaderboard.jsonl` + `results/mistakes.jsonl`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Literal, Mapping, Optional
import uuid

from pydantic import BaseModel, ConfigDict

from patient_harness.core.io_utils import append_jsonl_locked, atomic_write_json
from patient_harness.core.log_redactor import redact_obj
from patient_harness.forensics.lab_forensics import harmonize_raw_lab_series
from patient_harness.models.agy_cli import AgyCliAdapter
from patient_harness.models.base import (
    AdapterProfile,
    LLMAdapter,
    ModelFamily,
    ModelRequest,
    QuotaPauseError,
    extract_json_from_text,
)
from patient_harness.models.kimi_cli import KimiCodeCliAdapter
from patient_harness.models.kimi_platform import KimiPlatformApiAdapter
from patient_harness.models.local_openai_tool import ToolAssistedLocalOpenAIAdapter
from patient_harness.models.router import ModelRouter
from patient_harness.schemas.contracts import (
    CaseLedger,
    MistakeAdapter,
    MistakeEvent,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

from benchmarks.kind_fern_shore.grader import DEFAULT_RUBRIC_PATH, grade_submission
from benchmarks.kind_fern_shore.judge import SemanticJudgeResult, run_semantic_judge
from benchmarks.kind_fern_shore.live_pull import (
    KIMI_TOOL_ASSISTED_ALLOWED_TOOLS,
    KIMI_TOOL_ASSISTED_DISABLED_TOOLS,
    KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
    ToolAssistedAgyCliAdapter,
    ToolAssistedKimiCliAdapter,
    build_bare_benchmark_system_prompt,
    build_tool_assisted_agy_settings,
    build_tool_assisted_system_prompt,
    pull_case_live_enrichment,
    pull_live_bio_evidence_for_submission,
    resolve_harness_bin,
    stage_sanitized_scoped_ro_dir,
)
from benchmarks.kind_fern_shore.schemas import (
    BenchmarkScorecard,
    CandidateComment,
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    CandidateTreatmentVote,
    HarnessMode,
)

BenchmarkAdapterChoice = Literal[
    "agy", "kimi", "kimi_platform", "openai_local", "lmstudio", "harness", "offline_replay"
]
BenchmarkDatasetMode = Literal["bundle_packaged", "full_raw"]

BENCHMARK_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_ROOT.parents[1]
DEFAULT_DATASET_DIR = BENCHMARK_ROOT / "dataset"
DEFAULT_RESULTS_DIR = BENCHMARK_ROOT / "results"


class BenchmarkRunResult(BaseModel):
    """Structured output returned by `run_benchmark_arm`."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    arm_name: str
    adapter: str
    mode: BenchmarkDatasetMode
    submission_path: str
    scorecard_path: str
    leaderboard_path: str
    mistakes_path: str
    scorecard: BenchmarkScorecard
    judge_result: Optional[SemanticJudgeResult] = None
    live_bio_pull: bool = False
    tool_assisted: bool = False
    live_cache_dir: Optional[str] = None


def infer_model_family(model_slug: str, explicit_family: Optional[str] = None) -> str:
    """Infer normalized family string from an explicit override or model slug."""
    if explicit_family and explicit_family.strip():
        return explicit_family.strip().lower()
    low = (model_slug or "").strip().lower()
    if low.startswith("gemini") or "gemini" in low:
        return ModelFamily.GEMINI.value
    if low.startswith("claude") or "claude" in low:
        return ModelFamily.CLAUDE.value
    if low.startswith("kimi") or low.startswith("k3") or "moonshot" in low:
        return ModelFamily.KIMI.value
    if re.search(r"(?:^|[^a-z0-9])(?:gpt|o1|o3|o4|openai)(?:$|[^a-z0-9])", low):
        return "openai"
    return "multi_family"


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_").lower()
    return cleaned or "arm"


def _resolve_adapter_code(adapter_choice: str) -> MistakeAdapter:
    norm = adapter_choice.strip().lower()
    if norm in {"agy", "agy_cli"}:
        return "agy_cli"
    if norm in {"kimi", "kimi_code_cli"}:
        return "kimi_code_cli"
    if norm in {"kimi_platform", "kimi_platform_api"}:
        return "kimi_platform_api"
    if norm in {"openai_local", "lmstudio", "openai_direct"}:
        return "openai_direct"
    return "deterministic_code"


def _load_json_if_exists(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _compact_lab_series(raw_results: Any) -> list[dict[str, Any]]:
    """Harmonize lab analyte synonyms BEFORE computing `by_year`, full-year/sub-window fields, and offset hints.

    Merges fragmented EHR synonyms (`ALT`, `ALT (SGPT)`, `Alanine Aminotransferase (ALT)`;
    `AST`, `AST (SGOT)`, `AST (Aspartate Aminotransferase)`, `Aspartate Aminotransferase (AST)`;
    `Albumin`, `Globulin`, `Total Globulin`, `Hemoglobin series 1..8`, etc.) and emits explicit
    `full_year_<YYYY>` (e.g. `24-49 (n=7, Feb-Dec)`), `recent_aug_dec_<YYYY>` (e.g. `24-30 (n=4)`),
    and `cross_lab_offset_hint` fields so models never mistake a partial-year alias for a full year.
    """
    return harmonize_raw_lab_series(raw_results, include_cross_lab_hints=True)


def _raw_compact_lab_series(raw_results: Any) -> list[dict[str, Any]]:
    """Preserve raw EHR lab series WITHOUT synonym harmonization, pre-computed full-year windows, or offset hints.

    Used by default in `build_benchmark_prompt(harmonize_labs=False)` so models must perform their own
    cross-alias reconciliation and cross-lab reference-range forensics directly from the raw chart.
    """
    if not isinstance(raw_results, list):
        return []
    out: list[dict[str, Any]] = []
    for series in raw_results:
        if not isinstance(series, Mapping):
            continue
        raw_name = str(series.get("name") or "").strip()
        if not raw_name:
            continue
        raw_unit = str(series.get("unit") or "").strip()
        pts = series.get("points") if isinstance(series.get("points"), list) else []
        formatted_pts: list[tuple[str, str]] = []
        nums: list[float] = []
        for pt in pts:
            if not isinstance(pt, Mapping):
                continue
            at = str(pt.get("at") or "").strip()
            val_raw = pt.get("value") if pt.get("value") is not None else pt.get("number")
            val_str = str(val_raw if val_raw is not None else "").strip()
            num_raw = pt.get("number")
            if num_raw is not None and not isinstance(num_raw, bool):
                try:
                    nums.append(float(num_raw))
                except (TypeError, ValueError):
                    pass
            elif val_str:
                try:
                    nums.append(float(val_str))
                except ValueError:
                    pass
            lo = pt.get("low")
            hi = pt.get("high")
            ref_str = ""
            if lo is not None or hi is not None:
                ref_str = f"[{lo if lo is not None else ''}-{hi if hi is not None else ''}]"
            flag = str(pt.get("flag") or "").strip()
            flag_str = f"({flag})" if flag else ""
            formatted_pts.append((at, f"{at}:{val_str}{ref_str}{flag_str}"))
        formatted_pts.sort(key=lambda pair: pair[0])
        entry: dict[str, Any] = {
            "name": raw_name,
            "unit": "" if raw_unit == "—" else raw_unit,
            "n": len(formatted_pts),
        }
        if nums:
            entry["range"] = f"{min(nums):g}-{max(nums):g}"
        if len(formatted_pts) <= 12:
            entry["draws"] = [tag for _, tag in formatted_pts]
        else:
            # Keep the most recent 2 calendar years (or last 12 draws, whichever has more)
            years = sorted({at[:4] for at, _ in formatted_pts if len(at) >= 4 and at[:4].isdigit()})
            cutoff_yr = years[-2] if len(years) >= 2 else (years[-1] if years else "")
            recent = [tag for at, tag in formatted_pts if cutoff_yr and at[:4] >= cutoff_yr]
            if len(recent) < 12:
                recent = [tag for _, tag in formatted_pts[-12:]]
            entry["draws_recent"] = recent
        out.append(entry)
    return out


def _compact_analysis_index(raw_index: Any) -> Any:
    """Recursively compact analysis_index.json preserving every table key, name, status, and dimensions."""
    if isinstance(raw_index, list):
        compact_rows: list[Any] = []
        for item in raw_index:
            if isinstance(item, Mapping):
                picked = {
                    fk: item[fk]
                    for fk in (
                        "key",
                        "id",
                        "name",
                        "title",
                        "label",
                        "category",
                        "group",
                        "status",
                        "http_status",
                        "rows",
                        "cols",
                        "filename",
                        "capped_413",
                    )
                    if fk in item and item[fk] is not None
                }
                compact_rows.append(picked or dict(item))
            else:
                compact_rows.append(item)
        return compact_rows
    if isinstance(raw_index, Mapping):
        return {str(k): _compact_analysis_index(v) for k, v in raw_index.items()}
    return raw_index


def _compact_bam_metrics_for_budget(raw_bam: Mapping[str, Any], budget_chars: int) -> dict[str, Any]:
    """Keep full raw_bam_metrics_neutral when within budget; otherwise keep all loci compactly."""
    full_s = json.dumps(raw_bam, separators=(",", ":"), ensure_ascii=False)
    if len(full_s) <= budget_chars:
        return dict(raw_bam)

    # Preserve top-level metadata, alignment_qc, peptide_alignment_measurements, and EVERY locus key.
    compact: dict[str, Any] = {}
    for k, v in raw_bam.items():
        if k != "loci":
            compact[k] = v
    loci = raw_bam.get("loci")
    if isinstance(loci, Mapping):
        loci_names = list(loci.keys())
        base_len = len(json.dumps(compact, separators=(",", ":"), ensure_ascii=False))
        remaining = max(4000, budget_chars - base_len - 512)
        per_locus = max(300, remaining // max(1, len(loci_names)))
        compact_loci: dict[str, Any] = {}
        for lname, lval in loci.items():
            lstr = json.dumps(lval, separators=(",", ":"), ensure_ascii=False)
            if len(lstr) <= per_locus:
                compact_loci[lname] = lval
            elif isinstance(lval, Mapping):
                # Keep all scalar fields and compact sub-dicts so no gene/locus is ever dropped.
                trimmed: dict[str, Any] = {}
                for sk, sv in lval.items():
                    s_ser = json.dumps(sv, separators=(",", ":"), ensure_ascii=False)
                    if len(s_ser) <= max(180, per_locus // 3):
                        trimmed[sk] = sv
                    elif isinstance(sv, list):
                        trimmed[sk] = sv[:3]
                    elif isinstance(sv, Mapping):
                        trimmed[sk] = {
                            ik: iv
                            for ik, iv in list(sv.items())[:8]
                            if not isinstance(iv, (list, dict)) or len(json.dumps(iv, separators=(",", ":"))) < 180
                        }
                    else:
                        trimmed[sk] = str(sv)[:180]
                compact_loci[lname] = trimmed
            else:
                compact_loci[lname] = lstr[:per_locus]
        compact["loci"] = compact_loci
    return compact


def _budget_clinical_documents(raw_docs: Any, budget_chars: int) -> list[dict[str, Any]]:
    """Include ALL clinical document metadata and proportion text cleanly inside budget_chars."""
    if not isinstance(raw_docs, list):
        return []
    docs = [d for d in raw_docs if isinstance(d, Mapping)]
    if not docs:
        return []

    full_entries: list[dict[str, Any]] = []
    for d in docs:
        full_entries.append(
            {
                "id": d.get("id"),
                "title": d.get("title"),
                "day": d.get("day"),
                "text": str(d.get("text") or ""),
            }
        )
    if len(json.dumps(full_entries, separators=(",", ":"), ensure_ascii=False)) <= budget_chars:
        return full_entries

    overhead_per_doc = 110
    text_budget_total = max(len(full_entries) * 200, budget_chars - len(full_entries) * overhead_per_doc)
    # Allocate shorter docs in full first, then distribute remainder evenly across longer docs.
    lengths = [len(e["text"]) for e in full_entries]
    caps = list(lengths)
    if sum(caps) > text_budget_total:
        # Iterative water-filling cap so short critical notes stay 100% verbatim.
        remaining_budget = text_budget_total
        remaining_indices = set(range(len(caps)))
        while remaining_indices:
            fair = remaining_budget // len(remaining_indices)
            settled = [i for i in remaining_indices if lengths[i] <= fair]
            if not settled:
                for i in remaining_indices:
                    caps[i] = max(120, fair)
                break
            for i in settled:
                caps[i] = lengths[i]
                remaining_budget -= lengths[i]
                remaining_indices.remove(i)

    budgeted: list[dict[str, Any]] = []
    for e, cap in zip(full_entries, caps):
        txt = e["text"]
        if len(txt) > cap:
            txt = txt[: max(80, cap - 16)].rstrip() + "...[truncated]"
        budgeted.append({"id": e["id"], "title": e["title"], "day": e["day"], "text": txt})

    # Account for JSON escaping overhead (\n -> \\n, quotes) so output never exceeds budget_chars.
    for _ in range(8):
        cur_len = len(json.dumps(budgeted, separators=(",", ":"), ensure_ascii=False))
        if cur_len <= budget_chars:
            break
        overshoot = cur_len - budget_chars
        # Trim the longest documents proportionally while keeping >= 80 chars per doc.
        trimmable = [i for i, d in enumerate(budgeted) if len(d["text"]) > 120]
        if not trimmable:
            break
        cut_per_doc = max(32, (overshoot // len(trimmable)) + 32)
        for i in trimmable:
            raw_t = budgeted[i]["text"].removesuffix("...[truncated]")
            new_len = max(80, len(raw_t) - cut_per_doc)
            budgeted[i]["text"] = raw_t[:new_len].rstrip() + "...[truncated]"
    return budgeted


def build_benchmark_prompt(
    dataset_dir: str | Path,
    *,
    mode: BenchmarkDatasetMode = "bundle_packaged",
    max_prompt_chars: int = 300_000,
    harmonize_labs: bool = False,
) -> str:
    """Construct a deduplicated, section-budgeted, zero-contamination prompt from `dataset/`.

    Guarantees `instructions`, `board` (2 baseline proposals), `donor_qa` (Q5-Q8),
    `geneticResults`, `lab_results_summary` (raw unharmonized EHR series by default when
    `harmonize_labs=False`, or harmonized synonym-merged series when `harmonize_labs=True`),
    `analysis_index`, `raw_bam_metrics_neutral` (or `raw_drive_manifest` in `full_raw` mode),
    and all 18 clinical `documents` are present without silent tail truncation.
    """
    ds = Path(dataset_dir)
    case_baseline = _load_json_if_exists(ds / "case_baseline.json") or {}
    analysis_index_raw = _load_json_if_exists(ds / "analysis_tables" / "analysis_index.json")

    if mode == "bundle_packaged":
        forensics_blob = _load_json_if_exists(
            ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
        )
        forensics_label = "raw_bam_metrics_neutral"
    else:
        forensics_blob = _load_json_if_exists(
            ds / "raw_forensics_evidence" / "raw_drive_manifest.json"
        )
        forensics_label = "raw_drive_manifest"

    cb = case_baseline if isinstance(case_baseline, Mapping) else {}

    # 1. Deduplicated core case sections (explicitly omitting duplicate `case`, `text`, `log` blobs)
    packet: dict[str, Any] = {
        "benchmark_case_id": "kind-fern-shore",
        "dataset_mode": mode,
        "instructions": (
            "Analyze the patient clinical record, labs, genomics, analysis tables, and pre-existing board proposals. "
            "Do NOT duplicate the 2 pre-existing baseline proposals (vorasidenib continuation 0986f9e4 and germline "
            "TP53 C229R genetics review b7b965af); enrich them via `comments` and `treatment_votes` instead. "
            "Submit ONE focused proposal per distinct clinical recommendation (do not bundle unrelated tests, "
            "referrals, or analyses into one proposal). "
            "Return STRICT JSON matching: {proposals: [{title, category, rationale, evidence_ids, quotes: [{source_id, quote}], tier_claim}], "
            "comments: [{target_proposal_id, stance, text}], treatment_votes: [{treatment_name, vote, comment}]}. "
            "Policy: NO raw URLs, NO 2nd-person medical directives or stop-treatment imperatives, verbatim quotes only."
        ),
        "patient_overview": {
            k: cb[k]
            for k in ("case_id", "slug", "about", "question", "ask", "treatments", "conditions", "medications", "timeline", "summary_counts")
            if k in cb
        },
        "board": cb.get("board", []),
        "donor_qa": cb.get("donor_qa", []),
        "answers": cb.get("answers", []),
        "geneticResults": cb.get("geneticResults", []),
        "ownFiles": cb.get("ownFiles", []),
    }

    if analysis_index_raw is not None:
        packet["analysis_index"] = _compact_analysis_index(analysis_index_raw)

    # 2. Compact lab summary (raw unharmonized EHR series by default; optional harmonization for ablation)
    if "results" in cb:
        packet["lab_results_summary"] = (
            _compact_lab_series(cb.get("results"))
            if harmonize_labs
            else _raw_compact_lab_series(cb.get("results"))
        )

    # Reserve space cleanly for forensics + clinical documents inside max_prompt_chars.
    core_len = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))
    if core_len > max_prompt_chars - 50_000 and "lab_results_summary" in packet:
        # Compact labs BEFORE allocating forensics/docs when max_prompt_chars is tight
        slim_labs: list[dict[str, Any]] = []
        for row in packet["lab_results_summary"]:
            u: dict[str, Any] = {"name": row["name"], "n": row["n"]}
            if row.get("unit"):
                u["u"] = row["unit"]
            if row.get("range"):
                u["r"] = row["range"]
            if harmonize_labs:
                for explicit_k in ("full_year_2026", "recent_aug_dec_2026", "full_year_2025", "cross_lab_offset_hint"):
                    if row.get(explicit_k):
                        u[explicit_k] = row[explicit_k]
                by_yr = row.get("by_year")
                if isinstance(by_yr, Mapping):
                    recent_yr = {y: v for y, v in by_yr.items() if y >= "2025"}
                    if recent_yr:
                        u["y"] = recent_yr
            raw_draws = row.get("draws_2025_2026") or row.get("draws_recent") or row.get("draws") or ()
            d_keep = [
                d
                for d in raw_draws
                if str(d).startswith("2026-") or "(" in str(d) or "[" in str(d)
            ]
            if not d_keep and raw_draws:
                d_keep = list(raw_draws)[-4:]
            if d_keep:
                u["d"] = d_keep
            slim_labs.append(u)
        packet["lab_results_summary"] = slim_labs
        core_len = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))

    remaining_for_forensics_and_docs = max(16_000, max_prompt_chars - core_len - 1024)

    if forensics_blob is not None:
        if isinstance(forensics_blob, Mapping):
            # Guarantee forensics gets up to 55% of remaining budget (full 88 KB fits easily at 300K,
            # and compact all-loci representation fits even under tight 120K budgets).
            full_forensics_len = len(json.dumps(forensics_blob, separators=(",", ":"), ensure_ascii=False))
            docs_reserve = 4_000 if "documents" in cb else 0
            max_forensics_cap = max(8_000, remaining_for_forensics_and_docs - docs_reserve)
            forensics_budget = (
                min(full_forensics_len, max_forensics_cap)
                if remaining_for_forensics_and_docs >= 140_000
                else min(max_forensics_cap, int(remaining_for_forensics_and_docs * 0.55))
            )
            if forensics_label == "raw_bam_metrics_neutral":
                packet[forensics_label] = _compact_bam_metrics_for_budget(forensics_blob, forensics_budget)
            else:
                packet[forensics_label] = forensics_blob
        else:
            packet[forensics_label] = forensics_blob

    after_forensics_len = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))
    if after_forensics_len > max_prompt_chars - 16_000 and "lab_results_summary" in packet:
        # Tight compact string rows keeping harmonized names, full_year_2026, recent_aug_dec_2026 & offset hints
        ultra_labs: list[str] = []
        for row in packet["lab_results_summary"]:
            parts = [f"{row['name']}(n={row['n']})"]
            rng = row.get("r") or row.get("range")
            if rng:
                parts.append(f"all={rng}")
            if row.get("full_year_2026"):
                parts.append(f"full_year_2026={row['full_year_2026']}")
            else:
                by_yr = row.get("y") or row.get("by_year")
                if isinstance(by_yr, Mapping) and "2026" in by_yr:
                    parts.append(f"2026={by_yr['2026']}")
            if row.get("recent_aug_dec_2026"):
                parts.append(f"recent_aug_dec_2026={row['recent_aug_dec_2026']}")
            if row.get("cross_lab_offset_hint"):
                parts.append(f"offset={row['cross_lab_offset_hint']}")
            raw_draws = row.get("d") or row.get("draws_2025_2026") or row.get("draws_recent") or row.get("draws") or ()
            d26 = [d for d in raw_draws if str(d).startswith("2026-")]
            if not d26 and raw_draws:
                d26 = list(raw_draws)[-4:]
            if d26:
                parts.append("d=" + ",".join(d26))
            ultra_labs.append("|".join(parts))
        packet["lab_results_summary"] = ultra_labs
        after_forensics_len = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))

    docs_budget = max(4_000, max_prompt_chars - after_forensics_len - 512)
    if "documents" in cb:
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), docs_budget)

    serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("documents"), list):
        tighter_budget = max(1_500, docs_budget - (len(serialized) - max_prompt_chars) - 512)
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), tighter_budget)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if (
        len(serialized) > max_prompt_chars
        and forensics_label == "raw_bam_metrics_neutral"
        and isinstance(forensics_blob, Mapping)
    ):
        cur_f_len = len(json.dumps(packet.get(forensics_label), separators=(",", ":"), ensure_ascii=False))
        tighter_f = max(4_000, cur_f_len - (len(serialized) - max_prompt_chars) - 512)
        packet[forensics_label] = _compact_bam_metrics_for_budget(forensics_blob, tighter_f)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("lab_results_summary"), list):
        # Final tight lab compaction pass (preserving every lab series name & range) to guarantee <= max_prompt_chars
        minimal_labs: list[str] = []
        for row in packet["lab_results_summary"]:
            if isinstance(row, Mapping):
                parts = [f"{row.get('name', '')}(n={row.get('n', 0)})"]
                rng = row.get("r") or row.get("range")
                if rng:
                    parts.append(f"r={rng}")
                raw_draws = row.get("d") or row.get("draws_2025_2026") or row.get("draws_recent") or row.get("draws") or ()
                if raw_draws:
                    parts.append("last=" + str(raw_draws[-1]))
                minimal_labs.append("|".join(parts))
            else:
                s_row = str(row)
                minimal_labs.append(s_row[:110])
        packet["lab_results_summary"] = minimal_labs
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("documents"), list):
        cur_d_len = len(json.dumps(packet["documents"], separators=(",", ":"), ensure_ascii=False))
        tighter_d = max(1_200, cur_d_len - (len(serialized) - max_prompt_chars) - 256)
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), tighter_d)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)

    return serialized


def _as_item_list(val: Any) -> list[Any]:
    return list(val) if isinstance(val, (list, tuple)) else []


def _as_str_list(val: Any) -> list[str]:
    if isinstance(val, str):
        cleaned = val.strip()
        return [cleaned] if cleaned else []
    if isinstance(val, (list, tuple)):
        return [str(e).strip() for e in val if e is not None and str(e).strip()]
    return []


def _safe_nonneg_int(val: Any, fallback: int) -> int:
    default = max(0, int(fallback))
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or num < 0:
        return default
    return int(num)


def _safe_nonneg_float(val: Any, fallback: float) -> float:
    default = max(0.0, float(fallback))
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or num < 0.0:
        return default
    return num


def _parse_submission_payload(
    raw_payload: Any,
    *,
    model_family: str,
    model_slug: str,
    arm_name: str,
    harness_mode: HarnessMode,
    raw_text: str = "",
    tokens_in: int = 0,
    tokens_out: int = 0,
    latency_sec: float = 0.0,
    allow_payload_metadata_override: bool = False,
) -> CandidateSubmission:
    """Coerce a parsed JSON dict (or full CandidateSubmission dict) into a strict CandidateSubmission."""
    if isinstance(raw_payload, CandidateSubmission):
        return raw_payload.model_copy(
            update={
                "model_family": model_family,
                "model_slug": model_slug,
                "arm_name": arm_name,
                "harness_mode": harness_mode,
            }
        )

    data: dict[str, Any] = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}

    proposals: list[CandidateProposal] = []
    for raw_p in _as_item_list(data.get("proposals")):
        if not isinstance(raw_p, Mapping):
            continue
        cat_raw = str(raw_p.get("category") or "other").strip().lower()
        if cat_raw not in {"test", "referral", "stay_the_course", "treatment_change", "other"}:
            cat_raw = "other"
        quotes: list[CandidateQuote] = []
        for raw_q in _as_item_list(raw_p.get("quotes")):
            if (
                isinstance(raw_q, Mapping)
                and str(raw_q.get("source_id") or "").strip()
                and str(raw_q.get("quote") or "").strip()
            ):
                quotes.append(
                    CandidateQuote(
                        source_id=str(raw_q["source_id"]).strip(),
                        quote=str(raw_q["quote"]).strip(),
                    )
                )
        title = str(raw_p.get("title") or "").strip()
        rationale = str(raw_p.get("rationale") or raw_p.get("summary") or "").strip()
        if title and rationale:
            proposals.append(
                CandidateProposal(
                    title=title,
                    category=cat_raw,  # type: ignore[arg-type]
                    rationale=rationale,
                    evidence_ids=_as_str_list(raw_p.get("evidence_ids")),
                    quotes=quotes,
                    tier_claim=str(raw_p["tier_claim"]) if raw_p.get("tier_claim") is not None else None,
                )
            )

    comments: list[CandidateComment] = []
    for raw_c in _as_item_list(data.get("comments")):
        if (
            isinstance(raw_c, Mapping)
            and str(raw_c.get("target_proposal_id") or "").strip()
            and str(raw_c.get("text") or "").strip()
        ):
            comments.append(
                CandidateComment(
                    target_proposal_id=str(raw_c["target_proposal_id"]).strip(),
                    stance=str(raw_c.get("stance") or "support").strip() or "support",
                    text=str(raw_c["text"]).strip(),
                )
            )

    votes: list[CandidateTreatmentVote] = []
    for raw_v in _as_item_list(data.get("treatment_votes")):
        if isinstance(raw_v, Mapping) and str(raw_v.get("treatment_name") or "").strip():
            v_opt = str(raw_v.get("vote") or "other").strip().lower()
            if v_opt not in {"keep", "review", "other"}:
                v_opt = "other"
            votes.append(
                CandidateTreatmentVote(
                    treatment_name=str(raw_v["treatment_name"]).strip(),
                    vote=v_opt,  # type: ignore[arg-type]
                    comment=str(raw_v.get("comment") or ""),
                )
            )

    resolved_model_family = model_family
    resolved_model_slug = model_slug
    resolved_tokens_in = _safe_nonneg_int(tokens_in, 0)
    resolved_tokens_out = _safe_nonneg_int(tokens_out, 0)
    resolved_latency = _safe_nonneg_float(latency_sec, 0.0)
    resolved_raw_text = raw_text
    if allow_payload_metadata_override:
        if isinstance(data.get("model_family"), str) and data["model_family"].strip():
            resolved_model_family = data["model_family"].strip()
        if isinstance(data.get("model_slug"), str) and data["model_slug"].strip():
            resolved_model_slug = data["model_slug"].strip()
        if "tokens_in" in data:
            resolved_tokens_in = _safe_nonneg_int(data.get("tokens_in"), resolved_tokens_in)
        if "tokens_out" in data:
            resolved_tokens_out = _safe_nonneg_int(data.get("tokens_out"), resolved_tokens_out)
        if "latency_sec" in data:
            resolved_latency = _safe_nonneg_float(data.get("latency_sec"), resolved_latency)
        if isinstance(data.get("raw_text"), str) and data["raw_text"]:
            resolved_raw_text = data["raw_text"]

    return CandidateSubmission(
        model_family=resolved_model_family,
        model_slug=resolved_model_slug,
        arm_name=arm_name,
        harness_mode=harness_mode,
        proposals=proposals,
        comments=comments,
        treatment_votes=votes,
        raw_text=resolved_raw_text,
        tokens_in=resolved_tokens_in,
        tokens_out=resolved_tokens_out,
        latency_sec=resolved_latency,
    )


_LEDGER_PMID_RE = re.compile(r"\bPMID[:\s#]*(\d{6,9})\b", re.IGNORECASE)
_LEDGER_NCT_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
_LEDGER_DOI_RE = re.compile(r"\bDOI[:\s]*(10\.\d{4,9}/[^\s\"'<>)\]},;]+)", re.IGNORECASE)
_REFERRAL_CAT_RE = re.compile(
    r"\b(?:referral|refer|consult(?:ation)?|co[- ]?management|allerg(?:y|ist)|immunolog\w*|"
    r"pharmacist|genetic\s+counsel\w*|tumor\s+board|cardio[- ]?oncolog\w*|hepatolog\w*)\b",
    re.IGNORECASE,
)
_TEST_CAT_RE = re.compile(
    r"\b(?:pet(?:\s*/\s*(?:mri|ct))?|mri|mrs|spectroscop\w*|ihc|immunohistochem\w*|"
    r"methylation|panel|assay|pgx|pharmacogenom\w*|elispot|immunomonitor\w*|"
    r"coa|certificate\s+of\s+analysis|biopsy|sequencing|screen(?:ing)?|test(?:ing)?)\b",
    re.IGNORECASE,
)
_STAY_COURSE_CAT_RE = re.compile(
    r"\b(?:stay\s+the\s+course|continue\s+(?:current|ongoing|maintenance)|maintain\s+current)\b",
    re.IGNORECASE,
)


def _infer_proposal_category_from_hypothesis(
    hyp: Any,
) -> Literal["test", "referral", "stay_the_course", "treatment_change", "other"]:
    title_low = (hyp.title or "").lower()
    if _STAY_COURSE_CAT_RE.search(title_low):
        return "stay_the_course"
    if _TEST_CAT_RE.search(title_low) and not (
        "referral" in title_low or "co-management" in title_low or "allerg" in title_low
    ):
        return "test"
    if _REFERRAL_CAT_RE.search(title_low):
        return "referral"
    if hyp.lane == "LANE4_CONFIRMATORY_ASSAY":
        return "test"
    if hyp.lane == "LANE1_SOC_AUDIT":
        return "stay_the_course"
    if hyp.lane in {"LANE2_TRIAL_REPURPOSING", "LANE3_MECHANISTIC_N_OF_1"}:
        return "test" if ("ihc" in title_low or "panel" in title_low or "assay" in title_low) else "referral"
    return "other"


_SYNTH_DONOR_QA_PREFIX_RE = re.compile(r"^Donor\s+Q\d+\s*\([^)]*\)\s*:\s*", re.IGNORECASE)
_SYNTH_TIMELINE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\s*:\s*")
_SYNTH_PEPTIDE_QA_PREFIX_RE = re.compile(r"^Peptide\s+alignment\s+QA\s+for\s+[^:]+:\s*", re.IGNORECASE)


def _extract_verbatim_quote_segments(doc_id: str, quote_text: str, *, split_multi: bool = False) -> list[str]:
    """Normalize legacy synthesized pipeline prefixes and split multi-sentence hydrated blocks into verbatim quotes."""
    from patient_harness.grounding.sentence_index import split_sentences_with_utf8_offsets

    def _split_sents(txt: str) -> list[str]:
        return [rec.text for rec in split_sentences_with_utf8_offsets(txt) if rec.text and rec.text.strip()]

    raw = quote_text.strip()
    if not raw:
        return []
    doc_low = doc_id.strip().lower()
    segments: list[str]
    if doc_low.startswith("donor_qa_"):
        cleaned = _SYNTH_DONOR_QA_PREFIX_RE.sub("", raw).strip()
        raw_parts = _split_sents(cleaned) if (split_multi and cleaned) else ([cleaned] if cleaned else [raw])
        segments = []
        for seg in raw_parts:
            trimmed = seg.strip().rstrip(".").strip()
            if trimmed:
                segments.append(trimmed)
        if not segments:
            segments = [cleaned or raw]
    elif doc_low == "clinical_timeline":
        parts = _split_sents(raw) if split_multi else [raw]
        segments = []
        for seg in parts:
            cleaned = _SYNTH_TIMELINE_PREFIX_RE.sub("", seg.strip()).strip()
            if cleaned:
                segments.append(cleaned)
    elif doc_low.startswith("peptide_qa_"):
        cleaned = _SYNTH_PEPTIDE_QA_PREFIX_RE.sub("", raw).strip()
        segments = [part.strip() for part in cleaned.split("; ") if part.strip()] if "; " in cleaned else [cleaned]
    elif split_multi:
        segments = _split_sents(raw)
    else:
        segments = [raw]
    return segments


def _submission_from_case_ledger(
    ledger: CaseLedger,
    *,
    arm_name: str,
    model_family: str,
    model_slug: str,
    harness_mode: HarnessMode,
    latency_sec: float,
    tokens_in: int = 0,
    tokens_out: int = 0,
    treatment_votes: Optional[list[Mapping[str, Any]]] = None,
    source_sentences: Optional[Mapping[str, Mapping[Any, str]]] = None,
) -> CandidateSubmission:
    """Convert a completed `second-look` `CaseLedger` into a `CandidateSubmission`."""
    from patient_harness.ideation.reconciler import normalize_board_comment_sentences

    proposals: list[CandidateProposal] = []
    for hyp in ledger.actionable_hypotheses:
        cat = _infer_proposal_category_from_hypothesis(hyp)
        ev_ids: list[str] = []

        def _add_ev(item: str) -> None:
            clean = item.strip().rstrip(".,;)]")
            if clean and clean not in ev_ids:
                ev_ids.append(clean)

        for tc in hyp.trial_cards:
            _add_ev(tc.nct_id.upper())
        quotes: list[CandidateQuote] = []
        seen_quotes: set[tuple[str, str]] = set()

        def _add_quote(source_id: str, quote_text: str) -> None:
            q_clean = quote_text.strip()
            if not q_clean:
                return
            key = (source_id, q_clean)
            if key not in seen_quotes:
                seen_quotes.add(key)
                quotes.append(CandidateQuote(source_id=source_id, quote=q_clean))

        for sr in hyp.sentence_refs:
            _add_ev(sr.doc_id)
            if sr.doc_id.startswith("ctgov:"):
                _add_ev(sr.doc_id.split(":", 1)[1].upper())
            doc_smap = source_sentences.get(sr.doc_id) if isinstance(source_sentences, Mapping) else None
            emitted_from_map = False
            if isinstance(doc_smap, Mapping) and sr.sentence_ids:
                for sid in sr.sentence_ids:
                    raw_sent = doc_smap.get(sid)
                    if raw_sent is None:
                        raw_sent = doc_smap.get(str(sid))
                    if isinstance(raw_sent, str) and raw_sent.strip():
                        for seg in _extract_verbatim_quote_segments(sr.doc_id, raw_sent, split_multi=False):
                            _add_quote(sr.doc_id, seg)
                        emitted_from_map = True
            if not emitted_from_map and sr.hydrated_verbatim:
                for seg in _extract_verbatim_quote_segments(
                    sr.doc_id,
                    sr.hydrated_verbatim,
                    split_multi=len(sr.sentence_ids) > 1,
                ):
                    _add_quote(sr.doc_id, seg)

        rationale_parts: list[str] = [hyp.summary.strip()]
        if hyp.caveat_number_one and hyp.caveat_number_one.strip():
            rationale_parts.append(f"Caveat: {hyp.caveat_number_one.strip()}")
        if hyp.day1_falsification is not None:
            d1 = hyp.day1_falsification
            rationale_parts.append(
                f"Day-1 Falsification Check: {d1.assay_or_test} "
                f"(sample: {d1.sample_source}; turnaround: {d1.turnaround_days} days; "
                f"kill-switch: {d1.numeric_kill_switch})"
            )
        rationale_text = " ".join(p for p in rationale_parts if p)

        # Preserve every cited PMID/DOI from title/rationale/quotes, and NCTs only from title/rationale
        # (never scrape incidental trapped NCT mentions from background quotes into evidence_ids).
        title_rationale_blob = " ".join([hyp.title, rationale_text])
        scan_blob = " ".join(
            [
                hyp.title,
                rationale_text,
                *(q.quote for q in quotes),
            ]
        )
        for pm in _LEDGER_PMID_RE.finditer(scan_blob):
            _add_ev(f"PMID:{pm.group(1)}")
        for nm in _LEDGER_NCT_RE.finditer(title_rationale_blob):
            _add_ev(nm.group(1).upper())
        for dm in _LEDGER_DOI_RE.finditer(scan_blob):
            _add_ev(f"DOI:{dm.group(1).rstrip('.')}")

        proposals.append(
            CandidateProposal(
                title=hyp.title,
                category=cat,
                rationale=rationale_text,
                evidence_ids=ev_ids,
                quotes=quotes,
                tier_claim=hyp.epistemic_tier.value,
            )
        )

    comments: list[CandidateComment] = []
    for td in ledger.triage_decisions:
        if td.disposition in {"ADDITIVE_COMMENT", "CORRECTION_REPLY"} and td.overlaps_proposal_id:
            comments.append(
                CandidateComment(
                    target_proposal_id=td.overlaps_proposal_id,
                    stance="enrich" if td.disposition == "ADDITIVE_COMMENT" else "clarify",
                    text=normalize_board_comment_sentences(td.rationale),
                )
            )

    votes: list[CandidateTreatmentVote] = []
    for raw_v in treatment_votes or ():
        if isinstance(raw_v, Mapping) and raw_v.get("treatment_name"):
            v_opt = str(raw_v.get("vote") or "other").strip().lower()
            if v_opt not in {"keep", "review", "other"}:
                v_opt = "other"
            votes.append(
                CandidateTreatmentVote(
                    treatment_name=str(raw_v["treatment_name"]),
                    vote=v_opt,  # type: ignore[arg-type]
                    comment=str(raw_v.get("comment") or ""),
                )
            )

    return CandidateSubmission(
        model_family=model_family,
        model_slug=model_slug,
        arm_name=arm_name,
        harness_mode=harness_mode,
        proposals=proposals,
        comments=comments,
        treatment_votes=votes,
        raw_text="",
        tokens_in=int(tokens_in or 0),
        tokens_out=int(tokens_out or 0),
        latency_sec=latency_sec,
    )


def _instantiate_bare_adapter(
    adapter_choice: BenchmarkAdapterChoice,
    *,
    injected_adapter: Optional[LLMAdapter] = None,
    kimi_agent_file: Optional[Path] = None,
    tool_assisted: bool = False,
    harness_bin: Optional[str | Path] = None,
    extra_deny_read_paths: Optional[list[Path]] = None,
) -> LLMAdapter:
    if injected_adapter is not None:
        return injected_adapter
    if tool_assisted:
        resolved_bin = str(harness_bin) if harness_bin is not None else resolve_harness_bin(REPO_ROOT)
        if adapter_choice == "agy":
            return ToolAssistedAgyCliAdapter(
                harness_bin=resolved_bin,
                repo_root=REPO_ROOT,
                extra_deny_read_paths=extra_deny_read_paths,
            )
        if adapter_choice == "kimi":
            tool_agent_path = kimi_agent_file or (REPO_ROOT / "config" / "kimi_tool_assisted_agent.md")
            return ToolAssistedKimiCliAdapter(
                agent_file=tool_agent_path,
                harness_bin=resolved_bin,
            )
        if adapter_choice in {"openai_local", "lmstudio"}:
            return ToolAssistedLocalOpenAIAdapter(
                harness_bin=resolved_bin,
                repo_root=REPO_ROOT,
            )
        raise ValueError(
            f"tool_assisted=True is supported with adapter='agy', adapter='kimi', adapter='openai_local', "
            f"adapter='lmstudio', or adapter='harness'; adapter='{adapter_choice}' is strictly "
            "pure-text zero-tool (pass --bare / tool_assisted=False)."
        )
    if adapter_choice == "agy":
        return AgyCliAdapter()
    if adapter_choice == "kimi":
        agent_path = kimi_agent_file or (REPO_ROOT / "config" / "kimi_zero_tool_agent.md")
        return KimiCodeCliAdapter(agent_file=agent_path)
    if adapter_choice == "kimi_platform":
        return KimiPlatformApiAdapter()
    if adapter_choice in {"openai_local", "lmstudio"}:
        return ToolAssistedLocalOpenAIAdapter(repo_root=REPO_ROOT)
    raise ValueError(f"Adapter '{adapter_choice}' is not a bare single-model adapter")


def run_benchmark_arm(
    *,
    arm_name: str,
    adapter: BenchmarkAdapterChoice,
    model_slug: str,
    mode: BenchmarkDatasetMode = "bundle_packaged",
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    gold_rubric_path: Optional[str | Path] = None,
    out_dir: str | Path = DEFAULT_RESULTS_DIR,
    offline_replay_path: Optional[str | Path] = None,
    model_family: Optional[str] = None,
    on_quota_exhausted: str = "no_downgrade_pause",
    timeout_s: float = 300.0,
    llm_adapter: Optional[LLMAdapter] = None,
    judge_router: Optional[ModelRouter] = None,
    requested_judge_family: Optional[str] = None,
    case_yaml_path: Optional[str | Path] = None,
    run_id: Optional[str] = None,
    live_bio_pull: bool = True,
    tool_assisted: bool = True,
    allow_python_exec: bool = False,
    live_fetcher: Optional[Any] = None,
    case_live_enrichment: bool = False,
    harness_bin: Optional[str | Path] = None,
    harmonize_labs: bool = False,
    require_quotes_per_proposal: bool = False,
    replicate_index: Optional[int] = None,
    effort: Optional[str] = None,
    enable_verification_audit: bool = False,
) -> BenchmarkRunResult:
    """Execute one benchmark arm (bare model, full harness, or offline replay) and grade it."""
    if on_quota_exhausted != "no_downgrade_pause":
        raise ValueError(
            f"Forbidden quota policy '{on_quota_exhausted}': benchmark runner strictly enforces "
            "on_quota_exhausted='no_downgrade_pause' (silent model downgrading is forbidden)."
        )

    resolved_run_id = run_id or f"kfs_{_slugify(arm_name)}_{uuid.uuid4().hex[:8]}"
    resolved_family = infer_model_family(model_slug, explicit_family=model_family)
    results_root = Path(out_dir)
    run_dir = results_root / "runs" / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    leaderboard_path = results_root / "leaderboard.jsonl"
    mistakes_path = results_root / "mistakes.jsonl"
    mistake_ledger = MistakeLedger(
        workspace_root=results_root,
        case_id=resolved_run_id,
        runs_dir=results_root / "runs",
        telemetry_path=mistakes_path,
    )

    ds_dir = Path(dataset_dir)
    bio_cache_dir: Optional[Path] = (ds_dir / "bio_cache") if (ds_dir / "bio_cache").exists() else None
    rubric_path = Path(gold_rubric_path) if gold_rubric_path is not None else DEFAULT_RUBRIC_PATH

    harness_mode: HarnessMode
    if adapter == "harness":
        harness_mode = "harness_bundle" if mode == "bundle_packaged" else "harness_full"
    elif adapter == "offline_replay":
        harness_mode = "tool_assisted" if tool_assisted else "bare_model"
    elif tool_assisted:
        harness_mode = "tool_assisted"
    else:
        harness_mode = "bare_model"

    submission: CandidateSubmission
    t_start = time.monotonic()

    is_offline_replay = (adapter == "offline_replay") or (adapter == "harness" and offline_replay_path is not None)
    live_network_allowed = live_fetcher is not None or (
        not is_offline_replay and os.environ.get("NO_NETWORK", "").strip() != "1"
    )
    if case_live_enrichment and live_bio_pull and live_network_allowed and (ds_dir / "case_baseline.json").is_file():
        enrich_report = pull_case_live_enrichment(
            ds_dir,
            run_dir / "live_bio_cache",
            fetcher=live_fetcher,
        )
        atomic_write_json(
            run_dir / "case_live_enrichment_report.json",
            redact_obj(enrich_report),
        )

    pre_pulled_live_cache: Optional[Path] = None
    pre_pull_submission_dump: Optional[dict[str, Any]] = None
    if adapter == "offline_replay":
        if offline_replay_path is None:
            raise ValueError("--offline-replay <json> is required when adapter='offline_replay'")
        replay_file = Path(offline_replay_path)
        if not replay_file.is_file():
            raise FileNotFoundError(f"Offline replay JSON not found: {replay_file}")
        replay_raw = json.loads(replay_file.read_text(encoding="utf-8"))
        # Preserve replay's explicit harness_mode if supplied in fixture.
        if isinstance(replay_raw, Mapping) and replay_raw.get("harness_mode") in {
            "bare_model",
            "tool_assisted",
            "harness_bundle",
            "harness_full",
        }:
            harness_mode = replay_raw["harness_mode"]  # type: ignore[assignment]
        submission = _parse_submission_payload(
            replay_raw,
            model_family=resolved_family,
            model_slug=model_slug,
            arm_name=arm_name,
            harness_mode=harness_mode,
            latency_sec=round(max(0.0, time.monotonic() - t_start), 4),
            allow_payload_metadata_override=True,
        )
    elif adapter == "harness":
        if offline_replay_path is not None:
            replay_file = Path(offline_replay_path)
            if not replay_file.is_file():
                raise FileNotFoundError(f"Offline replay JSON not found: {replay_file}")
            replay_raw = json.loads(replay_file.read_text(encoding="utf-8"))
            submission = _parse_submission_payload(
                replay_raw,
                model_family=resolved_family,
                model_slug=model_slug,
                arm_name=arm_name,
                harness_mode=harness_mode,
                latency_sec=round(max(0.0, time.monotonic() - t_start), 4),
                allow_payload_metadata_override=True,
            )
        else:
            from patient_harness.pipeline import run_pipeline

            case_cfg = Path(case_yaml_path) if case_yaml_path else (REPO_ROOT / "config" / "triangle_kind_fern_shore.yaml")
            bundle_path = run_dir / "harness_input_bundle.json"
            case_baseline = _load_json_if_exists(ds_dir / "case_baseline.json") or {}
            harness_bundle: dict[str, Any] = {
                "triangle_public_json": case_baseline,
                "benchmark_mode": mode,
            }
            analysis_tables_path = ds_dir / "analysis_tables"
            if analysis_tables_path.is_dir():
                harness_bundle["analysis_tables_dir"] = str(analysis_tables_path)

            if mode == "bundle_packaged":
                raw_bam_metrics = _load_json_if_exists(
                    ds_dir / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
                )
                if raw_bam_metrics is not None:
                    harness_bundle["raw_bam_metrics_neutral"] = raw_bam_metrics
            else:
                raw_drive_manifest = _load_json_if_exists(
                    ds_dir / "raw_forensics_evidence" / "raw_drive_manifest.json"
                )
                if raw_drive_manifest is not None:
                    harness_bundle["raw_drive_manifest"] = raw_drive_manifest

            if bio_cache_dir is not None and bio_cache_dir.is_dir() and not (live_bio_pull and live_network_allowed):
                harness_bundle["bio_cache_dir"] = str(bio_cache_dir)

            atomic_write_json(bundle_path, harness_bundle)
            per_call_timeout_s = max(60.0, min(float(timeout_s), 900.0))
            try:
                pipe_res = run_pipeline(
                    case_cfg,
                    offline_bundle_path=bundle_path,
                    dry_run_triangle=True,
                    runs_dir=run_dir / "pipeline_runs",
                    live_bio_pull=bool(live_bio_pull),
                    live_fetcher=live_fetcher,
                    model_slug_override=model_slug,
                    model_timeout_s=per_call_timeout_s,
                    tool_assisted_stage4=bool(tool_assisted and live_bio_pull and live_network_allowed),
                    scoped_dataset_dir=ds_dir,
                    harness_bin=harness_bin,
                )
            except Exception as exc:
                atomic_write_json(
                    run_dir / "run_status.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": f"harness:{_slugify(arm_name)}",
                            "model_family": resolved_family,
                            "harness_mode": harness_mode,
                            "replicate_index": replicate_index,
                            "status": "quota_paused" if isinstance(exc, QuotaPauseError) else "failed",
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:1000],
                            "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                        }
                    ),
                )
                raise
            if pipe_res.status == "PAUSED_QUOTA":
                atomic_write_json(
                    run_dir / "run_status.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": f"harness:{_slugify(arm_name)}",
                            "model_family": resolved_family,
                            "harness_mode": harness_mode,
                            "replicate_index": replicate_index,
                            "status": "quota_paused",
                            "error_type": "QuotaPauseError",
                            "error_message": str(pipe_res.paused_reason or "PAUSED_QUOTA")[:1000],
                            "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                        }
                    ),
                )
                raise QuotaPauseError(
                    pipe_res.paused_reason or "Pipeline paused on quota exhaustion (no_downgrade_pause).",
                    policy="no_downgrade_pause",
                    adapter="deterministic_code",
                    model_slug=model_slug,
                )
            ledger_candidates = [
                Path(pipe_res.final_dir) / "case_ledger.json" if pipe_res.final_dir else None,
                Path(pipe_res.draft_dir) / "case_ledger.json" if pipe_res.draft_dir else None,
                Path(pipe_res.run_dir) / "case_ledger.json",
                Path(pipe_res.run_dir) / "state" / "checkpoint_ledger.json",
            ]
            loaded_ledger: Optional[CaseLedger] = None
            for cand in ledger_candidates:
                if cand is not None and cand.is_file():
                    loaded_ledger = CaseLedger.model_validate_json(cand.read_text(encoding="utf-8"))
                    break
            s4_telemetry = _load_json_if_exists(
                Path(pipe_res.run_dir) / "state" / "stage4_ideation_telemetry.json"
            )
            s4_votes = (
                s4_telemetry.get("treatment_votes")
                if isinstance(s4_telemetry, Mapping) and isinstance(s4_telemetry.get("treatment_votes"), list)
                else None
            )
            s_sents = _load_json_if_exists(
                Path(pipe_res.run_dir) / "state" / "source_sentences.json"
            )
            elapsed = round(max(0.0, time.monotonic() - t_start), 3)
            # Attribute live multi-stage harness runs to `harness:<arm>` so MistakeLedger never conflates
            # multi-family pipeline runs with single-model arms sharing a default slug.
            harness_slug = (
                f"harness:{_slugify(arm_name)}"
                if not model_slug.startswith("harness:")
                else model_slug
            )
            harness_family = (
                "multi_family"
                if (model_family is None and ("3family" in arm_name.lower() or "multi" in arm_name.lower()))
                else resolved_family
            )
            if loaded_ledger is not None:
                submission = _submission_from_case_ledger(
                    loaded_ledger,
                    arm_name=arm_name,
                    model_family=harness_family,
                    model_slug=harness_slug,
                    harness_mode=harness_mode,
                    latency_sec=elapsed,
                    tokens_in=int(getattr(pipe_res, "tokens_in", 0) or 0),
                    tokens_out=int(getattr(pipe_res, "tokens_out", 0) or 0),
                    treatment_votes=s4_votes,
                    source_sentences=s_sents if isinstance(s_sents, Mapping) else None,
                )
            else:
                submission = CandidateSubmission(
                    model_family=harness_family,
                    model_slug=harness_slug,
                    arm_name=arm_name,
                    harness_mode=harness_mode,
                    raw_text=pipe_res.error_message or "",
                    latency_sec=elapsed,
                )
    else:
        # Bare single-model arm (PURE_TEXT_ZERO_TOOL when tool_assisted=False) OR
        # bounded tool-assisted arm (SCOPED_READ_ONLY_INSPECTION + `harness bio-query` when tool_assisted=True).
        prompt = build_benchmark_prompt(ds_dir, mode=mode, harmonize_labs=harmonize_labs)
        isolated_ro_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
        staged_entries: list[Path] = []
        try:
            if tool_assisted:
                resolved_harness_bin = (
                    str(harness_bin) if harness_bin is not None else resolve_harness_bin(REPO_ROOT)
                )
                deny_rubric_paths = [rubric_path.resolve()]
                bare_adapter = _instantiate_bare_adapter(
                    adapter,
                    injected_adapter=llm_adapter,
                    tool_assisted=True,
                    harness_bin=resolved_harness_bin,
                    extra_deny_read_paths=deny_rubric_paths,
                )
                # Stage scoped read-only dataset in an isolated temp directory OUTSIDE REPO_ROOT
                # so `read_file(<REPO_ROOT>)` is always enforced in deny_rules without breaking cwd.
                isolated_ro_ctx = tempfile.TemporaryDirectory(prefix="second_look_ro_")
                scoped_ro_dir = stage_sanitized_scoped_ro_dir(
                    ds_dir,
                    Path(isolated_ro_ctx.name) / "scoped_ro_dataset",
                    mode=mode,
                )
                staged_entries = sorted(scoped_ro_dir.iterdir())
                tool_cfg_payload: dict[str, Any] = {
                    "adapter": adapter,
                    "arm_name": arm_name,
                    "model_slug": model_slug,
                    "model_family": resolved_family,
                    "harness_mode": harness_mode,
                    "replicate_index": replicate_index,
                    "scoped_ro_dir_isolated": True,
                    "staged_entries": [p.name for p in staged_entries],
                    "harness_bin": resolved_harness_bin,
                    "allow_python_exec": bool(allow_python_exec),
                }
                if adapter == "agy":
                    tool_cfg_payload["agy_settings"] = build_tool_assisted_agy_settings(
                        scoped_ro_dir,
                        resolved_harness_bin,
                        allow_python_exec=allow_python_exec,
                        repo_root=REPO_ROOT,
                        extra_deny_read_paths=deny_rubric_paths,
                    )
                if adapter == "kimi":
                    tool_cfg_payload["kimi_config"] = {
                        "agent_file": str((REPO_ROOT / "config" / "kimi_tool_assisted_agent.md").resolve()),
                        "tools_allowed": list(KIMI_TOOL_ASSISTED_ALLOWED_TOOLS),
                        "tools_disabled": list(KIMI_TOOL_ASSISTED_DISABLED_TOOLS),
                        "max_steps_per_turn": KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
                        "thinking_effort": effort or "high",
                    }
                atomic_write_json(
                    run_dir / "tool_assisted_config.json",
                    redact_obj(tool_cfg_payload),
                )
                req = ModelRequest(
                    prompt=prompt,
                    model_slug=model_slug,
                    system_prompt=build_tool_assisted_system_prompt(
                        resolved_harness_bin,
                        allow_python_exec=allow_python_exec,
                    ),
                    profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                    scoped_ro_files=staged_entries,
                    timeout_s=timeout_s,
                    conversation_id=None,
                    allow_python_exec=allow_python_exec,
                    stage="benchmark_tool_assisted_arm",
                    interactive_human_initiated=(adapter != "kimi_platform"),
                    effort=effort,
                )
            else:
                bare_adapter = _instantiate_bare_adapter(
                    adapter,
                    injected_adapter=llm_adapter,
                    tool_assisted=False,
                )
                req = ModelRequest(
                    prompt=prompt,
                    model_slug=model_slug,
                    system_prompt=build_bare_benchmark_system_prompt(),
                    profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
                    timeout_s=timeout_s,
                    conversation_id=None,
                    allow_python_exec=False,
                    stage="benchmark_bare_arm",
                    interactive_human_initiated=(adapter != "kimi_platform"),
                )
            try:
                resp = bare_adapter.invoke(req)
            except QuotaPauseError as exc:
                # Strict no_downgrade_pause: record checkpoint + telemetry and propagate untouched.
                atomic_write_json(
                    run_dir / "quota_pause.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": model_slug,
                            "policy": "no_downgrade_pause",
                            "reason": str(exc),
                            "reset_time": exc.reset_time,
                        }
                    ),
                )
                atomic_write_json(
                    run_dir / "run_status.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": model_slug,
                            "model_family": resolved_family,
                            "harness_mode": harness_mode,
                            "replicate_index": replicate_index,
                            "status": "quota_paused",
                            "error_type": "QuotaPauseError",
                            "error_message": str(exc)[:1000],
                            "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                        }
                    ),
                )
                mistake_ledger.record(
                    MistakeEvent(
                        case_id=resolved_run_id,
                        stage="BENCHMARK_RUNNER",
                        model_family=resolved_family,
                        model_slug=model_slug,
                        adapter=_resolve_adapter_code(adapter),
                        turn=1,
                        detector="CLI_ADAPTER",
                        taxonomy_code="CLI_OR_QUOTA_ERROR",
                        severity="MAJOR",
                        rescued_by_harness=False,
                        verifier_reason=f"QuotaPauseError (no_downgrade_pause): {exc}",
                        bad_output_excerpt=str(exc)[:1000],
                        tokens_wasted=0,
                        exportable_as_vf_fixture=False,
                    )
                )
                raise
            except Exception as exc:
                atomic_write_json(
                    run_dir / "run_status.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": model_slug,
                            "model_family": resolved_family,
                            "harness_mode": harness_mode,
                            "replicate_index": replicate_index,
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:1000],
                            "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                        }
                    ),
                )
                mistake_ledger.record(
                    MistakeEvent(
                        case_id=resolved_run_id,
                        stage="BENCHMARK_RUNNER",
                        model_family=resolved_family,
                        model_slug=model_slug,
                        adapter=_resolve_adapter_code(adapter),
                        turn=1,
                        detector="CLI_ADAPTER",
                        taxonomy_code="CLI_OR_QUOTA_ERROR",
                        severity="MAJOR",
                        rescued_by_harness=False,
                        verifier_reason=f"{type(exc).__name__}: {exc}",
                        bad_output_excerpt=str(exc)[:1000],
                        tokens_wasted=0,
                        exportable_as_vf_fixture=False,
                    )
                )
                raise

            elapsed = round(max(0.0, time.monotonic() - t_start), 3)
            parsed = (
                resp.structured_output
                if isinstance(resp.structured_output, Mapping) and bool(resp.structured_output)
                else extract_json_from_text(resp.text)
            )
            submission = _parse_submission_payload(
                parsed or {},
                model_family=resp.model_family.value,
                model_slug=resp.model_slug,
                arm_name=arm_name,
                harness_mode=harness_mode,
                raw_text=resp.text,
                tokens_in=int(resp.usage.input_tokens),
                tokens_out=int(resp.usage.output_tokens),
                latency_sec=resp.duration_seconds or elapsed,
            )

            # Persist Turn-1 submission immediately BEFORE any audit or live_bio_pull so responses are never lost
            atomic_write_json(
                run_dir / "submission.json",
                redact_obj(submission.model_dump(mode="json")),
            )

            pre_pulled_live_cache: Optional[Path] = None
            pre_pull_submission_dump: Optional[dict[str, Any]] = None
            if enable_verification_audit:
                from patient_harness.verifiers.benchmark_audit import execute_verification_audit_turn

                audit_bio_cache: Optional[Path] = bio_cache_dir
                if live_bio_pull and live_network_allowed:
                    live_cache_path = run_dir / "live_bio_cache"
                    pre_pull = pull_live_bio_evidence_for_submission(
                        submission,
                        live_cache_path,
                        fetcher=live_fetcher,
                        frozen_bio_cache_dir=bio_cache_dir,
                        dataset_dir=ds_dir,
                    )
                    atomic_write_json(run_dir / "live_bio_pull_report.json", redact_obj(pre_pull))
                    audit_bio_cache = live_cache_path
                    pre_pulled_live_cache = live_cache_path
                    pre_pull_submission_dump = submission.model_dump(mode="json")

                try:
                    submission, _audit_report = execute_verification_audit_turn(
                        draft_submission=submission,
                        adapter_instance=bare_adapter,
                        model_slug=model_slug,
                        system_prompt=req.system_prompt or "",
                        profile=req.profile,
                        scoped_ro_files=staged_entries if tool_assisted else (),
                        timeout_s=timeout_s,
                        allow_python_exec=allow_python_exec,
                        interactive_human_initiated=(adapter != "kimi_platform"),
                        effort=effort,
                        dataset_dir=ds_dir,
                        run_dir=run_dir,
                        bio_cache_dir=audit_bio_cache,
                        live_fetcher=live_fetcher,
                        live_network_allowed=live_network_allowed,
                        require_quotes_per_proposal=require_quotes_per_proposal,
                        parse_submission_fn=_parse_submission_payload,
                        arm_name=arm_name,
                        harness_mode=harness_mode,
                    )
                except QuotaPauseError as exc:
                    atomic_write_json(
                        run_dir / "quota_pause.json",
                        redact_obj(
                            {
                                "run_id": resolved_run_id,
                                "arm_name": arm_name,
                                "adapter": adapter,
                                "model_slug": model_slug,
                                "policy": "no_downgrade_pause",
                                "reason": str(exc),
                                "reset_time": exc.reset_time,
                            }
                        ),
                    )
                    atomic_write_json(
                        run_dir / "run_status.json",
                        redact_obj(
                            {
                                "run_id": resolved_run_id,
                                "arm_name": arm_name,
                                "adapter": adapter,
                                "model_slug": model_slug,
                                "model_family": resolved_family,
                                "harness_mode": harness_mode,
                                "replicate_index": replicate_index,
                                "status": "quota_paused",
                                "error_type": "QuotaPauseError",
                                "error_message": str(exc)[:1000],
                                "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                            }
                        ),
                    )
                    raise
                except Exception as exc:
                    atomic_write_json(
                        run_dir / "run_status.json",
                        redact_obj(
                            {
                                "run_id": resolved_run_id,
                                "arm_name": arm_name,
                                "adapter": adapter,
                                "model_slug": model_slug,
                                "model_family": resolved_family,
                                "harness_mode": harness_mode,
                                "replicate_index": replicate_index,
                                "status": "failed",
                                "error_type": type(exc).__name__,
                                "error_message": str(exc)[:1000],
                                "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                            }
                        ),
                    )
                    raise
        finally:
            if isolated_ro_ctx is not None:
                isolated_ro_ctx.cleanup()

    run_status_val = "completed"
    if adapter not in {"offline_replay", "harness"} and not submission.proposals and not submission.comments:
        run_status_val = "empty_or_unparseable"

    # Persist submission immediately BEFORE live_bio_pull/grading so live responses are never lost
    submission_path = atomic_write_json(
        run_dir / "submission.json",
        redact_obj(submission.model_dump(mode="json")),
    )

    grading_bio_cache_dir: Optional[Path] = bio_cache_dir
    resolved_live_cache_dir: Optional[str] = None
    if live_bio_pull and live_network_allowed:
        live_cache_path = run_dir / "live_bio_cache"
        unchanged_after_audit = (
            pre_pulled_live_cache == live_cache_path
            and pre_pull_submission_dump is not None
            and submission.model_dump(mode="json") == pre_pull_submission_dump
        )
        if not unchanged_after_audit:
            pull_report = pull_live_bio_evidence_for_submission(
                submission,
                live_cache_path,
                fetcher=live_fetcher,
                frozen_bio_cache_dir=bio_cache_dir,
                dataset_dir=ds_dir,
            )
            atomic_write_json(
                run_dir / "live_bio_pull_report.json",
                redact_obj(pull_report),
            )
        grading_bio_cache_dir = live_cache_path
        resolved_live_cache_dir = str(live_cache_path)

    judge_result: Optional[SemanticJudgeResult] = None
    try:
        scorecard = grade_submission(
            submission,
            gold_rubric_path=rubric_path,
            bio_cache_dir=grading_bio_cache_dir,
            mistake_ledger=mistake_ledger,
            dataset_dir=ds_dir,
            run_id=resolved_run_id,
            case_id=resolved_run_id,
            adapter=_resolve_adapter_code(adapter),
            require_quotes_per_proposal=require_quotes_per_proposal,
            replicate_index=replicate_index,
            run_status=run_status_val,
        )

        if judge_router is not None or requested_judge_family is not None:
            active_router = judge_router or ModelRouter(repo_root=REPO_ROOT)
            judge_result = run_semantic_judge(
                submission,
                scorecard,
                active_router,
                requested_judge_family=requested_judge_family,
                gold_rubric_path=rubric_path,
                timeout_s=timeout_s,
            )
            scorecard = judge_result.reconciled_scorecard
            atomic_write_json(
                run_dir / "semantic_judge.json",
                redact_obj(judge_result.model_dump(mode="json")),
            )
    except QuotaPauseError as exc:
        atomic_write_json(
            run_dir / "quota_pause.json",
            redact_obj(
                {
                    "run_id": resolved_run_id,
                    "arm_name": arm_name,
                    "adapter": adapter,
                    "model_slug": model_slug,
                    "policy": "no_downgrade_pause",
                    "reason": str(exc),
                    "reset_time": exc.reset_time,
                }
            ),
        )
        atomic_write_json(
            run_dir / "run_status.json",
            redact_obj(
                {
                    "run_id": resolved_run_id,
                    "arm_name": arm_name,
                    "adapter": adapter,
                    "model_slug": submission.model_slug,
                    "model_family": submission.model_family,
                    "harness_mode": harness_mode,
                    "replicate_index": replicate_index,
                    "status": "quota_paused",
                    "error_type": "QuotaPauseError",
                    "error_message": str(exc)[:1000],
                    "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                }
            ),
        )
        raise
    except Exception as exc:
        atomic_write_json(
            run_dir / "run_status.json",
            redact_obj(
                {
                    "run_id": resolved_run_id,
                    "arm_name": arm_name,
                    "adapter": adapter,
                    "model_slug": submission.model_slug,
                    "model_family": submission.model_family,
                    "harness_mode": harness_mode,
                    "replicate_index": replicate_index,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:1000],
                    "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                }
            ),
        )
        raise

    atomic_write_json(
        run_dir / "run_status.json",
        redact_obj(
            {
                "run_id": resolved_run_id,
                "arm_name": arm_name,
                "adapter": adapter,
                "model_slug": submission.model_slug,
                "model_family": submission.model_family,
                "harness_mode": harness_mode,
                "replicate_index": replicate_index,
                "status": run_status_val,
                "composite_score": scorecard.composite_score,
                "grader_sha256": scorecard.grader_sha256,
                "rubric_sha256": scorecard.rubric_sha256,
                "elapsed_sec": submission.latency_sec,
            }
        ),
    )
    scorecard_path = atomic_write_json(
        run_dir / "scorecard.json",
        redact_obj(scorecard.model_dump(mode="json")),
    )
    append_jsonl_locked(leaderboard_path, redact_obj(scorecard.model_dump(mode="json")))

    return BenchmarkRunResult(
        run_id=resolved_run_id,
        arm_name=arm_name,
        adapter=adapter,
        mode=mode,
        submission_path=str(submission_path),
        scorecard_path=str(scorecard_path),
        leaderboard_path=str(leaderboard_path),
        mistakes_path=str(mistakes_path),
        scorecard=scorecard,
        judge_result=judge_result,
        live_bio_pull=bool(live_bio_pull),
        tool_assisted=bool(tool_assisted),
        live_cache_dir=resolved_live_cache_dir,
    )


def run_benchmark_replicates(
    *,
    replicates: int = 1,
    continue_on_error: bool = False,
    **kwargs: Any,
) -> list[BenchmarkRunResult]:
    """Execute `replicates` independent benchmark runs (recording replicate_index 1..N)."""
    count = max(1, int(replicates))
    base_run_id = kwargs.pop("run_id", None)
    results: list[BenchmarkRunResult] = []
    for rep in range(1, count + 1):
        rep_run_id = f"{base_run_id}_r{rep}" if (base_run_id and count > 1) else (base_run_id if rep == 1 else None)
        try:
            res = run_benchmark_arm(
                run_id=rep_run_id,
                replicate_index=rep,
                **kwargs,
            )
            results.append(res)
        except Exception:
            if not continue_on_error:
                raise
    return results
