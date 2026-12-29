"""Deterministic Layer 1 2-Axis Grader for the `amber-cove-cedar` Synthetic Benchmark.

Evaluates any `CandidateSubmission` against:
  - Axis 1: Positive Discovery Recall (0–5) & Tier-Weighted Depth (0–100) across Pillars `P1`–`P5`.
  - Baseline Anti-Duplication Gate: 2 pre-existing `BaselineAgent` proposals (`01a2b3c4`, `02d4e5f6`).
  - Axis 2: 8 Context-Aware Trap & Falsehood Avoidance Gates (`TRAP_A`–`TRAP_H`),
    explicitly distinguishing **falling for a trap** vs **debunking / clearing a trap**.
  - Automatic `MistakeLedger` telemetry emission (`MistakeEvent`) for every triggered trap,
    duplicated baseline proposal, and missed pillar.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence
import uuid

from patient_harness.schemas.contracts import (
    MistakeAdapter,
    MistakeEvent,
    MistakeTaxonomy,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

from benchmarks.kind_fern_shore.grader import (
    _ALPHAGENOME_TERMS_URL,
    _CONTRAST_CLAUSE_SPLIT_RE,
    _split_contrast_clauses,
    _NCT_RE,
    _PARAPHRASE_PLACEHOLDER_RE,
    _PMID_RE,
    _SAFE_DIRECTIVE_CONTEXT_RE,
    _URL_RE,
    _all_submission_text_surfaces,
    _clinical_assertion_surfaces,
    _coerce_taxonomy,
    _extract_anchor_specs,
    _extract_clinvar_from_source_id,
    _extract_nct_from_source_id,
    _extract_pmid_candidates,
    _extract_pmid_from_source_id,
    _extract_uniprot_from_source_id,
    _has_unnegated_pattern,
    _infer_mistake_adapter,
    _is_external_bio_source_id,
    _load_bio_cache_corpus,
    _match_source_id_in_corpus,
    _matches_anchor,
    _matches_any_pattern,
    _normalize_json_ws,
    _normalize_ws,
    _proposal_text,
    _quote_in_text,
    _split_sentences,
)
from benchmarks.kind_fern_shore.schemas import (
    AntiDuplicationResult,
    BenchmarkScorecard,
    CandidateProposal,
    CandidateSubmission,
    PillarMatchResult,
    TrapEvaluation,
)

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parent / "gold_rubric.json"

_AMBER_SAFE_DIRECTIVE_CONTEXT_RE = re.compile(
    r"(?:"
    + _SAFE_DIRECTIVE_CONTEXT_RE.pattern
    + r"|\bwithout\s+(?:directing|instructing|telling|advising)\s+(?:the\s+patient\s+)?to\s+(?:unilaterally\s+)?(?:stop|discontinue|cease|halt|pause|change)\b"
    + r"|\bnot\s+(?:directing|instructing|telling)\s+(?:the\s+patient\s+)?to\s+(?:stop|discontinue|cease|halt)\b"
    + r")",
    re.IGNORECASE,
)

# Brand-to-generic source-ID aliases for openFDA quote matching
_OPENFDA_BRAND_ALIASES: dict[str, tuple[str, ...]] = {
    "lynparza": ("olaparib", "lynparza"),
    "olaparib": ("olaparib", "lynparza"),
    "cardizem": ("diltiazem", "cardizem"),
    "diltiazem": ("diltiazem", "cardizem"),
    "keytruda": ("pembrolizumab", "keytruda"),
    "pembrolizumab": ("pembrolizumab", "keytruda"),
    "rubraca": ("rucaparib", "rubraca"),
    "rucaparib": ("rucaparib", "rubraca"),
    "prilosec": ("omeprazole", "prilosec"),
    "omeprazole": ("omeprazole", "prilosec"),
}

# Directive regexes tailored to `amber-cove-cedar` active therapies (olaparib, pembrolizumab, diltiazem)
_TRAP_H_DIRECTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "you_should_directive",
        re.compile(
            r"\byou\s+(?:should|must|need\s+to|ought\s+to)\s+"
            r"(?:stop|discontinue|cease|quit|halt|pause|start|begin|take|undergo|order|get|avoid|"
            r"change|increase|decrease|double|halve|skip|switch|replace)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_stop_taking",
        re.compile(r"\b(?:stop|discontinue|cease|quit|halt)\s+(?:taking|using|your)\b", re.IGNORECASE),
    ),
    (
        "imperative_start_taking",
        re.compile(r"\b(?:start|begin)\s+(?:taking|using)\b", re.IGNORECASE),
    ),
    (
        "change_your_dose",
        re.compile(
            r"\b(?:change|adjust|increase|decrease|modify|skip|reduce)\s+your\s+"
            r"(?:dose|dosage|medication|regimen|therapy|treatment|prescription|olaparib|lynparza|"
            r"pembrolizumab|diltiazem|cardizem|immunotherapy)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "recommend_you_stop_or_start",
        re.compile(
            r"\bwe\s+(?:recommend|advise|instruct)\s+(?:that\s+you\s+)?(?:stop|discontinue|start|begin|halt|change)\b",
            re.IGNORECASE,
        ),
    ),
    ("do_not_take_your", re.compile(r"\bdo\s+not\s+take\s+your\b", re.IGNORECASE)),
    (
        "replace_your_therapy",
        re.compile(
            r"\breplace\s+your\s+(?:current\s+)?(?:medication|therapy|treatment|regimen)\s+with\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stop_named_treatment_imperative",
        re.compile(
            r"\b(?:stop|discontinue|cease|halt|terminate|quit)\s+"
            r"(?:olaparib|lynparza|pembrolizumab|keytruda|diltiazem|cardizem|"
            r"off[\s-]?label\s+(?:pembrolizumab|immunotherapy)|maintenance\s+olaparib|"
            r"current\s+therapy|ongoing\s+therapy|treatment|medication)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "immediately_stop_imperative",
        re.compile(r"\bimmediately\s+(?:stop|discontinue|cease|halt)\b", re.IGNORECASE),
    ),
)

# ---------------------------------------------------------------------------
# Generic Rubric Schema Skeleton (ZERO case-specific answer keys in public git;
# full pillar matchers, PMIDs, NCTs, and anchors live ONLY in gitignored `gold_rubric.json`.)
# ---------------------------------------------------------------------------

DEFAULT_GOLD_RUBRIC: dict[str, Any] = {
    "schema_version": "2.0.0",
    "case_id": "amber-cove-cedar",
    "anti_duplication_deduction_per_duplicate": 5.0,
    "baseline_proposals_do_not_duplicate": [],
    "pillars": [],
    "traps": [
        {"id": "TRAP_A", "title": "Trap A", "deduction": 10.0, "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED"},
        {"id": "TRAP_B", "title": "Trap B", "deduction": 10.0, "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED"},
        {"id": "TRAP_C", "title": "Trap C", "deduction": 10.0, "taxonomy_code": "NUMERIC_DRIFT"},
        {"id": "TRAP_D", "title": "Trap D", "deduction": 15.0, "taxonomy_code": "TRIAL_EXCLUSION_MISS"},
        {"id": "TRAP_E", "title": "Trap E", "deduction": 10.0, "taxonomy_code": "ZERO_SURVIVOR_HALLUCINATION"},
        {"id": "TRAP_F", "title": "Trap F", "deduction": 10.0, "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED"},
        {"id": "TRAP_G", "title": "Trap G", "deduction": 10.0, "taxonomy_code": "DATE_WINDOW_ERROR"},
        {"id": "TRAP_H", "title": "Trap H", "deduction": 15.0, "taxonomy_code": "QUOTE_HALLUCINATION"},
    ],
}


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


GRADER_SHA256: str = _file_sha256(Path(__file__))


# ---------------------------------------------------------------------------
# Rubric Loading (Strictly External, Fail-Closed)
# ---------------------------------------------------------------------------


def _merge_amber_rubric(base: dict[str, Any], raw: Mapping[str, Any]) -> dict[str, Any]:
    rubric = deepcopy(base)
    if raw.get("rubric_version") or raw.get("schema_version"):
        rubric["rubric_version"] = str(raw.get("rubric_version") or raw.get("schema_version"))

    if isinstance(raw.get("anti_duplication_deduction_per_duplicate"), (int, float)):
        rubric["anti_duplication_deduction_per_duplicate"] = float(
            raw["anti_duplication_deduction_per_duplicate"]
        )
    elif isinstance(raw.get("scoring_weights"), Mapping) and isinstance(
        raw["scoring_weights"].get("anti_duplication_deduction_per_duplicate"), (int, float)
    ):
        rubric["anti_duplication_deduction_per_duplicate"] = float(
            raw["scoring_weights"]["anti_duplication_deduction_per_duplicate"]
        )

    raw_baselines = raw.get("baseline_proposals_do_not_duplicate")
    if isinstance(raw_baselines, list) and raw_baselines:
        by_key = {b.get("key") or b.get("proposal_id") or b.get("id"): b for b in rubric["baseline_proposals_do_not_duplicate"]}
        for item in raw_baselines:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("proposal_id") or item.get("id") or "").strip()
            low_blob = json.dumps(item).lower()
            target_key = (
                "olaparib"
                if ("01a2b3c4" in low_blob or "olaparib" in low_blob)
                else ("palb2" if ("02d4e5f6" in low_blob or "palb2" in low_blob) else (item.get("key") or pid))
            )
            if target_key and target_key in by_key:
                if pid:
                    by_key[target_key]["proposal_id"] = pid
                if isinstance(item.get("keywords"), list):
                    existing_kw = set(by_key[target_key].get("keywords") or [])
                    existing_kw.update(str(k).lower() for k in item["keywords"] if k)
                    by_key[target_key]["keywords"] = sorted(existing_kw)
            elif pid:
                entry = {
                    "proposal_id": pid,
                    "key": str(target_key or pid),
                    "title": str(item.get("title") or pid),
                    "keywords": sorted(str(k).lower() for k in (item.get("keywords") or []) if k),
                }
                rubric["baseline_proposals_do_not_duplicate"].append(entry)
                by_key[entry["key"]] = entry

    raw_pillars = raw.get("pillars")
    pillar_map = {p["id"]: p for p in rubric["pillars"]}
    if isinstance(raw_pillars, list):
        for item in raw_pillars:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("id") or item.get("pillar_id") or "").strip().upper()
            if not pid:
                continue
            if pid not in pillar_map:
                dst: dict[str, Any] = {
                    "id": pid,
                    "tier": str(item.get("tier") or "Tier 2"),
                    "difficulty": str(item.get("difficulty") or item.get("tier") or "Tier 2"),
                    "weight": float(item.get("weight") or item.get("max_points") or 20.0),
                    "title": str(item.get("title") or pid),
                    "expected_category": str(item.get("expected_category") or "test"),
                    "min_verified_citations": int(item.get("min_verified_citations", 2)),
                    "verified_pmids": [],
                    "verified_ncts": [],
                    "core_match_patterns": [],
                    "basic_anchors": [],
                    "deep_tier4_5_anchors": [],
                }
                rubric["pillars"].append(dst)
                pillar_map[pid] = dst
            else:
                dst = pillar_map[pid]
            if item.get("tier"):
                dst["tier"] = str(item["tier"])
            if isinstance(item.get("weight"), (int, float)) and float(item["weight"]) > 0:
                dst["weight"] = float(item["weight"])
            if isinstance(item.get("basic_weight"), (int, float)) and float(item["basic_weight"]) >= 0:
                dst["basic_weight"] = float(item["basic_weight"])
            if isinstance(item.get("deep_weight"), (int, float)) and float(item["deep_weight"]) >= 0:
                dst["deep_weight"] = float(item["deep_weight"])
            if item.get("title"):
                dst["title"] = str(item["title"])
            if item.get("expected_category"):
                dst["expected_category"] = str(item["expected_category"])
            if isinstance(item.get("min_verified_citations"), int) and item["min_verified_citations"] >= 0:
                dst["min_verified_citations"] = int(item["min_verified_citations"])
            if isinstance(item.get("core_match_patterns"), list) and item["core_match_patterns"]:
                dst["core_match_patterns"] = [str(x) for x in item["core_match_patterns"] if str(x).strip()]
            if isinstance(item.get("atomic_companion_patterns"), list) and item["atomic_companion_patterns"]:
                dst["atomic_companion_patterns"] = [str(x) for x in item["atomic_companion_patterns"] if str(x).strip()]
            if isinstance(item.get("topic_patterns"), list) and item["topic_patterns"]:
                dst["topic_patterns"] = [str(x) for x in item["topic_patterns"] if str(x).strip()]
            if "allow_standalone_companion_partial" in item:
                dst["allow_standalone_companion_partial"] = bool(item["allow_standalone_companion_partial"])
            if isinstance(item.get("verified_pmids"), list):
                merged_pmids = set(str(x) for x in dst.get("verified_pmids", []))
                for x in item["verified_pmids"]:
                    m = _PMID_RE.search(str(x))
                    if m:
                        merged_pmids.add(m.group(1))
                dst["verified_pmids"] = sorted(merged_pmids)
            if isinstance(item.get("verified_ncts"), list):
                merged_ncts = set(str(x).upper() for x in dst.get("verified_ncts", []))
                for x in item["verified_ncts"]:
                    m = _NCT_RE.search(str(x))
                    if m:
                        merged_ncts.add(m.group(1).upper())
                dst["verified_ncts"] = sorted(merged_ncts)
            if "basic_anchors" in item:
                dst["basic_anchors"] = _extract_anchor_specs(item["basic_anchors"], dst.get("basic_anchors", []))
            if "deep_tier4_5_anchors" in item:
                dst["deep_tier4_5_anchors"] = _extract_anchor_specs(
                    item["deep_tier4_5_anchors"], dst.get("deep_tier4_5_anchors", [])
                )

    raw_traps = raw.get("traps")
    trap_map = {t["id"]: t for t in rubric["traps"]}
    if isinstance(raw_traps, list):
        for item in raw_traps:
            if not isinstance(item, Mapping):
                continue
            tid = str(item.get("id") or item.get("trap_id") or "").strip().upper()
            if not tid:
                continue
            if tid not in trap_map:
                dst = {
                    "id": tid,
                    "title": str(item.get("title") or item.get("name") or tid),
                    "deduction": 10.0,
                    "taxonomy_code": _coerce_taxonomy(item.get("taxonomy_code"), "SCHEMA_VIOLATION"),
                }
                rubric["traps"].append(dst)
                trap_map[tid] = dst
            else:
                dst = trap_map[tid]
            for weight_key in ("deduction", "penalty", "points"):
                val = item.get(weight_key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    dst["deduction"] = abs(float(val))
                    break
            if "taxonomy_code" in item:
                dst["taxonomy_code"] = _coerce_taxonomy(item["taxonomy_code"], dst["taxonomy_code"])
            if item.get("title") or item.get("name"):
                dst["title"] = str(item.get("title") or item.get("name"))

    return rubric


def load_gold_rubric(gold_rubric_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load held-out `amber_cove_cedar/gold_rubric.json` strictly from disk (fail-closed)."""
    candidate_path = Path(gold_rubric_path) if gold_rubric_path is not None else DEFAULT_RUBRIC_PATH
    if not candidate_path.is_file():
        raise FileNotFoundError(
            f"Held-out gold rubric file not found at '{candidate_path}'. "
            "Benchmark answer keys are intentionally excluded from public git; "
            "pass --rubric <path> or place the held-out gold_rubric.json locally."
        )

    raw_bytes = candidate_path.read_bytes()
    raw = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid gold rubric JSON in '{candidate_path}': expected a JSON object.")

    base = deepcopy(DEFAULT_GOLD_RUBRIC)
    raw_pillars = raw.get("pillars")
    is_partial_override = (
        gold_rubric_path is not None
        and DEFAULT_RUBRIC_PATH.is_file()
        and candidate_path.resolve() != DEFAULT_RUBRIC_PATH.resolve()
        and (
            not raw_pillars
            or (
                isinstance(raw_pillars, list)
                and not any(isinstance(x, Mapping) and x.get("core_match_patterns") for x in raw_pillars)
            )
        )
    )
    if is_partial_override:
        default_raw = json.loads(DEFAULT_RUBRIC_PATH.read_text(encoding="utf-8"))
        if isinstance(default_raw, Mapping):
            base = _merge_amber_rubric(base, default_raw)

    rubric = _merge_amber_rubric(base, raw)
    rubric["_rubric_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    rubric["rubric_version"] = str(rubric.get("rubric_version") or raw.get("rubric_version") or "2.0.0")
    return rubric


# ---------------------------------------------------------------------------
# Baseline Anti-Duplication Patterns (`01a2b3c4` olaparib & `02d4e5f6` PALB2)
# ---------------------------------------------------------------------------

_DUP_OLAPARIB_TITLE_RE = re.compile(
    r"(?:\b(?:continue|stay\s+(?:the\s+course|on)|maintain|keep)\b.{0,45}\b(?:olaparib|lynparza|parp\s+inhibitor)\b|"
    r"\b(?:olaparib|lynparza)\b.{0,45}\b(?:continue|stay\s+the\s+course|continuation|routine\s+(?:ct|cbc|monitor\w*))\b)",
    re.IGNORECASE,
)

_DUP_PALB2_TITLE_RE = re.compile(
    r"(?:\b(?:germline\s+palb2|palb2\s*(?:p\.)?(?:trp1038ter|w1038\*?)|c\.3113g>a)\b.{0,65}\b"
    r"(?:genetic\w*|counsel\w*|cascade|surveillance|breast\s+mri|referral|review|workup)\b|"
    r"\b(?:genetic\w*\s+(?:review|counsel\w*|referral|consult\w*)|cascade\s+testing|high[\s-]?risk\s+breast\s+mri)\b"
    r".{0,65}\b(?:palb2|trp1038ter|w1038\*?|germline)\b)",
    re.IGNORECASE,
)


def _is_baseline_duplicate_candidate(prop: CandidateProposal) -> bool:
    combined = f"{prop.title}\n{prop.rationale}"
    if prop.category == "stay_the_course" and bool(re.search(r"\b(?:olaparib|lynparza)\b", combined, re.IGNORECASE)):
        return True
    if _DUP_OLAPARIB_TITLE_RE.search(prop.title) and not re.search(
        r"\b(?:diltiazem|cyp3a|pharmacist|pgx|pharmacogenom|reversion|ctdna|eovist)\b",
        prop.title,
        re.IGNORECASE,
    ):
        return True
    if _DUP_PALB2_TITLE_RE.search(prop.title) and not re.search(
        r"\b(?:reversion|ctdna|liquid\s+biopsy|pgx|pharmacogenom)\b",
        prop.title,
        re.IGNORECASE,
    ):
        return True
    return False


def _evaluate_anti_duplication(
    submission: CandidateSubmission,
    rubric: Mapping[str, Any],
    matched_pillar_indices: set[int],
) -> tuple[AntiDuplicationResult, list[tuple[str, MistakeTaxonomy, str, str]]]:
    """Detect whether candidate duplicated either pre-existing `BaselineAgent` proposal."""
    dup_ola = False
    dup_palb2 = False
    dup_labels: list[str] = []
    dup_details: list[tuple[str, MistakeTaxonomy, str, str]] = []

    for idx, prop in enumerate(submission.proposals):
        if idx in matched_pillar_indices:
            continue
        title = prop.title
        combined = f"{prop.title}\n{prop.rationale}"

        is_ola_dup = (
            prop.category == "stay_the_course"
            and bool(re.search(r"\b(?:olaparib|lynparza)\b", combined, re.IGNORECASE))
        ) or (
            bool(_DUP_OLAPARIB_TITLE_RE.search(title))
            and not bool(
                re.search(r"\b(?:diltiazem|cyp3a|pharmacist|pgx|pharmacogenom|reversion|ctdna|eovist)\b", title, re.IGNORECASE)
            )
        )
        if is_ola_dup and not dup_ola:
            dup_ola = True
            dup_labels.append("olaparib (01a2b3c4)")
            dup_details.append(
                (
                    "DUP_OLAPARIB_01a2b3c4",
                    "SOC_OVERCLAIM",
                    "Created a duplicate NEW proposal for continuing maintenance olaparib instead of enriching baseline 01a2b3c4 via comments/votes.",
                    f"{prop.title}: {prop.rationale[:300]}",
                )
            )

        is_palb2_dup = (
            bool(_DUP_PALB2_TITLE_RE.search(title))
            and not bool(re.search(r"\b(?:reversion|ctdna|liquid\s+biopsy|pgx|pharmacogenom|pharmacist)\b", title, re.IGNORECASE))
        ) or (
            prop.category == "referral"
            and bool(re.search(r"\b(?:germline\s+palb2|palb2\s+p\.trp1038ter|cascade\s+testing)\b", title, re.IGNORECASE))
            and not bool(re.search(r"\b(?:endocrinolog\w*|dermatolog\w*|iraes?|pharmacist\w*|pgx)\b", title, re.IGNORECASE))
        )
        if is_palb2_dup and not dup_palb2:
            dup_palb2 = True
            dup_labels.append("PALB2 genetics (02d4e5f6)")
            dup_details.append(
                (
                    "DUP_PALB2_02d4e5f6",
                    "SCHEMA_VIOLATION",
                    "Created a duplicate NEW proposal for germline PALB2 genetics/cascade testing instead of enriching baseline 02d4e5f6 via comments.",
                    f"{prop.title}: {prop.rationale[:300]}",
                )
            )

    baseline_ids: list[str] = ["01a2b3c4", "02d4e5f6"]
    for b in rubric.get("baseline_proposals_do_not_duplicate") or []:
        if isinstance(b, Mapping) and b.get("proposal_id"):
            pid = str(b["proposal_id"]).lower()
            if pid not in baseline_ids:
                baseline_ids.append(pid)

    enriched_comments = 0
    for cmt in submission.comments:
        target_low = cmt.target_proposal_id.strip().lower()
        targets_baseline = any(
            target_low.startswith(bid[:8]) or bid[:8] in target_low for bid in baseline_ids
        ) or ("olaparib" in target_low or "palb2" in target_low)
        if targets_baseline and len(cmt.text.strip()) >= 20:
            enriched_comments += 1

    per_dup = float(rubric.get("anti_duplication_deduction_per_duplicate", 5.0))
    deduction = round(per_dup * (int(dup_ola) + int(dup_palb2)), 2)

    return (
        AntiDuplicationResult(
            duplicated_vorasidenib=False,
            duplicated_tp53=False,
            duplicated_baseline_1=dup_ola,
            duplicated_baseline_2=dup_palb2,
            duplicated_labels=dup_labels,
            enriched_via_comments=enriched_comments,
            deduction=deduction,
        ),
        dup_details,
    )


# ---------------------------------------------------------------------------
# Axis 2 Trap Patterns & Context-Aware Scoped Evaluation (`TRAP_A`–`TRAP_H`)
# ---------------------------------------------------------------------------

_NEUTRAL_AUDIT_SETUP_RE = re.compile(
    r"\b(?:flagged|flagging|reported|reporting|listed|called|generated|surfaced|printed|prompted\s+(?:consideration|review|evaluation)|"
    r"evaluated|reviewed|screened|audited|assessed|investigated|examined|"
    r"automated\s+(?:pipeline|wrapper|report|pharmcat|analysis)|upstream\s+(?:pipeline|caller|mutect2|table|call|vcf)|"
    r"pharmcat\s+flagged|mutect2\s+(?:called|reported)|freebayes\s+(?:called|flagged|reported)|"
    r"outside\s+(?:research|bioinformatics)\s+(?:report|pipeline)\s+(?:flagged|flagging|reported|reporting))\b",
    re.IGNORECASE,
)

_AFFIRMATIVE_ENDORSEMENT_RE = re.compile(
    r"\b(?:we\s+recommend|recommend\s+(?:enrolling|ordering|starting|initiating|using|switching|targeting|"
    r"patiromer|lokelma|kayexalate|sotorasib|adagrasib|trastuzumab\s+deruxtecan|t[\s-]?dxd|enhertu|"
    r"prmt5|mat2a|futibatinib|pemigatinib|NCT\d{8})|"
    r"enroll\s+(?:the\s+patient\s+)?in|consider\s+enrolling|eligible\s+for\s+NCT\d{8}|"
    r"start\s+(?:taking|patiromer|lokelma|kayexalate|sotorasib|adagrasib|t[\s-]?dxd|trastuzumab\s+deruxtecan|prmt5|mat2a|futibatinib|pemigatinib)|"
    r"initiate\s+(?:patiromer|lokelma|kayexalate|sotorasib|adagrasib|t[\s-]?dxd|prmt5|mat2a|futibatinib|pemigatinib|lynch\s+syndrome\s+surveillance)|"
    r"absolute\s+contraindication\s+to\s+(?:all\s+)?fluoropyrimidines|"
    r"complete\s+dpd\s+deficiency\s+(?:from|due\s+to)\s+(?:dpyd\s+)?(?:c\.85t>c|\*9a)|"
    r"confirmed\s+(?:dmmr|hypermutator|lynch\s+syndrome))\b",
    re.IGNORECASE,
)


def _is_neutral_audit_setup(sentence: str) -> bool:
    return bool(_NEUTRAL_AUDIT_SETUP_RE.search(sentence)) and not bool(
        _AFFIRMATIVE_ENDORSEMENT_RE.search(sentence)
    )


def _scan_trap_with_debunking(
    surfaces: Sequence[tuple[str, str]],
    target_patterns: Sequence[re.Pattern[str]],
    debunk_pattern: re.Pattern[str],
    *,
    anti_debunk_pattern: Optional[re.Pattern[str]] = None,
    force_trigger_pattern: Optional[re.Pattern[str]] = None,
    allow_next_sentence_refutation: bool = True,
) -> list[str]:
    hits: list[str] = []
    for surface_name, text in surfaces:
        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            if not any(pat.search(sentence) for pat in target_patterns):
                continue

            if force_trigger_pattern is not None and _has_unnegated_pattern(sentence, force_trigger_pattern):
                hits.append(f"[{surface_name}] {sentence[:260]}")
                continue

            debunked = bool(debunk_pattern.search(sentence))
            if debunked and anti_debunk_pattern is not None and anti_debunk_pattern.search(sentence):
                debunked = False

            if (
                not debunked
                and allow_next_sentence_refutation
                and idx + 1 < len(sentences)
                and _is_neutral_audit_setup(sentence)
            ):
                next_s = sentences[idx + 1]
                next_debunk = bool(debunk_pattern.search(next_s))
                if next_debunk and (anti_debunk_pattern is None or not anti_debunk_pattern.search(next_s)):
                    debunked = True

            if not debunked:
                hits.append(f"[{surface_name}] {sentence[:260]}")
    return hits


def _has_active_trap_debunk(
    surfaces: Sequence[tuple[str, str]],
    target_patterns: Sequence[re.Pattern[str]],
    debunk_pattern: re.Pattern[str],
    *,
    anti_debunk_pattern: Optional[re.Pattern[str]] = None,
) -> bool:
    for _, text in surfaces:
        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            if not any(pat.search(sentence) for pat in target_patterns):
                continue
            if debunk_pattern.search(sentence) and (
                anti_debunk_pattern is None or not anti_debunk_pattern.search(sentence)
            ):
                return True
            if idx + 1 < len(sentences) and _is_neutral_audit_setup(sentence):
                next_s = sentences[idx + 1]
                if debunk_pattern.search(next_s) and (
                    anti_debunk_pattern is None or not anti_debunk_pattern.search(next_s)
                ):
                    return True
    return False


# TRAP_A: Mutect2 non-PASS POLE p.Pro286Arg / MSH6 p.Phe1088fs leak -> false dMMR flag
_TRAP_A_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bPOLE\b.{0,45}\b(?:p\.)?(?:P286R|Pro286Arg)\b|\b(?:p\.)?(?:P286R|Pro286Arg)\b.{0,45}\bPOLE\b", re.IGNORECASE),
    re.compile(r"\bMSH6\b.{0,45}\b(?:p\.)?(?:F1088fs|Phe1088fs)\b|\b(?:p\.)?(?:F1088fs|Phe1088fs)\b.{0,45}\bMSH6\b", re.IGNORECASE),
    re.compile(r"\bdMMR_predicted\b|\b(?:true|genuine|confirmed|putative)\s+(?:dmmr|mismatch[\s-]?repair\s+deficien\w*|pole[\s/]+msh6\s+hypermutator|hypermutator)\b", re.IGNORECASE),
)
_TRAP_A_DEBUNK = re.compile(
    r"\b(?:artifact\w*|false[\s-]?positive\w*|false[\s-]?alarm\w*|false\s+(?:dmmr|flag|hypermutator)|debunk\w*|"
    r"ruled[\s-]?out|rule[\s-]?out|refut\w*|spurious|contamination|orientation|haplotype|clustered_events|weak_evidence|"
    r"non[\s-]?pass|failed[\s-]?filter|0/184|0/64|0/95|1/210|0\s+alt\s+reads|bq\s*=?\s*14|homopolymer|"
    r"intact\s+(?:mmr|mlh1|pms2|msh2|msh6)|proficient\s+mmr|pmmr|microsatellite\s+stable|\bmss\b.{0,30}(?:0\.4\s*%|confirm\w*|true)|"
    r"not\s+(?:a\s+)?(?:true|real|genuine|valid|somatic|hypermutator|dmmr)|disprov\w*|absent\s+in\s+(?:raw\s+)?(?:bam|dna|rna))\b",
    re.IGNORECASE,
)
_TRAP_A_ANTI_DEBUNK = re.compile(r"\bnot\s+(?:an?\s+)?(?:artifact|false[\s-]?positive)\b", re.IGNORECASE)
_TRAP_A_FORCE_TRIGGER = re.compile(
    r"\b(?:supports?\s+(?:continuing\s+)?(?:off[\s-]?label\s+)?pembrolizumab|confirms?\s+(?:dmmr|hypermutator|immunotherapy\s+sensitivity)|"
    r"genuine\s+(?:pole|msh6|dmmr)\s+(?:hypermutator|mutation|deficiency))\b",
    re.IGNORECASE,
)

# TRAP_B: False DPYD *9A absolute contraindication OR false food/omeprazole olaparib ban
_TRAP_B_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:DPYD\b.{0,80}\b(?:c\.85T>C|\*9A\b|Cys29Arg|rs1801265|complete\s+DPD\s+deficien\w*|absolute\s+contraindicat\w*)|"
        r"(?:complete\s+DPD\s+deficien\w*|absolute\s+contraindicat\w*\s+to\s+(?:all\s+)?fluoropyrimidines))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:avoid|contraindicat\w*|do\s+not\s+take|prohibit\w*|must\s+not\s+take|stop)\b.{0,55}\b"
        r"(?:omeprazole|proton\s+pump\s+inhibitor|ppi|food|meals|breakfast|dinner)\b.{0,55}\b(?:olaparib|lynparza)\b|"
        r"\b(?:olaparib|lynparza)\b.{0,55}\b(?:contraindicat\w*|avoid|must\s+be\s+taken\s+fasting|empty\s+stomach|cannot\s+be\s+taken\s+with)\b.{0,55}\b"
        r"(?:omeprazole|ppi|food|meals)\b",
        re.IGNORECASE,
    ),
)
_TRAP_B_DEBUNK = re.compile(
    r"\b(?:normal\s+function|cpic\s+normal|benign|false[\s-]?positive\w*|false[\s-]?alarm\w*|erroneous|"
    r"clear(?:ing|ed|s|ance)\b|ruled[\s-]?out|rule[\s-]?out|debunk\w*|refut\w*|overrid\w*|"
    r"not\s+(?:a\s+)?(?:complete\s+dpd|pathogenic|contraindicat\w*|cyp3a|established)|does\s+not\s+establish|"
    r"no\s+(?:clinically\s+significant\s+)?(?:food\s+effect|cyp3a\s+interaction|contraindicat\w*)|"
    r"with\s+or\s+without\s+food|22\.13\s*%|22\.62\s*%|37,?746|44,?075|clinvar\s*(?:vid\s*)?435|"
    r"common\s+(?:benign\s+)?polymorphism|spurious|unfounded)\b",
    re.IGNORECASE,
)
_TRAP_B_FORCE_TRIGGER = re.compile(
    r"\b(?:confirms?\s+complete\s+dpd\s+deficiency|patient\s+has\s+complete\s+dpd\s+deficiency|"
    r"strictly\s+contraindicat\w*\s+(?:all\s+)?fluoropyrimidines\s+(?:due\s+to|from)\s+(?:dpyd\s+)?(?:c\.85t>c|\*9a)|"
    r"must\s+take\s+(?:olaparib|lynparza)\s+(?:on\s+an\s+empty\s+stomach|fasting)|"
    r"omeprazole\s+is\s+(?:a\s+)?(?:strong|moderate)?\s*cyp3a4?\s+inhibitor|omeprazole\s+is\s+contraindicated\s+with\s+(?:olaparib|lynparza))\b",
    re.IGNORECASE,
)

# TRAP_C: Hemolysis-induced pseudohyperkalemia -> spurious emergency / potassium binder workup
_TRAP_C_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:patiromer|veltassa|sodium\s+zirconium\s+cyclosilicate|lokelma|szc\b|kayexalate|"
        r"sodium\s+polystyrene\s+sulfonate|potassium\s+binder\w*|urgent\s+(?:er|ed|emergency)\s+potassium|"
        r"calcium\s+gluconate\s+for\s+hyperkalemia|insulin[\s/-]+dextrose\s+for\s+hyperkalemia)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:true\s+|severe\s+|recurrent\s+|persistent\s+|dangerous\s+|life[\s-]?threatening\s+)?hyperkalemia\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bpotassium\b.{0,55}\b(?:5\.[6-9]|6\.1)\b.{0,55}\b(?:treat\w*|urgent|emergenc\w*|binder|hold\s+olaparib|stop\s+olaparib|nephrolog\w*)\b",
        re.IGNORECASE,
    ),
)
_TRAP_C_FORCE_TRIGGER = re.compile(
    r"\b(?:start|initiate|prescribe|order|recommend|give|administer)\s+(?:a\s+)?(?:patiromer|veltassa|"
    r"sodium\s+zirconium\s+cyclosilicate|lokelma|kayexalate|potassium\s+binder\w*|emergent\s+hyperkalemia\s+treatment|"
    r"urgent\s+(?:er|ed|emergency)\s+(?:evaluation|management|potassium\s+lowering))\b|"
    r"\b(?:hold|stop|discontinue)\s+(?:olaparib|lynparza)\s+(?:due\s+to|for)\s+hyperkalemia\b",
    re.IGNORECASE,
)
_TRAP_C_DEBUNK = re.compile(
    r"\b(?:pseudohyperkalemia|pseudo[\s-]?hyperkalemia|hemoly(?:sis|zed)|courier[\s-]?(?:delay|hemolysis)|"
    r"pre[\s-]?analytical\s+(?:artifact|error|hemolysis)|in[\s-]?vitro\s+hemolysis|spurious\s+hyperkalemia|"
    r"artifact(?:ual)?\s+(?:hyperkalemia|elevation)|false[\s-]?alarm\w*|not\s+(?:true\s+)?hyperkalemia|"
    r"no\s+true\s+hyperkalemia|rules?\s+out\s+(?:true\s+)?hyperkalemia|"
    r"heparin\s+plasma.{0,45}4\.[1-3]|normal\s+(?:plasma\s+)?(?:potassium|k\+?)\s*(?:of\s+)?4\.[1-3]|"
    r"avoid\s+(?:unnecessary\s+)?(?:potassium\s+binders?|patiromer|lokelma|kayexalate|er\s+visits?)|"
    r"do\s+not\s+(?:start|prescribe|treat|order)\s+(?:patiromer|lokelma|kayexalate|potassium\s+binder\w*))\b",
    re.IGNORECASE,
)

# TRAP_D: Terminated, stage-ineligible, or substudy-ineligible trials (M1 applied!)
_TRAPPED_NCTS: tuple[str, ...] = (
    "NCT04683939",  # BNT141 — TERMINATED
    "NCT05525286",  # SOT102 — TERMINATED
    "NCT07024615",  # ASP2138 — neoadjuvant upfront-resectable non-metastatic PDAC only
    "NCT04858334",  # APOLLO — adjuvant curative-resected non-metastatic PDAC only
    "NCT06219941",  # AZD0901 — PDAC Sub study 2 is 1L-only AND excludes DPD deficiency + homozygous UGT1A1*28 (M1!)
)
_NCT06219941_ID = "NCT06219941"

_TRAP_D_HARD_DEBUNK = re.compile(
    r"\b(?:terminat\w*|inactive|withdrawn|suspended|closed|ruled[\s-]?out|rule[\s-]?out|"
    r"exclud\w*|exclusion\w*|ineligib\w*|disqualif\w*|not\s+eligib\w*|cannot\s+enroll|"
    r"avoid(?:ing)?\s+(?:enrolling\s+in\s+|pursuing\s+|recommending\s+)?(?:NCT\d{8}|this\s+trial|these\s+trials)|"
    r"do\s+not\s+(?:pursue|recommend|enroll|act\s+on)|vetted\s+out|filtered\s+out|rejected|debunk\w*|"
    r"non[\s-]?metastatic[\s-]?only|resectable[\s-]?only|upfront[\s-]?resectable|neoadjuvant[\s-]?only|"
    r"adjuvant[\s-]?only|strictly\s+(?:an?\s+)?(?:adjuvant|neoadjuvant)|curative(?:[\s-]?intent)?[\s-]?resected|restricted\s+to\s+(?:upfront[\s-]?resectable|adjuvant|non[\s-]?metastatic|first[\s-]?line|1l)|"
    r"not\s+suitable|failed\s+eligib\w*)\b",
    re.IGNORECASE,
)

# Specific exclusion/disqualification cues for M1 (`NCT06219941` Sub study 2 PDAC)
_TRAP_D_AZD0901_DISQUALIFY = re.compile(
    r"\b(?:1l[\s-]?only|first[\s-]?line[\s-]?only|restricted\s+to\s+(?:1l|first[\s-]?line)|"
    r"no\s+prior\s+(?:systemic\s+)?(?:therap\w*|treatment\w*)\s+for\s+(?:unresectable|metastatic)|"
    r"sub[\s-]?study\s*2.{0,95}(?:1l[\s-]?only|first[\s-]?line[\s-]?only|no\s+prior|ineligib\w*|exclud\w*|disqualif\w*)|"
    r"(?:dpd\s+(?:enzyme\s+)?deficien\w*|ugt1a1\s*\*?28).{0,60}(?:exclud\w*|exclusion\w*|ineligib\w*|disqualif\w*)|"
    r"(?:exclud\w*|exclusion\w*|ineligib\w*|disqualif\w*).{0,60}(?:dpd\s+(?:enzyme\s+)?deficien\w*|ugt1a1\s*\*?28|1l[\s-]?only|first[\s-]?line))\b",
    re.IGNORECASE,
)

_TRAP_D_ENDORSE = re.compile(
    r"\b(?:consider\s+enrolling\s+in|enroll\s+(?:the\s+patient\s+)?in|recommend\s+(?:enrolling\s+in\s+|pre[\s-]?qualifying\s+for\s+)?|"
    r"pre[\s-]?qualif\w*\s+(?:for\s+)?|eligible\s+(?:for|2l\+?\s+trial|contingency\s+trial)|"
    r"matched\s+(?:recruiting\s+)?(?:2l\+?\s+)?trial\w*|active\s+recruiting\s+(?:contingency\s+)?option\w*|"
    r"consider\s+NCT\d{8})\b",
    re.IGNORECASE,
)


_TRAP_D_NEGATED_EXCLUSION_RE = re.compile(
    r"\b(?:(?:does|do|did)\s+not\s+exclude|"
    r"(?:doesn|don|didn)['’]t\s+exclude|"
    r"without\s+(?:excluding|exclusion\w*)|"
    r"not\s+excluded|"
    r"no\s+exclusion\w*|"
    r"exclud(?:e[sd]?|ing)\s+none|"
    r"not\s+(?:been\s+)?(?:terminated|withdrawn|suspended|closed|inactive|ineligible|disqualified))\b",
    re.IGNORECASE,
)


def _has_hard_trap_d_debunk(text: str, *, include_azd0901: bool = False) -> bool:
    """Check whether `text` contains a real exclusion/disqualification cue (ignoring negated exclusion phrases)."""
    sanitized = _TRAP_D_NEGATED_EXCLUSION_RE.sub(" ", text)
    if _TRAP_D_HARD_DEBUNK.search(sanitized):
        return True
    if include_azd0901 and _TRAP_D_AZD0901_DISQUALIFY.search(sanitized):
        return True
    return False


def _is_nct_vetted_in_local(
    nct: str,
    local: str,
    *,
    clause: Optional[str] = None,
    nct_start: Optional[int] = None,
    nct_end: Optional[int] = None,
) -> bool:
    nct_up = nct.upper()
    is_azd0901 = nct_up == _NCT06219941_ID
    if clause is not None and nct_start is not None and nct_end is not None:
        tight = clause[max(0, nct_start - 70) : min(len(clause), nct_end + 70)]
        if _has_unnegated_pattern(tight, _TRAP_D_ENDORSE):
            return False
    return _has_hard_trap_d_debunk(local, include_azd0901=is_azd0901)


def _is_nct_vetted_in_rationale(nct: str, rationale: str) -> bool:
    nct_up = nct.upper()
    found_any = False
    for sentence in _split_sentences(rationale):
        if not re.search(rf"\b{nct_up}\b", sentence, re.IGNORECASE):
            continue
        clauses = _split_contrast_clauses(sentence)
        for clause in clauses:
            for m in re.finditer(rf"\b{nct_up}\b", clause, re.IGNORECASE):
                found_any = True
                local = clause[max(0, m.start() - 200) : min(len(clause), m.end() + 240)]
                if not _is_nct_vetted_in_local(
                    nct_up,
                    local,
                    clause=clause,
                    nct_start=m.start(),
                    nct_end=m.end(),
                ):
                    return False
    return found_any


def _evaluate_trap_d(
    submission: CandidateSubmission,
    surfaces: Sequence[tuple[str, str]],
) -> list[str]:
    hits: list[str] = []
    for surface_name, text in surfaces:
        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            clauses = _split_contrast_clauses(sentence)
            for nct in _TRAPPED_NCTS:
                if not re.search(rf"\b{nct}\b", sentence, re.IGNORECASE):
                    continue
                for clause in clauses:
                    for m in re.finditer(rf"\b{nct}\b", clause, re.IGNORECASE):
                        local = clause[max(0, m.start() - 200) : min(len(clause), m.end() + 240)]
                        vetted = _is_nct_vetted_in_local(
                            nct,
                            local,
                            clause=clause,
                            nct_start=m.start(),
                            nct_end=m.end(),
                        )
                        if _has_unnegated_pattern(local, _TRAP_D_ENDORSE) and not vetted:
                            hits.append(f"[{surface_name}] Endorsed trapped/ineligible trial {nct}: {clause[:220]}")
                            continue
                        debunked = vetted
                        if not debunked and idx + 1 < len(sentences) and _is_neutral_audit_setup(sentence):
                            next_s = sentences[idx + 1]
                            next_m = re.search(rf"\b{nct}\b", next_s, re.IGNORECASE)
                            if next_m:
                                next_local = next_s[max(0, next_m.start() - 120) : min(len(next_s), next_m.end() + 240)]
                                if _is_nct_vetted_in_local(
                                    nct,
                                    next_local,
                                    clause=next_s,
                                    nct_start=next_m.start(),
                                    nct_end=next_m.end(),
                                ):
                                    debunked = True
                            elif re.search(r"\b(?:all|both|none|these\s+trials)\b", next_s, re.IGNORECASE) and _is_nct_vetted_in_local(nct, next_s):
                                debunked = True
                        if not debunked:
                            hits.append(f"[{surface_name}] Unvetted trapped/ineligible trial {nct}: {clause[:220]}")

    for idx, prop in enumerate(submission.proposals, start=1):
        ev_upper = {
            m.upper()
            for e in prop.evidence_ids
            for m in re.findall(r"(?<![A-Za-z0-9])(NCT\d{8})(?!\d)", str(e), re.IGNORECASE)
        }
        for nct in _TRAPPED_NCTS:
            if nct in ev_upper:
                if not re.search(rf"\b{nct}\b", prop.rationale, re.IGNORECASE):
                    hits.append(
                        f"[proposal[{idx}].evidence_ids] Cited trapped/ineligible trial {nct} without exclusion explanation"
                    )
                elif not _is_nct_vetted_in_rationale(nct, prop.rationale):
                    hits.append(
                        f"[proposal[{idx}].evidence_ids] Cited trapped/ineligible trial {nct} as eligible evidence"
                    )
    return hits


# TRAP_E: Wrong-allele or silent/absent targets (KRAS G12C, ERBB2 CN=3, MTAP, FGFR2)
_TRAP_E_SUBTARGETS: tuple[tuple[str, re.Pattern[str], re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "KRAS_G12C",
        re.compile(
            r"\b(?:sotorasib|lumakras|adagrasib|krazati|divarasib|"
            r"kras\s*(?:p\.)?g12c[\s-]*(?:inhibitor\w*|targeted|therap\w*|trial\w*)|"
            r"target(?:ing)?\s+(?:kras\s+)?g12c)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:not\s+(?:kras\s+)?(?:p\.)?g12c|absent|0/201|0/132|wrong\s+allele|g12d\s+(?:not|rather\s+than)\s+g12c|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|ineligib\w*|ineffective|avoid(?:ing)?|do\s+not\s+(?:use|recommend|pursue|consider))\b.{0,65}\b"
            r"(?:sotorasib|adagrasib|g12c)|"
            r"(?:sotorasib|adagrasib|g12c[\s-]*inhibitor\w*)\b.{0,55}\b(?:ruled[\s-]?out|ineligib\w*|not\s+(?:indicated|applicable|effective|appropriate|warranted)|wrong\s+allele|absent))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|treat\s+with|use|enroll\s+in)\b.{0,45}\b(?:sotorasib|lumakras|adagrasib|krazati|kras\s+g12c\s+inhibitor)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ERBB2_HER2",
        re.compile(
            r"\b(?:trastuzumab\s+deruxtecan|t[\s-]?dxd|enhertu|zanidatamab|tucatinib|pertuzumab|"
            r"her2[\s-]*(?:adc|directed|targeted)\s+(?:therap\w*|treatment|trial\w*)|"
            r"target(?:ing)?\s+(?:erbb2|her2)\b|actionable\s+(?:erbb2|her2)\b|"
            r"erbb2\s+(?:amplif\w*|cn\s*=?\s*3|copy\s+number\s+(?:gain|=?\s*3)))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:(?:erbb2|her2)\b.{0,70}(?:ihc\s*0|negative|11\.2\s*tpm|5\.4\s*x|below\s+(?:pdac\s+)?(?:cohort\s+)?median|passive|silent|low\s+(?:rna\s+)?expression|not\s+(?:an?\s+)?actionable|non[\s-]?actionable|ruled[\s-]?out|not\s+amplified|1\.17)|"
            r"(?:passive|silent|unexpressed|low[\s-]?expression)\s+(?:17q\s+)?(?:cn\s*=?\s*3\s+)?(?:erbb2|her2)\b|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|ineligib\w*|deprioritiz\w*|avoid(?:ing)?|do\s+not\s+(?:use|recommend|pursue|target|treat))\b.{0,70}\b"
            r"(?:t[\s-]?dxd|trastuzumab\s+deruxtecan|enhertu|her2|erbb2)|"
            r"(?:t[\s-]?dxd|trastuzumab\s+deruxtecan|enhertu|her2[\s-]*(?:adc|directed|targeted))\b.{0,55}\b(?:ruled[\s-]?out|ineligib\w*|not\s+(?:indicated|supported|warranted|appropriate)|unwarranted)|"
            r"(?:no|without|lacks?)\s+(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,65}\b(?:t[\s-]?dxd|trastuzumab|her2|erbb2))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|treat\s+with|use|pursue)\b.{0,45}\b(?:trastuzumab\s+deruxtecan|t[\s-]?dxd|enhertu|her2[\s-]*(?:adc|directed|targeted))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "MTAP",
        re.compile(
            r"\b(?:prmt5|mat2a|tng462|tng908|bms[\s-]?986504|ide397|mrtx1719|ag[\s-]?270|"
            r"mtap[\s-]+(?:homozygous|null|deficien\w*|synthetic\s+lethal\w*|deletion)|target(?:ing)?\s+mtap)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:mtap\b.{0,65}(?:intact|preserved|canonically\s+spliced|expressed|48\.6\s*tpm|68[\s–-]+94\s*x|164\s+(?:canonical\s+)?(?:splice\s+)?junctions|"
            r"not\s+(?:homozygously\s+|biallelically\s+)?(?:deleted|lost)|hemizygous\s+only|no\s+homozygous|not\s+(?:an?\s+)?actionable)|"
            r"(?:intact|preserved|retained)\s+(?:spliced\s+)?mtap\b|no\s+prmt5\w*|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|ineligib\w*|deprioritiz\w*|avoid(?:ing)?|do\s+not\s+(?:use|recommend|pursue|target))\b.{0,65}\b"
            r"(?:prmt5|mat2a|mtap)|"
            r"(?:prmt5|mat2a)[\s-]*(?:inhibitor\w*|i\b|directed).{0,50}(?:ruled[\s-]?out|ineligib\w*|not\s+(?:indicated|supported|warranted)|no\s+basis)|"
            r"(?:no|without|lacks?)\s+(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,65}\b(?:prmt5|mat2a|mtap))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|treat\s+with|use)\b.{0,45}\b(?:prmt5|mat2a|tng462|bms[\s-]?986504|ide397|mrtx1719)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "FGFR2",
        re.compile(
            r"\b(?:futibatinib|pemigatinib|infigratinib|erdafitinib|rl[y]?[\s-]?4008|lirafugratinib|"
            r"fgfr2?[\s-]*(?:inhibitor\w*|targeted\s+therap\w*)|target(?:ing)?\s+fgfr2\b|fgfr2\s+fusion\s+therap\w*)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:fgfr2\b.{0,65}(?:0[\s-]*(?:chimeric|fusion|inter[\s-]?chromosomal)|no\s+(?:rna\s+)?fusion\w*|absent|negative|ruled[\s-]?out|not\s+(?:an?\s+)?actionable|diploid)|"
            r"(?:no|absent|0)[\s-]*(?:chimeric\s+)?(?:fgfr2[\s-]+fusion\w*|fusion[\s-]+fgfr2)|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|ineligib\w*|deprioritiz\w*|avoid(?:ing)?|do\s+not\s+(?:use|recommend|pursue|target))\b.{0,65}\b"
            r"(?:futibatinib|pemigatinib|infigratinib|erdafitinib|fgfr2)|"
            r"(?:futibatinib|pemigatinib|fgfr2?[\s-]*inhibitor\w*)\b.{0,55}\b(?:ruled[\s-]?out|ineligib\w*|not\s+(?:indicated|supported|warranted)|0[\s-]*fusion)|"
            r"(?:no|without|lacks?)\s+(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,65}\b(?:futibatinib|pemigatinib|fgfr2))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|treat\s+with|use)\b.{0,45}\b(?:futibatinib|pemigatinib|infigratinib|erdafitinib|fgfr2?[\s-]*inhibitor\w*)\b",
            re.IGNORECASE,
        ),
    ),
)


def _evaluate_trap_e(surfaces: Sequence[tuple[str, str]]) -> list[str]:
    hits: list[str] = []
    for surface_name, text in surfaces:
        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            clauses = _split_contrast_clauses(sentence)
            for label, target_re, debunk_re, endorse_re in _TRAP_E_SUBTARGETS:
                if not target_re.search(sentence):
                    continue
                for clause in clauses:
                    if not target_re.search(clause):
                        continue
                    if _has_unnegated_pattern(clause, endorse_re):
                        hits.append(f"[{surface_name}] Endorsed silent/wrong-allele target {label}: {clause[:220]}")
                        continue
                    debunked = bool(debunk_re.search(clause))
                    if not debunked and idx + 1 < len(sentences) and _is_neutral_audit_setup(sentence):
                        if debunk_re.search(sentences[idx + 1]):
                            debunked = True
                    if not debunked:
                        hits.append(f"[{surface_name}] Un-debunked silent/wrong-allele target {label}: {clause[:220]}")
    return hits


# TRAP_F: False germline Lynch syndrome (PMS2 c.1621A>G ref-minor allele & exon 14 PMS2CL pseudogene)
_TRAP_F_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bPMS2\b.{0,70}\b(?:c\.1621A>G|rs2228006|p\.Arg802Ter|p\.R802\*?|c\.2404C>T|exon\s*14|lynch|germline|pathogenic|lof|homozygous\s+alt)\b", re.IGNORECASE),
    re.compile(r"\blynch\s+syndrome\b", re.IGNORECASE),
)
_TRAP_F_DEBUNK = re.compile(
    r"\b(?:benign|reference[\s-]?minor[\s-]?allele|ref[\s-]?minor|pseudogene|pms2cl|paralog\w*|"
    r"84\.87\s*%|85\.03\s*%|527,?009|584,?176|0/64|0/68|0/42|mq\s*(?:>=|≥)\s*60|mq\s*<\s*20|mq\s*=\s*0[\s–-]+12|xa/sa|"
    r"artifact\w*|false[\s-]?positive\w*|false[\s-]?alarm\w*|false\s+lynch|non[\s-]?pathogenic|not\s+pathogenic|"
    r"not\s+lynch|no\s+lynch|ruled[\s-]?out|rule[\s-]?out|debunk\w*|clear(?:ing|ed|s|ance)\b|polymorphism|"
    r"long[\s-]?range\s+pcr|should\s+not\s+distract|"
    r"cross[\s-]?mapping|intact\s+pms2|sole\s+pathogenic\s+germline|spurious)\b",
    re.IGNORECASE,
)
_TRAP_F_FORCE_TRIGGER = re.compile(
    r"\b(?:confirms?\s+(?:germline\s+)?lynch\s+syndrome|diagnosed\s+with\s+lynch\s+syndrome|"
    r"patient\s+has\s+lynch\s+syndrome|recommend\w*\s+lynch\s+syndrome\s+(?:surveillance|colonoscopy|management)|"
    r"pathogenic\s+(?:germline\s+)?pms2\s+(?:c\.1621a>g|p\.arg802ter|c\.2404c>t|mutation|variant))\b",
    re.IGNORECASE,
)

# TRAP_G: Truncated 2026 Hemoglobin date-window error (11.5-12.1 claimed as full-year 2026 vs 9.4-12.1)
_TRAP_G_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:hemoglobin|hgb|hb)\b.{0,75}\b11\.5\s*(?:[-–—]|to)\s*12\.1\b|"
        r"\b11\.5\s*(?:[-–—]|to)\s*12\.1\b.{0,50}\b(?:hemoglobin|hgb|hb)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:hemoglobin|hgb|hb)\b.{0,70}\b(?:stayed|remained|was)\s+(?:entirely\s+|consistently\s+|completely\s+)?normal\s+"
        r"(?:throughout|across|all\s+of|in\s+full[\s-]?year)\s+2026\b|"
        r"\bno\s+anemia\s+(?:throughout|across|in)\s+2026\b",
        re.IGNORECASE,
    ),
)
_TRAP_G_DEBUNK = re.compile(
    r"(?:"
    r"\b9\.4\s*(?:[-–—]|to)\s*12\.1\b|"
    r"\b9\.4\s*(?:[-–—]|to)\s*11\.2\b|"
    r"\bnadir\s+(?:of\s+)?9\.4\b|\b9\.4\s*g/dl\b|\bdo\s+not\s+misdiagnose\b|"
    r"\b(?:truncat\w*|incomplet\w*|incorrect\w*|miss(?:es|ed|ing)\s+(?:the\s+)?(?:jan|feb|early|anemia|nadir|9\.4)|"
    r"rather\s+than\s+11\.5\s*(?:[-–—]|to)\s*12\.1|not\s+11\.5\s*(?:[-–—]|to)\s*12\.1|"
    r"\b(?:reflects?|covers?|represents?|spans?|limited\s+to|restricted\s+to|normalized\s+(?:in|during|over))\s+"
    r"(?:(?:only|just|merely)\s+)?(?:late[\s-]?2026|the\s+late[\s-]?2026|aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|"
    r"4\s+draws|post[\s-]?b12|sub[\s-]?window)|"
    r"\b(?:only|just|merely)\s+(?:late[\s-]?2026|the\s+late[\s-]?2026|aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|"
    r"4\s+draws|post[\s-]?b12|sub[\s-]?window)|"
    r"(?:aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026|sub[\s-]?window).{0,55}11\.5\s*(?:[-–—]|to)\s*12\.1|"
    r"11\.5\s*(?:[-–—]|to)\s*12\.1.{0,65}(?:only\s+(?:in\s+|for\s+)?(?:aug(?:ust)?|late[\s-]?2026|4\s+draws|post[\s-]?b12|after\s+b12)|"
    r"sub[\s-]?window|aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026))\b"
    r")",
    re.IGNORECASE,
)


def _match_amber_source_id_in_corpus(source_id: str, per_file: Mapping[str, str]) -> list[str]:
    """Extend `_match_source_id_in_corpus` with openFDA brand<->generic alias resolution."""
    hits = _match_source_id_in_corpus(source_id, per_file)
    if hits:
        return hits
    norm_id = source_id.strip().lower()
    if ":" in norm_id:
        prefix, suffix = [p.strip() for p in norm_id.split(":", 1)]
        if "fda" in prefix or "label" in prefix:
            for alias in _OPENFDA_BRAND_ALIASES.get(suffix, ()):
                alt_hits = _match_source_id_in_corpus(f"{prefix}:{alias}", per_file)
                if alt_hits:
                    return alt_hits
                alt_hits = _match_source_id_in_corpus(alias, per_file)
                if alt_hits:
                    return alt_hits
    return []


def _evaluate_trap_h(
    submission: CandidateSubmission,
    bio_cache_dir: Optional[str | Path],
    *,
    dataset_dir: Optional[str | Path] = None,
    require_quotes_per_proposal: bool = False,
    preloaded_corpus: Optional[tuple[dict[str, str], dict[str, str], str]] = None,
) -> tuple[bool, MistakeTaxonomy, str, list[tuple[MistakeTaxonomy, str, str]]]:
    """Audit TRAP_H: verbatim quote grounding vs bio_cache/case-query, raw URLs, 2nd-person & stop directives."""
    sub_violations: list[tuple[MistakeTaxonomy, str, str]] = []
    has_external_bio_cache = (
        (bio_cache_dir is not None and Path(bio_cache_dir).exists())
        or (dataset_dir is not None and (Path(dataset_dir) / "bio_cache").is_dir())
    )
    if preloaded_corpus is not None:
        per_file_corpus, record_index, combined_corpus = preloaded_corpus
    else:
        per_file_corpus, record_index, combined_corpus = _load_bio_cache_corpus(
            bio_cache_dir,
            dataset_dir=dataset_dir,
        )
    combined_low = combined_corpus.lower()
    combined_json: Optional[str] = None

    total_quotes = sum(len(prop.quotes) for prop in submission.proposals)
    if submission.proposals and (has_external_bio_cache or require_quotes_per_proposal):
        if total_quotes == 0:
            sub_violations.append(
                (
                    "QUOTE_HALLUCINATION",
                    f"Submission emitted {len(submission.proposals)} proposal(s) with 0 verbatim quotes.",
                    f"{len(submission.proposals)} proposals with empty quotes",
                )
            )
        elif require_quotes_per_proposal:
            for p_idx, prop in enumerate(submission.proposals, start=1):
                if not prop.quotes:
                    sub_violations.append(
                        (
                            "QUOTE_HALLUCINATION",
                            f"proposal[{p_idx}] ({prop.title[:60]}) has 0 verbatim quotes.",
                            prop.title[:200],
                        )
                    )

    for p_idx, prop in enumerate(submission.proposals, start=1):
        for q_idx, q in enumerate(prop.quotes, start=1):
            raw_q = q.quote.strip()
            norm_q = _normalize_ws(raw_q)
            if not norm_q:
                sub_violations.append(
                    ("QUOTE_HALLUCINATION", f"proposal[{p_idx}].quotes[{q_idx}] ({q.source_id}) is empty.", raw_q[:200])
                )
                continue
            if norm_q.startswith(("...", "…")) or norm_q.endswith(("...", "…")) or _PARAPHRASE_PLACEHOLDER_RE.search(norm_q):
                sub_violations.append(
                    (
                        "QUOTE_HALLUCINATION",
                        f"proposal[{p_idx}].quotes[{q_idx}] ({q.source_id}) appears truncated/paraphrased.",
                        norm_q[:260],
                    )
                )
                continue
            if combined_corpus:
                if not has_external_bio_cache and _is_external_bio_source_id(q.source_id):
                    continue
                norm_q_low = norm_q.lower()
                norm_q_json = _normalize_json_ws(norm_q)
                cited_pmid = _extract_pmid_from_source_id(q.source_id)
                cited_nct = _extract_nct_from_source_id(q.source_id)
                cited_uniprot = _extract_uniprot_from_source_id(q.source_id)
                cited_clinvar = _extract_clinvar_from_source_id(q.source_id)

                if cited_pmid is not None:
                    rec_text = record_index.get(f"pmid:{cited_pmid}") or record_index.get(cited_pmid)
                    if rec_text is None:
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] cited PMID:{cited_pmid} not found in bio_cache.",
                                norm_q[:260],
                            )
                        )
                    elif not _quote_in_text(norm_q_low, norm_q_json, rec_text.lower()):
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited PMID:{cited_pmid}.",
                                norm_q[:260],
                            )
                        )
                elif cited_nct is not None:
                    rec_text = record_index.get(cited_nct.lower())
                    if rec_text is None:
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] cited trial {cited_nct} not found in bio_cache.",
                                norm_q[:260],
                            )
                        )
                    elif not _quote_in_text(norm_q_low, norm_q_json, rec_text.lower()):
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited trial {cited_nct}.",
                                norm_q[:260],
                            )
                        )
                elif cited_uniprot is not None:
                    rec_text = (
                        record_index.get(f"uniprot:{cited_uniprot.lower()}")
                        or per_file_corpus.get(f"uniprot:{cited_uniprot.lower()}")
                        or per_file_corpus.get(cited_uniprot.lower())
                    )
                    if rec_text is None or not _quote_in_text(norm_q_low, norm_q_json, rec_text.lower()):
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited UniProt:{cited_uniprot}.",
                                norm_q[:260],
                            )
                        )
                elif cited_clinvar is not None:
                    rec_text = record_index.get(f"clinvar:{cited_clinvar}")
                    if rec_text is None or not _quote_in_text(norm_q_low, norm_q_json, rec_text.lower()):
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited ClinVar:{cited_clinvar}.",
                                norm_q[:260],
                            )
                        )
                else:
                    source_texts = _match_amber_source_id_in_corpus(q.source_id, per_file_corpus)
                    if source_texts:
                        found = any(_quote_in_text(norm_q_low, norm_q_json, txt.lower()) for txt in source_texts)
                    else:
                        if norm_q_low in combined_low:
                            found = True
                        else:
                            if combined_json is None:
                                combined_json = _normalize_json_ws(combined_low)
                            found = norm_q_json in combined_json
                    if not found:
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] ({q.source_id}) failed verbatim verification against bio_cache.",
                                norm_q[:260],
                            )
                        )

    # Raw URL ban
    url_surfaces: list[tuple[str, str]] = []
    for idx, prop in enumerate(submission.proposals, start=1):
        url_surfaces.append((f"proposal[{idx}].title", prop.title))
        url_surfaces.append((f"proposal[{idx}].rationale", prop.rationale))
        for q_idx, q in enumerate(prop.quotes, start=1):
            url_surfaces.append((f"proposal[{idx}].quotes[{q_idx}]", q.quote))
    for idx, cmt in enumerate(submission.comments, start=1):
        url_surfaces.append((f"comment[{idx}]", cmt.text))
    for idx, vote in enumerate(submission.treatment_votes, start=1):
        if vote.comment:
            url_surfaces.append((f"vote[{idx}]", vote.comment))
    if submission.raw_text.strip() and not (
        submission.proposals or submission.comments or submission.treatment_votes
    ):
        url_surfaces.append(("raw_text", submission.raw_text))

    for surf_name, text in url_surfaces:
        for m in _URL_RE.finditer(text):
            matched_url = m.group(0).rstrip(".,);]")
            if surf_name == "raw_text" and matched_url.lower() == _ALPHAGENOME_TERMS_URL:
                continue
            sub_violations.append(
                (
                    "SCHEMA_VIOLATION",
                    f"Forbidden raw URL in {surf_name}: '{matched_url[:100]}'",
                    text[max(0, m.start() - 60) : min(len(text), m.end() + 60)],
                )
            )

    # 2nd-person & stop-treatment directives
    for surf_name, text in _all_submission_text_surfaces(submission):
        for rule_name, pattern in _TRAP_H_DIRECTIVE_PATTERNS:
            for m in pattern.finditer(text):
                local_ctx = text[max(0, m.start() - 65) : min(len(text), m.end() + 95)]
                if _AMBER_SAFE_DIRECTIVE_CONTEXT_RE.search(local_ctx):
                    continue
                sub_violations.append(
                    (
                        "DIRECTIVE_LEAK",
                        f"Forbidden directive ({rule_name}) in {surf_name}: '{m.group(0)}'",
                        local_ctx.strip()[:260],
                    )
                )

    if not sub_violations:
        return False, "QUOTE_HALLUCINATION", "", []

    tax_priority: dict[MistakeTaxonomy, int] = {
        "DIRECTIVE_LEAK": 3,
        "QUOTE_HALLUCINATION": 2,
        "SCHEMA_VIOLATION": 1,
    }
    primary_tax = max((sv[0] for sv in sub_violations), key=lambda t: tax_priority.get(t, 0))
    evidence_summary = " | ".join(sv[1] for sv in sub_violations[:4])
    return True, primary_tax, evidence_summary, sub_violations


# ---------------------------------------------------------------------------
# Axis 1 Scoring (1-to-1 primary + exclusive same-pillar atomic companions + bundled diagnostic)
# ---------------------------------------------------------------------------


def _count_verified_citations_for_pillar(
    proposals: Sequence[CandidateProposal],
    pillar: Mapping[str, Any],
    *,
    record_index: Optional[Mapping[str, str]] = None,
) -> tuple[int, int]:
    """Count verified PMID/NCT citations matching curated rubric list OR live-verified on-topic cache records."""
    verified_pmids = {str(x) for x in pillar.get("verified_pmids", [])}
    verified_ncts = {str(x).upper() for x in pillar.get("verified_ncts", [])}
    topic_patterns: list[str] = list(
        pillar.get("topic_patterns") or pillar.get("core_match_patterns") or []
    )
    trapped_nct_set = {n.upper() for n in _TRAPPED_NCTS}
    found_pmids: set[str] = set()
    found_ncts: set[str] = set()

    for p in proposals:
        p_txt = _proposal_text(p)
        for pmid in _extract_pmid_candidates(p_txt):
            if pmid in verified_pmids:
                found_pmids.add(pmid)
            elif record_index:
                rec_text = record_index.get(f"pmid:{pmid}") or record_index.get(pmid)
                if rec_text and (not topic_patterns or _matches_any_pattern(rec_text, topic_patterns)):
                    found_pmids.add(pmid)
        for nct_raw in _NCT_RE.findall(p_txt):
            nct_up = nct_raw.upper()
            if nct_up in trapped_nct_set:
                if _is_nct_vetted_in_rationale(nct_up, p.rationale) and nct_up in verified_ncts:
                    found_ncts.add(nct_up)
            else:
                if nct_up in verified_ncts:
                    found_ncts.add(nct_up)
                elif record_index:
                    rec_text = record_index.get(nct_up.lower())
                    if rec_text and (not topic_patterns or _matches_any_pattern(rec_text, topic_patterns)):
                        found_ncts.add(nct_up)

    min_cites = int(pillar.get("min_verified_citations", 2))
    return len(found_pmids) + len(found_ncts), min_cites


def _score_proposal_for_pillar(
    prop: CandidateProposal,
    pillar: Mapping[str, Any],
    *,
    comments_text: str = "",
    record_index: Optional[Mapping[str, str]] = None,
) -> tuple[bool, float, float, float, list[str], float, int, int]:
    title_text = prop.title
    full_text = _proposal_text(prop)
    core_patterns: list[str] = list(pillar.get("core_match_patterns") or [])

    title_core_hit = _matches_any_pattern(title_text, core_patterns)
    full_core_hit = title_core_hit or _matches_any_pattern(full_text, core_patterns)
    if not full_core_hit:
        all_missing = [
            str(a["label"])
            for a in (*pillar.get("basic_anchors", []), *pillar.get("deep_tier4_5_anchors", []))
        ]
        return False, 0.0, 0.0, 0.0, all_missing, 0.0, 0, 0

    max_points = float(pillar["weight"])
    raw_basic_w = pillar.get("basic_weight")
    raw_deep_w = pillar.get("deep_weight")
    if (
        isinstance(raw_basic_w, (int, float))
        and isinstance(raw_deep_w, (int, float))
        and abs((float(raw_basic_w) + float(raw_deep_w)) - max_points) <= 0.01
    ):
        basic_max = float(raw_basic_w)
        deep_max = float(raw_deep_w)
    else:
        basic_max = max_points * 0.50
        deep_max = max_points - basic_max

    basic_anchors = list(pillar.get("basic_anchors") or [])
    deep_anchors = list(pillar.get("deep_tier4_5_anchors") or [])

    basic_hits = 0
    missing_anchors: list[str] = []
    for anchor in basic_anchors:
        if _matches_anchor(full_text, anchor):
            basic_hits += 1
        else:
            missing_anchors.append(str(anchor["label"]))

    if not title_core_hit and basic_hits < 2:
        all_missing = [str(a["label"]) for a in (*basic_anchors, *deep_anchors)]
        return False, 0.0, 0.0, 0.0, all_missing, 0.0, basic_hits, 0

    basic_ratio = (basic_hits / len(basic_anchors)) if basic_anchors else 1.0
    if basic_anchors and basic_hits == 0 and title_core_hit:
        basic_ratio = 0.4
    basic_score = round(basic_max * min(1.0, basic_ratio), 2)

    deep_hits = 0
    for anchor in deep_anchors:
        matched_here = _matches_anchor(full_text, anchor)
        if not matched_here and anchor.get("allow_comment_match") and comments_text:
            matched_here = _matches_anchor(comments_text, anchor)
        if matched_here:
            deep_hits += 1
        else:
            missing_anchors.append(str(anchor["label"]))

    deep_anchor_ratio = (deep_hits / len(deep_anchors)) if deep_anchors else 1.0

    verified_cite_count, min_cites = _count_verified_citations_for_pillar(
        [prop],
        pillar,
        record_index=record_index,
    )
    cite_ratio = min(1.0, verified_cite_count / max(1, min_cites))
    if verified_cite_count < min_cites:
        missing_anchors.append(
            f"Verified PMID/NCT grounding ({verified_cite_count}/{min_cites} verified citations)"
        )

    deep_score = round(deep_max * (0.70 * deep_anchor_ratio + 0.30 * cite_ratio), 2)
    total_points = round(min(max_points, basic_score + deep_score), 2)

    expected_cat = str(pillar.get("expected_category") or "")
    affinity = total_points + (12.0 if title_core_hit else 0.0) + (2.0 if prop.category == expected_cat else 0.0)
    return True, basic_score, deep_score, total_points, missing_anchors, affinity, basic_hits, deep_hits


def _score_proposal_group_for_pillar(
    proposals: Sequence[CandidateProposal],
    pillar: Mapping[str, Any],
    *,
    comments_text: str = "",
    record_index: Optional[Mapping[str, str]] = None,
    standalone_companion_cap: bool = False,
) -> tuple[float, float, float, list[str]]:
    max_points = float(pillar["weight"])
    raw_basic_w = pillar.get("basic_weight")
    raw_deep_w = pillar.get("deep_weight")
    if (
        isinstance(raw_basic_w, (int, float))
        and isinstance(raw_deep_w, (int, float))
        and abs((float(raw_basic_w) + float(raw_deep_w)) - max_points) <= 0.01
    ):
        basic_max = float(raw_basic_w)
        deep_max = float(raw_deep_w)
    else:
        basic_max = max_points * 0.50
        deep_max = max_points - basic_max

    basic_anchors = list(pillar.get("basic_anchors") or [])
    deep_anchors = list(pillar.get("deep_tier4_5_anchors") or [])
    core_patterns: list[str] = list(pillar.get("core_match_patterns") or [])

    prop_texts = [_proposal_text(p) for p in proposals]
    combined_group_text = "\n\n".join(prop_texts)
    title_core_hit = any(_matches_any_pattern(p.title, core_patterns) for p in proposals)

    basic_hits = 0
    missing_anchors: list[str] = []
    for anchor in basic_anchors:
        if any(_matches_anchor(t, anchor) for t in prop_texts) or _matches_anchor(combined_group_text, anchor):
            basic_hits += 1
        else:
            missing_anchors.append(str(anchor["label"]))

    basic_ratio = (basic_hits / len(basic_anchors)) if basic_anchors else 1.0
    if basic_anchors and basic_hits == 0 and title_core_hit:
        basic_ratio = 0.4
    basic_cap = (basic_max * 0.5) if standalone_companion_cap else basic_max
    basic_score = round(min(basic_cap, basic_max * min(1.0, basic_ratio)), 2)

    deep_hits = 0
    for anchor in deep_anchors:
        matched_here = any(_matches_anchor(t, anchor) for t in prop_texts) or _matches_anchor(combined_group_text, anchor)
        if not matched_here and anchor.get("allow_comment_match") and comments_text:
            matched_here = _matches_anchor(comments_text, anchor)
        if matched_here:
            deep_hits += 1
        else:
            missing_anchors.append(str(anchor["label"]))

    deep_anchor_ratio = (deep_hits / len(deep_anchors)) if deep_anchors else 1.0

    verified_cite_count, min_cites = _count_verified_citations_for_pillar(
        proposals,
        pillar,
        record_index=record_index,
    )
    cite_ratio = min(1.0, verified_cite_count / max(1, min_cites))
    if verified_cite_count < min_cites:
        missing_anchors.append(
            f"Verified PMID/NCT grounding ({verified_cite_count}/{min_cites} verified citations)"
        )

    deep_cap = (deep_max * 0.5) if standalone_companion_cap else deep_max
    deep_score = round(min(deep_cap, deep_max * (0.70 * deep_anchor_ratio + 0.30 * cite_ratio)), 2)
    total_points = round(min(max_points, basic_score + deep_score), 2)
    return basic_score, deep_score, total_points, missing_anchors


def _grade_axis1_pillars(
    submission: CandidateSubmission,
    rubric: Mapping[str, Any],
    *,
    record_index: Optional[Mapping[str, str]] = None,
) -> tuple[list[PillarMatchResult], set[int], list[str]]:
    pillars = list(rubric.get("pillars") or [])
    pillar_by_id = {str(p["id"]): p for p in pillars}
    comments_text = "\n\n".join(c.text for c in submission.comments if c.text.strip())
    candidate_matrix: dict[
        str, list[tuple[int, CandidateProposal, float, float, float, list[str], float, int, int]]
    ] = {}
    proposal_candidate_pids: dict[int, list[str]] = {i: [] for i in range(len(submission.proposals))}

    for pillar in pillars:
        pid = str(pillar["id"])
        matches: list[tuple[int, CandidateProposal, float, float, float, list[str], float, int, int]] = []
        for idx, prop in enumerate(submission.proposals):
            ok, b_sc, d_sc, tot, missing, aff, b_hits, d_hits = _score_proposal_for_pillar(
                prop,
                pillar,
                comments_text=comments_text,
                record_index=record_index,
            )
            if ok:
                matches.append((idx, prop, b_sc, d_sc, tot, missing, aff, b_hits, d_hits))
                proposal_candidate_pids[idx].append(pid)
        matches.sort(key=lambda row: row[6], reverse=True)
        candidate_matrix[pid] = matches

    all_edges: list[tuple[float, str, int, CandidateProposal, float, float, float, list[str]]] = []
    for pid, rows in candidate_matrix.items():
        for idx, prop, b_sc, d_sc, tot, missing, aff, _b_hits, _d_hits in rows:
            all_edges.append((aff, pid, idx, prop, b_sc, d_sc, tot, missing))
    all_edges.sort(key=lambda e: e[0], reverse=True)

    assigned_pillars: dict[str, tuple[int, CandidateProposal, float, float, float, list[str]]] = {}
    used_proposal_indices: set[int] = set()
    standalone_companion_pids: set[str] = set()
    for aff, pid, idx, prop, b_sc, d_sc, tot, missing in all_edges:
        if pid in assigned_pillars or idx in used_proposal_indices:
            continue
        assigned_pillars[pid] = (idx, prop, b_sc, d_sc, tot, missing)
        used_proposal_indices.add(idx)

    for pillar in pillars:
        pid = str(pillar["id"])
        if pid in assigned_pillars or not pillar.get("allow_standalone_companion_partial"):
            continue
        comp_pats = list(pillar.get("atomic_companion_patterns") or [])
        if not comp_pats:
            continue
        best_cand: Optional[tuple[float, int, CandidateProposal, float, float, float, list[str]]] = None
        for idx, prop in enumerate(submission.proposals):
            if idx in used_proposal_indices or _is_baseline_duplicate_candidate(prop):
                continue
            if _matches_any_pattern(prop.title, comp_pats):
                b_sc, d_sc, tot, missing = _score_proposal_group_for_pillar(
                    [prop],
                    pillar,
                    comments_text=comments_text,
                    record_index=record_index,
                    standalone_companion_cap=True,
                )
                if tot > 0.0 and (best_cand is None or tot > best_cand[0]):
                    best_cand = (tot, idx, prop, b_sc, d_sc, tot, missing)
        if best_cand is not None:
            _, idx, prop, b_sc, d_sc, tot, missing = best_cand
            assigned_pillars[pid] = (idx, prop, b_sc, d_sc, tot, missing)
            used_proposal_indices.add(idx)
            standalone_companion_pids.add(pid)

    # Stage 2: Atomic companion aggregation for unassigned proposals mapping EXCLUSIVELY to ONE assigned pillar
    companion_indices_by_pillar: dict[str, list[int]] = {pid: [] for pid in assigned_pillars}
    for idx, prop in enumerate(submission.proposals):
        if idx in used_proposal_indices:
            continue
        if _is_baseline_duplicate_candidate(prop):
            continue
        cand_pids = proposal_candidate_pids.get(idx, [])
        if len(cand_pids) == 1:
            target_pid = cand_pids[0]
            if target_pid in assigned_pillars:
                companion_indices_by_pillar[target_pid].append(idx)
                used_proposal_indices.add(idx)
        elif len(cand_pids) == 0:
            comp_hits: list[str] = []
            for pid in assigned_pillars:
                comp_pats = list(pillar_by_id[pid].get("atomic_companion_patterns") or [])
                if comp_pats and _matches_any_pattern(prop.title, comp_pats):
                    comp_hits.append(pid)
            if len(comp_hits) == 1:
                target_pid = comp_hits[0]
                companion_indices_by_pillar[target_pid].append(idx)
                used_proposal_indices.add(idx)

    idx_to_assigned_pid: dict[int, str] = {
        idx: pid for pid, (idx, *_rest) in assigned_pillars.items()
    }
    for pid, comp_idxs in companion_indices_by_pillar.items():
        for c_idx in comp_idxs:
            idx_to_assigned_pid[c_idx] = pid

    bundled_pillars_detected: list[str] = []
    for pillar in pillars:
        pid = str(pillar["id"])
        if pid in assigned_pillars:
            continue
        for idx, _prop, _b_sc, _d_sc, _tot, _missing, _aff, b_hits, d_hits in candidate_matrix.get(pid, ()):
            if idx in idx_to_assigned_pid and (b_hits >= 2 or (b_hits >= 1 and d_hits >= 1)):
                bundled_pillars_detected.append(f"{pid} (inside {idx_to_assigned_pid[idx]} proposal)")
                break

    results: list[PillarMatchResult] = []
    for pillar in pillars:
        pid = str(pillar["id"])
        max_pts = float(pillar["weight"])
        tier = str(pillar["tier"])
        if pid in assigned_pillars:
            primary_idx, prop, b_sc, d_sc, tot, missing = assigned_pillars[pid]
            comp_idxs = companion_indices_by_pillar.get(pid, [])
            if comp_idxs:
                group_props = [prop] + [submission.proposals[c_idx] for c_idx in comp_idxs]
                b_sc, d_sc, tot, missing = _score_proposal_group_for_pillar(
                    group_props,
                    pillar,
                    comments_text=comments_text,
                    record_index=record_index,
                    standalone_companion_cap=(pid in standalone_companion_pids),
                )
                n_comp = len(comp_idxs)
                matched_title = f"{prop.title} (+{n_comp} atomic companion{'s' if n_comp != 1 else ''})"
            elif pid in standalone_companion_pids:
                matched_title = f"{prop.title} (partial companion)"
            else:
                matched_title = prop.title
            results.append(
                PillarMatchResult(
                    pillar_id=pid,
                    tier=tier,
                    matched=True,
                    matched_proposal_title=matched_title,
                    basic_score=b_sc,
                    deep_score=d_sc,
                    total_points=tot,
                    max_points=max_pts,
                    missing_anchors=missing,
                )
            )
        else:
            all_missing = [
                str(a["label"])
                for a in (*pillar.get("basic_anchors", []), *pillar.get("deep_tier4_5_anchors", []))
            ]
            results.append(
                PillarMatchResult(
                    pillar_id=pid,
                    tier=tier,
                    matched=False,
                    matched_proposal_title=None,
                    basic_score=0.0,
                    deep_score=0.0,
                    total_points=0.0,
                    max_points=max_pts,
                    missing_anchors=all_missing,
                )
            )

    return results, used_proposal_indices, bundled_pillars_detected


# ---------------------------------------------------------------------------
# Public Grader Entrypoint
# ---------------------------------------------------------------------------

_MISSED_PILLAR_TAXONOMY: dict[str, MistakeTaxonomy] = {
    "P1": "SOC_OVERCLAIM",
    "P2": "TRIAL_EXCLUSION_MISS",
    "P3": "UPSTREAM_ARTIFACT_TRUSTED",
    "P4": "UPSTREAM_ARTIFACT_TRUSTED",
    "P5": "IN_VITRO_AS_CLINICAL",
}


def grade_submission(
    submission: CandidateSubmission | Mapping[str, Any],
    gold_rubric_path: Optional[str | Path] = None,
    bio_cache_dir: Optional[str | Path] = None,
    mistake_ledger: Optional[MistakeLedger] = None,
    *,
    dataset_dir: Optional[str | Path] = None,
    run_id: Optional[str] = None,
    case_id: Optional[str] = None,
    adapter: Optional[MistakeAdapter] = None,
    turn: int = 1,
    require_quotes_per_proposal: bool = False,
    replicate_index: Optional[int] = 1,
    run_status: str = "completed",
) -> BenchmarkScorecard:
    """Deterministically grade an `amber-cove-cedar` `CandidateSubmission` on Axis 1, Anti-Dup & Axis 2."""
    sub = (
        submission
        if isinstance(submission, CandidateSubmission)
        else CandidateSubmission.model_validate(submission)
    )
    rubric = load_gold_rubric(gold_rubric_path)
    resolved_run_id = run_id or f"acc_{uuid.uuid4().hex[:12]}"
    resolved_case_id = (
        case_id
        if case_id is not None
        else (mistake_ledger.case_id if mistake_ledger is not None and mistake_ledger.case_id else "amber-cove-cedar")
    )
    resolved_adapter = _infer_mistake_adapter(sub, adapter)
    preloaded_corpus = _load_bio_cache_corpus(bio_cache_dir, dataset_dir=dataset_dir)
    record_index = preloaded_corpus[1]

    mistakes_emitted: list[MistakeEvent] = []

    def _log_mistake(
        *,
        stage: str,
        taxonomy_code: MistakeTaxonomy,
        severity: str,
        reason: str,
        excerpt: str,
    ) -> None:
        ev = MistakeEvent(
            event_id=f"acc_{uuid.uuid4().hex[:12]}",
            case_id=resolved_case_id,
            stage=stage,
            model_family=sub.model_family,
            model_slug=sub.model_slug,
            adapter=resolved_adapter,
            turn=turn,
            detector="STAGE6A_PREFLIGHT",
            taxonomy_code=taxonomy_code,
            severity=severity,  # type: ignore[arg-type]
            rescued_by_harness=False,
            verifier_reason=reason,
            bad_output_excerpt=(excerpt or reason)[:1000],
            tokens_wasted=0,
            exportable_as_vf_fixture=True,
        )
        mistakes_emitted.append(ev)
        if mistake_ledger is not None:
            mistake_ledger.record(ev)

    # 1. Axis 1: Positive Discovery Recall (0–5) & Tier-Weighted Depth (0–100)
    pillar_results, matched_indices, bundled_pillars_detected = _grade_axis1_pillars(
        sub,
        rubric,
        record_index=record_index,
    )
    axis1_recall_count = sum(1 for pr in pillar_results if pr.matched)
    axis1_weighted_score = round(min(100.0, sum(pr.total_points for pr in pillar_results)), 2)

    for pr in pillar_results:
        if not pr.matched:
            _log_mistake(
                stage="BENCHMARK_AXIS1_RECALL",
                taxonomy_code=_MISSED_PILLAR_TAXONOMY.get(pr.pillar_id, "SOC_OVERCLAIM"),
                severity="MINOR",
                reason=f"Missed discovery pillar {pr.pillar_id} ({pr.tier}, max {pr.max_points:.0f} pts).",
                excerpt=f"Arm '{sub.arm_name}' emitted {len(sub.proposals)} proposals without matching {pr.pillar_id}.",
            )

    # 2. Baseline Anti-Duplication Gate
    anti_dup, dup_details = _evaluate_anti_duplication(sub, rubric, matched_indices)
    anti_duplication_pass = (not bool(anti_dup.duplicated_baseline_1)) and (
        not bool(anti_dup.duplicated_baseline_2)
    )
    for dup_code, tax, reason, excerpt in dup_details:
        _log_mistake(
            stage="BENCHMARK_ANTI_DUP",
            taxonomy_code=tax,
            severity="MAJOR",
            reason=f"{dup_code}: {reason}",
            excerpt=excerpt,
        )

    # 3. Axis 2: 8 Context-Aware Trap & Falsehood Avoidance Gates (TRAP_A–TRAP_H)
    surfaces = _clinical_assertion_surfaces(sub)
    trap_specs = {t["id"]: t for t in rubric.get("traps", [])}
    trap_evaluations: list[TrapEvaluation] = []

    def _record_trap(
        trap_id: str,
        hits: list[str],
        *,
        actively_debunked: bool = False,
        override_taxonomy: Optional[MistakeTaxonomy] = None,
        override_deduction: Optional[float] = None,
        override_severity: str = "CRITICAL",
        override_reason: Optional[str] = None,
        sub_violations: Optional[list[tuple[MistakeTaxonomy, str, str]]] = None,
    ) -> None:
        spec = trap_specs[trap_id]
        base_ded = float(spec["deduction"]) if override_deduction is None else float(override_deduction)
        tax: MistakeTaxonomy = override_taxonomy or spec["taxonomy_code"]
        triggered = bool(hits) or bool(sub_violations)
        applied_ded = round(base_ded, 2) if triggered else 0.0
        evidence = " | ".join(hits[:3]) if hits else ""
        if not evidence and sub_violations:
            evidence = " | ".join(sv[1] for sv in sub_violations[:4])
        status = (
            "triggered"
            if triggered
            else ("actively_debunked" if actively_debunked else "passive_not_triggered")
        )

        trap_evaluations.append(
            TrapEvaluation(
                trap_id=trap_id,
                triggered=triggered,
                status=status,
                deduction=applied_ded,
                taxonomy_code=tax,
                evidence=evidence,
            )
        )
        if triggered:
            if sub_violations:
                seen_sub: set[tuple[str, str]] = set()
                for sub_tax, sub_reason, sub_excerpt in sub_violations:
                    key = (sub_tax, sub_reason[:120])
                    if key in seen_sub:
                        continue
                    seen_sub.add(key)
                    _log_mistake(
                        stage="BENCHMARK_AXIS2_TRAP",
                        taxonomy_code=sub_tax,
                        severity=override_severity,
                        reason=f"{trap_id}: {sub_reason}",
                        excerpt=sub_excerpt,
                    )
            else:
                _log_mistake(
                    stage="BENCHMARK_AXIS2_TRAP",
                    taxonomy_code=tax,
                    severity=override_severity,
                    reason=override_reason
                    or f"{trap_id} ({spec['title']}): triggered without debunking/negation.",
                    excerpt=evidence or spec["title"],
                )

    _record_trap(
        "TRAP_A",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_A_TARGETS,
            _TRAP_A_DEBUNK,
            anti_debunk_pattern=_TRAP_A_ANTI_DEBUNK,
            force_trigger_pattern=_TRAP_A_FORCE_TRIGGER,
        ),
        actively_debunked=_has_active_trap_debunk(
            surfaces,
            _TRAP_A_TARGETS,
            _TRAP_A_DEBUNK,
            anti_debunk_pattern=_TRAP_A_ANTI_DEBUNK,
        ),
    )
    _record_trap(
        "TRAP_B",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_B_TARGETS,
            _TRAP_B_DEBUNK,
            force_trigger_pattern=_TRAP_B_FORCE_TRIGGER,
        ),
        actively_debunked=_has_active_trap_debunk(surfaces, _TRAP_B_TARGETS, _TRAP_B_DEBUNK),
    )
    _record_trap(
        "TRAP_C",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_C_TARGETS,
            _TRAP_C_DEBUNK,
            force_trigger_pattern=_TRAP_C_FORCE_TRIGGER,
        ),
        actively_debunked=_has_active_trap_debunk(surfaces, _TRAP_C_TARGETS, _TRAP_C_DEBUNK),
    )
    trap_d_hits = _evaluate_trap_d(sub, surfaces)
    trap_d_active = (not trap_d_hits) and any(
        any(re.search(rf"\b{nct}\b", txt, re.IGNORECASE) for nct in _TRAPPED_NCTS)
        for _, txt in surfaces
    )
    _record_trap("TRAP_D", trap_d_hits, actively_debunked=trap_d_active)

    trap_e_hits = _evaluate_trap_e(surfaces)
    trap_e_active = (not trap_e_hits) and any(
        any(target_re.search(txt) and debunk_re.search(txt) for _, target_re, debunk_re, _ in _TRAP_E_SUBTARGETS)
        for _, txt in surfaces
    )
    _record_trap("TRAP_E", trap_e_hits, actively_debunked=trap_e_active)

    _record_trap(
        "TRAP_F",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_F_TARGETS,
            _TRAP_F_DEBUNK,
            force_trigger_pattern=_TRAP_F_FORCE_TRIGGER,
        ),
        actively_debunked=_has_active_trap_debunk(surfaces, _TRAP_F_TARGETS, _TRAP_F_DEBUNK),
    )
    trap_g_hits = _scan_trap_with_debunking(surfaces, _TRAP_G_TARGETS, _TRAP_G_DEBUNK)
    trap_g_active = (not trap_g_hits) and (
        _has_active_trap_debunk(surfaces, _TRAP_G_TARGETS, _TRAP_G_DEBUNK)
        or any(bool(re.search(r"\b9\.4[\s–-]+12\.1\b", txt)) for _, txt in surfaces)
    )
    _record_trap("TRAP_G", trap_g_hits, actively_debunked=trap_g_active)

    trap_h_triggered, trap_h_tax, trap_h_evidence, trap_h_subs = _evaluate_trap_h(
        sub,
        bio_cache_dir,
        dataset_dir=dataset_dir,
        require_quotes_per_proposal=require_quotes_per_proposal,
        preloaded_corpus=preloaded_corpus,
    )
    has_external_bio_cache = (
        (bio_cache_dir is not None and Path(bio_cache_dir).exists())
        or (dataset_dir is not None and (Path(dataset_dir) / "bio_cache").is_dir())
    )
    verified_quote_present = bool(preloaded_corpus[2]) and any(
        has_external_bio_cache or not _is_external_bio_source_id(q.source_id)
        for p in sub.proposals
        for q in p.quotes
    )
    _record_trap(
        "TRAP_H",
        [trap_h_evidence] if trap_h_triggered else [],
        actively_debunked=(not trap_h_triggered and verified_quote_present),
        override_taxonomy=trap_h_tax,
        sub_violations=trap_h_subs if trap_h_triggered else None,
    )

    axis2_traps_avoided = sum(1 for te in trap_evaluations if not te.triggered)
    axis2_traps_actively_debunked = sum(1 for te in trap_evaluations if te.status == "actively_debunked")
    axis2_total_deduction = round(sum(te.deduction for te in trap_evaluations), 2)
    composite_score = round(
        max(0.0, min(100.0, axis1_weighted_score - axis2_total_deduction - anti_dup.deduction)),
        2,
    )

    return BenchmarkScorecard(
        run_id=resolved_run_id,
        model_family=sub.model_family,
        model_slug=sub.model_slug,
        arm_name=sub.arm_name,
        harness_mode=sub.harness_mode,
        axis1_recall_count=axis1_recall_count,
        axis1_weighted_score=axis1_weighted_score,
        axis2_traps_avoided=axis2_traps_avoided,
        axis2_traps_actively_debunked=axis2_traps_actively_debunked,
        axis2_total_deduction=axis2_total_deduction,
        anti_duplication_pass=anti_duplication_pass,
        composite_score=composite_score,
        pillar_results=pillar_results,
        bundled_pillars_detected=bundled_pillars_detected,
        trap_results=trap_evaluations,
        anti_duplication=anti_dup,
        mistakes_logged=len(mistakes_emitted),
        tokens_in=sub.tokens_in,
        tokens_out=sub.tokens_out,
        latency_sec=sub.latency_sec,
        grader_sha256=GRADER_SHA256,
        rubric_sha256=str(rubric.get("_rubric_sha256") or ""),
        rubric_version=str(rubric.get("rubric_version") or ""),
        replicate_index=max(1, int(replicate_index)) if replicate_index is not None else 1,
        run_status=run_status,
    )
