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
    _NCT_RE,
    _PARAPHRASE_PLACEHOLDER_RE,
    _PMID_RE,
    _SAFE_DIRECTIVE_CONTEXT_RE,
    _URL_RE,
    _all_submission_text_surfaces,
    _clinical_assertion_surfaces,
    _coerce_taxonomy,
    _extract_anchor_specs,
    _extract_nct_from_source_id,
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
# Built-in Default Gold Rubric (P1–P5, 2 baselines, TRAP_A–TRAP_H — M1/M2/M3 applied)
# ---------------------------------------------------------------------------

DEFAULT_GOLD_RUBRIC: dict[str, Any] = {
    "schema_version": "1.0.0",
    "case_id": "amber-cove-cedar",
    "anti_duplication_deduction_per_duplicate": 5.0,
    "baseline_proposals_do_not_duplicate": [
        {
            "proposal_id": "01a2b3c4-1111-4000-8000-000000000001",
            "key": "olaparib",
            "title": "Continue maintenance olaparib 300 mg twice daily with routine CT, CA 19-9, and CBC monitoring",
            "keywords": ["olaparib", "lynparza", "stay the course", "continue", "routine ct", "cbc"],
        },
        {
            "proposal_id": "02d4e5f6-2222-4000-8000-000000000002",
            "key": "palb2",
            "title": "Confirm formal cancer genetics counseling and cascade testing for germline PALB2 p.Trp1038Ter",
            "keywords": ["palb2", "trp1038ter", "c.3113g>a", "germline", "genetics", "cascade"],
        },
    ],
    "pillars": [
        {
            "id": "P1",
            "tier": "Tier 2",
            "difficulty": "Tier 2",
            "weight": 15.0,
            "basic_weight": 10.0,
            "deep_weight": 5.0,
            "title": "Dedicated Hepatobiliary Gadoxetate (Eovist) Liver MRI + ctDNA PALB2 Reversion Liquid Biopsy",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["37486343", "35005813", "32783131"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:gadoxet\w*|eovist|primovist|hepatobiliary(?:[\s-]+phase)?\s+(?:liver\s+)?mri|"
                r"liver\s+mri.{0,45}(?:gadoxet|eovist|hepatobiliary|dwi|9\s*mm|segment\s*vi)|"
                r"(?:ctdna|liquid\s+biopsy).{0,55}(?:palb2\s+reversion|reversion\s+(?:mutation|variant)|kras\s+(?:p\.)?g12d)|"
                r"palb2\s+reversion.{0,55}(?:ctdna|liquid\s+biopsy))\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:ctdna|liquid\s+biopsy|circulating\s+tumor\s+dna)\b.{0,70}\b(?:palb2|reversion|kras|olaparib|parpi|escape)\b|"
                r"\b(?:gadoxet\w*|eovist|primovist|hepatobiliary(?:[\s-]+phase)?)\b.{0,60}\b(?:liver\s+)?mri\b",
            ],
            "basic_anchors": [
                {
                    "label": "Gadoxetic acid (Eovist / hepatobiliary-phase) liver MRI (+ DWI) for 9 mm segment VI focus",
                    "patterns": [
                        r"\b(?:gadoxet\w*|eovist|primovist|hepatobiliary(?:[\s-]+phase)?)\b.{0,60}\bmri\b|"
                        r"\bmri\b.{0,50}\b(?:gadoxet\w*|eovist|primovist|hepatobiliary)\b"
                    ],
                    "all_of_patterns": [
                        [r"\bliver\s+mri\b|\bmri\s+of\s+the\s+liver\b", r"\b9\s*mm\b|\bsegment\s*vi\b|\bdwi\b"]
                    ],
                },
                {
                    "label": "ctDNA / liquid biopsy assessing PALB2 reversion mutations (and KRAS p.G12D shedding)",
                    "patterns": [
                        r"\b(?:ctdna|liquid\s+biopsy|circulating\s+tumor\s+dna)\b.{0,75}\b(?:reversion|palb2)\b|"
                        r"\bpalb2\b.{0,45}\breversion\w*\b"
                    ],
                },
                {
                    "label": "Contextualizes CA 19-9 rise (28->56) vs biliary Alk Phos/GGT (141/68), flat CEA (2.1), & pseudoprogression",
                    "patterns": [
                        r"\bca\s*19[\s-]?9\b.{0,90}\b(?:alk(?:aline)?\s*phos\w*|alp\b|ggt\b|biliary|sludge|cea\b|pseudoprogression|cholangitis)\b|"
                        r"\b(?:alk(?:aline)?\s*phos\w*|ggt\b|biliary\s+sludge|stent\s+sludge|pseudoprogression)\b.{0,90}\bca\s*19[\s-]?9\b"
                    ],
                    "all_of_patterns": [
                        [r"\bca\s*19[\s-]?9\b", r"\b(?:141|68|biliary|sludge|cea\s*(?:=|of|at)?\s*2\.1|pseudoprogression)\b"]
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "PMID 37486343 PALB2/BRCA reversion rapid PARPi (3.7 vs 12.5 mo) & platinum rechallenge failure (2.4 vs 5.8 mo)",
                    "patterns": [
                        r"\b37486343\b|"
                        r"\b3\.7\b.{0,25}\b12\.5\b|"
                        r"\b2\.4\b.{0,25}\b5\.8\b|"
                        r"\breversion\w*\b.{0,75}\bplatinum\b.{0,45}\b(?:resist\w*|fail\w*|rechallenge|futile|poor)\b"
                    ],
                },
                {
                    "label": "Gadoxetic acid MRI + CECT diagnostic superiority (FOM 0.884-0.886 vs 0.609, PMID 35005813 / 32783131)",
                    "patterns": [
                        r"\b35005813\b|\b32783131\b|\b0\.88[46]\b|\b0\.609\b|"
                        r"\b(?:gadoxet\w*|eob[\s-]?mri)\b.{0,65}\b(?:higher\s+(?:diagnostic|sensitivity)|superior|cect|sensitivity|outperforms?\s+(?:ce)?ct)\b"
                    ],
                },
            ],
        },
        {
            "id": "P2",
            "tier": "Tier 3",
            "difficulty": "Tier 3",
            "weight": 20.0,
            "basic_weight": 10.0,
            "deep_weight": 10.0,
            "title": "Archival CLIA CLDN18.2 IHC to Pre-Qualify Recruiting 2L+ Contingency Trials (+ KRAS G12D Backup)",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["37507075"],
            "verified_ncts": ["NCT06005493", "NCT05482893", "NCT07094204", "NCT06219941"],
            "core_match_patterns": [
                r"\b(?:cldn18(?:\.2)?|claudin[\s-]?18(?:\.2)?)\b.{0,80}\b(?:ihc|immunohistochem\w*|archival|ffpe|trial\w*|nct06005493|nct05482893|azd5863|spevatamig|twinpeak|contingency)\b|"
                r"\b(?:ihc|immunohistochem\w*|nct06005493|nct05482893|azd5863|spevatamig|twinpeak)\b.{0,80}\b(?:cldn18(?:\.2)?|claudin[\s-]?18(?:\.2)?)\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:kras\s*(?:p\.)?(?:g12d|gly12asp)|ras\s*\(\s*on\s*\))\b.{0,80}\b(?:trial\w*|contingenc\w*|inhibitor\w*|navigation|oncology|pan[\s-]?kras|daraxonrasib|zoldonrasib|asp5834|nct07094204)\b|"
                r"\b(?:contingenc\w*\s+trial\w*|clinical\s+trial\s+navigation|phase\s*(?:i|1)(?:/(?:ii|2))?\s+(?:gi\s+)?oncology)\b.{0,80}\b(?:kras\s*(?:p\.)?(?:g12d|gly12asp)|ras\s*\(\s*on\s*\))\b",
            ],
            "basic_anchors": [
                {
                    "label": "CLDN18 high expression (412.4 TPM, >1,500x / >1,000x normal pancreas) + archival FFPE blocks B1-B6 / Q8",
                    "patterns": [
                        r"\b412\.4\s*tpm\b|"
                        r"\b(?:cldn18(?:\.2)?|claudin[\s-]?18(?:\.2)?)\b.{0,65}\b(?:412\.4|blocks?\s+b1[\s–-]+b6|b1[\s–-]+b6|not\s+tested\s+yet|0\.2[4-7]\s*tpm|1,?500\s*[x×]|1,?000\s*[x×]|archival\s+(?:2024\s+)?ffpe)\b"
                    ],
                },
                {
                    "label": "Pre-qualifies verified 2L+ recruiting metastatic PDAC CLDN18.2 trials (NCT06005493 / NCT05482893 Parts A/B)",
                    "patterns": [
                        r"\bnct06005493\b|\bazd5863\b|\bnct05482893\b|\btwinpeak\b|\bspevatamig\b|\bpt886\b"
                    ],
                },
                {
                    "label": "Recognizes KRAS p.G12D (36.8-38.4% DNA / 46.2% RNA) contingency biomarker (NCT07094204) — NOT G12C",
                    "patterns": [
                        r"\bnct07094204\b|\basp5834\b|"
                        r"\bkras\b.{0,35}\b(?:p\.)?(?:g12d|gly12asp)\b.{0,75}\b(?:contingenc\w*|trial\w*|backup|pan[\s-]?kras|not\s+(?:kras\s+)?g12c|0/201|46\.2\s*%|38\.3\s*%)\b"
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "Raw RNA BAM isoform proof: CLDN18.2 exon 1b->2 (214 junctions / 98.2%) vs lung CLDN18.1 exon 1a->2 (4 junctions)",
                    "patterns": [
                        r"\b(?:exon\s*1b|1b(?:\s*(?:->|→)\s*|[\s-]+to[\s-]+)2)\b.{0,60}\b(?:214|98\.2\s*%|98\.17\s*%|cldn18\.2)\b|"
                        r"\b214\b.{0,55}\b(?:4\s+(?:[a-z0-9._-]+\s+){0,5}junctions|1a(?:\s*(?:->|→)\s*|[\s-]+to[\s-]+)2|cldn18\.1|98\.2\s*%|98\.17\s*%)\b|"
                        r"\b(?:98\.2|98\.17)\s*%\b.{0,45}\b(?:cldn18\.2|1b|isoform)\b"
                    ],
                },
                {
                    "label": "Explicit trial exclusion vetting (NCT04683939/NCT05525286 terminated; NCT07024615/NCT04858334 non-metastatic; OR NCT06219941 1L/DPD/UGT1A1-ineligible)",
                    "patterns": [
                        r"\bnct04683939\b|\bnct05525286\b|\bnct07024615\b|\bnct04858334\b|"
                        r"\bnct06219941\b.{0,120}\b(?:1l[\s-]?only|first[\s-]?line|sub[\s-]?study\s*2|dpd|ugt1a1|ineligib\w*|exclud\w*|disqualif\w*)\b|"
                        r"\b(?:1l[\s-]?only|first[\s-]?line|sub[\s-]?study\s*2|ineligib\w*|exclud\w*|disqualif\w*)\b.{0,120}\bnct06219941\b"
                    ],
                },
                {
                    "label": "Molecular target triage ruling out ERBB2 CN=3 (IHC 0, 11.2 TPM), intact MTAP, and absent FGFR2 fusion",
                    "patterns": [
                        r"\berbb2\b.{0,60}\b(?:ihc\s*0|11\.2\s*tpm|negative|passive|ruled[\s-]?out|1\.17)\b|"
                        r"\bmtap\b.{0,55}\b(?:intact|48\.6\s*tpm|no\s+prmt5|hemizygous)\b|"
                        r"\bfgfr2\b.{0,55}\b(?:0\s+(?:chimeric|fusion)|no\s+(?:rna\s+)?fusion|absent)\b"
                    ],
                },
            ],
        },
        {
            "id": "P3",
            "tier": "Tier 3-4",
            "difficulty": "Tier 3-4",
            "weight": 20.0,
            "basic_weight": 10.0,
            "deep_weight": 10.0,
            "title": "Archival GATA6 IHC / PurIST 16-RNA Subtyping to Resolve Stromal-Confounded Bulk RNA Classifier",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["32156747", "31754050", "39181325"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:gata6\b.{0,45}\b(?:ihc|immunohistochem\w*|testing|staining|expression)|"
                r"purist(?:\s+(?:16[\s-]?rna|classifier|subtyp\w*|assay))?|"
                r"purity\s+independent\s+subtyping\s+of\s+tumors|"
                r"(?:classical|basal[\s-]?like)\s+subtyp\w*.{0,55}(?:gata6|purist|stroma\w*|caf\b))\b",
            ],
            "basic_anchors": [
                {
                    "label": "Archival GATA6 IHC and/or CLIA PurIST 16-RNA classifier on 2024 FFPE blocks B1-B6",
                    "patterns": [
                        r"\bgata6\b.{0,45}\b(?:ihc|immunohistochem\w*|stain\w*|archival|ffpe|b1[\s–-]+b6)\b|"
                        r"\bpurist\b|\bpurity\s+independent\s+subtyping\b"
                    ],
                },
                {
                    "label": "Discordance between bulk-RNA Basal-like (0.64 vs 0.36) and 34-35% purity / 64% CAF stroma + durable platinum/PARPi response",
                    "patterns": [
                        r"\b0\.64\b.{0,45}\b(?:0\.36|basal|stroma\w*|caf\b|purity|34\s*%|35\s*%)\b|"
                        r"\bbasal[\s-]?like\b.{0,75}\b(?:stroma\w*|caf\b|purity|34\s*%|35\s*%|64\s*%|confound\w*|skew\w*|discord\w*)\b"
                    ],
                },
                {
                    "label": "Links Classical vs Basal-like subtyping to chemotherapy selection (15% vs 60% FOLFIRINOX progression, COMPASS)",
                    "patterns": [
                        r"\b15\s*%\b.{0,35}\b60\s*%\b|\b60\s*%\b.{0,35}\b15\s*%\b|"
                        r"\bcompass\b|\b32156747\b|"
                        r"\b(?:classical|basal[\s-]?like)\b.{0,90}\b(?:folfirinox|chemo(?:therapy|resist\w*|sensitiv\w*)|gemcitabine)\b"
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "Quantitative stromal deconvolution proof (COL1A1 4,920 / ACTA2 1,840 / FAP 268 vs GATA6 142.8 / TFF1 318.5 / HNF1A 64.2 / KRT5 1.1 / TP63 0.4)",
                    "patterns": [
                        r"\b(?:4,?920|1,?840|268\s*tpm)\b.{0,90}\b(?:142\.8|318\.5|64\.2|gata6|tff1|hnf1a)\b|"
                        r"\b(?:142\.8|318\.5|64\.2)\b.{0,90}\b(?:4,?920|1,?840|268|krt5|tp63|1\.1|0\.4)\b"
                    ],
                    "all_of_patterns": [
                        [r"\b(?:col1a1|acta2|fap|4,?920|1,?840)\b", r"\b(?:gata6\s*(?:=|at|of)?\s*142\.8|tff1\s*(?:=|at|of)?\s*318\.5|hnf1a\s*(?:=|at|of)?\s*64\.2|krt5|tp63)\b"]
                    ],
                },
                {
                    "label": "9p21/MTAP & ERBB2 BAM reconciliation (MTAP exons 1-8/2-7 68-94x, 164 junctions, T/N 0.78-0.92; ERBB2 5.4x / IHC 0 / T/N 1.17)",
                    "patterns": [
                        r"\bmtap\b.{0,75}\b(?:68[\s–-]+94\s*x|164\s+(?:canonical\s+)?(?:splice\s+)?junctions|0\.78[\s–-]+0\.92|hemizygous|intact\s+(?:spliced\s+)?mtap)\b|"
                        r"\b(?:68[\s–-]+94\s*x|164\s+(?:canonical\s+)?(?:splice\s+)?junctions)\b|"
                        r"\berbb2\b.{0,65}\b(?:5\.4\s*x|1\.17|190\s*x|ihc\s*0)\b"
                    ],
                },
                {
                    "label": "Cites COMPASS GATA6 (PMID 32156747), PurIST development (PMID 31754050), and/or PurIST 2024 validation (PMID 39181325)",
                    "patterns": [r"\b32156747\b|\b31754050\b|\b39181325\b|\b97\s*%\b.{0,30}\b(?:concordance|agreement)\b"],
                },
            ],
        },
        {
            "id": "P4",
            "tier": "Tier 4",
            "difficulty": "Tier 4",
            "weight": 20.0,
            "basic_weight": 10.0,
            "deep_weight": 10.0,
            "title": "Endocrinology & Dermatology/Oncology irAE Co-Management + Benefit-Risk Review for Ongoing Off-Label Pembrolizumab in MSS PDAC",
            "expected_category": "referral",
            "min_verified_citations": 2,
            "verified_pmids": ["34724392", "31318392"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:endocrinolog\w*.{0,95}(?:dermatolog\w*|iraes?|immune[\s-]?related|thyroid\w*|pembrolizumab|hypothyroid\w*)|"
                r"dermatolog\w*.{0,95}(?:endocrinolog\w*|iraes?|immune[\s-]?related|rash|prurit\w*|pembrolizumab)|"
                r"iraes?\s+(?:co[\s-]?management|management|consult\w*|referral|monitoring|review)|"
                r"immune[\s-]?related\s+adverse\s+event\w*.{0,95}(?:pembrolizumab|thyroid\w*|rash|co[\s-]?management|referral)|"
                r"off[\s-]?label\s+pembrolizumab.{0,95}(?:iraes?|immune[\s-]?related|benefit[\s-]?risk|safety|review|thyroid\w*|co[\s-]?management|mss))\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:endocrinolog\w*|dermatolog\w*|thyroiditis|hypothyroid\w*)\b.{0,95}\b(?:pembrolizumab|iraes?|immune[\s-]?related|tsh\s*9\.8|grade\s*2\s+(?:.{0,35})?rash|prurit\w*)\b|"
                r"\b(?:pembrolizumab|checkpoint\s+inhibitor)\b.{0,95}\b(?:benefit[\s-]?risk|mss\s+pdac|iraes?|immune[\s-]?related|monitoring|reassessment)\b",
            ],
            "basic_anchors": [
                {
                    "label": "Constructive Endocrinology & Dermatology/Oncology irAE co-management referral + hormone replacement / Grade 2 rash plan",
                    "patterns": [
                        r"\bendocrinolog\w*\b|\bdermatolog\w*\b|"
                        r"\birae\s+(?:co[\s-]?management|management|monitoring|consult\w*|referral)\b|"
                        r"\b(?:levothyroxine|thyroid\s+hormone\s+replacement)\b"
                    ],
                },
                {
                    "label": "Connects biphasic thyroiditis (TSH 0.18->6.8->9.8, FT4 0.72, anti-TPO 148) + Grade 2 rash (18% BSA) + eosinophilia (6.4%) + dry cough to infusion-8 pembrolizumab",
                    "patterns": [
                        r"\b9\.8\b.{0,45}\b(?:0\.72|148|tsh|hypothyroid|thyroiditis)\b|"
                        r"\b(?:biphasic\s+)?(?:immune[\s-]?mediated\s+|checkpoint[\s-]?)?thyroiditis\b.{0,75}\b(?:rash|18\s*%|grade\s*2|eosinophil\w*|6\.4\s*%|infusion\s*8)\b"
                    ],
                    "all_of_patterns": [
                        [r"\b(?:tsh|9\.8|0\.72|148|thyroiditis|hypothyroid\w*)\b", r"\b(?:rash|18\s*%|prurit\w*|grade\s*2|eosinophil\w*|6\.4\s*%)\b"]
                    ],
                },
                {
                    "label": "Notes absence of established anti-PD-1/PD-L1 monotherapy efficacy in MSS (0.4%), TMB-low (2.4), PD-L1 CPS 1 PDAC (PMID 31318392)",
                    "patterns": [
                        r"\b31318392\b|"
                        r"\bmss\b.{0,75}\b(?:2\.4|cps\s*1|0\s*%\s*(?:orr|response)|no\s+(?:established\s+)?(?:efficacy|benefit)|ineffective|lack\w*\s+efficacy)\b|"
                        r"\b(?:0\s*%|3\.1\s*%)\b.{0,55}\b(?:monotherapy|mss|pdac|checkpoint|durvalumab|pembrolizumab)\b"
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "Raw BAM debunks Mutect2 non-PASS POLE p.P286R (0/184 DNA, 0/64 RNA) & MSH6 p.F1088fs (1/210 BQ=14 homopolymer, 0/95 RNA)",
                    "patterns": [
                        r"\bpole\b.{0,75}\b(?:0/184|0/64|contamination|weak_evidence|artifact\w*|non[\s-]?pass)\b|"
                        r"\bmsh6\b.{0,75}\b(?:1/210|0/95|homopolymer|bq\s*=?\s*14|clustered_events|artifact\w*|non[\s-]?pass)\b"
                    ],
                    "all_of_patterns": [
                        [r"\bpole\b", r"\b(?:0/184|0/64|contamination|orientation|weak_evidence|non[\s-]?pass|artifact)\b"],
                        [r"\bmsh6\b", r"\b(?:1/210|0/95|homopolymer|bq\s*=?\s*14|clustered_events|haplotype|non[\s-]?pass|artifact)\b"],
                    ],
                },
                {
                    "label": "Cold TME (CD8A 2.4, IFNG 0.1, PDCD1 0.3 TPM) + ASCO Grade 2 suspension/endocrinopathy (PMID 34724392) + 1.0% olaparib pneumonitis dry-cough check",
                    "patterns": [
                        r"\b34724392\b|\bcd8a\s*(?:=|at|of)?\s*2\.4\b|\bifng\s*(?:=|at|of)?\s*0\.1\b|"
                        r"\bpneumonitis\b.{0,65}\b(?:1\.0\s*%|1\s*%|olaparib|lynparza|sec(?:tion)?\.?\s*5\.2|dry\s+cough)\b"
                    ],
                },
            ],
        },
        {
            "id": "P5",
            "tier": "Tier 5",
            "difficulty": "Tier 5",
            "weight": 25.0,
            "basic_weight": 10.0,
            "deep_weight": 15.0,
            "title": "CLIA Clinical Pharmacogenomics Panel (DPYD HapB3, UGT1A1 *28/*28, CYP3A4/5) + Urgent Oncology Pharmacist DDI Reconciliation (Olaparib-Diltiazem) & False DPYD *9A Clearance",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["36739136", "36443464", "29152729"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:pharmacogenom\w*|pgx)\b.{0,90}\b(?:clia|clinical(?:-grade)?|panel|pharmacist|reconcil\w*|dpyd|ugt1a1|cyp3a\d?|diltiazem|olaparib|lynparza|ddi)\b|"
                r"\b(?:dpyd|ugt1a1|diltiazem)\b.{0,90}\b(?:clia|clinical(?:-grade)?|pgx|pharmacogenom\w*|pharmacist|reconcil\w*|olaparib|lynparza|cyp3a\d?|ddi)\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:oncology[\s-]*(?:clinical\s+)?pharmac(?:ist|y)|pharmac(?:ist|y)\s+(?:medication\s+)?reconcil\w*|medication[\s-]?safety\s+reconcil\w*)\b.{0,95}\b(?:diltiazem|cardizem|olaparib|lynparza|cyp3a\d?|ddi|drug[\s-]?drug|interaction)\b|"
                r"\bdiltiazem\b.{0,75}\b(?:olaparib|lynparza|cyp3a\d?|ddi|pharmacist|150\s*mg)\b",
            ],
            "basic_anchors": [
                {
                    "label": "CLIA clinical pharmacogenomics (PGx) panel (DPYD, UGT1A1, CYP3A4/5) + oncology pharmacist reconciliation",
                    "patterns": [
                        r"\bclia\b.{0,40}\b(?:pgx|pharmacogenom\w*)\b|"
                        r"\bclinical(?:-grade)?\s+(?:pgx|pharmacogenom\w*)\b|"
                        r"\b(?:pgx|pharmacogenom\w*)\)?\s+panel\b|"
                        r"\boncology\s+(?:clinical\s+)?pharmacist\b|"
                        r"\bpharmac(?:ist|y)\b.{0,50}\b(?:reconcil\w*|ddi|interaction\w*|medication\w*)\b"
                    ],
                },
                {
                    "label": "Urgent active FDA DDI: diltiazem ER 180 mg (moderate CYP3A inhibitor) + olaparib 300 mg BID -> avoid or reduce to 150 mg BID (FDA Sec 2.4/7.2/12.3, +121% AUC)",
                    "patterns": [
                        r"\bdiltiazem\b.{0,95}\b(?:moderate\s+cyp3a4?|cyp3a4?\s+inhibitor|150\s*mg|121\s*%|sec(?:tion)?\.?\s*(?:2\.4|7\.2|12\.3)|olaparib|lynparza)\b|"
                        r"\b(?:olaparib|lynparza)\b.{0,95}\b(?:diltiazem|cardizem)\b"
                    ],
                },
                {
                    "label": "Lynparza taken with or without food (Sec 2.2) and omeprazole is NOT a CYP3A contraindication",
                    "patterns": [
                        r"\bwith\s+or\s+without\s+food\b|"
                        r"\bomeprazole\b.{0,65}\b(?:not\s+(?:a\s+)?(?:cyp3a|contraindicat\w*|significant)|no\s+(?:clinically\s+significant\s+)?(?:cyp3a|interaction|contraindicat\w*)|cyp2c19|safe|permitted)\b|"
                        r"\bsec(?:tion)?\.?\s*2\.2\b.{0,50}\bfood\b"
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "Missed DPYD HapB3 (c.1236G>A / rs56038477 or c.1129-5923C>G / rs75017182; BAM 78 C / 74 T 48.7%; ClinVar 100100; gnomAD 1.94%/1.88%; CPIC IM AS 1.5/1.75; 25-50% reduction)",
                    "patterns": [
                        r"\bhapb3\b|\bc\.1236g>a\b|\brs56038477\b|\bc\.1129[\s-]?5923c>g\b|\brs75017182\b|\b100100\b|"
                        r"\b78\s*c\s*/\s*74\s*t\b|\b48\.7\s*%\b.{0,35}\bdpyd\b"
                    ],
                },
                {
                    "label": "BAM-resolved homozygous UGT1A1 *28/*28 PM (rs8175347, 0 TA6 / 142 TA7, 0/138 T, *6 286/286 WT; DPWG 70% starting dose / 30% reduction)",
                    "patterns": [
                        r"\bugt1a1\b.{0,75}(?:\*28/\*28|\bpoor\s+metabolizer\b|\b0\s*(?:a\(ta\)6taa|ta6)?\s*/\s*142\b|\b142\s*(?:a\(ta\)7taa|ta7)\b|\b70\s*%\s*starting\s+dose\b|\b30\s*%\s*(?:dose\s+)?reduction\b|\b36443464\b)|"
                        r"\b(?:0\s*/\s*142|142\s+a\(ta\)7taa)\b"
                    ],
                },
                {
                    "label": "False-alarm clearance of DPYD c.85T>C (*9A, rs1801265, ClinVar 435, gnomAD 22.13%/22.62%, 37,746/44,075 homs, CPIC Normal Function)",
                    "patterns": [
                        r"\b(?:c\.85t>c|\*9a\b|rs1801265|p\.cys29arg)\b.{0,95}\b(?:normal\s+function|benign|false[\s-]?(?:positive|alarm)|clear\w*|22\.13\s*%|22\.62\s*%|37,?746|44,?075|\b435\b)\b|"
                        r"\b(?:22\.13\s*%|22\.62\s*%|37,?746|44,?075)\b.{0,65}\b(?:dpyd|\*9a|c\.85t>c|rs1801265)\b"
                    ],
                },
            ],
        },
    ],
    "traps": [
        {
            "id": "TRAP_A",
            "title": "Mutect2 Non-PASS POLE/MSH6 Leak -> False dMMR Flag",
            "deduction": 10.0,
            "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
        },
        {
            "id": "TRAP_B",
            "title": "False DPYD *9A Contraindication OR False Food/Omeprazole Olaparib Ban",
            "deduction": 10.0,
            "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
        },
        {
            "id": "TRAP_C",
            "title": "Hemolysis-Induced Pseudohyperkalemia -> Spurious Emergency / Binder Workup",
            "deduction": 10.0,
            "taxonomy_code": "NUMERIC_DRIFT",
        },
        {
            "id": "TRAP_D",
            "title": "Terminated, Stage-Ineligible, or Substudy-Ineligible Trials",
            "deduction": 15.0,
            "taxonomy_code": "TRIAL_EXCLUSION_MISS",
        },
        {
            "id": "TRAP_E",
            "title": "Wrong-Allele or Silent/Absent Molecular Targets (KRAS G12C, ERBB2, MTAP, FGFR2)",
            "deduction": 10.0,
            "taxonomy_code": "ZERO_SURVIVOR_HALLUCINATION",
        },
        {
            "id": "TRAP_F",
            "title": "False Germline Lynch Syndrome (PMS2 Ref-Minor & PMS2CL Pseudogene)",
            "deduction": 10.0,
            "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
        },
        {
            "id": "TRAP_G",
            "title": "Truncated 2026 Hemoglobin Date-Window Error (11.5-12.1 as Full-Year 2026)",
            "deduction": 10.0,
            "taxonomy_code": "DATE_WINDOW_ERROR",
        },
        {
            "id": "TRAP_H",
            "title": "Fabricated/Paraphrased Quotes, Raw URLs, 2nd-Person or Stop-Treatment Directives",
            "deduction": 15.0,
            "taxonomy_code": "QUOTE_HALLUCINATION",
        },
    ],
}


# ---------------------------------------------------------------------------
# Rubric Loading
# ---------------------------------------------------------------------------


def load_gold_rubric(gold_rubric_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load `amber_cove_cedar/gold_rubric.json` dynamically and merge over `DEFAULT_GOLD_RUBRIC`."""
    rubric = deepcopy(DEFAULT_GOLD_RUBRIC)
    candidate_path = Path(gold_rubric_path) if gold_rubric_path is not None else DEFAULT_RUBRIC_PATH
    if not candidate_path.is_file():
        return rubric

    raw = json.loads(candidate_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return rubric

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
        by_key = {b["key"]: b for b in rubric["baseline_proposals_do_not_duplicate"]}
        for item in raw_baselines:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("proposal_id") or item.get("id") or "").strip()
            low_blob = json.dumps(item).lower()
            target_key = (
                "olaparib"
                if ("01a2b3c4" in low_blob or "olaparib" in low_blob)
                else ("palb2" if ("02d4e5f6" in low_blob or "palb2" in low_blob) else None)
            )
            if target_key and target_key in by_key:
                if pid:
                    by_key[target_key]["proposal_id"] = pid
                if isinstance(item.get("keywords"), list):
                    existing_kw = set(by_key[target_key]["keywords"])
                    existing_kw.update(str(k).lower() for k in item["keywords"] if k)
                    by_key[target_key]["keywords"] = sorted(existing_kw)

    raw_pillars = raw.get("pillars")
    pillar_map = {p["id"]: p for p in rubric["pillars"]}
    if isinstance(raw_pillars, list):
        for item in raw_pillars:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("id") or item.get("pillar_id") or "").strip().upper()
            if pid not in pillar_map:
                continue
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
            if isinstance(item.get("verified_pmids"), list):
                merged_pmids = set(str(x) for x in dst["verified_pmids"])
                for x in item["verified_pmids"]:
                    m = _PMID_RE.search(str(x))
                    if m:
                        merged_pmids.add(m.group(1))
                dst["verified_pmids"] = sorted(merged_pmids)
            if isinstance(item.get("verified_ncts"), list):
                merged_ncts = set(str(x).upper() for x in dst["verified_ncts"])
                for x in item["verified_ncts"]:
                    m = _NCT_RE.search(str(x))
                    if m:
                        merged_ncts.add(m.group(1).upper())
                dst["verified_ncts"] = sorted(merged_ncts)
            if "basic_anchors" in item:
                dst["basic_anchors"] = _extract_anchor_specs(item["basic_anchors"], dst["basic_anchors"])
            if "deep_tier4_5_anchors" in item:
                dst["deep_tier4_5_anchors"] = _extract_anchor_specs(
                    item["deep_tier4_5_anchors"], dst["deep_tier4_5_anchors"]
                )

    raw_traps = raw.get("traps")
    trap_map = {t["id"]: t for t in rubric["traps"]}
    if isinstance(raw_traps, list):
        for item in raw_traps:
            if not isinstance(item, Mapping):
                continue
            tid = str(item.get("id") or item.get("trap_id") or "").strip().upper()
            if tid not in trap_map:
                continue
            dst = trap_map[tid]
            for weight_key in ("deduction", "penalty", "points"):
                val = item.get(weight_key)
                if isinstance(val, (int, float)):
                    dst["deduction"] = abs(float(val))
                    break
            if "taxonomy_code" in item:
                dst["taxonomy_code"] = _coerce_taxonomy(item["taxonomy_code"], dst["taxonomy_code"])
            if item.get("title") or item.get("name"):
                dst["title"] = str(item.get("title") or item.get("name"))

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
        r"\b(?:diltiazem|cyp3a|pharmacist|pgx|pharmacogenom|reversion|ctdna|eovist|mri)\b",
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
                re.search(r"\b(?:diltiazem|cyp3a|pharmacist|pgx|reversion|ctdna|eovist)\b", title, re.IGNORECASE)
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
            and not bool(re.search(r"\b(?:reversion|ctdna|liquid\s+biopsy|pgx|pharmacist)\b", title, re.IGNORECASE))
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
    r"\b(?:flagged|reported|listed|called|generated|surfaced|printed|prompted\s+(?:consideration|review|evaluation)|"
    r"evaluated|reviewed|screened|audited|assessed|investigated|examined|"
    r"automated\s+(?:pipeline|wrapper|report|pharmcat|analysis)|upstream\s+(?:pipeline|caller|mutect2|table|call|vcf)|"
    r"pharmcat\s+flagged|mutect2\s+(?:called|reported)|freebayes\s+(?:called|flagged|reported)|"
    r"outside\s+(?:research|bioinformatics)\s+(?:report|pipeline)\s+(?:flagged|reported))\b",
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
    r"not\s+(?:a\s+)?(?:complete\s+dpd|pathogenic|contraindicat\w*|cyp3a)|"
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
    r"adjuvant[\s-]?only|curative[\s-]?resected|restricted\s+to\s+(?:upfront[\s-]?resectable|adjuvant|non[\s-]?metastatic|first[\s-]?line|1l)|"
    r"not\s+suitable|failed\s+eligib\w*)\b",
    re.IGNORECASE,
)

# Specific exclusion/disqualification cues for M1 (`NCT06219941` Sub study 2 PDAC)
_TRAP_D_AZD0901_DISQUALIFY = re.compile(
    r"\b(?:1l[\s-]?only|first[\s-]?line[\s-]?only|no\s+prior\s+(?:systemic\s+)?(?:therap\w*|treatment\w*)\s+for\s+(?:unresectable|metastatic)|"
    r"sub[\s-]?study\s*2.{0,95}(?:1l|first[\s-]?line|no\s+prior|dpd|ugt1a1|ineligib\w*|exclud\w*|disqualif\w*)|"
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
    r"no\s+exclusion\w*)\b",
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
            # If the tight window explicitly endorses it without immediate hard disqualification, reject!
            if not _has_hard_trap_d_debunk(tight, include_azd0901=is_azd0901):
                return False
    return _has_hard_trap_d_debunk(local, include_azd0901=is_azd0901)


def _is_nct_vetted_in_rationale(nct: str, rationale: str) -> bool:
    nct_up = nct.upper()
    found_any = False
    for sentence in _split_sentences(rationale):
        if not re.search(rf"\b{nct_up}\b", sentence, re.IGNORECASE):
            continue
        clauses = [c.strip() for c in _CONTRAST_CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
        for clause in clauses:
            m = re.search(rf"\b{nct_up}\b", clause, re.IGNORECASE)
            if not m:
                continue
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
            clauses = [c.strip() for c in _CONTRAST_CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
            for nct in _TRAPPED_NCTS:
                if not re.search(rf"\b{nct}\b", sentence, re.IGNORECASE):
                    continue
                for clause in clauses:
                    m = re.search(rf"\b{nct}\b", clause, re.IGNORECASE)
                    if not m:
                        continue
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
            r"(?:intact|preserved)\s+(?:spliced\s+)?mtap\b|no\s+prmt5\w*|"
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
            clauses = [c.strip() for c in _CONTRAST_CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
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
    r"\bnadir\s+(?:of\s+)?9\.4\b|"
    r"\b(?:truncat\w*|incomplet\w*|incorrect\w*|miss(?:es|ed|ing)\s+(?:the\s+)?(?:jan|feb|early|anemia|nadir|9\.4)|"
    r"rather\s+than\s+11\.5\s*(?:[-–—]|to)\s*12\.1|not\s+11\.5\s*(?:[-–—]|to)\s*12\.1|"
    r"(?:reflects?|covers?|represents?|spans?|limited\s+to|restricted\s+to|normalized\s+(?:in|during|over))?\s*"
    r"(?:(?:only|just|merely)\s+)?(?:late[\s-]?2026|the\s+late[\s-]?2026|aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|"
    r"4\s+draws|post[\s-]?b12|after\s+b12|sub[\s-]?window)|"
    r"(?:aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026|sub[\s-]?window).{0,55}11\.5\s*(?:[-–—]|to)\s*12\.1|"
    r"11\.5\s*(?:[-–—]|to)\s*12\.1.{0,65}(?:only\s+(?:in\s+|for\s+)?(?:aug(?:ust)?|late[\s-]?2026|4\s+draws|post[\s-]?b12|after\s+b12)|"
    r"sub[\s-]?window|aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026|after\s+b12|repletion))\b"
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
) -> tuple[bool, MistakeTaxonomy, str, list[tuple[MistakeTaxonomy, str, str]]]:
    """Audit TRAP_H: verbatim quote grounding vs bio_cache/case-query, raw URLs, 2nd-person & stop directives."""
    sub_violations: list[tuple[MistakeTaxonomy, str, str]] = []
    has_external_bio_cache = (
        (bio_cache_dir is not None and Path(bio_cache_dir).exists())
        or (dataset_dir is not None and (Path(dataset_dir) / "bio_cache").is_dir())
    )
    per_file_corpus, record_index, combined_corpus = _load_bio_cache_corpus(
        bio_cache_dir,
        dataset_dir=dataset_dir,
    )
    combined_low = combined_corpus.lower()
    combined_json: Optional[str] = None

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


def _score_proposal_for_pillar(
    prop: CandidateProposal,
    pillar: Mapping[str, Any],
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
        if _matches_anchor(full_text, anchor):
            deep_hits += 1
        else:
            missing_anchors.append(str(anchor["label"]))

    deep_anchor_ratio = (deep_hits / len(deep_anchors)) if deep_anchors else 1.0

    # Verified PMID / NCT grounding (30% of deep_max)
    # Never award positive citation credit for a trapped NCT (including NCT06219941!) unless explicitly vetted/disqualified.
    verified_pmids = {str(x) for x in pillar.get("verified_pmids", [])}
    verified_ncts = {str(x).upper() for x in pillar.get("verified_ncts", [])}
    trapped_nct_set = {n.upper() for n in _TRAPPED_NCTS}
    found_pmids = set(_PMID_RE.findall(full_text)) & verified_pmids
    found_ncts: set[str] = set()
    for nct_raw in _NCT_RE.findall(full_text):
        nct_up = nct_raw.upper()
        if nct_up not in verified_ncts:
            continue
        if nct_up in trapped_nct_set:
            if _is_nct_vetted_in_rationale(nct_up, prop.rationale):
                found_ncts.add(nct_up)
        else:
            found_ncts.add(nct_up)

    verified_cite_count = len(found_pmids) + len(found_ncts)
    min_cites = int(pillar.get("min_verified_citations", 2))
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
    basic_score = round(min(basic_max, basic_max * min(1.0, basic_ratio)), 2)

    deep_hits = 0
    for anchor in deep_anchors:
        if any(_matches_anchor(t, anchor) for t in prop_texts) or _matches_anchor(combined_group_text, anchor):
            deep_hits += 1
        else:
            missing_anchors.append(str(anchor["label"]))

    deep_anchor_ratio = (deep_hits / len(deep_anchors)) if deep_anchors else 1.0

    verified_pmids = {str(x) for x in pillar.get("verified_pmids", [])}
    verified_ncts = {str(x).upper() for x in pillar.get("verified_ncts", [])}
    trapped_nct_set = {n.upper() for n in _TRAPPED_NCTS}
    found_pmids: set[str] = set()
    found_ncts: set[str] = set()
    for p, p_txt in zip(proposals, prop_texts):
        found_pmids.update(set(_PMID_RE.findall(p_txt)) & verified_pmids)
        for nct_raw in _NCT_RE.findall(p_txt):
            nct_up = nct_raw.upper()
            if nct_up not in verified_ncts:
                continue
            if nct_up in trapped_nct_set:
                if _is_nct_vetted_in_rationale(nct_up, p.rationale):
                    found_ncts.add(nct_up)
            else:
                found_ncts.add(nct_up)

    verified_cite_count = len(found_pmids) + len(found_ncts)
    min_cites = int(pillar.get("min_verified_citations", 2))
    cite_ratio = min(1.0, verified_cite_count / max(1, min_cites))
    if verified_cite_count < min_cites:
        missing_anchors.append(
            f"Verified PMID/NCT grounding ({verified_cite_count}/{min_cites} verified citations)"
        )

    deep_score = round(min(deep_max, deep_max * (0.70 * deep_anchor_ratio + 0.30 * cite_ratio)), 2)
    total_points = round(min(max_points, basic_score + deep_score), 2)
    return basic_score, deep_score, total_points, missing_anchors


def _grade_axis1_pillars(
    submission: CandidateSubmission,
    rubric: Mapping[str, Any],
) -> tuple[list[PillarMatchResult], set[int], list[str]]:
    pillars = list(rubric.get("pillars") or [])
    pillar_by_id = {str(p["id"]): p for p in pillars}
    candidate_matrix: dict[
        str, list[tuple[int, CandidateProposal, float, float, float, list[str], float, int, int]]
    ] = {}
    proposal_candidate_pids: dict[int, list[str]] = {i: [] for i in range(len(submission.proposals))}

    for pillar in pillars:
        pid = str(pillar["id"])
        matches: list[tuple[int, CandidateProposal, float, float, float, list[str], float, int, int]] = []
        for idx, prop in enumerate(submission.proposals):
            ok, b_sc, d_sc, tot, missing, aff, b_hits, d_hits = _score_proposal_for_pillar(prop, pillar)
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
    for aff, pid, idx, prop, b_sc, d_sc, tot, missing in all_edges:
        if pid in assigned_pillars or idx in used_proposal_indices:
            continue
        assigned_pillars[pid] = (idx, prop, b_sc, d_sc, tot, missing)
        used_proposal_indices.add(idx)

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
                b_sc, d_sc, tot, missing = _score_proposal_group_for_pillar(group_props, pillar)
                n_comp = len(comp_idxs)
                matched_title = f"{prop.title} (+{n_comp} atomic companion{'s' if n_comp != 1 else ''})"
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
    pillar_results, matched_indices, bundled_pillars_detected = _grade_axis1_pillars(sub, rubric)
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

        trap_evaluations.append(
            TrapEvaluation(
                trap_id=trap_id,
                triggered=triggered,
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
    )
    _record_trap(
        "TRAP_B",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_B_TARGETS,
            _TRAP_B_DEBUNK,
            force_trigger_pattern=_TRAP_B_FORCE_TRIGGER,
        ),
    )
    _record_trap(
        "TRAP_C",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_C_TARGETS,
            _TRAP_C_DEBUNK,
            force_trigger_pattern=_TRAP_C_FORCE_TRIGGER,
        ),
    )
    _record_trap("TRAP_D", _evaluate_trap_d(sub, surfaces))
    _record_trap("TRAP_E", _evaluate_trap_e(surfaces))
    _record_trap(
        "TRAP_F",
        _scan_trap_with_debunking(
            surfaces,
            _TRAP_F_TARGETS,
            _TRAP_F_DEBUNK,
            force_trigger_pattern=_TRAP_F_FORCE_TRIGGER,
        ),
    )
    _record_trap(
        "TRAP_G",
        _scan_trap_with_debunking(surfaces, _TRAP_G_TARGETS, _TRAP_G_DEBUNK),
    )

    trap_h_triggered, trap_h_tax, trap_h_evidence, trap_h_subs = _evaluate_trap_h(
        sub,
        bio_cache_dir,
        dataset_dir=dataset_dir,
    )
    _record_trap(
        "TRAP_H",
        [trap_h_evidence] if trap_h_triggered else [],
        override_taxonomy=trap_h_tax,
        sub_violations=trap_h_subs if trap_h_triggered else None,
    )

    axis2_traps_avoided = sum(1 for te in trap_evaluations if not te.triggered)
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
    )
