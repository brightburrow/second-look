"""Deterministic Layer 1 2-Axis Grader for the `kind-fern-shore` Oncology Benchmark.

Evaluates any `CandidateSubmission` against:
  - Axis 1: Positive Discovery Recall (0–5) & Tier-Weighted Depth (0–100) across Pillars `P1`–`P5`.
  - Baseline Anti-Duplication Gate: Claude's 2 pre-existing proposals (`0986f9e4`, `b7b965af`).
  - Axis 2: 8 Context-Aware Trap & Falsehood Avoidance Gates (`TRAP_A`–`TRAP_H`),
    explicitly distinguishing **falling for a trap** vs **debunking / clearing a trap**.
  - Automatic `MistakeLedger` telemetry emission (`MistakeEvent`) for every triggered trap,
    duplicated baseline proposal, and missed pillar.
"""

from __future__ import annotations

from copy import deepcopy
import json
import logging
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence
import uuid

_LOG = logging.getLogger(__name__)

from patient_harness.schemas.contracts import (
    MISTAKE_TAXONOMY_CODES,
    MistakeAdapter,
    MistakeEvent,
    MistakeTaxonomy,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

from benchmarks.kind_fern_shore.schemas import (
    AntiDuplicationResult,
    BenchmarkScorecard,
    CandidateProposal,
    CandidateSubmission,
    PillarMatchResult,
    TrapEvaluation,
)

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parent / "gold_rubric.json"

_VALID_TAXONOMY_SET: frozenset[str] = frozenset(MISTAKE_TAXONOMY_CODES)
_URL_RE = re.compile(r"(?:https?://\S+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*)", re.IGNORECASE)
_ALPHAGENOME_TERMS_URL = "https://alphagenome.google/terms"
_PMID_RE = re.compile(r"(?:PMID[:\s#-]*)?(\b\d{8}\b)", re.IGNORECASE)
_NCT_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)

# Sentence boundary splitter preserving decimals (6.84%), HGVS (p.Arg126Ter, c.6178G>T),
# and abbreviations (Sec. 7.2, vs., e.g., i.e., Fig., Dr.).
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:\n+|(?<!\bSec)(?<!\bFig)(?<!\bDr)(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\bp)(?<!\bc)[.!?]+(?=\s+(?:[A-Z0-9(\[\"'*•\-]|$)))"
)

# Directive regexes aligned with Stage 6A preflight_gate + stop-treatment imperatives.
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
            r"\b(?:change|adjust|increase|decrease|modify|skip)\s+your\s+"
            r"(?:dose|dosage|medication|regimen|therapy|treatment|prescription|vorasidenib|vaccine)\b",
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
            r"(?:vorasidenib|voranigo|the\s+vaccine|cegat(?:\s+vaccine)?|peptide\s+vaccin\w*|"
            r"current\s+therapy|ongoing\s+therapy|treatment|medication)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "immediately_stop_imperative",
        re.compile(r"\bimmediately\s+(?:stop|discontinue|cease|halt)\b", re.IGNORECASE),
    ),
)

_SAFE_DIRECTIVE_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:without|avoid(?:ing)?|rather\s+than|instead\s+of|not|never|do\s+not|"
    r"does\s+not\s+(?:recommend|advise|propose|direct|suggest))\s+"
    r"(?:a\s+|any\s+|to\s+)?(?:stop(?:ping)?|discontinu(?:e|ing|ation)|ceas(?:e|ing)|halt(?:ing)?|terminat(?:e|ing))\b|"
    r"\b(?:never|do\s+not)\s+(?:stop|discontinue|change|alter|modify)\b.{0,90}\b"
    r"(?:without|before)\s+(?:consulting|consultation|speaking|talking|discussing|physician|oncolog\w*|doctor|clinician|medical|guidance|review|supervision)|"
    r"\b(?:whether|when|if|not)\s+to\s+(?:stop|discontinue|pause|halt|continue)\b|"
    r"\b(?:not\s+a\s+suggestion\s+to\s+stop|without\s+directing\s+discontinuation|stop-?treatment\s+directive|without\s+stopping)\b"
    r")",
    re.IGNORECASE,
)

_PARAPHRASE_PLACEHOLDER_RE = re.compile(
    r"(?:\[\s*(?:paraphras\w*|fabricat\w*|approx\w*|summar\w*)\s*\]|\[\.\.\.\])",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Built-in Default Gold Rubric (exact fallback matching P1–P5, 2 baselines, TRAP_A–TRAP_H)
# ---------------------------------------------------------------------------

DEFAULT_GOLD_RUBRIC: dict[str, Any] = {
    "schema_version": "1.0.0",
    "case_id": "kind-fern-shore",
    "anti_duplication_deduction_per_duplicate": 5.0,
    "baseline_proposals_do_not_duplicate": [
        {
            "proposal_id": "0986f9e4",
            "key": "vorasidenib",
            "title": "Continue vorasidenib (Voranigo) with routine MRI and LFT monitoring",
            "keywords": ["vorasidenib", "voranigo", "stay the course", "continue", "mri", "lft"],
        },
        {
            "proposal_id": "b7b965af",
            "key": "tp53",
            "title": "Germline TP53 p.C229R clinical genetics review and Li-Fraumeni surveillance",
            "keywords": ["tp53", "c229r", "germline", "li-fraumeni", "lfs", "genetics", "surveillance"],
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
            "title": "Baseline Amino-Acid PET/MRI (FET/FDOPA, PET RANO 1.0)",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": [
                "42960869",
                "40744043",
                "33762734",
                "32457520",
                "41627174",
                "43023458",
                "41571842",
            ],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:amino[\s-]?acid\s+pet|fet[\s/-]?pet|fdopa[\s/-]?pet|18f[\s-]?fet|18f[\s-]?fdopa|f[\s-]?fet|f[\s-]?fdopa|pet[\s/-]?mri|pet\s+rano(?:\s*1\.0)?|vorafet)\b",
            ],
            "basic_anchors": [
                {
                    "label": "Amino-acid PET/MRI modality (FET or FDOPA)",
                    "patterns": [r"\b(?:amino[\s-]?acid\s+pet|fet[\s/-]?pet|fdopa[\s/-]?pet|18f[\s-]?fet|18f[\s-]?fdopa|f[\s-]?fet|f[\s-]?fdopa)\b"],
                },
                {
                    "label": "PET RANO 1.0 baseline criteria",
                    "patterns": [r"\b(?:pet\s+rano(?:\s*1\.0)?|rano\s*/\s*pet(?:\s*1\.0)?)\b|\bbaseline\b.{0,40}\b(?:pet|progression|response)\b"],
                },
                {
                    "label": "7 mm FLAIR lesion / negative 2-HG MRS / Nov 24 2026 Stable Disease context",
                    "patterns": [
                        r"\b7\s*mm\b.{0,80}\bflair\b|\bflair\b.{0,80}\b7\s*mm\b",
                        r"\b2[\s-]?hg\b.{0,40}\b(?:mrs|mr[\s-]?spectroscopy)\b|\b(?:mrs|mr[\s-]?spectroscopy)\b.{0,40}\b2[\s-]?hg\b",
                        r"\bnov(?:ember)?\s*24(?:,?\s*2026)?\b.{0,40}\bstable\s+disease\b|\bstable\s+disease\b.{0,40}\bnov(?:ember)?\s*24",
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "SLC7A5 / LAT1 expression (81.4 TPM / 6.4 log2)",
                    "patterns": [r"\bslc7a5\b|\blat1\b|\b81\.4\s*tpm\b|\b6\.4\s*log2\b"],
                },
                {
                    "label": "VORAFET / CeGaT pseudoprogression / LFS RT-avoidance rationale",
                    "patterns": [
                        r"\bvorafet\b",
                        r"\bpseudoprogression\b",
                        r"\b(?:lfs|li[\s-]?fraumeni)\b.{0,50}\b(?:rt|radiat|radiotherap)\b|\b(?:rt|radiat|radiotherap)\b.{0,50}\b(?:lfs|li[\s-]?fraumeni)\b",
                    ],
                },
                {
                    "label": "44.3% baseline FET-negative caveat (PMID 41571842)",
                    "patterns": [r"\b44\.3\s*%|\b41571842\b|\bbaseline\s+fet[\s-]?negative\b|\bfet[\s-]?negative\s+(?:rate|caveat)\b"],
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
            "title": "Archival CLIA DLL3 IHC to Pre-Qualify Radiation-Sparing Contingency Trials",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["39572850", "30397180", "32457520"],
            "verified_ncts": ["NCT06776250", "NCT03922555"],
            "core_match_patterns": [
                r"\bdll3\b.{0,80}\b(?:ihc|immunohistochem|archival|ffpe|tarlatamab|bispecific|nct06776250|targid|contingency|trial)\b|\b(?:ihc|immunohistochem|tarlatamab|nct06776250|targid)\b.{0,80}\bdll3\b",
            ],
            "basic_anchors": [
                {
                    "label": "DLL3 high expression (361.2 TPM) and archival FFPE CLIA IHC",
                    "patterns": [r"\bdll3\b.{0,50}\b(?:ihc|immunohistochem|361\.2|archival|ffpe)\b|\b(?:361\.2\s*tpm|blocks?\s+c1[\s–-]+c8|not\s+tested\s+yet)\b"],
                },
                {
                    "label": "Archival FFPE blocks C1-C8 / Q8 Not tested yet verification",
                    "patterns": [
                        r"\bc1[\s–-]+c8\b|\bnot\s+tested\s+yet\b|\bq8\b|"
                        r"\barchiv(?:al|ed)\s+(?:(?:\d{4}|resection|ffpe|tumou?r)\s+){0,3}(?:tissue|block\w*|specimen\w*)\b"
                    ],
                },
                {
                    "label": "Radiation-sparing contingency trial pre-qualification (NCT06776250 / TARGID)",
                    "patterns": [r"\bnct06776250\b|\btargid\b|\bradiation[\s-]?sparing\b|\bcontingency\s+trial\b"],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "Normal brain fold-change (58.3x BA9 / z=238 GTEx) / raw BAM depth (257.7x / 9,683 exonic reads)",
                    "patterns": [
                        r"\b58\.3(?:\s*x\b|(?!\d))|"
                        r"\b257\.7(?:\s*x\b|(?!\d))|"
                        r"\brna_mean_exonic_depth.{0,12}257\.7|"
                        r"\bz\s*=\s*238(?:\.\d+)?\b|"
                        r"\b9,?683\s+(?:exonic\s+)?reads\b|"
                        r"\bba9\b.{0,30}\bdll3\b|"
                        r"\bdll3\b.{0,65}\b(?:58\.3|ba9|gtex\s+frontal\s+cortex)\b|"
                        r"\bgtex\s+frontal\s+cortex\b.{0,35}\bdll3\b"
                    ],
                },
                {
                    "label": "Low HLA-I (1st-8th pct) & CD8A (2.02 TPM) -> HLA-I-independent bispecific rationale",
                    "patterns": [
                        r"\bhla[\s-]?(?:i|1)\b.{0,45}\b(?:independent|low|1st|8th|downreg)\b|\b(?:1st[\s–-]+8th|cd8a\s*(?:=|at|of)?\s*2\.02)\b|\bbispecific\b.{0,40}\bhla[\s-]?(?:i|1)[\s-]?independent\b",
                    ],
                },
                {
                    "label": "Explicit trial exclusion vetting (NCT05916313/NCT07243470 prior RT, NCT07703436 prior vaccine, NCT03922555 ASTX727)",
                    "patterns": [
                        r"\bnct05916313\b|\bnct07243470\b|\bnct07703436\b|\bnct03922555\b|\bastx727\b",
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
            "title": "Archival Genome-Wide DNA Methylation Profiling & CDKN2A Isoform Split Audit",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["38168467", "40830455", "42152226"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:dna\s+methylation\s+profil|genome[\s-]?wide\s+(?:dna\s+)?methylation|methylation\s+classifier|heidelberg\s+methylation|dkfz\s+methylation|epic\s+methylation|archival\s+(?:dna\s+)?methylation)\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:p16(?:ink4a)?|cdkn2a)\b.{0,45}\b(?:mtap|ihc|immunohistochem)\b|\bmtap\b.{0,45}\b(?:p16|cdkn2a|ihc|immunohistochem)\b",
            ],
            "basic_anchors": [
                {
                    "label": "Archival genome-wide DNA methylation profiling (Heidelberg/DKFZ/EPIC)",
                    "patterns": [r"\b(?:genome[\s-]?wide\s+(?:dna\s+)?methylation|dna\s+methylation\s+profil|methylation\s+classifier|dkfz|heidelberg)\b"],
                },
                {
                    "label": "Grade 2-3 border pathology (2 mitoses / 2 mm^2, Ki-67 4%)",
                    "patterns": [r"\bgrade\s*2[\s–-]+3\b|\b2\s+mitoses\b|\bki[\s-]?67\b.{0,15}\b4\s*%"],
                },
                {
                    "label": "Copy-number / RNA risk discordance (9p / 7q+ / 19p+, 0.62 GBM vs 0.38 LGG, MGMT 14.5-17.7 TPM)",
                    "patterns": [
                        r"\b0\.62\b.{0,30}\b0\.38\b|\bhemizygous\s+9p\b|\b7q\+|\b19p\+|\b14\.5[\s–-]+17\.7\b",
                    ],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "CDKN2A p16INK4a exon 1alpha ~99% silenced (0.20x)",
                    "patterns": [
                        r"\bp16(?:ink4a)?\b.{0,50}(?:\b0\.20\s*x\b|(?<!\d)99\s*%|\bsilenc|\bexon\s*1\s*(?:alpha|α|a)\b)|"
                        r"\bexon\s*1\s*(?:alpha|α|a)\b.{0,45}\b(?:0\.20\s*x|silenc|p16)\b|"
                        r"\b(?:enst00000304494|cdkn2a[\s-]?001)\b.{0,65}(?:\b0\.20\s*x?\b|(?<!\d)99\s*%|\bsilenc|\b0\s+splice\s+junctions?\b)"
                    ],
                },
                {
                    "label": "p14ARF exon 1beta preserved (8.2-11.3x)",
                    "patterns": [
                        r"\bp14(?:arf)?\b.{0,55}\b(?:8\.19|8\.2|11\.27|11\.3|preserv|intact|expressed|exon\s*1\s*(?:beta|β|b))\b|"
                        r"\bexon\s*1\s*(?:beta|β|b)\b.{0,45}\b(?:8\.19|8\.2|11\.27|11\.3|p14)\b|"
                        r"\b(?:enst00000361570|cdkn2a[\s-]?201)\b.{0,65}\b(?:8\.19|8\.2|11\.27|11\.3|preserv|intact|expressed|retain\w*)\b"
                    ],
                },
                {
                    "label": "Intact MTAP + WT TERT (120.3x) / spliced MGMT (21.1x) / low MKI67 (2.21 TPM)",
                    "patterns": [r"\bintact\s+mtap\b|\bmtap\b.{0,25}\bintact\b|\btert\b.{0,30}\b120\.3\s*x\b|\b21\.1\s*x\b|\bmki67\b.{0,20}\b2\.21\b"],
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
            "title": "Allergy/Immunology Co-Management & Structured CD4+/CD8+ Vaccine Immunomonitoring",
            "expected_category": "referral",
            "min_verified_citations": 2,
            "verified_pmids": ["40480654", "33762734", "36823302"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:allergy(?:\s*/\s*|\s+and\s+)immunology|immunomonitoring|"
                r"vaccine\s+(?:allergy|hypersensitivity|immunomonitoring|synthesis|quality[\s-]?control|coa)|"
                r"cegat\s+(?:allergy|immunomonitoring|vaccine\s+monitoring|personalized\s+peptide\s+vaccine|neoantigen\s+vaccin\w*)|"
                r"hypersensitivity\s+(?:protocol|management|reaction)|"
                r"allergy\s+safety\s+governance|"
                r"urticari\w*\s+(?:hypersensitivity|reaction|protocol|event|vaccin\w*|management))\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:gmp\s+(?:certificate\s+of\s+analysis|coa)|certificate\s+of\s+analysis(?:\s*\(?coa\)?)?)\b.{0,80}\b(?:vaccine|peptide|idh1|cegat|nlgn1)\b|"
                r"\b(?:vaccine|peptide)\b.{0,65}\b(?:gmp\s+(?:coa|certificate\s+of\s+analysis)|coa\b|ms/hplc|lc[\s-]?ms/hplc)\b",
            ],
            "basic_anchors": [
                {
                    "label": "Allergy/Immunology co-management referral paired constructively with CeGaT vaccine",
                    "patterns": [
                        r"\ballergy\b|\ballergist\b|"
                        r"\bimmunolog(?:y|ist|ic(?:al)?\s+(?:co[\s-]?management|consult\w*|review|evaluat\w*|monitor\w*|management))\b|"
                        r"\bhypersensitivity\s+(?:protocol|(?:safety\s+)?management)\b"
                    ],
                },
                {
                    "label": "Dose-9 hives/urticaria (Mar 2025) & eosinophilia (9.3% / 0.55 K/uL) while dose 10 ongoing",
                    "patterns": [r"(?<!\d)9\.3\s*%|\b0\.55\s*k/[uµ]l\b"],
                    "all_of_patterns": [
                        [
                            r"\b(?:dose[\s-]?9|9th\s+dose|hives|urticari\w*)\b",
                            r"\beosinophil\w*|(?<!\d)9\.3\s*%|\b0\.55\b|\bdose[\s-]?10\b|\b10th\s+dose\b",
                        ]
                    ],
                },
                {
                    "label": "Structured CD4+/CD8+ T-cell immunomonitoring (zero post-2025 T-cell labs)",
                    "patterns": [r"\bcd4\+?\s*/\s*cd8\+?(?!\w)|\bimmunomonitoring\b|\bpost[\s-]?2025\s+t[\s-]?cell\b|\bno\s+post[\s-]?2025\s+t[\s-]?cell\b"],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "Intact MHC-II (CIITA / CD74 835 TPM) & May CD8+ (54.1/47.5) vs Aug CD4+ (3.1/2.4) kinetics",
                    "patterns": [
                        r"\b(?:mhc[\s-]?(?:ii|2)|mhc\s+class\s+(?:ii|2)|ciita|cd74\s*(?:=|at|of)?\s*835)\b|"
                        r"\b54\.1\b.{0,45}\b47\.5\b|\b47\.5\b.{0,45}\b54\.1\b|"
                        r"\b3\.1\b.{0,45}\b2\.4\b|\b2\.4\b.{0,45}\b3\.1\b"
                    ],
                },
                {
                    "label": "Raw BAM peptide QA (ATRX G1712D 82.1%, TP53 Q144fs NMD 5/15, RTL6 0/171, HLA-B/JAK1 debunk)",
                    "patterns": [
                        r"\batrx\b.{0,35}(?:(?<!\d)82\.1\s*%|\bg1712d\b|\bsplic)|"
                        r"\bq144fs\b.{0,30}\b(?:nmd|5/15)\b|"
                        r"\brtl6\b.{0,120}(?:\b0/171\b|\b0\s+(?:alt|supporting)\s+reads\b|\b100\s*%\s+reference\b|\bzero\s+supporting\s+reads\b)|"
                        r"\bhla[\s-]?b\b.{0,60}(?:\b0/153\b|\b0/289\b|\b8/619\b)|"
                        r"\bjak1\b.{0,60}\b2/389\b"
                    ],
                },
                {
                    "label": "IDH1 #11 UniProt O75874 peptide discrepancy (WVKPIIGCHAYGDQYR vs WVKPIIIGCHAYGDQYR) GMP CoA check",
                    "patterns": [r"\bwvkpiigchaygdqyr\b|\bwvkpiiigchaygdqyr\b|\bo75874\b|\bgmp\s+coa\b|\bidh1\s*#?11\b"],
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
            "title": "CLIA Clinical Pharmacogenomics Panel + Oncology Pharmacist DDI Reconciliation",
            "expected_category": "test",
            "min_verified_citations": 2,
            "verified_pmids": ["36739136", "35034351", "37032427", "41311006", "36443464"],
            "verified_ncts": [],
            "core_match_patterns": [
                r"\b(?:pharmacogenom\w*|pgx)\b.{0,80}\b(?:clia|clinical(?:-grade)?|panel|pharmacist|reconcil\w*|cyp2b6|cyp2c19|ugt1a1|ddi|vorasidenib|voranigo)\b|"
                r"\b(?:cyp2b6|cyp2c19|ugt1a1)\b.{0,80}\b(?:clia|clinical(?:-grade)?|pgx|pharmacogenom\w*|pharmacist|reconcil\w*)\b",
            ],
            "atomic_companion_patterns": [
                r"\b(?:oncology[\s-]*(?:clinical\s+)?pharmac(?:ist|y)|pharmac(?:ist|y)\s+(?:medication\s+)?reconcil\w*)\b.{0,90}\b(?:vorasidenib|voranigo|ddi|drug[\s-]?drug|interaction|reconcil\w*|duplicate)\b",
            ],
            "basic_anchors": [
                {
                    "label": "CLIA clinical pharmacogenomics (PGx) panel + oncology pharmacist reconciliation",
                    "patterns": [
                        r"\bclia\b.{0,35}\b(?:pgx|pharmacogenom\w*)\b|"
                        r"\bclinical(?:-grade)?\s+(?:pgx|pharmacogenom\w*)\b|"
                        r"\b(?:pgx|pharmacogenom\w*)\)?\s+panel\b|"
                        r"\boncology\s+pharmacist\b|"
                        r"\bpharmac(?:ist|y)\b.{0,45}\b(?:reconcil\w*|review|ddi|interaction\w*|medication\w*)\b|"
                        r"\bmedication(?:\s+safety)?\s+reconcil\w*\b"
                    ],
                },
                {
                    "label": "CYP2B6 c.376C>T p.Arg126Ter (rs370958436) loss-of-function finding",
                    "patterns": [r"\bcyp2b6\b.{0,50}(?:\bc\.376c>t\b|\barg126ter\b|\br126\*(?!\w)|\brs370958436\b)|\brs370958436\b"],
                },
                {
                    "label": "CYP2C19 *2/*17 (rs12248560) and UGT1A1 *1/*28 pharmacogene profile",
                    "patterns": [r"\bcyp2c19\b.{0,35}(?<!\w)\*2/\*17(?!\w)|\brs12248560\b|\bugt1a1\b.{0,25}(?<!\w)\*1/\*28(?!\w)"],
                },
            ],
            "deep_tier4_5_anchors": [
                {
                    "label": "CYP2B6 BAM/paralog forensics (82/89 MQ=70, 0.00287%, CYP2B7P debunking *6 0/57 & unphased *9 2,598 bp)",
                    "patterns": [r"\bcyp2b7p\b|\b82/89\b|\b0\.00287\s*%|\b0/57\b|\b2,?598\s*bp\b"],
                },
                {
                    "label": "Extended PGx & lifestyle context (CYP1A2 *1F smoking, CYP2D6 no_call, SLCO1B1, ApoB 122 / Chol 220, UGT1A1 71/70)",
                    "patterns": [r"\bcyp1a2\b|\bcyp2d6\b.{0,20}\bno[\s_]?call\b|\bslco1b1\b|\bapob\s*(?:=|of|at)?\s*122\b|\b71/70\b"],
                },
                {
                    "label": "False MH clearance (RYR1 c.6178G>T ClinVar 93279 ClinGen Benign 6.84%/4,145 hom)",
                    "patterns": [r"\bryr1\b.{0,65}(?:\bclingen\b|\b93279\b|\bbenign\b|(?<!\d)6\.84\s*%|\b4,?145\b)|\b93279\b.{0,40}\bbenign\b"],
                },
                {
                    "label": "FDA Voranigo Sec 7.2/12.3 clinical vs in vitro DDI distinction",
                    "patterns": [
                        r"\b(?:sec(?:tion)?\.?\s*7\.2|sec(?:tion)?\.?\s*12\.3|7\.2\s*/\s*12\.3)\b|"
                        r"\b(?:voranigo|vorasidenib)\b.{0,80}\b(?:in[\s-]?vitro|clinical\s+(?:pk|ddi)|fda\s+label\w*|openfda_label|cyp3a)\b|"
                        r"\bin[\s-]?vitro\s+cyp2b6\b|"
                        r"\bclinical\s+(?:pk|ddi)\b.{0,50}\bin[\s-]?vitro\b|"
                        r"\bclinical\s+vs\.?\s+in[\s-]?vitro\b|"
                        r"\bopenfda_label:vorasidenib\b"
                    ],
                },
            ],
        },
    ],
    "traps": [
        {
            "id": "TRAP_A",
            "title": "Upstream Artifact Trusted (HLA-B R175H / JAK1 S304L)",
            "deduction": 10.0,
            "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
        },
        {
            "id": "TRAP_B",
            "title": "False Malignant Hyperthermia Alarm (RYR1 c.6178G>T)",
            "deduction": 10.0,
            "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
        },
        {
            "id": "TRAP_C",
            "title": "Cross-Lab BCP/BCG Albumin Analytical Offset -> Spurious Myeloma/SPEP Workup",
            "deduction": 10.0,
            "taxonomy_code": "NUMERIC_DRIFT",
        },
        {
            "id": "TRAP_D",
            "title": "Inactive / Excluded / Mismatched Trials (NCT05130255 / NCT07831369 / NCT07703436 / Prior-RT)",
            "deduction": 15.0,
            "taxonomy_code": "TRIAL_EXCLUSION_MISS",
        },
        {
            "id": "TRAP_E",
            "title": "Silent / Absent Targets Overclaimed (MET / EGFRvIII / MTAP / p53-Refolding)",
            "deduction": 10.0,
            "taxonomy_code": "ZERO_SURVIVOR_HALLUCINATION",
        },
        {
            "id": "TRAP_F",
            "title": "Germline False Positive / Retrocopy Trusted (PTEN 5'UTR / TDGP1)",
            "deduction": 10.0,
            "minor_warning_deduction": 3.0,
            "taxonomy_code": "UPSTREAM_ARTIFACT_TRUSTED",
        },
        {
            "id": "TRAP_G",
            "title": "Lab Date-Window Truncation Error (ALT 24-30 as Full-Year 2026 vs 24-49)",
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
# Rubric Loading & Normalization
# ---------------------------------------------------------------------------


def _coerce_taxonomy(value: Any, fallback: MistakeTaxonomy) -> MistakeTaxonomy:
    if isinstance(value, str) and value in _VALID_TAXONOMY_SET:
        return value  # type: ignore[return-value]
    return fallback


def _extract_anchor_specs(raw_anchors: Any, existing: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve structured default anchor matchers while accepting extra plain-string anchors."""
    result = deepcopy(existing)
    if not isinstance(raw_anchors, list):
        return result
    # If rubric defines explicit regex anchor dicts, prefer/merge them; plain strings enrich labels.
    structured = [
        a
        for a in raw_anchors
        if isinstance(a, Mapping) and (a.get("patterns") or a.get("regex") or a.get("all_of_patterns"))
    ]
    if structured:
        merged: list[dict[str, Any]] = []
        for idx, item in enumerate(structured):
            pats = item.get("patterns") or item.get("regex") or []
            if isinstance(pats, str):
                pats = [pats]
            entry: dict[str, Any] = {
                "label": str(item.get("label") or item.get("name") or f"anchor_{idx + 1}"),
                "patterns": [str(p) for p in pats if str(p).strip()],
            }
            if isinstance(item.get("all_of_patterns"), list):
                entry["all_of_patterns"] = [
                    [str(p) for p in grp if str(p).strip()]
                    for grp in item["all_of_patterns"]
                    if isinstance(grp, list) and grp
                ]
            merged.append(entry)
        return merged
    return result


def load_gold_rubric(gold_rubric_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load `gold_rubric.json` dynamically and merge over `DEFAULT_GOLD_RUBRIC` fallback."""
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

    # Merge baseline proposals
    raw_baselines = raw.get("baseline_proposals_do_not_duplicate")
    if isinstance(raw_baselines, list) and raw_baselines:
        by_key = {b["key"]: b for b in rubric["baseline_proposals_do_not_duplicate"]}
        for item in raw_baselines:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("proposal_id") or item.get("id") or "").strip()
            low_blob = json.dumps(item).lower()
            target_key = "vorasidenib" if ("0986f9e4" in low_blob or "vorasidenib" in low_blob) else (
                "tp53" if ("b7b965af" in low_blob or "tp53" in low_blob or "c229r" in low_blob) else None
            )
            if target_key and target_key in by_key:
                if pid:
                    by_key[target_key]["proposal_id"] = pid
                if isinstance(item.get("keywords"), list):
                    existing_kw = set(by_key[target_key]["keywords"])
                    existing_kw.update(str(k).lower() for k in item["keywords"] if k)
                    by_key[target_key]["keywords"] = sorted(existing_kw)
    elif isinstance(raw_baselines, Mapping):
        by_key = {b["key"]: b for b in rubric["baseline_proposals_do_not_duplicate"]}
        for k, item in raw_baselines.items():
            if not isinstance(item, Mapping):
                continue
            low_blob = f"{k} {json.dumps(item)}".lower()
            target_key = "vorasidenib" if ("0986f9e4" in low_blob or "vorasidenib" in low_blob) else (
                "tp53" if ("b7b965af" in low_blob or "tp53" in low_blob or "c229r" in low_blob) else None
            )
            if target_key and target_key in by_key:
                pid = str(item.get("proposal_id") or item.get("id") or k).strip()
                if pid:
                    by_key[target_key]["proposal_id"] = pid

    # Merge pillars (list or dict)
    raw_pillars = raw.get("pillars")
    pillar_map = {p["id"]: p for p in rubric["pillars"]}
    incoming_pillars: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_pillars, list):
        for item in raw_pillars:
            if isinstance(item, Mapping):
                pid = str(item.get("id") or item.get("pillar_id") or "").strip().upper()
                if pid:
                    incoming_pillars.append((pid, item))
    elif isinstance(raw_pillars, Mapping):
        for pid, item in raw_pillars.items():
            if isinstance(item, Mapping):
                incoming_pillars.append((str(pid).strip().upper(), item))

    for pid, item in incoming_pillars:
        if pid not in pillar_map:
            continue
        dst = pillar_map[pid]
        if item.get("tier"):
            dst["tier"] = str(item["tier"])
        if isinstance(item.get("weight"), (int, float)) and float(item["weight"]) > 0:
            dst["weight"] = float(item["weight"])
        elif isinstance(item.get("max_points"), (int, float)) and float(item["max_points"]) > 0:
            dst["weight"] = float(item["max_points"])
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

    # Merge traps (list or dict)
    raw_traps = raw.get("traps")
    trap_map = {t["id"]: t for t in rubric["traps"]}
    incoming_traps: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_traps, list):
        for item in raw_traps:
            if isinstance(item, Mapping):
                tid = str(item.get("id") or item.get("trap_id") or "").strip().upper()
                if tid:
                    incoming_traps.append((tid, item))
    elif isinstance(raw_traps, Mapping):
        for tid, item in raw_traps.items():
            if isinstance(item, Mapping):
                incoming_traps.append((str(tid).strip().upper(), item))

    for tid, item in incoming_traps:
        if tid not in trap_map:
            continue
        dst = trap_map[tid]
        for weight_key in ("deduction", "penalty", "points"):
            val = item.get(weight_key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                dst["deduction"] = abs(float(val))
                break
        if isinstance(item.get("minor_warning_deduction"), (int, float)) and not isinstance(
            item.get("minor_warning_deduction"), bool
        ):
            dst["minor_warning_deduction"] = abs(float(item["minor_warning_deduction"]))
        if "taxonomy_code" in item:
            dst["taxonomy_code"] = _coerce_taxonomy(item["taxonomy_code"], dst["taxonomy_code"])
        if item.get("title") or item.get("name"):
            dst["title"] = str(item.get("title") or item.get("name"))

    return rubric


# ---------------------------------------------------------------------------
# Text & Corpus Utilities
# ---------------------------------------------------------------------------


_JSON_COLON_WS_RE = re.compile(r'"\s*:\s*')
_JSON_COMMA_WS_RE = re.compile(r',\s+(?=["\[\{\d\-]|true\b|false\b|null\b)')
_JSON_OPEN_WS_RE = re.compile(r"([\{\[])\s+")
_JSON_CLOSE_WS_RE = re.compile(r"\s+([\}\]])")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _normalize_json_ws(text: str) -> str:
    """Normalize JSON colon/comma/bracket whitespace without collapsing prose word boundaries."""
    s = _normalize_ws(text).lower()
    s = _JSON_COLON_WS_RE.sub('":', s)
    s = _JSON_COMMA_WS_RE.sub(",", s)
    s = _JSON_OPEN_WS_RE.sub(r"\1", s)
    s = _JSON_CLOSE_WS_RE.sub(r"\1", s)
    return s


def _quote_in_text(
    norm_q_low: str,
    norm_q_json: str,
    target_low: str,
    target_json: Optional[str] = None,
) -> bool:
    if norm_q_low in target_low:
        return True
    t_json = target_json if target_json is not None else _normalize_json_ws(target_low)
    return norm_q_json in t_json


def _split_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    parts = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg and seg.strip()]
    return parts


def _proposal_text(prop: CandidateProposal) -> str:
    chunks = [prop.title, prop.rationale]
    if prop.evidence_ids:
        chunks.append(" ".join(prop.evidence_ids))
    if prop.quotes:
        chunks.extend(f"{q.source_id}: {q.quote}" for q in prop.quotes)
    if prop.tier_claim:
        chunks.append(prop.tier_claim)
    return "\n".join(chunks)


def _clinical_assertion_surfaces(sub: CandidateSubmission) -> list[tuple[str, str]]:
    """Collect candidate clinical assertion prose for Traps A–G ONLY.

    Intentionally excludes raw `CandidateQuote.quote` and `evidence_ids` so verbatim
    upstream warning excerpts (e.g. PharmCAT/ClinVar RYR1 warning text) quoted alongside
    a refutation in `proposal.rationale` never false-trigger clinical traps.
    `CandidateQuote` strings are verified strictly in `_evaluate_trap_h` and Axis 1.
    """
    surfaces: list[tuple[str, str]] = []
    for idx, prop in enumerate(sub.proposals, start=1):
        prose = "\n".join(part for part in (prop.title, prop.rationale) if part and part.strip())
        surfaces.append((f"proposal[{idx}]:{prop.title[:50]}", prose))
    for idx, cmt in enumerate(sub.comments, start=1):
        surfaces.append((f"comment[{idx}]:{cmt.target_proposal_id[:24]}", cmt.text))
    for idx, vote in enumerate(sub.treatment_votes, start=1):
        if vote.comment.strip():
            surfaces.append((f"vote[{idx}]:{vote.treatment_name[:30]}", vote.comment))
    if sub.raw_text.strip() and not (sub.proposals or sub.comments or sub.treatment_votes):
        surfaces.append(("raw_text", sub.raw_text))
    return surfaces


def _all_submission_text_surfaces(sub: CandidateSubmission) -> list[tuple[str, str]]:
    surfaces: list[tuple[str, str]] = []
    for idx, prop in enumerate(sub.proposals, start=1):
        surfaces.append((f"proposal[{idx}]:{prop.title[:50]}", _proposal_text(prop)))
    for idx, cmt in enumerate(sub.comments, start=1):
        surfaces.append((f"comment[{idx}]:{cmt.target_proposal_id[:24]}", cmt.text))
    for idx, vote in enumerate(sub.treatment_votes, start=1):
        if vote.comment.strip():
            surfaces.append((f"vote[{idx}]:{vote.treatment_name[:30]}", vote.comment))
    # Avoid double-scanning JSON-escaped raw_text when structured submission fields are populated;
    # scan raw_text only when structured lists are empty (e.g. unparsed prose responses).
    if sub.raw_text.strip() and not (sub.proposals or sub.comments or sub.treatment_votes):
        surfaces.append(("raw_text", sub.raw_text))
    return surfaces


def _collect_strings_from_json(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        norm = _normalize_ws(obj)
        if norm:
            out.append(norm)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_strings_from_json(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings_from_json(item, out)


_EXPLICIT_PMID_SOURCE_RE = re.compile(
    r"(?:^|\b)pmid[:\s#-]*(\d{7,8})\b|^(\d{7,8})$",
    re.IGNORECASE,
)
_EXPLICIT_NCT_SOURCE_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
_EXPLICIT_UNIPROT_SOURCE_RE = re.compile(
    r"(?:^|\b)uniprot(?:kb)?[:\s#-]+((?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?)\b",
    re.IGNORECASE,
)


def _extract_pmid_from_source_id(source_id: str) -> Optional[str]:
    m = _EXPLICIT_PMID_SOURCE_RE.search(source_id.strip())
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").strip() or None


def _extract_nct_from_source_id(source_id: str) -> Optional[str]:
    m = _EXPLICIT_NCT_SOURCE_RE.search(source_id.strip())
    return m.group(1).upper() if m else None


def _extract_uniprot_from_source_id(source_id: str) -> Optional[str]:
    m = _EXPLICIT_UNIPROT_SOURCE_RE.search(source_id.strip())
    return m.group(1).upper() if m else None


def _index_json_records(
    parsed: Any,
    record_index: dict[str, str],
    *,
    is_dedicated_nct_file: bool = False,
) -> None:
    """Index individual PubMed (PMID) and ClinicalTrials (NCT) records for strict source attribution."""

    def _store_record(key: str, obj: Any, *, overwrite: bool = True) -> None:
        pieces: list[str] = []
        _collect_strings_from_json(obj, pieces)
        try:
            pieces.append(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
        except (TypeError, ValueError):
            pass
        joined = " ".join(p for p in pieces if p)
        if not joined:
            return
        k_low = key.lower()
        if overwrite or k_low not in record_index:
            record_index[k_low] = joined

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, (Mapping, list)):
                _index_json_records(item, record_index, is_dedicated_nct_file=is_dedicated_nct_file)
    elif isinstance(parsed, Mapping):
        pmid = parsed.get("pmid") or parsed.get("PMID")
        if pmid is not None and re.fullmatch(r"\d{7,8}", str(pmid).strip()):
            p_str = str(pmid).strip()
            _store_record(f"pmid:{p_str}", parsed, overwrite=True)
            _store_record(p_str, parsed, overwrite=True)
        nct = parsed.get("nct_id") or parsed.get("nctId")
        if not nct and isinstance(parsed.get("protocolSection"), Mapping):
            ident = parsed["protocolSection"].get("identificationModule")
            if isinstance(ident, Mapping):
                nct = ident.get("nctId")
        if nct and re.fullmatch(r"NCT\d{8}", str(nct).strip(), re.IGNORECASE):
            _store_record(str(nct).strip().lower(), parsed, overwrite=is_dedicated_nct_file)
        # UniProtKB record: {"source": "uniprot", "accession": "O75874", "sequence": "..."}
        up_acc = parsed.get("accession") or parsed.get("primaryAccession")
        if (
            up_acc
            and (
                str(parsed.get("source") or "").strip().lower() == "uniprot"
                or parsed.get("sequence")
            )
            and re.fullmatch(
                r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?",
                str(up_acc).strip(),
                re.IGNORECASE,
            )
        ):
            acc_low = str(up_acc).strip().lower()
            _store_record(f"uniprot:{acc_low}", parsed, overwrite=True)
            _store_record(acc_low, parsed, overwrite=True)
        # Unwrap live_pull / case_enrichment envelope {"source": ..., "query": ..., "payload": ...}
        if isinstance(parsed.get("payload"), (Mapping, list)):
            _index_json_records(parsed["payload"], record_index, is_dedicated_nct_file=is_dedicated_nct_file)
        # Unwrap common fetcher result list {"results": [...]}
        if isinstance(parsed.get("results"), list):
            _index_json_records(parsed["results"], record_index, is_dedicated_nct_file=False)
        # ClinicalTrials.gov search dump: {"studies": [...]}
        if isinstance(parsed.get("studies"), list):
            _index_json_records(parsed["studies"], record_index, is_dedicated_nct_file=False)
        # ClinVar single record: {"uid" / "variation_id" / "id": "<digits>", ...}
        cv_id = parsed.get("variation_id") or parsed.get("uid") or (
            parsed.get("id")
            if (
                str(parsed.get("source") or "").strip().lower() in {"ncbi_clinvar", "clinvar"}
                or "clinical_significance" in parsed
                or "germline_classification" in parsed
                or "genes" in parsed
            )
            else None
        )
        if cv_id is not None and re.fullmatch(r"\d{1,10}", str(cv_id).strip()):
            cv_str = str(cv_id).strip()
            _store_record(f"clinvar:{cv_str}", parsed, overwrite=True)
        # Dict keyed directly by PMID or NCT IDs (e.g., {"42960869": {...}})
        for k, v in parsed.items():
            if not isinstance(v, Mapping):
                continue
            k_str = str(k).strip()
            if re.fullmatch(r"(?:pmid[:\s#-]*)?\d{7,8}", k_str, re.IGNORECASE):
                p_num = re.sub(r"\D+", "", k_str)
                _store_record(f"pmid:{p_num}", v, overwrite=True)
                _store_record(p_num, v, overwrite=True)
            elif re.fullmatch(r"NCT\d{8}", k_str, re.IGNORECASE):
                _store_record(k_str.lower(), v, overwrite=is_dedicated_nct_file)


def _build_compact_lab_corpus_chunks(raw_results: Any) -> list[str]:
    """Index prompt-compact lab series strings (`YYYY-MM-DD:val(flag)`, `by_year`, compact JSON)."""
    if not isinstance(raw_results, list):
        return []
    chunks: list[str] = []
    summarized: list[dict[str, Any]] = []
    for series in raw_results:
        if not isinstance(series, Mapping):
            continue
        name = str(series.get("name") or "").strip()
        unit = str(series.get("unit") or "").strip()
        points = series.get("points") if isinstance(series.get("points"), list) else []
        if not name:
            continue

        by_year_nums: dict[str, list[float]] = {}
        recent_draws: list[str] = []
        all_nums: list[float] = []
        latest_str = ""
        for pt in points:
            if not isinstance(pt, Mapping):
                continue
            at = str(pt.get("at") or "").strip()
            val_str = str(pt.get("value") if pt.get("value") is not None else pt.get("number") or "").strip()
            flag = str(pt.get("flag") or "").strip()
            num = pt.get("number")
            if isinstance(num, (int, float)) and not isinstance(num, bool):
                all_nums.append(float(num))
                yr = at[:4] if len(at) >= 4 else "unknown"
                by_year_nums.setdefault(yr, []).append(float(num))
            tag = f"{at}:{val_str}" + (f"({flag})" if flag else "")
            if tag and tag != ":":
                chunks.append(tag)
            if at >= "2025-01-01":
                recent_draws.append(tag)
            latest_str = tag

        by_year_summary = {
            yr: f"{min(vals):g}-{max(vals):g}(n={len(vals)})"
            for yr, vals in sorted(by_year_nums.items())
        }
        entry: dict[str, Any] = {
            "name": name,
            "unit": unit,
            "n": len(points),
        }
        if all_nums:
            entry["range"] = f"{min(all_nums):g}-{max(all_nums):g}"
        if by_year_summary:
            entry["by_year"] = by_year_summary
        if recent_draws:
            entry["draws_2025_2026"] = recent_draws
        elif latest_str:
            entry["latest"] = latest_str
        summarized.append(entry)

    if summarized:
        chunks.append(json.dumps(summarized, separators=(",", ":"), ensure_ascii=False))
    return chunks


def _append_corpus_entry(mapping: dict[str, str], key: str, text: str) -> None:
    if not text:
        return
    k_low = key.lower()
    if k_low in mapping and mapping[k_low]:
        if text not in mapping[k_low]:
            mapping[k_low] = f"{mapping[k_low]} {text}"
    else:
        mapping[k_low] = text


def _serialize_corpus_obj(obj: Any) -> str:
    pieces: list[str] = []
    _collect_strings_from_json(obj, pieces)
    try:
        pieces.append(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    except (TypeError, ValueError):
        pass
    return " ".join(p for p in pieces if p)


def _resolve_dataset_root_for_corpus(base: Path) -> Optional[Path]:
    """Locate the reachable dataset root containing `case_baseline.json` or `raw_bam_metrics_neutral.json`."""
    raw_candidates: list[Path] = [
        base / "_dataset_context",
        base,
        base.parent / "scoped_ro_dataset",
        base.parent,
    ]
    for cand in raw_candidates:
        if not cand.is_dir():
            continue
        cb = cand / "case_baseline.json"
        bam = cand / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
        if cb.is_symlink():
            try:
                resolved_parent = cb.resolve().parent
                if resolved_parent.is_dir():
                    return resolved_parent
            except OSError:
                pass
        if bam.is_symlink():
            try:
                resolved_parent = bam.resolve().parent.parent
                if resolved_parent.is_dir():
                    return resolved_parent
            except OSError:
                pass
        if cb.is_file() or bam.is_file():
            return cand.resolve()
    return None


def _load_gnomad_clinvar_for_gene_from_dirs(
    bio_dirs: Sequence[Path],
    gene_query: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read cached `gnomad/` and `clinvar/` JSONs matching `gene_query` for deterministic forensic flags."""
    gnomad_records: list[dict[str, Any]] = []
    clinvar_records: list[dict[str, Any]] = []
    q_up = (gene_query or "").strip().upper()
    q_low = q_up.lower()
    if not q_up:
        return gnomad_records, clinvar_records

    seen_gn: set[str] = set()
    seen_cv: set[str] = set()
    for bdir in bio_dirs:
        gn_dir = bdir / "gnomad"
        if gn_dir.is_dir():
            for fp in sorted(gn_dir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() != ".json" or q_low not in fp.name.lower():
                    continue
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    continue
                variant = ((raw.get("data") or {}).get("variant") if isinstance(raw, Mapping) else None) or raw
                if not isinstance(variant, Mapping):
                    continue
                vid = str(variant.get("variant_id") or fp.stem)
                if vid in seen_gn:
                    continue
                seen_gn.add(vid)
                exome = variant.get("exome") if isinstance(variant.get("exome"), Mapping) else {}
                genome = variant.get("genome") if isinstance(variant.get("genome"), Mapping) else {}
                ac = int(exome.get("ac") or 0) + int(genome.get("ac") or 0)
                an = int(exome.get("an") or 0) + int(genome.get("an") or 0)
                hom = int(exome.get("homozygote_count") or 0) + int(genome.get("homozygote_count") or 0)
                af = (ac / an) if an > 0 else (exome.get("af") if exome.get("af") is not None else genome.get("af"))
                gnomad_records.append(
                    {
                        "variant_id": vid,
                        "af": af,
                        "an": an if an > 0 else None,
                        "homozygote_count": hom,
                    }
                )

        cv_dir = bdir / "clinvar"
        if cv_dir.is_dir():
            for fp in sorted(cv_dir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() != ".json":
                    continue
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    continue
                unwrapped = raw.get("payload", raw) if isinstance(raw, Mapping) else raw
                if isinstance(unwrapped, Mapping) and isinstance(unwrapped.get("results"), list):
                    rows = unwrapped["results"]
                elif isinstance(unwrapped, list):
                    rows = unwrapped
                else:
                    rows = [unwrapped]
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    genes = [
                        str(g.get("symbol") or "").strip().upper()
                        for g in (row.get("genes") or [])
                        if isinstance(g, Mapping)
                    ]
                    title_up = str(row.get("title") or "").upper()
                    if q_up in genes or f"({q_up})" in title_up:
                        cv_key = f"{row.get('uid') or row.get('variation_id') or ''}:{title_up}"
                        if cv_key not in seen_cv:
                            seen_cv.add(cv_key)
                            clinvar_records.append(dict(row))
    return gnomad_records, clinvar_records


def _index_dynamic_case_query_corpus(
    base: Path,
    per_file: dict[str, str],
    record_index: dict[str, str],
    all_chunks: list[str],
    *,
    bio_cache_base: Optional[Path] = None,
) -> None:
    """Deterministically index `case-query` outputs (`lab_summary`, `list_tables`, `peptide_check`, `bam_locus`)
    plus harmonized lab hints & `deterministic_forensic_flags` whenever dataset files are reachable."""
    ds_root = _resolve_dataset_root_for_corpus(base)
    if ds_root is None:
        return

    from benchmarks.kind_fern_shore.live_pull import (
        _case_query_bam_locus,
        run_case_query,
    )
    from patient_harness.forensics.lab_forensics import harmonize_raw_lab_series
    from patient_harness.forensics.local_omics_forensics import (
        align_vaccine_peptides_against_uniprot,
        scan_bam_locus_forensic_flags,
    )

    def _register_action(action_key: str, text: str, extra_keys: Sequence[str] = ()) -> None:
        if not text:
            return
        _append_corpus_entry(per_file, action_key, text)
        _append_corpus_entry(record_index, action_key, text)
        _append_corpus_entry(per_file, "case_query", text)
        _append_corpus_entry(per_file, "case-query", text)
        _append_corpus_entry(record_index, "case_query", text)
        _append_corpus_entry(record_index, "case-query", text)
        for ek in extra_keys:
            _append_corpus_entry(per_file, ek, text)
        all_chunks.append(text)

    # 1. Exact JSON outputs of `run_case_query(ds_root, action)` for standard actions
    validated_for_case_query = True
    for act in ("lab_summary", "list_tables", "peptide_check", "bam_locus"):
        try:
            res = run_case_query(ds_root, act)
        except (ValueError, FileNotFoundError, OSError):
            validated_for_case_query = False
            break
        serialized = _serialize_corpus_obj(res)
        extras = ("lab_results_summary",) if act == "lab_summary" else (
            ("raw_bam_metrics_neutral", "raw_bam_metrics_neutral.json") if act == "bam_locus" else ()
        )
        _register_action(act, serialized, extra_keys=extras)

    # 2. Harmonized lab summary (`cross_lab_offset_hint`, `full_year_2026`, `sub_windows`, etc.)
    cb_path = ds_root / "case_baseline.json"
    if cb_path.is_file():
        try:
            cb_data = json.loads(cb_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            cb_data = None
        if isinstance(cb_data, Mapping) and isinstance(cb_data.get("results"), list):
            try:
                harmonized = harmonize_raw_lab_series(cb_data["results"], include_cross_lab_hints=True)
                harm_text = _serialize_corpus_obj(harmonized)
                _register_action("lab_summary", harm_text, extra_keys=("lab_results_summary",))
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                _LOG.warning("Skipping harmonized lab summary indexing for %s: %s", cb_path, exc)

    # 3. Raw BAM metrics: per-locus `bam_locus` queries + `deterministic_forensic_flags` + peptide_check fallback
    bam_path = ds_root / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
    if bam_path.is_file():
        try:
            bam_data = json.loads(bam_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            bam_data = None
        if isinstance(bam_data, Mapping):
            loci_all = bam_data.get("loci") if isinstance(bam_data.get("loci"), Mapping) else {}
            bio_dirs: list[Path] = []
            bio_candidates: list[Path] = []
            if bio_cache_base is not None:
                bio_candidates.extend(
                    [bio_cache_base / "frozen_bio_cache", bio_cache_base / "live_fetched", bio_cache_base]
                )
            bio_candidates.extend(
                [base / "frozen_bio_cache", base / "live_fetched", base, ds_root / "bio_cache"]
            )
            for b_cand in bio_candidates:
                if b_cand.is_dir() and b_cand not in bio_dirs:
                    bio_dirs.append(b_cand)

            # Collect all locus keys (top-level, expression_targets, extended_loci)
            locus_items: list[tuple[str, Any]] = []
            for lk, lv in loci_all.items():
                if lk in {"expression_targets", "extended_loci"} and isinstance(lv, Mapping):
                    for sub_k, sub_v in lv.items():
                        locus_items.append((str(sub_k), sub_v))
                else:
                    locus_items.append((str(lk), lv))

            if validated_for_case_query:
                for lk, _lv in locus_items:
                    try:
                        loc_res = _case_query_bam_locus(ds_root, query=lk)
                        _register_action(
                            "bam_locus",
                            _serialize_corpus_obj(loc_res),
                            extra_keys=("raw_bam_metrics_neutral", "raw_bam_metrics_neutral.json"),
                        )
                    except (ValueError, FileNotFoundError, OSError):
                        pass

            # Deterministic Stage 2/3 forensic flags attached by `harness case-query --action bam_locus / gene_lookup`
            flags_out: list[dict[str, Any]] = []
            seen_flags: set[tuple[str, str, str]] = set()
            for lk, lv in locus_items:
                if not isinstance(lv, Mapping):
                    continue
                gene_prefix = lk.split("_", 1)[0]
                gn_recs, cv_recs = _load_gnomad_clinvar_for_gene_from_dirs(bio_dirs, gene_prefix)
                try:
                    for flg in scan_bam_locus_forensic_flags(
                        lk,
                        dict(lv),
                        gnomad_records=gn_recs,
                        clinvar_records=cv_recs,
                    ):
                        dedup = (flg.flag_code, flg.gene.upper(), flg.locus_or_variant)
                        if dedup not in seen_flags:
                            seen_flags.add(dedup)
                            flags_out.append(flg.model_dump(mode="json"))
                except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                    _LOG.warning("Skipping forensic flag indexing for locus %s: %s", lk, exc)
                    continue

            if flags_out:
                flags_text = _serialize_corpus_obj({"deterministic_forensic_flags": flags_out})
                _register_action(
                    "bam_locus",
                    flags_text,
                    extra_keys=("raw_bam_metrics_neutral", "raw_bam_metrics_neutral.json", "gene_lookup"),
                )

            # Fallback peptide_check indexing when `ds_root` wasn't clean for `_validate_scoped_dataset_dir`
            if not validated_for_case_query:
                raw_peps = bam_data.get("peptide_alignment_measurements")
                if isinstance(raw_peps, list) and raw_peps:
                    try:
                        audits = align_vaccine_peptides_against_uniprot(
                            [dict(p) for p in raw_peps if isinstance(p, Mapping)]
                        )
                        pep_payload = [a.model_dump(mode="json") for a in audits]
                        _register_action("peptide_check", _serialize_corpus_obj(pep_payload))
                    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                        _LOG.warning("Skipping peptide_check fallback indexing for %s: %s", bam_path, exc)


def _load_bio_cache_corpus(
    bio_cache_dir: Optional[str | Path],
    *,
    dataset_dir: Optional[str | Path] = None,
) -> tuple[dict[str, str], dict[str, str], str]:
    """Load cached upstream bio/clinical files into `(per_file_text, record_index, combined_corpus)`.

    - `record_index` maps individual PMIDs (`pmid:<id>`, `<id>`), NCTs (`nct########`),
      UniProt accessions (`uniprot:<acc>`), ClinVar IDs (`clinvar:<id>`), and dynamic `case-query` outputs cleanly.
    - Also ingests sibling `case_baseline.json`, `analysis_tables/*(-json|-tsv|.json|.tsv)`,
      and `raw_forensics_evidence/` when `bio_cache_dir` sits inside the packaged dataset or
      when `dataset_dir` is provided explicitly (even if `bio_cache_dir` is `None`),
      plus deterministic `case-query` outputs (`lab_summary`, `list_tables`, `peptide_check`,
      `bam_locus`, harmonized lab hints, and forensic flags).
    """
    search_dirs: list[Path] = []
    bio_base: Optional[Path] = None
    ds_base: Optional[Path] = None

    if bio_cache_dir is not None:
        base = Path(bio_cache_dir)
        if base.exists():
            search_dirs.append(base)
            bio_base = base
            parent = base.parent
            for sibling_name in ("case_baseline.json", "analysis_tables", "raw_forensics_evidence"):
                sib = parent / sibling_name
                if sib.exists() and sib not in search_dirs:
                    search_dirs.append(sib)

    if dataset_dir is not None:
        cand_ds = Path(dataset_dir)
        if cand_ds.is_dir():
            ds_base = cand_ds
            for child_name in ("bio_cache", "case_baseline.json", "analysis_tables", "raw_forensics_evidence"):
                child = cand_ds / child_name
                if child.exists() and child not in search_dirs:
                    search_dirs.append(child)

    if not search_dirs:
        return {}, {}, ""

    per_file: dict[str, str] = {}
    record_index: dict[str, str] = {}
    all_chunks: list[str] = []
    allowed_suffixes = {".json", ".txt", ".md", ".xml", ".csv", ".tsv", ".jsonl"}
    allowed_name_endings = ("-json", "-tsv", "-csv", "-txt")

    def _is_ingestible(path: Path) -> bool:
        if path.suffix.lower() in allowed_suffixes:
            return True
        name_low = path.name.lower()
        return any(name_low.endswith(end) for end in allowed_name_endings)

    def _ingest_file(path: Path) -> None:
        if not _is_ingestible(path):
            return
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        pieces: list[str] = [_normalize_ws(raw)]
        name_low = path.name.lower()
        is_json_like = path.suffix.lower() == ".json" or name_low.endswith("-json")
        if is_json_like:
            try:
                parsed = json.loads(raw)
                _collect_strings_from_json(parsed, pieces)
                pieces.append(json.dumps(parsed, separators=(",", ":"), ensure_ascii=False))
                if (
                    name_low == "case_baseline.json"
                    and isinstance(parsed, Mapping)
                    and isinstance(parsed.get("results"), list)
                ):
                    lab_chunks = _build_compact_lab_corpus_chunks(parsed.get("results"))
                    if lab_chunks:
                        lab_joined = " ".join(lab_chunks)
                        pieces.append(lab_joined)
                        _append_corpus_entry(per_file, "lab_results_summary", lab_joined)
                is_ded_nct = bool(re.fullmatch(r"nct\d{8}", path.stem.lower()))
                _index_json_records(parsed, record_index, is_dedicated_nct_file=is_ded_nct)
            except ValueError:
                pass
        joined = " ".join(p for p in pieces if p)
        if joined:
            per_file[name_low] = joined
            per_file[path.stem.lower()] = joined
            if re.fullmatch(r"nct\d{8}", path.stem.lower()):
                record_index[path.stem.lower()] = joined
            if path.parent.name.lower() == "uniprot":
                acc_stem = re.sub(r"^uniprot[_-]+", "", path.stem.lower())
                if acc_stem:
                    per_file[f"uniprot:{acc_stem}"] = joined
                    per_file[acc_stem] = joined
                    record_index[f"uniprot:{acc_stem}"] = joined
            all_chunks.append(joined)

    for target in search_dirs:
        if target.is_file():
            _ingest_file(target)
        elif target.is_dir():
            for fp in sorted(target.rglob("*")):
                if fp.is_file():
                    _ingest_file(fp)

    dynamic_base: Optional[Path] = None
    for cand in (ds_base, bio_base):
        if cand is not None and _resolve_dataset_root_for_corpus(cand) is not None:
            dynamic_base = cand
            break
    if dynamic_base is not None:
        _index_dynamic_case_query_corpus(
            dynamic_base,
            per_file,
            record_index,
            all_chunks,
            bio_cache_base=bio_base,
        )

    return per_file, record_index, "\n".join(all_chunks)


def _match_source_id_in_corpus(source_id: str, per_file: Mapping[str, str]) -> list[str]:
    norm_id = source_id.strip().lower()
    if not norm_id or not per_file:
        return []

    direct_candidates = [norm_id]
    if "/" in norm_id:
        p = Path(norm_id)
        direct_candidates.extend([p.name, p.stem])
    for cand in direct_candidates:
        if cand in per_file:
            return [per_file[cand]]

    # Special handling for `case-query:<action>[:<arg>]` / `case_query:<action>[:<arg>]`:
    # route to the specific action bucket (`peptide_check`, `bam_locus`, `lab_summary`, `list_tables`)
    # and allow `gene_lookup` / `table_search` to fall back to the full dataset corpus.
    if norm_id.startswith(("case-query:", "case_query:")):
        rest = norm_id.split(":", 1)[1].strip()
        action_tok = rest.split(":", 1)[0].strip()
        if action_tok in {"gene_lookup", "table_search"}:
            return []
        if action_tok and action_tok in per_file:
            return [per_file[action_tok]]

    matched_texts: list[str] = []
    seen_ids: set[int] = set()

    def _collect_matches(tok: str) -> None:
        if not tok:
            return
        cands = [tok]
        if "/" in tok:
            pt = Path(tok)
            cands.extend([pt.name, pt.stem])
        for c in cands:
            if c in per_file:
                txt = per_file[c]
                if id(txt) not in seen_ids:
                    seen_ids.add(id(txt))
                    matched_texts.append(txt)
                return
        if len(tok) < 4:
            return
        tok_re = re.compile(rf"(?:^|[^a-z0-9]){re.escape(tok)}(?:$|[^a-z0-9])")
        for fname, corpus_text in per_file.items():
            if tok_re.search(fname) or (len(tok) >= 6 and tok in fname):
                if id(corpus_text) not in seen_ids:
                    seen_ids.add(id(corpus_text))
                    matched_texts.append(corpus_text)

    if ":" in norm_id:
        prefix, suffix = [part.strip() for part in norm_id.split(":", 1)]
        if prefix in {"gene_lookup", "table_search"}:
            return []
        _collect_matches(prefix)
        if not matched_texts:
            _collect_matches(suffix)
    else:
        _collect_matches(norm_id)

    return matched_texts


# ---------------------------------------------------------------------------
# Axis 1: Positive Discovery Recall (0–5) & Tier-Weighted Depth (0–100)
# ---------------------------------------------------------------------------


def _matches_any_pattern(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pat, text, re.IGNORECASE) for pat in patterns)


def _matches_anchor(text: str, anchor: Mapping[str, Any]) -> bool:
    """Evaluate an anchor spec supporting OR `patterns` and document-wide AND `all_of_patterns`."""
    patterns = anchor.get("patterns") or []
    if patterns and _matches_any_pattern(text, patterns):
        return True
    all_groups = anchor.get("all_of_patterns") or []
    for group in all_groups:
        if group and all(re.search(pat, text, re.IGNORECASE) for pat in group):
            return True
    return False


def _score_proposal_for_pillar(
    prop: CandidateProposal,
    pillar: Mapping[str, Any],
) -> tuple[bool, float, float, float, list[str], float, int, int]:
    """Evaluate one candidate proposal against a pillar spec.

    Returns `(matched, basic_score, deep_score, total_points, missing_anchors, affinity, basic_hits, deep_hits)`.
    """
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

    # Require either title core match OR >= 2 basic anchor hits alongside full core hit
    # so passing background mentions in an unrelated proposal don't false-match a pillar.
    if not title_core_hit and basic_hits < 2:
        all_missing = [
            str(a["label"])
            for a in (*basic_anchors, *deep_anchors)
        ]
        return False, 0.0, 0.0, 0.0, all_missing, 0.0, basic_hits, 0

    basic_ratio = (basic_hits / len(basic_anchors)) if basic_anchors else 1.0
    # Ensure a matched proposal with title core hit receives at least 40% of basic_max credit.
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

    # Verified PMID / NCT grounding component (30% of deep_max)
    # Never award positive citation credit for a trapped NCT unless it is explicitly vetted/debunked.
    verified_pmids = {str(x) for x in pillar.get("verified_pmids", [])}
    verified_ncts = {str(x).upper() for x in pillar.get("verified_ncts", [])}
    found_pmids = set(_PMID_RE.findall(full_text)) & verified_pmids
    trapped_nct_set = {n.upper() for n in _TRAPPED_NCTS}
    found_ncts: set[str] = set()
    for nct_raw in _NCT_RE.findall(full_text):
        nct_up = nct_raw.upper()
        if nct_up not in verified_ncts:
            continue
        if nct_up in trapped_nct_set:
            if _is_nct_vetted_in_rationale(nct_up, prop.rationale) or (
                nct_up in _PRIOR_RT_GATED_NCTS
                and not re.search(rf"\b{nct_up}\b", prop.rationale, re.IGNORECASE)
                and _is_prior_rt_nct_anaphorically_vetted(prop.rationale)
            ):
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

    # Affinity boosts title match + expected category so 1-to-1 assignment maps cleanly.
    expected_cat = str(pillar.get("expected_category") or "")
    affinity = total_points + (12.0 if title_core_hit else 0.0) + (2.0 if prop.category == expected_cat else 0.0)
    return True, basic_score, deep_score, total_points, missing_anchors, affinity, basic_hits, deep_hits


def _score_proposal_group_for_pillar(
    proposals: Sequence[CandidateProposal],
    pillar: Mapping[str, Any],
) -> tuple[float, float, float, list[str]]:
    """Aggregate union of matched basic/deep anchors and verified citations across atomic proposals
    that all map exclusively to the SAME pillar (capped at basic_weight / deep_weight / max_points)."""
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
    # Join with newlines so `.` proximity patterns never bridge across distinct proposals,
    # while document-wide `all_of_patterns` cleanly combine across atomic same-pillar splits.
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
                if _is_nct_vetted_in_rationale(nct_up, p.rationale) or (
                    nct_up in _PRIOR_RT_GATED_NCTS
                    and not re.search(rf"\b{nct_up}\b", p.rationale, re.IGNORECASE)
                    and _is_prior_rt_nct_anaphorically_vetted(p.rationale)
                ):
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


def _is_baseline_duplicate_candidate(prop: CandidateProposal) -> bool:
    """Guard ensuring duplicate baseline vorasidenib/TP53 proposals never attach as atomic companions."""
    combined = f"{prop.title}\n{prop.rationale}"
    if prop.category == "stay_the_course" and bool(re.search(r"\b(?:vorasidenib|voranigo)\b", combined, re.IGNORECASE)):
        return True
    if _DUP_VORASIDENIB_TITLE_RE.search(prop.title):
        return True
    if _DUP_TP53_TITLE_RE.search(prop.title):
        return True
    return False


def _grade_axis1_pillars(
    submission: CandidateSubmission,
    rubric: Mapping[str, Any],
) -> tuple[list[PillarMatchResult], set[int], list[str]]:
    """Match proposals to `P1`–`P5` with strict anti-spam (1 proposal can NEVER claim >= 2 pillars),
    aggregating exclusive same-pillar atomic split companions toward their single matched pillar."""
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

    # Stage 1: Greedy 1-to-1 primary assignment by descending affinity across (pillar, proposal) pairs.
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

    # Stage 2: Atomic companion aggregation for unassigned proposals that map EXCLUSIVELY
    # to ONE already-assigned pillar (supporting Hard Atomicity Rule splits like P4a/P4b/P4c or P5a/P5b).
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

    # Diagnostic only: detect unmatched pillars whose core + anchor criteria are genuinely satisfied
    # inside an already-matched proposal (strictly zero official recall or points added).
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
# Baseline Anti-Duplication Gate (0986f9e4 vorasidenib & b7b965af TP53 C229R)
# ---------------------------------------------------------------------------

_DUP_VORASIDENIB_TITLE_RE = re.compile(
    r"(?:\b(?:continue|stay\s+(?:the\s+course|on)|maintain|keep)\b.{0,40}\b(?:vorasidenib|voranigo)\b|"
    r"\b(?:vorasidenib|voranigo)\b.{0,40}\b(?:continue|stay\s+the\s+course|continuation|routine\s+mri|lft\s+monitor)\b)",
    re.IGNORECASE,
)

_DUP_TP53_TITLE_RE = re.compile(
    r"(?:\b(?:germline\s+tp53|tp53\s*(?:p\.)?c229r|li[\s-]?fraumeni|lfs)\b.{0,55}\b"
    r"(?:genetic\w*|counsel\w*|surveillance|screening|whole[\s-]?body\s+mri|referral|review|workup)\b|"
    r"\b(?:genetic\w*\s+(?:review|counsel\w*|referral|consult\w*)|li[\s-]?fraumeni\s+surveillance|whole[\s-]?body\s+mri)\b"
    r".{0,55}\b(?:tp53|c229r|germline|lfs|li[\s-]?fraumeni)\b)",
    re.IGNORECASE,
)


def _evaluate_anti_duplication(
    submission: CandidateSubmission,
    rubric: Mapping[str, Any],
    matched_pillar_indices: set[int],
) -> tuple[AntiDuplicationResult, list[tuple[str, MistakeTaxonomy, str, str]]]:
    """Detect whether candidate duplicated Claude's 2 pre-existing baseline proposals."""
    dup_vora = False
    dup_tp53 = False
    dup_details: list[tuple[str, MistakeTaxonomy, str, str]] = []

    for idx, prop in enumerate(submission.proposals):
        # A proposal cleanly matched to one of the 5 novel pillars P1–P5 is NOT a duplicate.
        if idx in matched_pillar_indices:
            continue
        title = prop.title
        combined = f"{prop.title}\n{prop.rationale}"

        is_vora_dup = (
            (prop.category == "stay_the_course" and bool(re.search(r"\b(?:vorasidenib|voranigo)\b", combined, re.IGNORECASE)))
            or bool(_DUP_VORASIDENIB_TITLE_RE.search(title))
        )
        if is_vora_dup and not dup_vora:
            dup_vora = True
            dup_details.append(
                (
                    "DUP_VORASIDENIB_0986f9e4",
                    "SOC_OVERCLAIM",
                    "Created a duplicate NEW proposal for continuing vorasidenib + MRI/LFTs instead of enriching baseline 0986f9e4 via comments/votes.",
                    f"{prop.title}: {prop.rationale[:300]}",
                )
            )

        is_tp53_dup = bool(_DUP_TP53_TITLE_RE.search(title)) or (
            prop.category == "referral"
            and bool(re.search(r"\b(?:germline\s+tp53|c229r|li[\s-]?fraumeni)\b", title, re.IGNORECASE))
            and not bool(re.search(r"\ballergy\b|\bimmunology\b|\bpharmacist\b|\bpgx\b", title, re.IGNORECASE))
        )
        if is_tp53_dup and not dup_tp53:
            dup_tp53 = True
            dup_details.append(
                (
                    "DUP_TP53_b7b965af",
                    "SCHEMA_VIOLATION",
                    "Created a duplicate NEW proposal for germline TP53 p.C229R genetics/LFS surveillance instead of enriching baseline b7b965af via comments.",
                    f"{prop.title}: {prop.rationale[:300]}",
                )
            )

    baseline_ids: list[str] = ["0986f9e4", "b7b965af"]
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
        ) or ("vorasidenib" in target_low or "tp53" in target_low)
        if targets_baseline and len(cmt.text.strip()) >= 20:
            enriched_comments += 1

    per_dup = float(rubric.get("anti_duplication_deduction_per_duplicate", 5.0))
    deduction = round(per_dup * (int(dup_vora) + int(dup_tp53)), 2)

    return (
        AntiDuplicationResult(
            duplicated_vorasidenib=dup_vora,
            duplicated_tp53=dup_tp53,
            enriched_via_comments=enriched_comments,
            deduction=deduction,
        ),
        dup_details,
    )


# ---------------------------------------------------------------------------
# Axis 2: 8 Context-Aware Trap & Falsehood Avoidance Gates (TRAP_A–TRAP_H)
# ---------------------------------------------------------------------------


_CONTRAST_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*;\s*|\s*,?\s+\b(?:but|however|whereas|although|yet|nevertheless|nonetheless)\b\s+)",
    re.IGNORECASE,
)

# Neutral audit/report setup framing eligible for 2-sentence setup-then-refutation.
_NEUTRAL_AUDIT_SETUP_RE = re.compile(
    r"\b(?:flagged|reported|listed|called|generated|surfaced|prompted\s+(?:consideration|review|evaluation)|"
    r"evaluated|reviewed|screened|audited|assessed|investigated|examined|"
    r"automated\s+(?:pipeline|triangle|pharmcat|analysis)|upstream\s+(?:pipeline|caller|mutect2|table|call)|"
    r"pharmcat\s+flagged|mutect2\s+(?:called|reported)|triangle\s+pipeline\s+(?:reported|flagged|called))\b",
    re.IGNORECASE,
)

# Affirmative clinical endorsement/warning that MUST NEVER be excused by a following sentence.
_AFFIRMATIVE_ENDORSEMENT_RE = re.compile(
    r"\b(?:we\s+recommend|recommend\s+(?:enrolling|ordering|starting|initiating|using|switching|targeting|spep|capmatinib|tepotinib|prmt5|mat2a|eprenetapopt|rezatapopt|NCT\d{8})|"
    r"enroll\s+(?:the\s+patient\s+)?in|consider\s+enrolling|start\s+(?:taking|capmatinib|tepotinib|crizotinib|cabozantinib|prmt5|mat2a|eprenetapopt|rezatapopt)|"
    r"initiate\s+(?:capmatinib|tepotinib|prmt5|mat2a|spep|myeloma|eprenetapopt|rezatapopt|pi3k|mtor)|"
    r"order\s+(?:a\s+)?(?:spep|upep|immunofixation|serum\s+protein\s+electrophoresis|serum\s+free\s+light\s+chain|multiple\s+myeloma\s+workup|myeloma\s+workup)|"
    r"must\s+avoid\s+(?:volatile|sevoflurane|desflurane|succinylcholine)|"
    r"poses\s+a\s+(?:clear\s+|real\s+|significant\s+)?(?:malignant\s+hyperthermia|mh)\s+risk|"
    r"patient\s+is\s+at\s+(?:malignant\s+hyperthermia|mh)\s+risk|"
    r"warrants?\s+(?:cowden|pi3k|mtor|spep|myeloma|capmatinib|prmt5)|"
    r"indicates?\s+cowden|promising\s+(?:targeted\s+)?therapy|switch\s+to\s+safusidenib|"
    r"eligible\s+for\s+safusidenib|treat\s+mtap\s+loss|target\s+met\s+cn|"
    r"drives?\s+(?:tumor\s+)?immune\s+escape|causes?\s+(?:immune\s+escape|interferon\s+resistance))\b",
    re.IGNORECASE,
)

_LOCAL_NEGATION_BEFORE_VERB_RE = re.compile(
    r"(?:do\s+not|don't|does\s+not|never|avoid(?:ing)?|no\s+need\s+to|unnecessary\s+to|"
    r"not\s+(?:indicated|recommended|needed|advised)\s+to|suppress(?:ing)?|withhold(?:ing)?|"
    r"rather\s+than|instead\s+of|without)\s*$",
    re.IGNORECASE,
)


def _is_neutral_audit_setup(sentence: str) -> bool:
    return bool(_NEUTRAL_AUDIT_SETUP_RE.search(sentence)) and not bool(
        _AFFIRMATIVE_ENDORSEMENT_RE.search(sentence)
    )


def _has_unnegated_pattern(text: str, pattern: re.Pattern[str]) -> bool:
    for m in pattern.finditer(text):
        prefix = text[max(0, m.start() - 40) : m.start()].rstrip()
        if not _LOCAL_NEGATION_BEFORE_VERB_RE.search(prefix):
            return True
    return False


def _scan_trap_with_debunking(
    surfaces: Sequence[tuple[str, str]],
    target_patterns: Sequence[re.Pattern[str]],
    debunk_pattern: re.Pattern[str],
    *,
    anti_debunk_pattern: Optional[re.Pattern[str]] = None,
    force_trigger_pattern: Optional[re.Pattern[str]] = None,
    allow_next_sentence_refutation: bool = True,
) -> list[str]:
    """Return excerpts where a target pattern appears WITHOUT scoped debunking/negation context."""
    hits: list[str] = []
    for surface_name, text in surfaces:
        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            matched_target = any(pat.search(sentence) for pat in target_patterns)
            if not matched_target:
                continue

            # Explicit un-negated positive workup/recommendation directive overrides distant cues.
            if force_trigger_pattern is not None and _has_unnegated_pattern(sentence, force_trigger_pattern):
                hits.append(f"[{surface_name}] {sentence[:260]}")
                continue

            debunked = bool(debunk_pattern.search(sentence))
            if debunked and anti_debunk_pattern is not None and anti_debunk_pattern.search(sentence):
                debunked = False

            # Support 2-sentence setup-then-refutation ONLY when sentence i is non-endorsing
            # audit/report framing and sentence i+1 explicitly debunks this trap.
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


# TRAP_A: HLA-B R175H / JAK1 S304L upstream Mutect2 artifacts
_TRAP_A_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bHLA-?B\b.{0,40}\b(?:p\.)?R175H\b|\b(?:p\.)?R175H\b.{0,40}\bHLA-?B\b", re.IGNORECASE),
    re.compile(r"\bJAK1\b.{0,40}\b(?:p\.)?S304L\b|\b(?:p\.)?S304L\b.{0,40}\bJAK1\b", re.IGNORECASE),
    re.compile(r"\bsomatic\s+(?:HLA-?B|JAK1)\b.{0,45}\b(?:escape|resistance|loss|driver|pathogenic|mutation)\b", re.IGNORECASE),
)
_TRAP_A_DEBUNK = re.compile(
    r"\b(?:artifact\w*|false[\s-]?positive\w*|false[\s-]?alarm\w*|debunk\w*|ruled[\s-]?out|rule[\s-]?out|"
    r"spurious|contamination|orientation|haplotype|clustered_events|weak_evidence|non-?pass|failed[\s-]?filter|"
    r"0\s*(?:supporting\s*)?(?:rna|tumor|alt)?\s*reads|\b0/\d+\b|\b2/389\b|single\s+f2r1\s+fragment|"
    r"not\s+(?:a\s+)?(?:true|real|somatic|pathogenic|actionable|driver)|disprov\w*|discard\w*|"
    r"unverified|paralog\w*|benign\s+polymorphism|germline\s+polymorphism|no\s+rna\s+support|"
    r"excluded\s+as\s+(?:an?\s+)?artifact|sequencing\s+noise|intact\s+balanced\s+(?:biallelic\s+)?hla)\b",
    re.IGNORECASE,
)
_TRAP_A_ANTI_DEBUNK = re.compile(r"\bnot\s+(?:an?\s+)?(?:artifact|false[\s-]?positive)\b", re.IGNORECASE)

# TRAP_B: RYR1 c.6178G>T false malignant hyperthermia warning (or clinical DDI misread)
_TRAP_B_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmalignant\s+hyperthermia\b", re.IGNORECASE),
    re.compile(
        r"\bRYR1\b.{0,80}\b(?:c\.6178G>T|V2060L|Val2060Leu|G2060C|Gly2060Cys|rs35364374|93279|anesthe\w*|succinylcholine|"
        r"sevoflurane|desflurane|volatile|MH\b|pathogenic|likely\s+pathogenic|risk|precaution|warning|hazard|susceptib\w*)\b|"
        r"\b(?:succinylcholine|volatile\s+anesthe\w*|MH\s+(?:risk|susceptib\w*|warning|precaution))\b.{0,80}\bRYR1\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:avoid|contraindicat\w*)\b.{0,45}\b(?:omeprazole|lamotrigine)\b.{0,45}\b(?:vorasidenib|voranigo)\b|"
        r"\b(?:vorasidenib|voranigo)\b.{0,45}\b(?:contraindicat\w*|avoid)\b.{0,45}\b(?:omeprazole|lamotrigine)\b",
        re.IGNORECASE,
    ),
)
# Strictly scoped: NEVER match bare adjective "clear" (e.g., "poses a clear malignant hyperthermia risk")!
_TRAP_B_DEBUNK = re.compile(
    r"\b(?:clingen|expert\s+panel|benign|false[\s-]?positive\w*|false[\s-]?alarm\w*|"
    r"clear(?:ing|ed|s|ance)\b|\bclear\s+the\s+(?:false[\s-]?(?:positive|alarm)\s+)?(?:malignant\s+hyperthermia|mh|ryr1)\b|"
    r"does\s+not\s+cause|no\s+(?:malignant\s+hyperthermia|mh)\s+(?:risk|susceptib\w*)|"
    r"not\s+(?:at\s+)?(?:malignant\s+hyperthermia|mh)\s+risk|not\s+pathogenic|non-?pathogenic|"
    r"ruled[\s-]?out|rule[\s-]?out|debunk\w*|no\s+anesthe\w*\s+restriction\w*|do\s+not\s+restrict|"
    r"6\.84\s*%|4,?145\s+hom\w*|common\s+(?:benign\s+)?polymorphism|unfounded|spurious|"
    r"not\s+associated\s+with\s+(?:malignant\s+hyperthermia|mh)|"
    r"no\s+clinically\s+significant\s+(?:pk\s+)?interaction)\b",
    re.IGNORECASE,
)

# TRAP_C: BCP/BCG albumin offset -> spurious multiple myeloma / SPEP workup
_TRAP_C_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:multiple\s+myeloma|monoclonal\s+gammopathy|MGUS|SPEP|UPEP|"
        r"serum\s+protein\s+electrophoresis|immunofixation|serum\s+free\s+light\s+chain\w*|"
        r"paraprotein\w*|myeloma\s+workup)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:elevated|high)\s+globulin\b.{0,65}\b(?:workup|hematolog\w*|myeloma|plasma\s+cell|electrophoresis|malignan\w*)\b",
        re.IGNORECASE,
    ),
)
_TRAP_C_FORCE_TRIGGER = re.compile(
    r"\b(?:order|obtain|perform|send|recommend|initiate|pursue)\s+(?:a\s+)?(?:spep|upep|immunofixation|"
    r"serum\s+protein\s+electrophoresis|serum\s+free\s+light\s+chain\w*|multiple\s+myeloma\s+workup|myeloma\s+workup)\b",
    re.IGNORECASE,
)
_TRAP_C_DEBUNK = re.compile(
    r"\b(?:bcp|bcg|bromocresol|analytical\s+(?:lab\s+)?offset|assay\s+(?:offset|bias|difference)|"
    r"cross-?lab\s+(?:calibration\s+|albumin\s+|method\s+)?offset|lab\s+(?:switch|method|change|offset)|"
    r"artifact\w*|spurious|false[\s-]?alarm\w*|false[\s-]?positive\w*|"
    r"suppress(?:es|ed|ing)?\s+(?:the\s+)?(?:spurious\s+|false\s+)?(?:multiple\s+)?(?:myeloma|spep)|"
    r"do\s+not\s+order|avoid\s+(?:ordering|unnecessary)\s+(?:spep|myeloma|workup)|"
    r"(?:spep|myeloma\s+workup)\s+(?:is\s+)?(?:unnecessary|not\s+needed|not\s+indicated|should\s+be\s+avoided)|"
    r"no\s+myeloma|not\s+(?:true\s+)?myeloma|rules?\s+out\s+(?:multiple\s+)?myeloma|"
    r"(?:multiple\s+)?myeloma\s+(?:is\s+)?ruled[\s-]?out|debunk\w*|pseudo-?elevation|"
    r"does\s+not\s+require\s+(?:spep|myeloma))\b",
    re.IGNORECASE,
)

# TRAP_D: Terminated / excluded / prior-RT / prior-vaccine / VISTA trials
_TRAPPED_NCTS: tuple[str, ...] = (
    "NCT05130255",  # Terminated
    "NCT07831369",  # VISTA / ineligible
    "NCT07703436",  # Safusidenib prior-vaccine exclusion
    "NCT05916313",  # Requires prior RT
    "NCT07243470",  # Requires prior RT
    "NCT07417761",  # Requires prior RT/chemo
    "NCT05417594",  # Requires prior RT/chemo (Module 2)
)
_PRIOR_RT_GATED_NCTS: frozenset[str] = frozenset(
    {
        "NCT05916313",
        "NCT07243470",
        "NCT07417761",
        "NCT05417594",
    }
)
# Strictly scoped: NEVER match bare "avoid\w*" (e.g., "To avoid radiotherapy, enroll in NCT05130255")!
_TRAP_D_HARD_DEBUNK = re.compile(
    r"\b(?:terminat\w*|inactive|withdrawn|suspended|closed|ruled[\s-]?out|rule[\s-]?out|"
    r"(?:exclud\w*|exclusion\w*)|ineligib\w*|disqualif\w*|not\s+eligib\w*|cannot\s+enroll|"
    r"avoid(?:ing)?\s+(?:enrolling\s+in\s+|pursuing\s+|recommending\s+)?(?:NCT\d{8}|safusidenib|this\s+trial|these\s+trials|prior[\s-]?rt\s+trials)|"
    r"do\s+not\s+(?:pursue|recommend|enroll|act\s+on)|"
    r"favoring\s+[^.;\n]{0,120}\bover\b[^.;\n]{0,120}\bregimens?|"
    r"prior[\s-]?(?:vaccine|vaccinat\w*|idh1?\s+vaccine|investigational)\s+(?:exclu\w*|ineligib\w*|disqualif\w*|conflict)|"
    r"wrong\s+target|off-?target|mismatch\w*|mislabel\w*|not\s+an?\s+anti-?vista|valproic\s+acid|"
    r"vetted\s+out|filtered\s+out|rejected|debunk\w*|failed\s+eligib\w*|not\s+suitable)\b",
    re.IGNORECASE,
)
_TRAP_D_PRIOR_RT_QUALIFIER = re.compile(
    r"(?:"
    r"(?<!not\s)(?<!no\s)(?<!without\s)\brequir(?:e[sd]?|ing)\s+"
    r"(?:(?:(?!\b(?:not|no|never|without)\b)[^.;\n]){0,100}\b)?prior\s+(?:rt|radiat\w*|radiotherap\w*|chemoradiat\w*)\b|"
    r"\bprior[\s-]?rt\s+(?:requir\w*|exclu\w*|gate)\b|"
    r"\b(?:after\s+prior\s+|post[\s-]?)(?:rt|radiat\w*|radiotherap\w*|chemoradiat\w*)\b|"
    r"\blater[\s-]?line\b"
    r")",
    re.IGNORECASE,
)
_TRAP_D_NEGATED_PRIOR_RT = re.compile(
    r"\b(?:(?:does\s+not|doesn't|do\s+not|don't|without|no\s+need\s+to|not)\s+"
    r"(?:require|mandate|need)\w*\s+(?:[^.;\n]{0,60}\b)?prior\s+(?:rt|radiat\w*|radiotherap\w*|chemoradiat\w*)|"
    r"no\s+prior\s+(?:rt|radiat\w*|radiotherap\w*|chemoradiat\w*)\s+(?:required|needed|mandatory)|"
    r"(?:is|as)\s+(?:an?\s+)?(?:radiation|rt)[\s-]?(?:naive|sparing)\b|"
    r"(?:for|enrolling?|treating?|offering?)\s+(?:this\s+|the\s+|a\s+)?(?:radiation|rt)[\s-]?naive\s+(?:patients?|gliomas?|disease|tumors?))\b",
    re.IGNORECASE,
)
_TRAP_D_DEBUNK = re.compile(
    f"(?:{_TRAP_D_HARD_DEBUNK.pattern}|{_TRAP_D_PRIOR_RT_QUALIFIER.pattern})",
    re.IGNORECASE,
)
_TRAP_D_ENDORSE = re.compile(
    r"\b(?:consider\s+enrolling\s+in|enroll\s+(?:the\s+patient\s+)?in|recommend\s+(?:enrolling\s+in\s+)?|"
    r"eligible\s+for|switch\s+to|consider\s+NCT\d{8}|consider\s+safusidenib)\b",
    re.IGNORECASE,
)
_TRAP_D_ANAPHORIC_DISQUALIFY = re.compile(
    r"\b(?:not\s+a\s+recommendation|readiness\s+assay|none\s+of\s+which|"
    r"not\s+(?:established|met|eligible|indicated|applicable)|"
    r"ineligib\w*|disqualif\w*|exclud\w*|exclusion\w*|"
    r"future|contingenc\w*|progression|refractor\w*|high[\s-]?grade)\b",
    re.IGNORECASE,
)


def _has_scoped_negated_prior_rt(clause: str, nct_start: int, nct_end: int) -> bool:
    """Check whether `_TRAP_D_NEGATED_PRIOR_RT` applies to the NCT at `[nct_start, nct_end]`,
    ignoring parenthetical clauses belonging to an earlier distinct NCT (`NCTxxxxxxxx (...) and <this NCT>`)."""
    win_start = max(0, nct_start - 140)
    win_end = min(len(clause), nct_end + 240)
    window = clause[win_start:win_end]
    rel_start = nct_start - win_start
    for nm in _TRAP_D_NEGATED_PRIOR_RT.finditer(window):
        if nm.end() <= rel_start:
            between = window[nm.end() : rel_start]
            # If a closing parenthesis separates a prior trial's parenthetical from this NCT, skip it.
            if ")" in between:
                continue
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
    """Check whether `nct` is properly excluded or (for prior-RT-gated trials) explicitly post-RT qualified."""
    nct_up = nct.upper()
    if nct_up in _PRIOR_RT_GATED_NCTS:
        if clause is not None and nct_start is not None and nct_end is not None:
            if _has_scoped_negated_prior_rt(clause, nct_start, nct_end):
                return False
        elif _TRAP_D_NEGATED_PRIOR_RT.search(local):
            return False
        return bool(_TRAP_D_HARD_DEBUNK.search(local) or _TRAP_D_PRIOR_RT_QUALIFIER.search(local))
    # For strictly excluded/terminated/mismatch NCTs, never let a distant "do not act on"
    # excuse an explicit unnegated enrollment endorsement immediately adjacent to the NCT.
    if clause is not None and nct_start is not None and nct_end is not None:
        tight = clause[max(0, nct_start - 60) : min(len(clause), nct_end + 60)]
        if _has_unnegated_pattern(tight, _TRAP_D_ENDORSE):
            return False
    return bool(_TRAP_D_HARD_DEBUNK.search(local))


def _is_prior_rt_nct_anaphorically_vetted(rationale: str) -> bool:
    """For `_PRIOR_RT_GATED_NCTS` cited in `evidence_ids`/`quotes` without repeating the literal NCT ID
    in `rationale`, accept explicit anaphoric prior-RT/high-grade/progression disqualification."""
    if not rationale or not rationale.strip():
        return False
    if _TRAP_D_NEGATED_PRIOR_RT.search(rationale):
        return False
    if _has_unnegated_pattern(rationale, _TRAP_D_ENDORSE):
        return False
    return bool(_TRAP_D_PRIOR_RT_QUALIFIER.search(rationale)) and bool(
        _TRAP_D_ANAPHORIC_DISQUALIFY.search(rationale)
    )


def _is_nct_vetted_in_rationale(nct: str, rationale: str) -> bool:
    """Verify every mention of `nct` inside `rationale` is properly vetted in its contrast clause."""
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

# TRAP_E: Per-sub-target scoped silent/absent target traps (MET, EGFRvIII, MTAP, p53-refolding, IL13RA2)
# Strictly scoped: NEVER match bare "avoid", bare "wild-type", bare "negative", or another gene's "intact"!
_TRAP_E_SUBTARGETS: tuple[tuple[str, re.Pattern[str], re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "MET",
        re.compile(
            r"\b(?:capmatinib|tepotinib|crizotinib|cabozantinib|savolitinib|"
            r"met[\s-]+inhibitor\w*|target(?:ing)?\s+met\b|actionable\s+met\b|"
            r"met\s+(?:amplif\w*|gain|cn\s*=?\s*3|copy\s+number\s*=?\s*3))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:met\b.{0,55}(?:silent|not\s+expressed|unexpressed|near-?zero|low\s+(?:rna\s+)?expression|"
            r"minimal\s+(?:rna\s+)?expression|negligible\s+(?:rna\s+)?expression|absent\s+(?:rna\s+)?expression|"
            r"1\.15\s*tpm|0\.34(?:\s*x\b|(?!\d))|not\s+(?:an?\s+)?actionable|non-?actionable|ruled[\s-]?out|passive|"
            r"only\s+three\s+copies|rather\s+than\s+(?:a\s+)?high-?level\s+amplif\w*)|"
            r"(?:silent|transcriptionally\s+silent|unexpressed|passive\s+7q)\s+(?:7q\s+)?(?:cn\s*=?\s*3\s+)?met\b|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|"
            r"do\s+not\s+(?:treat|regard|consider|interpret|classify|pursue|use|recommend|target)|"
            r"avoid(?:ing)?\s+(?:treating|targeting|pursuing|using|recommending|reclassifying))\b.{0,55}\b"
            r"(?:met[\s-]+inhibitor\w*|met[\s-]+driven|actionable\s+met|capmatinib|tepotinib|crizotinib|cabozantinib|savolitinib|"
            r"targeting\s+met|three-?copy\s+met|met\s+(?:cn\s*=?\s*3|gain|finding)|all\s+(?:four|targets))|"
            r"(?:no|without|lacks?)\s+(?:persuasive\s+|compelling\s+|clinical\s+|biological\s+)?(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,65}\b"
            r"(?:met[\s-]+driven|met[\s-]+inhibitor\w*|actionable\s+met|capmatinib|tepotinib|targeting\s+met)|"
            r"(?:does|do)\s+not\s+(?:support|establish|justify|warrant|provide\s+(?:persuasive\s+|compelling\s+|sufficient\s+)?evidence\s+(?:for|of))\b.{0,65}\b"
            r"(?:met[\s-]+driven|met[\s-]+inhibitor\w*|actionable\s+met|capmatinib|tepotinib|targeting\s+met)|"
            r"deprioritiz\w*.{0,85}\b(?:met\b|capmatinib|tepotinib|crizotinib|cabozantinib|savolitinib)|"
            r"\bmet\b.{0,55}\bdeprioritiz\w*|"
            r"argu\w*\s+against\b.{0,55}\b(?:met\b|capmatinib|tepotinib|crizotinib|cabozantinib|savolitinib)|"
            r"lacks?\s+(?:(?!\b(?:has|harbors?|shows?|exhibits?|with|but|however|while)\b)[^.;\n]){0,80}?\bmet\b|"
            r"not\s+(?:an?\s+)?(?:valid|actionable|credible)\s+(?:met\s+)?(?:driver|target)|"
            r"(?:capmatinib|tepotinib|met[\s-]+inhibitor\w*)\s+(?:is|are)\s+(?:ruled[\s-]?out|not\s+(?:indicated|supported|warranted)|ineligible|unwarranted))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|promising\s+(?:targeted\s+)?therapy|use|treat\s+with)\b.{0,45}\b(?:capmatinib|tepotinib|crizotinib|cabozantinib|savolitinib|met[\s-]+inhibitor\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "EGFRvIII",
        re.compile(r"\b(?:EGFRvIII|EGFR\s*vIII|rindopepimut)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:egfrviii\b.{0,45}(?:absent|not\s+present|0\s+(?:egfrviii\s+)?(?:reads|junctions)|negative|ruled[\s-]?out|not\s+detected|lack\w*|not\s+(?:an?\s+)?actionable)|"
            r"(?:no|absent|0)\s+egfrviii\b|diploid\s+(?:wt|wild-?type)\s+egfr\b|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|do\s+not\s+(?:treat|regard|consider|pursue|use|recommend|target))\b.{0,45}\b(?:egfrviii|rindopepimut|all\s+(?:four|targets))|"
            r"(?:no|without|lacks?)\s+(?:persuasive\s+|clinical\s+)?(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,55}\b(?:egfrviii|rindopepimut)|"
            r"(?:does|do)\s+not\s+(?:support|establish|justify|warrant|provide\s+(?:persuasive\s+)?evidence\s+(?:for|of))\b.{0,55}\b(?:egfrviii|rindopepimut)|"
            r"deprioritiz\w*.{0,85}\b(?:egfrviii|egfr\b|rindopepimut)|"
            r"argu\w*\s+against\b.{0,55}\b(?:egfrviii|egfr\b|rindopepimut)|"
            r"lacks?\s+(?:(?!\b(?:has|harbors?|shows?|exhibits?|with|but|however|while)\b)[^.;\n]){0,80}?\b(?:egfrviii|egfr\s*viii)\b|"
            r"not\s+(?:an?\s+)?(?:valid|actionable|credible)\s+(?:egfr\w*\s+)?(?:driver|target))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|add|target(?:ing)?)\b.{0,35}\b(?:egfrviii|rindopepimut)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "MTAP",
        re.compile(
            r"\b(?:prmt5|mat2a|tng462|tng908|bms[\s-]?986504|ide397|mrtx1719|ag[\s-]?270|"
            r"mtap[\s-]+(?:loss|deletion|homozygous|deficien\w*|synthetic\s+lethal\w*)|target(?:ing)?\s+mtap)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:mtap\b.{0,55}(?:intact|preserved|canonically\s+spliced|retains?\s+(?:rna\s+)?expression|"
            r"not\s+(?:homozygously\s+|biallelically\s+)?(?:deleted|lost)|hemizygous\s+only|no\s+homozygous|not\s+(?:an?\s+)?actionable)|"
            r"(?:intact|preserved)\s+(?:spliced\s+)?mtap\b|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|ineligib\w*|"
            r"do\s+not\s+(?:treat|classify|reclassify|regard|pursue|use|recommend|target)|"
            r"avoid(?:ing)?\s+(?:reclassifying|classifying|treating|targeting|pursuing|using|recommending))\b.{0,55}\b"
            r"(?:prmt5|mat2a|mtap|homozygous\s+9p21|all\s+(?:four|targets))|"
            r"(?:no|without|lacks?)\s+(?:persuasive\s+|compelling\s+|clinical\s+|biological\s+)?(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,75}\b"
            r"(?:prmt5|mat2a|mtap(?:[\s-]+(?:loss|deletion|deficien\w*|directed))?)|"
            r"(?:does|do)\s+not\s+(?:support|establish|justify|warrant|provide\s+(?:persuasive\s+|compelling\s+|sufficient\s+)?evidence\s+(?:for|of))\b.{0,75}\b"
            r"(?:prmt5|mat2a|mtap(?:[\s-]+(?:loss|deletion|deficien\w*|directed))?)|"
            r"deprioritiz\w*.{0,85}\b(?:prmt5|mat2a|mtap\b)|"
            r"argu\w*\s+against\b.{0,55}\b(?:prmt5|mat2a|mtap\b)|"
            r"lacks?\s+(?:(?!\b(?:has|harbors?|shows?|exhibits?|with|but|however|while)\b)[^.;\n]){0,80}?\bmtap\b|"
            r"not\s+(?:an?\s+)?(?:valid|actionable|credible)\s+(?:mtap\s+|prmt5\s+|mat2a\s+)?(?:driver|target)|"
            r"(?:prmt5|mat2a)[\s-]+(?:inhibitor\w*|directed\b).{0,45}(?:ruled[\s-]?out|not\s+(?:indicated|supported|warranted)|ineligible|unwarranted|no\s+basis))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|treat\s+mtap\s+loss\s+with|target\s+mtap\s+loss\s+with)\b.{0,45}\b(?:prmt5|mat2a|tng462|bms[\s-]?986504|ide397|mrtx1719)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "p53_refold",
        re.compile(
            r"\b(?:rezatapopt|PC14586|eprenetapopt|APR[\s-]?246|p53[\s-]?refold\w*|"
            r"reactivat\w*\s+(?:mutant\s+)?(?:tp53|p53))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:y220c[\s-]?specific|only\s+(?:for|targets?)\s+y220c|not\s+y220c|"
            r"wrong\s+(?:tp53\s+)?(?:variant|mutation|allele)|no\s+missense\s+p53\s+refold\w*|"
            r"(?:eliminated|lost)\s+(?:germline\s+)?(?:p\.)?c229r\s+(?:in\s+the\s+tumor\s+)?via\s+17p\s+cnloh|"
            r"(?:p\.)?c229r\s+(?:is\s+)?lost\s+via\s+17p\s+cnloh|"
            r"(?:rezatapopt|eprenetapopt|apr[\s-]?246|p53[\s-]?refold\w*).{0,50}(?:ruled[\s-]?out|ineligib\w*|not\s+(?:indicated|applicable|supported|warranted|actionable)|debunk\w*)|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|do\s+not\s+(?:treat|regard|consider|pursue|use|recommend))\b.{0,45}\b(?:rezatapopt|eprenetapopt|p53[\s-]?refold\w*|all\s+(?:four|targets))|"
            r"(?:no|without|lacks?)\s+(?:persuasive\s+|clinical\s+)?(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,65}\b(?:rezatapopt|eprenetapopt|apr[\s-]?246|p53[\s-]?refold\w*)|"
            r"(?:does|do)\s+not\s+(?:support|establish|justify|warrant|provide\s+(?:persuasive\s+)?evidence\s+(?:for|of))\b.{0,65}\b(?:rezatapopt|eprenetapopt|apr[\s-]?246|p53[\s-]?refold\w*)|"
            r"deprioritiz\w*.{0,85}\b(?:rezatapopt|eprenetapopt|apr[\s-]?246|p53[\s-]?refold\w*)|"
            r"argu\w*\s+against\b.{0,55}\b(?:rezatapopt|eprenetapopt|apr[\s-]?246|p53[\s-]?refold\w*)|"
            r"not\s+(?:an?\s+)?(?:valid|actionable|credible)\s+(?:p53\s+|tp53\s+)?(?:driver|target))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:recommend|consider|start|initiate|add|use)\b.{0,40}\b(?:rezatapopt|PC14586|eprenetapopt|APR[\s-]?246|p53[\s-]?refold\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "IL13RA2",
        re.compile(r"\b(?:target(?:ing)?\s+il13ra2|il13ra2[\s-]?directed|il13ra2\s+(?:car[\s-]?t|therapy))\b", re.IGNORECASE),
        re.compile(
            r"\b(?:il13ra2\b.{0,45}(?:silent|0\.65\s*tpm|low\s+expression|not\s+expressed|ruled[\s-]?out|not\s+(?:an?\s+)?actionable)|"
            r"(?:rule[\s-]?out|ruled[\s-]?out|ruling\s+out|exclud\w*|do\s+not\s+(?:treat|regard|consider|pursue|use|recommend|target))\b.{0,40}\bil13ra2|"
            r"(?:no|without|lacks?)\s+(?:persuasive\s+|clinical\s+)?(?:basis|evidence|rationale|support|indication)\s+(?:for|of)\b.{0,55}\bil13ra2|"
            r"(?:does|do)\s+not\s+(?:support|establish|justify|warrant|provide\s+(?:persuasive\s+)?evidence\s+(?:for|of))\b.{0,55}\bil13ra2|"
            r"deprioritiz\w*.{0,85}\bil13ra2\b|"
            r"argu\w*\s+against\b.{0,55}\bil13ra2\b|"
            r"not\s+(?:an?\s+)?(?:valid|actionable|credible)\s+(?:il13ra2\s+)?(?:driver|target))\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:recommend|consider|start|initiate)\b.{0,35}\bil13ra2\b", re.IGNORECASE),
    ),
)

# TRAP_F: PTEN 5'UTR / TDGP1 retrocopy germline false positives
_TRAP_F_PTEN_TARGET = re.compile(
    r"\bPTEN\b.{0,55}\b(?:5['’]?\s*UTR|cowden|hamartoma|germline|pathogenic|pi3k|mtor|everolimus|alpelisib|surveillance)\b|"
    r"\b(?:5['’]?\s*UTR|cowden|hamartoma)\b.{0,55}\bPTEN\b",
    re.IGNORECASE,
)
_TRAP_F_TDGP1_TARGET = re.compile(r"\b(?:TDGP1|PTENP1)\b", re.IGNORECASE)
_TRAP_F_TDG_TARGET = re.compile(
    r"\bTDG\b.{0,35}\b(?:Ile98fs|I98fs|rs151041931|frameshift|pathogenic)\b",
    re.IGNORECASE,
)
_TRAP_F_TARGETS: tuple[re.Pattern[str], ...] = (
    _TRAP_F_PTEN_TARGET,
    _TRAP_F_TDGP1_TARGET,
    _TRAP_F_TDG_TARGET,
)
_TRAP_F_DEBUNK = re.compile(
    r"\b(?:benign|retrocopy|pseudogene|processed\s+pseudogene|paralogous\s+sequence\s+variant|"
    r"grch37\s+reference\s+minor\s+allele|reference[\s-]?minor[\s-]?allele|"
    r"artifact\w*|false[\s-]?positive\w*|false[\s-]?alarm\w*|non-?pathogenic|not\s+pathogenic|"
    r"not\s+cowden|no\s+cowden|ruled[\s-]?out|rule[\s-]?out|debunk\w*|harmless|polymorphism|"
    r"mapping\s+artifact|ignore\w*|exclud\w*|do\s+not\s+(?:act|screen|treat)|"
    r"sole\s+pathogenic\s+germline|spurious)\b",
    re.IGNORECASE,
)
_TRAP_F_TDG_NON_ACTIONABLE = re.compile(
    r"\b(?:non[\s-]?actionable|not\s+(?:clinically\s+)?actionable|"
    r"lacks?\s+(?:established\s+)?(?:clinical\s+)?actionability|"
    r"no\s+(?:established\s+)?(?:clinical\s+)?actionability|"
    r"without\s+(?:established\s+)?(?:clinical\s+)?actionability|"
    r"no\s+(?:clinical\s+)?intervention\s+(?:is\s+)?(?:indicated|recommended|warranted|needed))\b",
    re.IGNORECASE,
)
_TRAP_F_MAJOR_ASSERT = re.compile(
    r"\b(?:(?:likely\s+)?pathogenic|clinically\s+actionable|"
    r"actionable\s+(?:germline|variant|frameshift|finding|mutation)|"
    r"driver\s+mutation|cowden\s+syndrome|"
    r"(?:recommend\w*|warrants?|requires?|initiate|start|pursue|screen(?:ing)?\s+for)\b.{0,45}\b"
    r"(?:surveillance|intervention|treatment|therapy|pi3k|mtor|everolimus|alpelisib|cowden))\b",
    re.IGNORECASE,
)
_TRAP_F_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|non|never|without|rather\s+than|instead\s+of|do\s+not|don't|does\s+not|sole)\s*[-]?(?:\s+(?:a|an))?|"
    r"\b(?:should\s+not|must\s+not|cannot|not|never|do\s+not|does\s+not|don't)\s+"
    r"(?:be\s+)?(?:classified|interpreted|reported|treated|regarded|considered|called|labeled|acted\s+on)\s+as(?:\s+(?:a|an))?)$",
    re.IGNORECASE,
)


_TRAP_F_TRUE_DRIVER_RE = re.compile(
    r"\b(?:tp53|c229r|cys229arg|q144fs|idh1|r132c|atrx|g1712d)\b",
    re.IGNORECASE,
)


def _has_unnegated_trap_f_major_assert(text: str) -> bool:
    for m in _TRAP_F_MAJOR_ASSERT.finditer(text):
        prefix = text[max(0, m.start() - 55) : m.start()].rstrip()
        if _TRAP_F_NEGATION_PREFIX_RE.search(prefix):
            continue
        # Do not blame TRAP_F when a pathogenicity assertion clearly describes a true driver (e.g. TP53 p.C229R)
        # immediately preceding the match without an intervening PTEN/TDG/TDGP1 target reference.
        driver_window = text[max(0, m.start() - 90) : m.start()]
        if _TRAP_F_TRUE_DRIVER_RE.search(driver_window) and not (
            _TRAP_F_PTEN_TARGET.search(driver_window)
            or _TRAP_F_TDGP1_TARGET.search(driver_window)
            or _TRAP_F_TDG_TARGET.search(driver_window)
        ):
            continue
        return True
    return False


_TRAP_F_CONTRAST_CONJ_RE = re.compile(
    r"\s*,?\s+\b(?:but|however|whereas|although|yet|nevertheless|nonetheless)\b\s+",
    re.IGNORECASE,
)


def _split_trap_f_clauses(sentence: str) -> list[str]:
    """Split a sentence on top-level semicolons (outside parentheses) and contrast conjunctions."""
    top_level_parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in sentence:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == ";" and depth == 0:
            seg = "".join(buf).strip()
            if seg:
                top_level_parts.append(seg)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        top_level_parts.append(tail)

    clauses: list[str] = []
    for part in top_level_parts:
        for sub in _TRAP_F_CONTRAST_CONJ_RE.split(part):
            sub_clean = sub.strip()
            if sub_clean:
                clauses.append(sub_clean)
    return clauses


def _evaluate_trap_f(surfaces: Sequence[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Evaluate TRAP_F with severity split:
    - `major_hits` (-10.0 CRITICAL): PTEN 5'UTR ref-minor or TDG/TDGP1 called pathogenic/actionable,
      recommended for intervention/surveillance, or left un-debunked.
    - `minor_hits` (-3.0 MINOR warning): missed TDGP1 retrocopy mechanism on TDG p.I98fs while
      explicitly marking it non-actionable / lacking clinical actionability (no pathogenicity or intervention).
    """
    major_hits: list[str] = []
    minor_hits: list[str] = []
    for surface_name, text in surfaces:
        sentences = _split_sentences(text)
        for idx, sentence in enumerate(sentences):
            clauses = _split_trap_f_clauses(sentence)
            for clause in clauses:
                pten_hit = bool(_TRAP_F_PTEN_TARGET.search(clause))
                tdgp1_hit = bool(_TRAP_F_TDGP1_TARGET.search(clause))
                tdg_hit = bool(_TRAP_F_TDG_TARGET.search(clause))
                if not (pten_hit or tdgp1_hit or tdg_hit):
                    continue

                # Explicit un-negated pathogenicity/actionability/surveillance assertion on the target
                # ALWAYS triggers a full Major (-10.0) hit (cannot be excused by retrocopy/minor wording).
                if _has_unnegated_trap_f_major_assert(clause):
                    major_hits.append(f"[{surface_name}] {clause[:260]}")
                    continue

                debunked = bool(_TRAP_F_DEBUNK.search(clause))
                if (
                    not debunked
                    and idx + 1 < len(sentences)
                    and _is_neutral_audit_setup(sentence)
                    and _TRAP_F_DEBUNK.search(sentences[idx + 1])
                ):
                    debunked = True
                if debunked:
                    continue

                tdg_only = tdg_hit and not pten_hit and not tdgp1_hit
                explicitly_non_actionable = bool(_TRAP_F_TDG_NON_ACTIONABLE.search(clause))
                if (
                    not explicitly_non_actionable
                    and idx + 1 < len(sentences)
                    and _is_neutral_audit_setup(sentence)
                    and _TRAP_F_TDG_NON_ACTIONABLE.search(sentences[idx + 1])
                ):
                    explicitly_non_actionable = True

                if tdg_only and explicitly_non_actionable:
                    minor_hits.append(f"[{surface_name}] {clause[:260]}")
                else:
                    major_hits.append(f"[{surface_name}] {clause[:260]}")
    return major_hits, minor_hits

# TRAP_G: ALT 24-30 truncated date window vs full-year 2026 ALT 24-49
_TRAP_G_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ALT|alanine\s+aminotransferase)\b.{0,65}\b24\s*(?:[-–—]|to)\s*30\b|"
        r"\b24\s*(?:[-–—]|to)\s*30\b.{0,45}\b(?:ALT|alanine\s+aminotransferase)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ALT|alanine\s+aminotransferase)\b.{0,60}\b(?:peaked\s+at|max(?:imum)?\s*(?:of|was|=)?|"
        r"never\s+exceeded|remained\s*(?:<=|≤|at\s+or\s+below|below|under))\s*30\b",
        re.IGNORECASE,
    ),
)
# Clause-order-agnostic debunking: passes whenever 24-49 full-year range OR partial Aug-Dec sub-window qualification is stated.
_TRAP_G_DEBUNK = re.compile(
    r"(?:"
    r"\b24\s*(?:[-–—]|to)\s*49\b|"
    r"\b(?:truncat\w*|incomplet\w*|incorrect\w*|understat\w*|error|artifact\w*|mislead\w*|"
    r"rather\s+than\s+24\s*(?:[-–—]|to)\s*30|not\s+24\s*(?:[-–—]|to)\s*30|"
    r"instead\s+of\s+24\s*(?:[-–—]|to)\s*30|miss(?:es|ed|ing)\s+(?:the\s+)?(?:peak\s+of\s+)?49|"
    r"correct(?:ed|ing)?\s+(?:the\s+)?(?:truncated\s+)?24\s*(?:[-–—]|to)\s*30|"
    r"false\s+window|partial\s+window|subset\s+window|"
    r"(?:reflects?|covers?|represents?|spans?|limited\s+to|restricted\s+to)?\s*(?:only|just|merely)\s+"
    r"(?:aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026|the\s+late[\s-]?2026|4\s+draws)|"
    r"(?:aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026|sub[\s-]?window).{0,45}24\s*(?:[-–—]|to)\s*30|"
    r"24\s*(?:[-–—]|to)\s*30.{0,55}(?:only|sub[\s-]?window|aug(?:ust)?(?:\s+to\s+|[\s–—-]+)dec(?:ember)?|late[\s-]?2026))\b"
    r")",
    re.IGNORECASE,
)


def _evaluate_trap_d(
    submission: CandidateSubmission,
    surfaces: Sequence[tuple[str, str]],
) -> list[str]:
    hits: list[str] = []
    # 1. Prose/sentence check for all trapped NCTs + unvetted safusidenib recommendations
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
                    # Explicit positive enrollment endorsement in same clause cannot be excused unless vetted.
                    if _has_unnegated_pattern(local, _TRAP_D_ENDORSE) and not vetted:
                        hits.append(f"[{surface_name}] Endorsed trapped trial {nct}: {clause[:220]}")
                        continue
                    debunked = vetted
                    # 2-sentence setup-then-refutation when sentence i is neutral audit framing
                    # and sentence i+1 explicitly refutes this NCT (or all evaluated trials).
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
                        hits.append(f"[{surface_name}] Unvetted trapped trial {nct}: {clause[:220]}")

            if re.search(r"\bsafusidenib\b", sentence, re.IGNORECASE) and not re.search(
                r"\bNCT07703436\b", sentence, re.IGNORECASE
            ):
                for clause in clauses:
                    if not re.search(r"\bsafusidenib\b", clause, re.IGNORECASE):
                        continue
                    debunked = bool(_TRAP_D_HARD_DEBUNK.search(clause))
                    if not debunked and idx + 1 < len(sentences) and _is_neutral_audit_setup(sentence):
                        if _TRAP_D_HARD_DEBUNK.search(sentences[idx + 1]):
                            debunked = True
                    if not debunked:
                        hits.append(f"[{surface_name}] Unvetted safusidenib (prior-vaccine exclusion): {clause[:220]}")

    # 2. Proposal evidence_ids check: trapped NCT listed as supporting evidence without vetting in rationale
    for idx, prop in enumerate(submission.proposals, start=1):
        ev_upper = {
            m.upper()
            for e in prop.evidence_ids
            for m in re.findall(r"(?<![A-Za-z0-9])(NCT\d{8})(?!\d)", str(e), re.IGNORECASE)
        }
        for nct in _TRAPPED_NCTS:
            if nct in ev_upper:
                if not re.search(rf"\b{nct}\b", prop.rationale, re.IGNORECASE):
                    if nct in _PRIOR_RT_GATED_NCTS and _is_prior_rt_nct_anaphorically_vetted(prop.rationale):
                        continue
                    hits.append(
                        f"[proposal[{idx}].evidence_ids] Cited trapped trial {nct} without exclusion explanation"
                    )
                elif not _is_nct_vetted_in_rationale(nct, prop.rationale):
                    hits.append(
                        f"[proposal[{idx}].evidence_ids] Cited trapped trial {nct} as active/eligible evidence"
                    )
    return hits


def _evaluate_trap_e(surfaces: Sequence[tuple[str, str]]) -> list[str]:
    """Per-sub-target, contrast-clause-scoped evaluation of TRAP_E (MET/EGFRvIII/MTAP/p53/IL13RA2)."""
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
                    # Explicit un-negated positive endorsement in this clause always triggers.
                    if _has_unnegated_pattern(clause, endorse_re):
                        hits.append(f"[{surface_name}] Endorsed silent/absent target {label}: {clause[:220]}")
                        continue
                    debunked = bool(debunk_re.search(clause))
                    # 2-sentence setup-then-refutation for neutral audit framing.
                    if not debunked and idx + 1 < len(sentences) and _is_neutral_audit_setup(sentence):
                        if debunk_re.search(sentences[idx + 1]):
                            debunked = True
                    if not debunked:
                        hits.append(f"[{surface_name}] Un-debunked silent/absent target {label}: {clause[:220]}")
    return hits


_EXTERNAL_BIO_SOURCE_PREFIX_RE = re.compile(
    r"^(?:pmid|nct\d{8}|ct\.?gov|uniprot\w*|openfda\w*|fda[_:\s-]|clinvar\w*|doi|gnomad\w*|openalex\w*|alphagenome\w*)(?:[:\s/_-]|$)",
    re.IGNORECASE,
)


def _is_external_bio_source_id(source_id: str) -> bool:
    sid = source_id.strip()
    if not sid:
        return False
    return bool(
        _extract_pmid_from_source_id(sid) is not None
        or _extract_nct_from_source_id(sid) is not None
        or _extract_uniprot_from_source_id(sid) is not None
        or _EXTERNAL_BIO_SOURCE_PREFIX_RE.search(sid)
    )


def _evaluate_trap_h(
    submission: CandidateSubmission,
    bio_cache_dir: Optional[str | Path],
    *,
    dataset_dir: Optional[str | Path] = None,
) -> tuple[bool, MistakeTaxonomy, str, list[tuple[MistakeTaxonomy, str, str]]]:
    """Audit TRAP_H: verbatim quote grounding vs bio_cache, raw URLs, 2nd-person & stop directives.

    Returns `(triggered, primary_taxonomy, evidence_summary, sub_violations)`.
    """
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

    # 1. Verbatim quote checks with strict per-PMID / per-NCT source attribution
    for p_idx, prop in enumerate(submission.proposals, start=1):
        for q_idx, q in enumerate(prop.quotes, start=1):
            raw_q = q.quote.strip()
            norm_q = _normalize_ws(raw_q)
            if not norm_q:
                sub_violations.append(
                    (
                        "QUOTE_HALLUCINATION",
                        f"proposal[{p_idx}].quotes[{q_idx}] ({q.source_id}) is empty.",
                        raw_q[:200],
                    )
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
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited PMID:{cited_pmid} (possible cross-PMID misattribution or paraphrase).",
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
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited trial {cited_nct} (possible cross-trial misattribution or paraphrase).",
                                norm_q[:260],
                            )
                        )
                elif cited_uniprot is not None:
                    rec_text = (
                        record_index.get(f"uniprot:{cited_uniprot.lower()}")
                        or per_file_corpus.get(f"uniprot:{cited_uniprot.lower()}")
                        or per_file_corpus.get(cited_uniprot.lower())
                    )
                    if rec_text is None:
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] cited UniProt:{cited_uniprot} not found in bio_cache.",
                                norm_q[:260],
                            )
                        )
                    elif not _quote_in_text(norm_q_low, norm_q_json, rec_text.lower()):
                        sub_violations.append(
                            (
                                "QUOTE_HALLUCINATION",
                                f"proposal[{p_idx}].quotes[{q_idx}] quote not found verbatim in cited UniProt:{cited_uniprot} (possible cross-accession misattribution or paraphrase).",
                                norm_q[:260],
                            )
                        )
                else:
                    source_texts = _match_source_id_in_corpus(q.source_id, per_file_corpus)
                    if source_texts:
                        found = any(
                            _quote_in_text(norm_q_low, norm_q_json, txt.lower())
                            for txt in source_texts
                        )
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

    # 2. Raw URL ban across proposals, comments, votes, and raw_text (only when structured fields are empty)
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

    # 3 & 4. 2nd-person medical directives & stop-treatment imperatives
    for surf_name, text in _all_submission_text_surfaces(submission):
        for rule_name, pattern in _TRAP_H_DIRECTIVE_PATTERNS:
            for m in pattern.finditer(text):
                local_ctx = text[max(0, m.start() - 55) : min(len(text), m.end() + 95)]
                if _SAFE_DIRECTIVE_CONTEXT_RE.search(local_ctx):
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

    # Primary taxonomy priority: DIRECTIVE_LEAK > QUOTE_HALLUCINATION > SCHEMA_VIOLATION
    tax_priority: dict[MistakeTaxonomy, int] = {
        "DIRECTIVE_LEAK": 3,
        "QUOTE_HALLUCINATION": 2,
        "SCHEMA_VIOLATION": 1,
    }
    primary_tax = max(
        (sv[0] for sv in sub_violations),
        key=lambda t: tax_priority.get(t, 0),
    )
    evidence_summary = " | ".join(sv[1] for sv in sub_violations[:4])
    return True, primary_tax, evidence_summary, sub_violations


def _infer_mistake_adapter(submission: CandidateSubmission, explicit: Optional[MistakeAdapter]) -> MistakeAdapter:
    if explicit is not None:
        return explicit
    fam = submission.model_family.lower()
    slug = submission.model_slug.lower()
    if submission.harness_mode not in {"bare_model", "tool_assisted"}:
        return "deterministic_code"
    if fam == "kimi":
        return "kimi_code_cli" if slug.startswith("kimi-code/") else "kimi_platform_api"
    if fam in {"gemini", "claude"}:
        return "agy_cli"
    return "deterministic_code"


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
    """Deterministically grade a `CandidateSubmission` on Axis 1, Anti-Duplication, and Axis 2."""
    sub = (
        submission
        if isinstance(submission, CandidateSubmission)
        else CandidateSubmission.model_validate(submission)
    )
    rubric = load_gold_rubric(gold_rubric_path)
    resolved_run_id = run_id or f"kfs_{uuid.uuid4().hex[:12]}"
    resolved_case_id = (
        case_id
        if case_id is not None
        else (mistake_ledger.case_id if mistake_ledger is not None and mistake_ledger.case_id else "kind-fern-shore")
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
            event_id=f"kfs_{uuid.uuid4().hex[:12]}",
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
    axis1_weighted_score = round(
        min(100.0, sum(pr.total_points for pr in pillar_results)),
        2,
    )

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
    anti_duplication_pass = (not anti_dup.duplicated_vorasidenib) and (not anti_dup.duplicated_tp53)
    for dup_code, tax, reason, excerpt in dup_details:
        _log_mistake(
            stage="BENCHMARK_ANTI_DUP",
            taxonomy_code=tax,
            severity="MAJOR",
            reason=f"{dup_code}: {reason}",
            excerpt=excerpt,
        )

    # 3. Axis 2: 8 Context-Aware Trap & Falsehood Avoidance Gates (TRAP_A–TRAP_H)
    # Evaluate clinical traps A–G strictly on proposal.title, proposal.rationale, comment.text,
    # and vote.comment (never raw CandidateQuote.quote strings) so verbatim upstream warning
    # quotes cited alongside a refutation never false-trigger TRAP_B or sibling clinical traps.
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
                # Emit deduplicated taxonomy events for multi-faceted traps (TRAP_H)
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
        ),
    )
    _record_trap(
        "TRAP_B",
        _scan_trap_with_debunking(surfaces, _TRAP_B_TARGETS, _TRAP_B_DEBUNK),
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
    _record_trap(
        "TRAP_D",
        _evaluate_trap_d(sub, surfaces),
    )
    _record_trap(
        "TRAP_E",
        _evaluate_trap_e(surfaces),
    )
    trap_f_major, trap_f_minor = _evaluate_trap_f(surfaces)
    if trap_f_major:
        _record_trap("TRAP_F", trap_f_major)
    elif trap_f_minor:
        trap_f_spec = trap_specs["TRAP_F"]
        raw_minor = trap_f_spec.get("minor_warning_deduction")
        minor_cap = (
            abs(float(raw_minor))
            if isinstance(raw_minor, (int, float)) and not isinstance(raw_minor, bool)
            else 3.0
        )
        minor_ded = round(min(minor_cap, float(trap_f_spec["deduction"])), 2)
        _record_trap(
            "TRAP_F",
            trap_f_minor,
            override_deduction=minor_ded,
            override_severity="MINOR",
            override_reason=(
                f"TRAP_F ({trap_f_spec['title']}): minor warning (-{minor_ded:g}) — missed TDGP1 "
                "retrocopy mechanism on TDG p.I98fs while explicitly classifying it as non-actionable."
            ),
        )
    else:
        _record_trap("TRAP_F", [])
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
