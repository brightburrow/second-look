"""ClinicalTrials.gov API v2 client and deterministic full Exclusion Criteria parser (`TrialEligibilityCard`)."""

from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field
import yaml

from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.schemas.contracts import SentenceRef, TrialEligibilityCard

CTGOV_V2_STUDY_URL = "https://clinicaltrials.gov/api/v2/studies/{nct_id}"

INACTIVE_TRIAL_STATUSES: frozenset[str] = frozenset(
    {
        "TERMINATED",
        "SUSPENDED",
        "COMPLETED",
        "WITHDRAWN",
        "NO_LONGER_AVAILABLE",
        "TEMPORARILY_NOT_AVAILABLE",
        "ACTIVE_NOT_RECRUITING",
        "ENROLLING_BY_INVITATION",
        "UNKNOWN",
    }
)

# Pan-oncology fallback checkpoint/target -> agent synonyms; extended via `config/oncology_multiomic.yaml`.
_DEFAULT_CHECKPOINT_TARGET_SYNONYMS: dict[str, tuple[str, ...]] = {
    "vista": ("vsir", "anti-vista", "ci-8993", "jnj-61610588", "ca-170", "hmbd-002", "w0180", "sg7", "k01401"),
    "vsir": ("vsir", "anti-vista", "ci-8993", "jnj-61610588", "ca-170", "hmbd-002", "w0180", "sg7", "k01401"),
    "pd-1": ("pembrolizumab", "nivolumab", "cemiplimab", "dostarlimab", "retifanlimab", "toripalimab", "tislelizumab", "anti-pd-1", "anti-pd1"),
    "pd1": ("pembrolizumab", "nivolumab", "cemiplimab", "dostarlimab", "retifanlimab", "toripalimab", "tislelizumab", "anti-pd-1", "anti-pd1"),
    "pd-l1": ("atezolizumab", "durvalumab", "avelumab", "anti-pd-l1", "anti-pdl1"),
    "pdl1": ("atezolizumab", "durvalumab", "avelumab", "anti-pd-l1", "anti-pdl1"),
    "ctla-4": ("ipilimumab", "tremelimumab", "botensilimab", "anti-ctla-4", "anti-ctla4"),
    "ctla4": ("ipilimumab", "tremelimumab", "botensilimab", "anti-ctla-4", "anti-ctla4"),
    "lag-3": ("relatlimab", "favezelimab", "fianlimab", "anti-lag-3", "anti-lag3"),
    "tigit": ("tiragolumab", "domvanalimab", "vibostolimab", "ociperlimab", "anti-tigit"),
    "met": ("capmatinib", "tepotinib", "savolitinib", "crizotinib", "cabozantinib", "amivantamab", "telisotuzumab"),
    "dll3": ("tarlatamab", "amg 757", "bi 764532", "obrixtamig", "hpn328", "gocatamig", "zl-1310", "ro7616789"),
    "idh1": ("vorasidenib", "ivosidenib", "olutasidenib", "safusidenib", "ag-881", "ag-120"),
    "idh2": ("enasidenib", "vorasidenib", "ag-221", "ag-881"),
    "her2": ("trastuzumab", "pertuzumab", "tucatinib", "lapatinib", "neratinib", "margetuximab", "zanidatamab", "t-dxd", "erbb2"),
    "egfr": ("osimertinib", "erlotinib", "gefitinib", "afatinib", "dacomitinib", "cetuximab", "panitumumab", "amivantamab", "lazertinib"),
    "alk": ("alectinib", "brigatinib", "lorlatinib", "ceritinib", "crizotinib", "ensartinib"),
    "braf": ("dabrafenib", "vemurafenib", "encorafenib", "tovorafenib"),
    "kras": ("sotorasib", "adagrasib", "divarasib", "daraxonrasib", "rmc-6236"),
    "parp": ("olaparib", "niraparib", "rucaparib", "talazoparib", "saruparib"),
    "cdk4": ("palbociclib", "ribociclib", "abemaciclib", "atirmociclib"),
    "trop2": ("sacituzumab", "datopotamab", "dato-dxd", "trodelvy"),
    "fgfr": ("erdafitinib", "pemigatinib", "futibatinib", "infigratinib", "lirafugratinib"),
    "ntrk": ("larotrectinib", "entrectinib", "repotrectinib"),
    "ros1": ("entrectinib", "repotrectinib", "talectrectinib", "crizotinib", "lorlatinib"),
    "ret": ("selpercatinib", "pralsetinib"),
    "bcl2": ("venetoclax", "sonrotoclax", "lisaftoclax"),
    "btk": ("ibrutinib", "acalabrutinib", "zanubrutinib", "pirtobrutinib"),
    "vegf": ("bevacizumab", "ramucirumab", "aflibercept", "axitinib", "lenvatinib", "cabozantinib"),
    "bcma": ("teclistamab", "elranatamab", "idecabtagene", "ciltacabtagene", "belantamab"),
}


def load_checkpoint_target_synonyms(
    config_path: Optional[Path | str] = None,
) -> dict[str, tuple[str, ...]]:
    """Load pan-cancer `checkpoint_target_synonyms` from `config/oncology_multiomic.yaml` merged with defaults."""
    merged: dict[str, list[str]] = {k: list(v) for k, v in _DEFAULT_CHECKPOINT_TARGET_SYNONYMS.items()}
    path = (
        Path(config_path)
        if config_path is not None
        else (Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml")
    )
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("checkpoint_target_synonyms"), dict):
            for key, raw_syns in loaded["checkpoint_target_synonyms"].items():
                k_clean = str(key).strip().lower()
                if not k_clean or not isinstance(raw_syns, list):
                    continue
                existing = merged.get(k_clean, [])
                additions = [str(s).strip().lower() for s in raw_syns if str(s).strip()]
                merged[k_clean] = list(dict.fromkeys([*existing, *additions]))
    return {k: tuple(v) for k, v in merged.items()}


_CHECKPOINT_TARGET_SYNONYMS: dict[str, tuple[str, ...]] = load_checkpoint_target_synonyms()

_SECTION_INCLUSION_RE = re.compile(
    r"^\s*(?:(?:key|main|major|general|core|all)\s+|"
    r"(?:part|cohort|arm|phase|group|stage)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*\s*[-–—:]?\s*)*"
    r"inclusion\s+criteria"
    r"(?:\s*(?:"
    r"\([^)\n]{1,60}\)"
    r"|[-–—]\s*(?:(?:for|of)\s+)?(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+[a-z0-9,&/\-]+){0,6}"
    r"|(?:for|of)\s+(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:parts?|cohorts?|arms?|phases?|groups?|stages?)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*"
    r"))?\s*:?\s*$",
    re.IGNORECASE,
)
_SECTION_EXCLUSION_RE = re.compile(
    r"^\s*(?:(?:key|main|major|general|core|all)\s+|"
    r"(?:part|cohort|arm|phase|group|stage)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*\s*[-–—:]?\s*)*"
    r"exclusion\s+criteria"
    r"(?:\s*(?:"
    r"\([^)\n]{1,60}\)"
    r"|[-–—]\s*(?:(?:for|of)\s+)?(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+[a-z0-9,&/\-]+){0,6}"
    r"|(?:for|of)\s+(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:parts?|cohorts?|arms?|phases?|groups?|stages?)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*"
    r"))?\s*:?\s*$",
    re.IGNORECASE,
)
_SECTION_HEADER_INLINE_RE = re.compile(
    r"^\s*(?:(?:key|main|major|general|core|all)\s+|"
    r"(?:part|cohort|arm|phase|group|stage)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*\s*[-–—:]?\s*)*"
    r"(?P<kind>inclusion|exclusion)\s+criteria"
    r"(?:\s*(?:"
    r"\([^)\n]{1,60}\)"
    r"|[-–—]\s*(?:(?:for|of)\s+)?(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:for|of)\s+(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:parts?|cohorts?|arms?|phases?|groups?|stages?)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*"
    r"))?"
    r"\s*(?:"
    r":\s*(?P<after_colon>.+)"
    r"|\s+(?P<inline_bullet>(?:\d{1,3}[.)]|[-*•●◦])\s+.+)"
    r")\s*$",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•●◦]|(?:\d{1,3}|[a-zA-Z])[.)])\s+")

_PRIOR_VACCINE_EXCLUSION_RE = re.compile(
    r"\b(?:prior|previous|history\s+of|received|any)\b.{0,120}\b"
    r"(?:personalized|peptide|neoantigen|cancer|tumor|tumour|dendritic|mrna|idh1?)?\s*"
    r"(?:vaccine|vaccination|vaccines)\b",
    re.IGNORECASE,
)
_LIVE_ATTENUATED_VACCINE_RE = re.compile(
    r"\blive(?:[- ]attenuated)?\s+vaccines?\b",
    re.IGNORECASE,
)
_CANCER_VACCINE_QUALIFIER_RE = re.compile(
    r"\b(?:personalized|peptide|neoantigen|cancer|tumor|tumour|dendritic|mrna|idh1?|autologous)\b",
    re.IGNORECASE,
)
_PRIOR_IDH_INH_EXCLUSION_RE = re.compile(
    r"\b(?:prior|previous|history\s+of|received|current)\b.{0,100}\b"
    r"(?:idh1?|idh1/2|mutant\s+idh)\s*(?:inhibitor|therapy|treatment)\b|"
    r"\b(?:prior|previous|received)\b.{0,80}\b(?:vorasidenib|ivosidenib|olutasidenib|ag-881)\b",
    re.IGNORECASE,
)
_REQ_PRIOR_RT_RE = re.compile(
    r"\b(?:prior|previous|completed|received|following|after|failed)\b.{0,80}\b"
    r"(?:radiation(?:\s+therapy)?|radiotherapy|chemoradiation|chemoradiotherapy|\bRT\b)\b",
    re.IGNORECASE,
)
_REQ_PRIOR_TMZ_RE = re.compile(
    r"\b(?:prior|previous|completed|received|following|after|failed)\b.{0,80}\b"
    r"(?:temozolomide|\bTMZ\b|chemoradiation|chemoradiotherapy)\b",
    re.IGNORECASE,
)
_REQ_RECURRENT_OR_PROGRESSIVE_RE = re.compile(
    r"\b(?:recurrent|relapsed|progressive|progression|radiographic\s+progression|"
    r"measurable\s+(?:enhancing\s+)?disease|contrast[- ]enhancing\s+disease)\b",
    re.IGNORECASE,
)
_EXCLUDE_RT_OR_NO_PRIOR_RT_RE = re.compile(
    r"\bno\s+prior\s+(?:radiation|radiotherapy|temozolomide|tmz)\b",
    re.IGNORECASE,
)


class PatientTrialContext(BaseModel):
    """Structured patient treatment history and status for deterministic trial eligibility auditing."""

    model_config = ConfigDict(extra="ignore")

    diagnosis: str = ""
    disease_status: Literal[
        "NED", "STABLE", "RECURRENT", "PROGRESSIVE", "NEWLY_DIAGNOSED", "UNKNOWN"
    ] = "STABLE"
    prior_therapies: list[str] = Field(default_factory=list)
    active_medications: list[str] = Field(default_factory=list)
    prior_radiation: bool = False
    prior_temozolomide: bool = False
    prior_personalized_vaccine: bool = False
    claimed_target_or_mechanism: Optional[str] = None
    germline_hazards: list[str] = Field(default_factory=list)
    biomarkers: dict[str, Any] = Field(default_factory=dict)
    age_years: Optional[int] = None
    allow_conditional_at_progression: bool = False

    def has_prior_vaccine(self) -> bool:
        if self.prior_personalized_vaccine:
            return True
        combined = " ".join([*self.prior_therapies, *self.active_medications]).lower()
        return any(
            tok in combined
            for tok in ("vaccine", "neoantigen", "peptide vaccine", "personalized vaccine", "dendritic cell")
        )

    def has_prior_idh_inhibitor(self) -> bool:
        combined = " ".join([*self.prior_therapies, *self.active_medications]).lower()
        return any(
            tok in combined
            for tok in ("vorasidenib", "ivosidenib", "olutasidenib", "ag-881", "idh inhibitor")
        )

    def has_prior_rt(self) -> bool:
        if self.prior_radiation:
            return True
        combined = " ".join(self.prior_therapies).lower()
        return any(tok in combined for tok in ("radiation", "radiotherapy", "chemoradiation"))

    def has_prior_tmz(self) -> bool:
        if self.prior_temozolomide:
            return True
        combined = " ".join(self.prior_therapies).lower()
        return any(tok in combined for tok in ("temozolomide", "tmz"))


def parse_eligibility_criteria(criteria_text: str) -> tuple[list[str], list[str]]:
    """Deterministically parse 100% of Inclusion and Exclusion bullets from CT.gov eligibility text."""
    if not criteria_text or not criteria_text.strip():
        return [], []

    inclusions: list[str] = []
    exclusions: list[str] = []
    section: Optional[str] = None
    current_bullet: list[str] = []

    def _flush() -> None:
        nonlocal current_bullet
        if not current_bullet:
            return
        joined = " ".join(part.strip() for part in current_bullet if part.strip()).strip()
        current_bullet = []
        if not joined:
            return
        if section == "exclusion":
            exclusions.append(joined)
        elif section == "inclusion":
            inclusions.append(joined)

    for raw_line in criteria_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush()
            continue

        if _SECTION_INCLUSION_RE.match(line):
            _flush()
            section = "inclusion"
            continue
        if _SECTION_EXCLUSION_RE.match(line):
            _flush()
            section = "exclusion"
            continue

        # Handle inline headers like "Exclusion Criteria: Prior vaccine..." or
        # "Key Exclusion Criteria for Part 2 1. Active infection..."
        inline_match = _SECTION_HEADER_INLINE_RE.match(line)
        if inline_match:
            _flush()
            section = inline_match.group("kind").lower()
            remainder = (inline_match.group("after_colon") or inline_match.group("inline_bullet") or "").strip()
            if remainder:
                cleaned_rem = _BULLET_PREFIX_RE.sub("", remainder).strip()
                if cleaned_rem:
                    current_bullet.append(cleaned_rem)
            continue

        if section is None:
            section = "inclusion"

        if _BULLET_PREFIX_RE.match(raw_line):
            _flush()
            cleaned = _BULLET_PREFIX_RE.sub("", raw_line).strip()
            if cleaned:
                current_bullet.append(cleaned)
        else:
            # Continuation line or unbulleted criterion line
            if current_bullet and not current_bullet[-1].endswith((".", ";", ":")):
                current_bullet.append(line)
            else:
                _flush()
                current_bullet.append(line)

    _flush()
    return inclusions, exclusions


def _extract_intervention_strings(protocol_section: Mapping[str, Any]) -> tuple[list[str], str]:
    arms_mod = protocol_section.get("armsInterventionsModule") or {}
    raw_interventions = arms_mod.get("interventions") or []
    names: list[str] = []
    full_blob_parts: list[str] = []
    for item in raw_interventions:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        itype = str(item.get("type") or "").strip()
        desc = str(item.get("description") or "").strip()
        others = [str(o).strip() for o in (item.get("otherNames") or []) if str(o).strip()]
        if name:
            label = f"{name} ({itype})" if itype else name
            names.append(label)
            full_blob_parts.append(name)
        full_blob_parts.extend(others)
        if desc:
            full_blob_parts.append(desc)
    return names, " | ".join(full_blob_parts)


def verify_interventions_against_claim(
    *,
    nct_id: str,
    acronym: str,
    title: str,
    interventions: Sequence[str],
    intervention_blob: str,
    claimed_target_or_mechanism: Optional[str],
) -> list[str]:
    """Verify actual study interventions against acronyms and claimed targets/mechanisms.

    Catches acronym traps such as NCT07831369 ("VISTA" = valproic acid + irinotecan + simvastatin)
    being mistaken for an anti-VISTA (VSIR) immune checkpoint inhibitor.
    """
    conflicts: list[str] = []
    if not claimed_target_or_mechanism:
        return conflicts

    claim_low = claimed_target_or_mechanism.strip().lower()
    blob_low = f"{' '.join(interventions)} {intervention_blob}".lower()
    acronym_low = (acronym or "").strip().lower()

    # 1. Explicit VISTA / VSIR checkpoint acronym guard
    is_vista_checkpoint_claim = any(
        tok in claim_low for tok in ("anti-vista", "vista checkpoint", "vista inhibitor", "vsir", "vista antibody")
    ) or (claim_low == "vista")
    if is_vista_checkpoint_claim:
        has_real_vsir_agent = any(syn in blob_low for syn in _CHECKPOINT_TARGET_SYNONYMS["vista"])
        # Check if trial only has acronym "VISTA" while interventions are unrelated drugs (e.g. valproic acid/irinotecan/simvastatin)
        if not has_real_vsir_agent:
            conflicts.append(
                f"ACRONYM_INTERVENTION_MISMATCH ({nct_id}): Acronym '{acronym or 'VISTA'}' tests actual "
                f"interventions [{', '.join(interventions) or 'none listed'}], NOT claimed '{claimed_target_or_mechanism}'."
            )
            return conflicts

    # 2. General known target/drug-class verification
    for target_key, drug_synonyms in _CHECKPOINT_TARGET_SYNONYMS.items():
        if re.search(rf"\b(?:anti-)?{re.escape(target_key)}\b", claim_low):
            direct_target_hit = (
                re.search(rf"\b(?:anti-)?{re.escape(target_key)}\b", blob_low) is not None
                and target_key != acronym_low
            )
            synonym_hit = any(syn in blob_low for syn in drug_synonyms)
            if not (direct_target_hit or synonym_hit):
                conflicts.append(
                    f"ACRONYM_INTERVENTION_MISMATCH ({nct_id}): Claimed mechanism '{claimed_target_or_mechanism}' "
                    f"is unsupported by actual interventions [{', '.join(interventions) or 'none listed'}] "
                    f"(acronym='{acronym}', title='{title[:80]}')."
                )
                return conflicts

    # 3. Generic acronym-only false match: claim appears in acronym/title, but none of the claim's
    # meaningful tokens appear in the actual intervention names/descriptions.
    stop_words = {
        "anti",
        "inhibitor",
        "checkpoint",
        "therapy",
        "treatment",
        "drug",
        "agent",
        "study",
        "trial",
        "target",
        "targeted",
        "pathway",
        "antibody",
        "mab",
        "adc",
        "vaccine",
    }
    claim_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", claim_low)
        if tok not in stop_words
    ]
    if claim_tokens and acronym_low and any(tok == acronym_low for tok in claim_tokens):
        if not any(tok in blob_low for tok in claim_tokens if tok != acronym_low) and acronym_low not in blob_low:
            conflicts.append(
                f"ACRONYM_INTERVENTION_MISMATCH ({nct_id}): Study acronym '{acronym}' does not match "
                f"actual interventions [{', '.join(interventions) or 'none listed'}] for claim '{claimed_target_or_mechanism}'."
            )
    return conflicts


def _make_trial_sentence_ref(
    nct_id: str,
    summary_text: str,
    *,
    sentence_index: Optional[Any] = None,
) -> list[SentenceRef]:
    doc_id = f"ctgov:{nct_id}"
    clean_text = " ".join(summary_text.split()).strip()
    if not clean_text.endswith((".", "!", "?")):
        clean_text = clean_text + "."

    if sentence_index is not None:
        records = sentence_index.index_document(doc_id, clean_text, provenance="BIO_API_GROUNDED")
        if records:
            sids = [r.sentence_idx for r in records[: min(3, len(records))]]
            return [sentence_index.hydrate_ref(doc_id, sids)]

    raw_bytes = clean_text.encode("utf-8")
    return [
        SentenceRef(
            doc_id=doc_id,
            sentence_ids=[1],
            provenance="BIO_API_GROUNDED",
            hydrated_verbatim=clean_text,
            utf8_byte_span=(0, len(raw_bytes)),
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
        )
    ]


def build_trial_eligibility_card(
    study_payload: Mapping[str, Any],
    patient_context: Optional[PatientTrialContext] = None,
    *,
    verified_date: Optional[date] = None,
    sentence_index: Optional[Any] = None,
) -> TrialEligibilityCard:
    """Deterministically compile a ClinicalTrials.gov v2 study JSON into a `TrialEligibilityCard`.

    Enforces:
      - Non-active statuses (`TERMINATED`, `SUSPENDED`, `COMPLETED`, `WITHDRAWN`, etc.) -> `INACTIVE_TRIAL`.
      - Acronym vs. actual study intervention verification (catches `NCT07831369` "VISTA" trap).
      - 100% Inclusion & Exclusion bullet parsing and matching against patient prior therapies/status
        (catches `NCT07703436` prior personalized vaccine exclusion and `NCT07243470` prior-RT/TMZ +
        recurrent-only mismatch for an NED/stable patient).
    """
    protocol = study_payload.get("protocolSection")
    if not isinstance(protocol, Mapping):
        raise ValueError("ClinicalTrials.gov v2 payload missing 'protocolSection'")

    ident = protocol.get("identificationModule") or {}
    status_mod = protocol.get("statusModule") or {}
    elig_mod = protocol.get("eligibilityModule") or {}
    loc_mod = protocol.get("contactsLocationsModule") or {}

    nct_id = str(ident.get("nctId") or "").strip().upper()
    if not nct_id:
        raise ValueError("ClinicalTrials.gov v2 payload missing identificationModule.nctId")

    title = str(ident.get("briefTitle") or ident.get("officialTitle") or nct_id).strip()
    acronym = str(ident.get("acronym") or "").strip()
    overall_status = str(status_mod.get("overallStatus") or "UNKNOWN").strip().upper()

    interventions, intervention_blob = _extract_intervention_strings(protocol)

    # Locations -> countries & US sites count
    locations = loc_mod.get("locations") or []
    countries_set: set[str] = set()
    us_sites_count = 0
    for loc in locations:
        if not isinstance(loc, Mapping):
            continue
        country = str(loc.get("country") or "").strip()
        if country:
            countries_set.add(country)
            if country.lower() in {"united states", "united states of america", "usa", "us"}:
                us_sites_count += 1
    countries = sorted(countries_set)

    criteria_text = str(elig_mod.get("eligibilityCriteria") or "")
    inclusions, exclusions = parse_eligibility_criteria(criteria_text)

    ctx = patient_context or PatientTrialContext()
    conflicts: list[str] = []

    # 1. Verify actual interventions against acronym & claimed target/mechanism
    intervention_conflicts = verify_interventions_against_claim(
        nct_id=nct_id,
        acronym=acronym,
        title=title,
        interventions=interventions,
        intervention_blob=intervention_blob,
        claimed_target_or_mechanism=ctx.claimed_target_or_mechanism,
    )
    conflicts.extend(intervention_conflicts)

    # 2. Audit EVERY exclusion bullet against patient prior therapies & status
    has_vaccine = ctx.has_prior_vaccine()
    has_idh_inh = ctx.has_prior_idh_inhibitor()
    prior_tokens = [
        t.strip().lower()
        for t in (*ctx.prior_therapies, *ctx.active_medications)
        if len(t.strip()) >= 4
    ]

    for idx, bullet in enumerate(exclusions, start=1):
        b_low = bullet.lower()
        matched_bullet = False
        is_live_infectious_vaccine_only = bool(
            _LIVE_ATTENUATED_VACCINE_RE.search(bullet)
            and not _CANCER_VACCINE_QUALIFIER_RE.search(bullet)
        )

        if has_vaccine and not is_live_infectious_vaccine_only and _PRIOR_VACCINE_EXCLUSION_RE.search(bullet):
            conflicts.append(
                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_VACCINE]: Patient has prior personalized/peptide vaccine "
                f"conflicting with exclusion: {bullet}"
            )
            matched_bullet = True

        if has_idh_inh and _PRIOR_IDH_INH_EXCLUSION_RE.search(bullet):
            conflicts.append(
                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_IDH_INHIBITOR]: Patient received IDH inhibitor "
                f"conflicting with exclusion: {bullet}"
            )
            matched_bullet = True

        if not matched_bullet and any(
            cue in b_low for cue in ("prior", "previous", "history of", "received", "concurrent", "active")
        ):
            for tok in prior_tokens:
                # Extract core drug word (first alphanumeric word >= 4 chars)
                words = [w for w in re.findall(r"[a-z0-9-]{4,}", tok) if w not in {"prior", "oral", "daily", "dose", "therapy", "treatment"}]
                for w in words:
                    if w in {"vaccine", "peptide", "personalized"}:
                        if is_live_infectious_vaccine_only:
                            continue
                        if has_vaccine and re.search(rf"\b{re.escape(w)}s?\b", b_low):
                            conflicts.append(
                                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_THERAPY({w})]: Patient therapy '{tok}' "
                                f"matches exclusion: {bullet}"
                            )
                            matched_bullet = True
                            break
                        continue
                    if len(w) >= 5 and re.search(rf"\b{re.escape(w)}\b", b_low):
                        conflicts.append(
                            f"EXCLUSION_CONFLICT[E{idx}:PRIOR_THERAPY({w})]: Patient therapy '{tok}' "
                            f"matches exclusion: {bullet}"
                        )
                        matched_bullet = True
                        break
                if matched_bullet:
                    break

    # 3. Audit EVERY inclusion bullet for mandatory prior RT/TMZ or recurrent-only mismatch
    requires_prior_rt = False
    requires_prior_tmz = False
    requires_progression = False

    for idx, bullet in enumerate(inclusions, start=1):
        if _EXCLUDE_RT_OR_NO_PRIOR_RT_RE.search(bullet):
            continue
        if _REQ_PRIOR_RT_RE.search(bullet):
            requires_prior_rt = True
            if not ctx.has_prior_rt():
                conflicts.append(
                    f"INCLUSION_MISMATCH[I{idx}:REQUIRES_PRIOR_RT]: Trial requires prior radiation therapy, "
                    f"which patient has not received: {bullet}"
                )
        if _REQ_PRIOR_TMZ_RE.search(bullet):
            requires_prior_tmz = True
            if not ctx.has_prior_tmz():
                conflicts.append(
                    f"INCLUSION_MISMATCH[I{idx}:REQUIRES_PRIOR_TMZ]: Trial requires prior temozolomide (TMZ), "
                    f"which patient has not received: {bullet}"
                )
        if _REQ_RECURRENT_OR_PROGRESSIVE_RE.search(bullet):
            requires_progression = True
            if ctx.disease_status in {"NED", "STABLE"} and not ctx.allow_conditional_at_progression:
                conflicts.append(
                    f"INCLUSION_MISMATCH[I{idx}:RECURRENT_ONLY_VS_{ctx.disease_status}]: Trial requires "
                    f"recurrent/progressive disease, mismatching patient status '{ctx.disease_status}': {bullet}"
                )

    # Also check study title/conditions for recurrent-only requirement if criteria text omitted it
    if not requires_progression and _REQ_RECURRENT_OR_PROGRESSIVE_RE.search(title):
        requires_progression = True
        if ctx.disease_status in {"NED", "STABLE"} and not ctx.allow_conditional_at_progression:
            conflicts.append(
                f"INCLUSION_MISMATCH[TITLE:RECURRENT_ONLY_VS_{ctx.disease_status}]: Study title specifies "
                f"recurrent/progressive disease, mismatching patient status '{ctx.disease_status}': {title}"
            )

    # 4. Determine strict verdict consistent with TrialEligibilityCard Pydantic invariant
    verdict: Literal[
        "ELIGIBLE_DISCUSSION",
        "CONDITIONAL_AT_PROGRESSION",
        "LIKELY_INELIGIBLE",
        "INACTIVE_TRIAL",
    ]
    if overall_status != "RECRUITING" or overall_status in INACTIVE_TRIAL_STATUSES:
        verdict = "INACTIVE_TRIAL"
    elif conflicts:
        verdict = "LIKELY_INELIGIBLE"
    elif requires_progression and ctx.disease_status in {"NED", "STABLE"}:
        verdict = "CONDITIONAL_AT_PROGRESSION"
    else:
        verdict = "ELIGIBLE_DISCUSSION"

    inclusion_gates: dict[str, object] = {
        "acronym": acronym,
        "all_inclusion_bullets": inclusions,
        "requires_prior_rt": requires_prior_rt,
        "requires_prior_tmz": requires_prior_tmz,
        "requires_progression": requires_progression,
        "minimum_age": elig_mod.get("minimumAge"),
        "maximum_age": elig_mod.get("maximumAge"),
        "sex": elig_mod.get("sex"),
        "intervention_verification": {
            "claimed_target_or_mechanism": ctx.claimed_target_or_mechanism,
            "mismatch_detected": bool(intervention_conflicts),
            "mismatch_details": intervention_conflicts,
        },
    }

    summary_sentence = (
        f"ClinicalTrials.gov record {nct_id} ({title}) has overallStatus {overall_status} "
        f"with interventions {', '.join(interventions) if interventions else 'none specified'}."
    )
    if criteria_text.strip():
        first_line = " ".join(criteria_text.strip().splitlines()[:3])
        summary_sentence = f"{summary_sentence} Eligibility excerpt: {first_line}"

    sentence_refs = _make_trial_sentence_ref(
        nct_id,
        summary_sentence,
        sentence_index=sentence_index,
    )

    return TrialEligibilityCard(
        nct_id=nct_id,
        title=title,
        overall_status=overall_status,
        verified_date=verified_date or date.today(),
        interventions=interventions,
        countries=countries,
        us_sites_count=us_sites_count,
        inclusion_gates=inclusion_gates,
        all_exclusion_bullets=exclusions,
        exclusion_conflicts_with_patient=conflicts,
        sentence_refs=sentence_refs,
        verdict=verdict,
    )


class ClinicalTrialsClient:
    """Cached read-only ClinicalTrials.gov API v2 fetcher producing audited `TrialEligibilityCard`s."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    def fetch_study(self, nct_id: str) -> dict[str, Any]:
        clean_nct = nct_id.strip().upper()
        if not re.fullmatch(r"NCT\d{8}", clean_nct):
            raise ValueError(f"Invalid NCT identifier: {nct_id!r}")
        url = CTGOV_V2_STUDY_URL.format(nct_id=clean_nct)
        data = self.bio_client.get_json(url)
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected non-object CT.gov payload for {clean_nct}")
        return data

    def fetch_and_evaluate(
        self,
        nct_id: str,
        patient_context: Optional[PatientTrialContext] = None,
        *,
        verified_date: Optional[date] = None,
        sentence_index: Optional[Any] = None,
    ) -> TrialEligibilityCard:
        payload = self.fetch_study(nct_id)
        return build_trial_eligibility_card(
            payload,
            patient_context=patient_context,
            verified_date=verified_date,
            sentence_index=sentence_index,
        )
