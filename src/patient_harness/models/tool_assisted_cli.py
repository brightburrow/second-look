"""Generic bounded read-only tool-assisted CLI adapters and scoped dataset staging helpers.

Provides case-agnostic, read-only execution sandboxing for CLI-backed LLM adapters:
  - `resolve_harness_bin`: locates the local `second-look` (or legacy `harness`) CLI binary without touching secrets.
  - `stage_sanitized_scoped_ro_dir`: stages allowlisted dataset entries as read-only
    (`0o444`) real files, strictly rejecting any rubric or `.env`/credential artifacts.
  - `build_tool_assisted_agy_settings`: constructs an airtight `AgyCliAdapter` `--settings`
    payload permitting only read-only dataset inspection + `harness bio-query` /
    `harness case-query` while denying writes, network URL tools, MCP, credentials, and
    held-out rubric files.
  - `ToolAssistedAgyCliAdapter` and `ToolAssistedKimiCliAdapter`: strictly bounded
    read-only CLI adapters with scrubbed zero-API-key subprocess environments.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence, Union

from patient_harness.models.agy_cli import (
    DEFAULT_MAX_DENIED_RECOVERIES,
    SUBPROCESS_TIMEOUT_PAD_S,
    AgyCliAdapter,
)
from patient_harness.models.base import (
    AdapterProfile,
    FailClosedAdapterError,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    TokenUsage,
    extract_json_from_text,
    run_subprocess_isolated,
    scrub_subprocess_env,
)
from patient_harness.models.kimi_cli import (
    KIMI_MAX_PAYLOAD_BYTES,
    KimiCodeCliAdapter,
    parse_kimi_stream_json,
)

KIMI_TOOL_ASSISTED_ALLOWED_TOOLS: tuple[str, ...] = (
    "Read",
    "Grep",
    "Glob",
    "Bash",
)

KIMI_TOOL_ASSISTED_DISABLED_TOOLS: tuple[str, ...] = (
    "Write",
    "Edit",
    "WebSearch",
    "FetchURL",
    "Agent",
    "AgentSwarm",
    "ExitPlanMode",
    "TodoList",
    "AskUserQuestion",
    "NotifyUser",
    "Skill",
    "TaskList",
    "TaskOutput",
    "TaskStop",
    "CronCreate",
    "CronList",
    "CronDelete",
)
KIMI_TOOL_ASSISTED_DISABLED_VALUE: str = ",".join(KIMI_TOOL_ASSISTED_DISABLED_TOOLS)
KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN: int = 40

# Strictly allowlisted sanitized dataset entries for scoped read-only staging.
_ALLOWED_DATASET_ENTRIES: tuple[str, ...] = (
    "case_baseline.json",
    "manifest.json",
    "analysis_tables",
    "bio_cache",
    "raw_forensics_evidence",
)

# Path fragments strictly barred from ever entering scoped_ro_dir or live_cache_dir.
_FORBIDDEN_NAME_TOKENS: tuple[str, ...] = (
    "gold_rubric",
    "rubric",
    "credentials.env",
    ".env",
)

_SHELL_META_CHARS: tuple[str, ...] = (";", "&", "|", "`", "$", "\n", "\r", ">", "<")


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _path_tokens_forbidden(path: Path) -> bool:
    parts_low = [p.lower() for p in path.parts]
    name_low = path.name.lower()
    if name_low == ".env" or name_low.endswith(".env"):
        return True
    if name_low.startswith(".env.") and name_low != ".env.example":
        return True
    for part in parts_low:
        if part == ".env" or part.endswith(".env") or (part.startswith(".env.") and part != ".env.example"):
            return True
    for tok in ("gold_rubric", "rubric", "credentials.env"):
        if tok in name_low or any(tok in part for part in parts_low):
            return True
    return False


def _is_forbidden_path(path: Path) -> bool:
    if _path_tokens_forbidden(path):
        return True
    if path.is_symlink():
        try:
            resolved = path.resolve()
        except OSError:
            return True
        if _path_tokens_forbidden(resolved):
            return True
    return False


def _make_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, _, filenames in os.walk(root):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                try:
                    os.chmod(fpath, 0o644)
                except OSError:
                    pass


def resolve_harness_bin(repo_root: Optional[Path] = None) -> str:
    """Resolve the local `second-look` (or legacy `harness`) CLI binary path without touching any secrets."""
    root = repo_root or _default_repo_root()
    for cmd in ("second-look", "harness"):
        venv_bin = root / ".venv" / "bin" / cmd
        if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
            return str(venv_bin.resolve())
    for cmd in ("second-look", "harness"):
        found = shutil.which(cmd)
        if found:
            return found
    return "second-look"


def _copy_sanitized_tree(
    src: Path,
    dst: Path,
    *,
    root_dir: Optional[Path] = None,
    _active_ancestors: frozenset[Path] = frozenset(),
) -> int:
    """Copy `src` (file or dir) to `dst`, stripping rubrics/envs, blocking escaping/cyclic symlinks, setting 0o444."""
    copied = 0
    if _is_forbidden_path(src):
        return 0
    allowed_root = (
        root_dir.resolve()
        if root_dir is not None
        else (src.resolve() if (not src.is_symlink() and src.is_dir()) else src.parent.resolve())
    )
    if src.is_symlink():
        resolved_target = src.resolve()
        if _is_forbidden_path(resolved_target):
            raise ValueError(
                f"Refusing to follow symlink '{src.name}' pointing to forbidden artifact '{resolved_target.name}'"
            )
        if not resolved_target.is_relative_to(allowed_root):
            raise ValueError(
                f"Refusing to follow escaping symlink '{src.name}' pointing outside staged source root"
            )
        if resolved_target.is_dir() and resolved_target in _active_ancestors:
            raise ValueError(
                f"Refusing to follow cyclic directory symlink '{src.name}' inside staged source tree"
            )
        src = resolved_target
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        return 1
    if src.is_dir():
        resolved_dir = src.resolve()
        if resolved_dir in _active_ancestors:
            raise ValueError(
                f"Refusing to follow cyclic directory '{src.name}' inside staged source tree"
            )
        next_ancestors = _active_ancestors | {resolved_dir}
        dst.mkdir(parents=True, exist_ok=True)
        for child in sorted(src.iterdir()):
            if _is_forbidden_path(child):
                continue
            copied += _copy_sanitized_tree(
                child,
                dst / child.name,
                root_dir=allowed_root,
                _active_ancestors=next_ancestors,
            )
    return copied


def _scan_dir_for_forbidden_or_escaping_artifacts(
    root: Path,
    *,
    forbid_all_symlinks: bool = False,
) -> None:
    """Walk `root` (including symlinked dirs) and fail closed on any forbidden or escaping artifact."""
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        return
    visited_dirs: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=True):
        cur_dir = Path(dirpath)
        cur_resolved = cur_dir.resolve()
        if cur_resolved in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(cur_resolved)
        for name in [*dirnames, *filenames]:
            fp = cur_dir / name
            if _is_forbidden_path(fp):
                raise ValueError(
                    f"forbidden artifact '{fp.name}' detected inside scoped_ro_dir"
                )
            if fp.is_symlink():
                target = fp.resolve()
                if forbid_all_symlinks:
                    raise ValueError(
                        f"forbidden symlink '{fp.name}' inside sanitized scoped_ro_dir"
                    )
                if _is_forbidden_path(target):
                    raise ValueError(
                        f"forbidden artifact via symlink '{fp.name}' -> '{target.name}' inside scoped_ro_dir"
                    )
                if not target.is_relative_to(resolved_root):
                    raise ValueError(
                        f"forbidden escaping symlink '{fp.name}' outside scoped_ro_dir boundary"
                    )


def stage_sanitized_scoped_ro_dir(
    dataset_dir: str | Path,
    target_dir: str | Path,
    *,
    mode: str = "bundle_packaged",
) -> Path:
    """Stage ONLY sanitized dataset artifacts as read-only copies inside `target_dir`.

    Guarantees:
      - NEVER copies `gold_rubric.json`, any `*rubric*` file, or any `.env`/credential file.
      - Copies real read-only (`0o444`) files inside `target_dir` so `--sandbox` path
        confinement never follows symlinks outside `scoped_ro_dir`.
      - In `bundle_packaged` mode, omits `raw_drive_manifest.json` if only neutral BAM
        metrics are requested (keeping both neutral forensics JSONs safe if present).
    """
    ds = Path(dataset_dir)
    dst = Path(target_dir)
    if dst.exists():
        _make_tree_writable(dst)
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    if ds.exists():
        ds_root = ds.resolve()
        for entry_name in _ALLOWED_DATASET_ENTRIES:
            src_entry = ds / entry_name
            if not src_entry.exists() or _is_forbidden_path(src_entry):
                continue
            if entry_name == "raw_forensics_evidence" and src_entry.is_dir():
                sub_dst = dst / entry_name
                sub_dst.mkdir(parents=True, exist_ok=True)
                preferred = (
                    "raw_bam_metrics_neutral.json"
                    if mode == "bundle_packaged"
                    else "raw_drive_manifest.json"
                )
                for child in sorted(src_entry.iterdir()):
                    if _is_forbidden_path(child):
                        continue
                    if mode == "bundle_packaged" and child.name == "raw_drive_manifest.json":
                        continue
                    if (
                        mode == "full_raw"
                        and child.name == "raw_bam_metrics_neutral.json"
                        and (src_entry / preferred).exists()
                    ):
                        continue
                    _copy_sanitized_tree(child, sub_dst / child.name, root_dir=ds_root)
            else:
                _copy_sanitized_tree(src_entry, dst / entry_name, root_dir=ds_root)

    # Hard post-condition check: ZERO rubric, secret, or symlink files may ever exist in target_dir.
    try:
        _scan_dir_for_forbidden_or_escaping_artifacts(dst, forbid_all_symlinks=True)
    except ValueError as exc:
        _make_tree_writable(dst)
        shutil.rmtree(dst, ignore_errors=True)
        raise ValueError(f"Sanitized staging aborted: {exc}") from exc
    return dst


def build_tool_assisted_agy_settings(
    scoped_ro_dir: str | Path,
    harness_bin: str | Path,
    *,
    allow_python_exec: bool = False,
    repo_root: Optional[str | Path] = None,
    home_dir: Optional[str | Path] = None,
    extra_deny_read_paths: Optional[Sequence[str | Path]] = None,
) -> dict[str, Any]:
    """Construct an airtight bounded `AgyCliAdapter` `--settings` dict for `agy` tool-assisted runs.

    Uses `toolPermission: "request-review"` + explicit `permissions.deny` (precedence
    `Deny > Ask > Allow`) so:
      - ONLY `read_file(<scoped_ro_dir>)`, `command(<harness_bin> bio-query)`, and
        `command(<harness_bin> case-query)` (plus optional `command(python3)` if
        `allow_python_exec=True`) are auto-approved.
      - Arbitrary shell commands (e.g. `cat /tmp/...`), `write_file(*)`, `read_url(*)`,
        `execute_url(*)`, `mcp(*)`, credential vaults (`~/.config/second-look`,
        legacy `~/.config/patient-frontier-harness`, `~/.env`, `<repo>/.env`), held-out
        rubric files, and the host repo tree (whenever `scoped_ro_dir` is outside
        `repo_root`) are strictly DENIED.
    """
    raw_dir = str(scoped_ro_dir or "").strip()
    if not raw_dir:
        raise ValueError("scoped_ro_dir must be a non-empty directory path")
    ro_path = Path(raw_dir).resolve()
    if _is_forbidden_path(ro_path):
        raise ValueError(f"Refusing to build tool-assisted settings for forbidden path: {ro_path.name}")
    if ro_path.is_dir():
        try:
            _scan_dir_for_forbidden_or_escaping_artifacts(ro_path, forbid_all_symlinks=False)
        except ValueError as exc:
            raise ValueError(f"Refusing to build tool-assisted settings: {exc}") from exc

    bin_str = str(harness_bin or "").strip()
    if not bin_str:
        raise ValueError("harness_bin must be a non-empty executable path or command name")
    if any(ch in bin_str for ch in _SHELL_META_CHARS):
        raise ValueError(f"Unsafe shell metacharacter in harness_bin: {bin_str!r}")

    resolved_repo = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    resolved_home = Path(home_dir).resolve() if home_dir is not None else Path.home().resolve()

    allow_rules: list[str] = [
        f"read_file({ro_path})",
        f"command({bin_str} bio-query)",
        f"command({bin_str} case-query)",
    ]
    if allow_python_exec:
        allow_rules.append("command(python3)")

    deny_rules: list[str] = [
        "write_file(*)",
        "read_url(*)",
        "execute_url(*)",
        "mcp(*)",
    ]

    def _add_deny_read(target: Path) -> None:
        rule = f"read_file({target})"
        if rule not in deny_rules:
            deny_rules.append(rule)

    _add_deny_read(resolved_home / ".config" / "second-look")
    _add_deny_read(resolved_home / ".config" / "patient-frontier-harness")
    _add_deny_read(resolved_home / ".env")
    _add_deny_read(resolved_repo / ".env")

    # Dynamically deny any held-out rubric JSON files present under <repo>/benchmarks
    # at any nesting depth without hardcoding any benchmark or case identifier.
    benchmarks_root = resolved_repo / "benchmarks"
    if benchmarks_root.is_dir():
        for rubric_fp in sorted(benchmarks_root.rglob("*rubric*.json")):
            rp = rubric_fp.resolve()
            if not ro_path.is_relative_to(rp):
                _add_deny_read(rp)

    if not ro_path.is_relative_to(resolved_repo):
        _add_deny_read(resolved_repo)

    for raw_extra in extra_deny_read_paths or ():
        s_extra = str(raw_extra or "").strip()
        if not s_extra:
            continue
        ep = Path(s_extra).resolve()
        if not ro_path.is_relative_to(ep):
            _add_deny_read(ep)

    return {
        "agentMode": "",
        "toolPermission": "request-review",
        "permissions": {
            "allow": allow_rules,
            "deny": deny_rules,
        },
    }


def build_tool_assisted_system_prompt(
    harness_bin: str | Path,
    *,
    allow_python_exec: bool = False,
) -> str:
    """Build generalizable bounded tool-use instructions with 5-Domain Coverage Sweep & Hard Atomicity Rule."""
    bin_str = str(harness_bin).strip()
    py_note = (
        " You may also run read-only `python3` one-liners over files in your current working directory "
        "to inspect JSON/TSV tables or recompute lab trajectories."
        if allow_python_exec
        else ""
    )
    py_allowed_cmd = " or `python3 ...`" if allow_python_exec else ""
    py_forbidden_tok = "" if allow_python_exec else "`python3`, "
    return (
        "You are an expert clinical oncology & genomic analysis system running in BOUNDED ALL-TOOLS mode.\n"
        "CRITICAL HEADLESS TOOL RULES (STRICT — any unapproved Bash command is auto-denied and aborts the turn):\n"
        f"- Every shell command MUST be ONE single standalone command starting with the exact absolute binary path "
        f"`{bin_str} case-query ...` or `{bin_str} bio-query ...`{py_allowed_cmd}.\n"
        f"- FORBIDDEN in Bash (will be auto-denied and abort the turn): `ls`, `cat`, `head`, `tail`, `find`, `grep`, "
        f"`cd`, `echo`, {py_forbidden_tok}relative `harness` paths, and ALL shell chaining (`&&`, `||`, `;`, `|`, subshells).\n"
        f"- To list or search files/tables, use `read_file` on workspace files OR "
        f"`{bin_str} case-query --dataset . --action list_tables` (do NOT run `ls`!).\n"
        "READ-ONLY TOOLS ENABLED (keep queries targeted for compact <=4 KB responses):\n"
        "1. Inspect the sanitized patient dataset files staged read-only in your current working directory "
        "(`case_baseline.json`, `analysis_tables/`, `bio_cache/`, `raw_forensics_evidence/`) using read-only file inspection.\n"
        "2. Run deterministic read-only dataset analytics over the staged case files via:\n"
        f"   {bin_str} case-query --dataset . --action <ACTION> [--query \"<QUERY>\"] [--limit 25]\n"
        "   Valid <ACTION> values:\n"
        "     - lab_summary    (harmonized per-year full-range & sub-window min/max/draws across patient lab series + cross-lab offset pairs, e.g. --query \"<ANALYTE>\" or omit --query for overview)\n"
        "     - gene_lookup    (searches RNA expression, cell-surface target profile, alteration registry, geneticResults, and raw BAM metrics with deterministic forensic flags for a gene symbol)\n"
        "     - list_tables    (lists all staged analysis_tables/ with sizes and index hints)\n"
        "     - table_search   (searches across analysis_tables/ for a keyword, gene, or variant)\n"
        "     - bam_locus      (extracts neutral read-count/MAPQ/junction measurements and deterministic forensic flags from raw_bam_metrics_neutral.json)\n"
        "     - peptide_check  (aligns synthetic/personalized vaccine peptide sequences against canonical UniProt reference proteins for neutral GMP CoA QA verification)\n"
        "3. Query ALL 11 live authoritative read-only biomedical databases (compact <=4 KB summaries by default; use `--limit 5`; pass `--full` when complete untruncated study or label text is required) via:\n"
        f"   {bin_str} bio-query --source <SOURCE> --query \"<QUERY>\" --limit 5\n"
        "   Valid <SOURCE> values:\n"
        "     - ncbi_pubmed    (PubMed abstracts & PMIDs — search recent 24-month literature when resolving clinical ambiguity)\n"
        "     - ncbi_clinvar   (ClinVar pathogenicity & ClinGen expert-panel review status)\n"
        "     - openfda_label  (compact FDA prescribing label sections & strict clinical vs in vitro DDI separation)\n"
        "     - openfda_faers  (FDA FAERS adverse event reports & background denominators)\n"
        "     - openalex       (OpenAlex DOIs, papers, citation counts & abstracts)\n"
        f"     - ctgov          (compact ClinicalTrials.gov v2 study status, structured eligibility/exclusion gates & trimmed eligibility_criteria; pass `--full` via `{bin_str} bio-query --source ctgov --query \"NCT...\" --full` whenever evaluating multi-substudy/basket trials or complex eligibility criteria)\n"
        "     - alphagenome    (Google DeepMind AlphaGenome GRCh38 non-coding/splice/variant scoring, e.g. \"chr<N>:<pos>:<ref>:<alt>\")\n"
        "     - gnomad         (gnomAD v4 all-ancestry allele frequencies & homozygote counts, e.g. \"<chr>-<pos>-<ref>-<alt>\" or rsID)\n"
        "     - uniprot        (UniProtKB canonical protein sequences & records, e.g. \"<accession>\" or \"<GENE>\")\n"
        "     - gtex           (GTEx tissue expression medians including normal organ/brain, whole blood & LCL, e.g. \"<GENE>\")\n"
        "     - europepmc      (Europe PMC abstract & open-access full-text XML search, keywords or \"PMC...\" IDs)\n"
        "   Credentials are loaded internally by `harness bio-query` (never in your environment)."
        f"{py_note}\n"
        "MANDATORY 5-DOMAIN CLINICAL COVERAGE SWEEP (audit every domain before finalizing proposals):\n"
        "1. Longitudinal Imaging & Response-Assessment Disambiguation: Inspect serial radiologic changes alongside active therapies; "
        "explicitly test (i) whether current targeted therapy could confound spectroscopy/biomarker readouts, (ii) whether active "
        "immunotherapy could cause pseudoprogression, and (iii) whether a host/germline predisposition constraint raises the stakes "
        "of premature escalation. If ambiguity remains, query recent 24-month PubMed for orthogonal functional/molecular imaging "
        "(e.g., PET/MRI, quantitative volumetrics) and verify relevant transporter RNA expression.\n"
        "2. Pathology, Grading & Molecular Classifier Discordance: Flag borderline histologic grades, discordant RNA/IHC/CNV/epigenetic "
        "classifiers, or isoform-level exon silencing -> evaluate WHO-recognized orthogonal archival classifiers.\n"
        "3. Per-Active-Treatment Safety, Toxicity & Durability Audit: Loop explicitly over EVERY entry in `treatments[]` (not just "
        "primary SoC, including ongoing, off-EHR, investigational, and personalized therapies). For each therapy check: (i) documented "
        "hypersensitivity or organ toxicity -> specialty co-management referral & supervised premedication protocol (never stop-treatment "
        "directives); (ii) historical PD/immunomonitoring assays gone stale -> structured re-testing; (iii) batch/sequence QA via "
        "`peptide_check` / GMP CoA reconciliation if synthetic or personalized.\n"
        "4. Biomarker-to-Contingency-Trial Readiness & Archival Tissue Pre-Screening: Rank expressed surface/molecular targets against "
        "normal-tissue fold-change (`gtex`), discard transcriptionally silent gains and inactive/terminated/acronym-trap trials, verify "
        "archival FFPE block availability, and check EVERY inclusion/exclusion criterion (using `--full` on `ctgov` whenever evaluating "
        "multi-substudy/basket trials or complex eligibility criteria) against prior therapies and host constraints.\n"
        "5. Host Germline, PGx & Medication-Safety Reconciliation: Cross-check automated germline/PGx flags against raw sequencing "
        "MAPQ/paralog mapping, indels/retrocopy PSVs, and ref-minor alleles (`bam_locus`, `gnomad`), ClinVar Expert Panel adjudications "
        "(`ncbi_clinvar`), FDA clinical vs in vitro DDI sections (`openfda_label`), and comorbidity labs/cross-lab analytical offsets (`lab_summary`).\n"
        "STRICT RULES:\n"
        "- Do NOT attempt file writes, edits, web scraping, path traversal outside `.`, or shell commands outside `bio-query` and `case-query`.\n"
        "- Do NOT duplicate pre-existing baseline board proposals listed in `case_baseline.json`; enrich them via `comments` and `treatment_votes` instead.\n"
        "- HARD ATOMICITY RULE: Submit ONE focused proposal per distinct clinical recommendation — one distinct clinical order, assay, or referral = "
        "one proposal; never merge two separate diagnostic orders into a single proposal. Route negative, ruled-out, or 'do not over-interpret' "
        "findings to `comments` or rationale rather than standalone proposals.\n"
        "- Output STRICT JSON matching CandidateSubmission: "
        "{proposals: [{title, category, rationale, evidence_ids, quotes: [{source_id, quote}], tier_claim}], "
        "comments: [{target_proposal_id, stance, text}], treatment_votes: [{treatment_name, vote, comment}]}.\n"
        "- Exact allowed enum values: `category` in {\"test\", \"referral\", \"stay_the_course\", \"treatment_change\", \"other\"}; "
        "`vote` in {\"keep\", \"review\", \"other\"}.\n"
        "- Policy: verbatim quotes ONLY (matching bio_cache, staged dataset files, or live bio-query output), NO raw URLs, "
        "and NO 2nd-person or stop-treatment medical directives."
    )


class ToolAssistedAgyCliAdapter(AgyCliAdapter):
    """Strictly bounded `AgyCliAdapter` allowing read-only dataset access + `harness bio-query`/`case-query`.

    Inherits `AgyCliAdapter`'s `--sandbox`, `--disable-slash-commands`, `--no-server`,
    `scrub_subprocess_env` (zero API keys in subprocess env!), read-only artifact staging,
    quota classification, and token accounting.
    """

    def __init__(
        self,
        *,
        harness_bin: str | Path,
        agy_bin: Optional[str] = None,
        base_env: Optional[Mapping[str, str]] = None,
        timeout_pad_s: float = SUBPROCESS_TIMEOUT_PAD_S,
        use_symlinks_for_ro: bool = False,
        repo_root: Optional[str | Path] = None,
        extra_deny_read_paths: Optional[Sequence[str | Path]] = None,
        max_denied_recoveries: int = DEFAULT_MAX_DENIED_RECOVERIES,
    ) -> None:
        if use_symlinks_for_ro:
            raise FailClosedAdapterError(
                "use_symlinks_for_ro=True is forbidden in ToolAssistedAgyCliAdapter (prevents symlink sandbox escapes)",
                reason_code="tool_assisted_symlink_forbidden",
                adapter=self.adapter_name,
            )
        super().__init__(
            agy_bin=agy_bin,
            base_env=base_env,
            timeout_pad_s=timeout_pad_s,
            use_symlinks_for_ro=False,
            max_denied_recoveries=max_denied_recoveries,
        )
        self.harness_bin = str(harness_bin)
        self.repo_root = repo_root
        self.extra_deny_read_paths: tuple[Path, ...] = tuple(
            Path(p).resolve() for p in (extra_deny_read_paths or ()) if str(p or "").strip()
        )

    def prepare_scoped_ro_dir(
        self,
        scoped_ro_files: Sequence[Union[str, Path]],
        target_dir: Path,
    ) -> list[Path]:
        """Stage strictly sanitized read-only copies into `target_dir`, blocking rubric/escaping symlinks."""
        if self.use_symlinks_for_ro:
            raise FailClosedAdapterError(
                "use_symlinks_for_ro=True is forbidden in ToolAssistedAgyCliAdapter",
                reason_code="tool_assisted_symlink_forbidden",
                adapter=self.adapter_name,
            )
        staged: list[Path] = []
        used_names: set[str] = set()
        for raw_path in scoped_ro_files:
            src = Path(raw_path)
            if _is_forbidden_path(src):
                raise FailClosedAdapterError(
                    f"Refusing to stage forbidden path into ToolAssistedAgyCliAdapter cwd: {src.name}",
                    reason_code="forbidden_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            resolved = src.resolve()
            if _is_forbidden_path(resolved):
                raise FailClosedAdapterError(
                    f"Refusing to stage symlink resolving to forbidden path: {resolved.name}",
                    reason_code="forbidden_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            if not resolved.exists():
                raise FailClosedAdapterError(
                    f"Scoped read-only artifact does not exist: {raw_path}",
                    reason_code="missing_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            name = resolved.name
            if name in used_names:
                stem, suffix = resolved.stem, resolved.suffix
                counter = 1
                while f"{stem}_{counter}{suffix}" in used_names:
                    counter += 1
                name = f"{stem}_{counter}{suffix}"
            used_names.add(name)
            dst = target_dir / name
            root_bound = resolved if resolved.is_dir() else resolved.parent
            try:
                _copy_sanitized_tree(resolved, dst, root_dir=root_bound)
            except ValueError as exc:
                raise FailClosedAdapterError(
                    str(exc),
                    reason_code="forbidden_scoped_ro_artifact",
                    adapter=self.adapter_name,
                ) from exc
            staged.append(dst)

        try:
            _scan_dir_for_forbidden_or_escaping_artifacts(target_dir, forbid_all_symlinks=True)
        except ValueError as exc:
            raise FailClosedAdapterError(
                str(exc),
                reason_code="forbidden_scoped_ro_artifact",
                adapter=self.adapter_name,
            ) from exc
        return staged

    def build_denied_recovery_nudge(self, *, allow_python_exec: bool = False) -> str:
        """Build the tool-assisted sandbox recovery nudge naming exact allowed `<harness_bin>` commands."""
        py_clause = " (or standalone `python3`)" if allow_python_exec else ""
        return (
            "Your last tool call was auto-denied by the read-only sandbox. "
            "Do NOT call `ls`, `cat`, `grep`, `write_file`, shell pipes/chaining, or paths outside the workspace. "
            f"Continue your analysis now using ONLY `read_file` on staged workspace files or standalone "
            f"`{self.harness_bin} case-query` / `{self.harness_bin} bio-query` commands{py_clause}, "
            "and emit the required JSON."
        )

    def _build_scoped_settings(
        self,
        scoped_ro_dir: str | Path,
        *,
        allow_python_exec: bool = False,
    ) -> dict[str, Any]:
        return build_tool_assisted_agy_settings(
            scoped_ro_dir,
            self.harness_bin,
            allow_python_exec=allow_python_exec,
            repo_root=self.repo_root,
            extra_deny_read_paths=self.extra_deny_read_paths,
        )

    def build_settings(
        self,
        profile: AdapterProfile,
        *,
        scoped_ro_dir: Optional[Union[str, Path]] = None,
        allow_python_exec: bool = False,
        stage: str = "",
    ) -> dict[str, Any]:
        if profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION:
            if not scoped_ro_dir:
                raise FailClosedAdapterError(
                    "SCOPED_READ_ONLY_INSPECTION requires an explicit scoped_ro_dir",
                    reason_code="missing_scoped_ro_dir",
                    adapter=self.adapter_name,
                )
            try:
                return self._build_scoped_settings(
                    scoped_ro_dir,
                    allow_python_exec=allow_python_exec,
                )
            except ValueError as exc:
                raise FailClosedAdapterError(
                    str(exc),
                    reason_code="tool_assisted_settings_violation",
                    adapter=self.adapter_name,
                ) from exc
        return super().build_settings(
            profile,
            scoped_ro_dir=scoped_ro_dir,
            allow_python_exec=allow_python_exec,
            stage=stage,
        )


class ToolAssistedKimiCliAdapter(KimiCodeCliAdapter):
    """Strictly bounded `KimiCodeCliAdapter` for read-only tool-assisted execution.

    Runs official `kimi -p --stdin --output-format stream-json` inside an isolated
    read-only `scoped_ro_dir` (`cwd`) with ONLY `Read`, `Grep`, `Glob`, and `Bash`
    enabled (`Write`, `Edit`, `WebSearch`, `FetchURL`, `Agent`, `AgentSwarm`, etc.
    disabled via BOTH `--agent-file` AND `KIMI_CODE_TOOLS_DISABLED`), multi-step
    budget `KIMI_LOOP_MAX_STEPS_PER_TURN=40`, scrubbed zero-API-key subprocess env
    (preserving `KIMI_CODE_HOME`/`HOME`), and strict post-run tool-call auditing.
    """

    def __init__(
        self,
        agent_file: Union[str, Path],
        *,
        harness_bin: str | Path,
        kimi_bin: Optional[str] = None,
        base_env: Optional[Mapping[str, str]] = None,
        kimi_code_home: Optional[str] = None,
        default_thinking_effort: str = "high",
        max_steps_per_turn: int = KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
        max_concurrency: int = 1,
        classifier: Optional[Any] = None,
        concurrency_semaphore: Optional[Any] = None,
    ) -> None:
        super().__init__(
            agent_file=agent_file,
            kimi_bin=kimi_bin,
            base_env=base_env,
            kimi_code_home=kimi_code_home,
            default_thinking_effort=default_thinking_effort,
            max_concurrency=max_concurrency,
            classifier=classifier,
            concurrency_semaphore=concurrency_semaphore,
        )
        bin_str = str(harness_bin or "").strip()
        if not bin_str or any(ch in bin_str for ch in _SHELL_META_CHARS):
            raise FailClosedAdapterError(
                f"Invalid harness_bin for ToolAssistedKimiCliAdapter: {bin_str!r}",
                reason_code="invalid_harness_bin",
                adapter=self.adapter_name,
            )
        self.harness_bin = bin_str
        self.max_steps_per_turn = max(1, int(max_steps_per_turn))

    def build_env(self, thinking_effort: Optional[str] = None) -> dict[str, str]:
        """Build scrubbed multi-step tool-assisted env (zero API keys, 17 tools disabled)."""
        effort = (thinking_effort or self.default_thinking_effort).strip().lower()
        extra = {
            "KIMI_CODE_TOOLS_DISABLED": KIMI_TOOL_ASSISTED_DISABLED_VALUE,
            "KIMI_LOOP_MAX_STEPS_PER_TURN": str(self.max_steps_per_turn),
            "KIMI_LOOP_MAX_ATTEMPTS_PER_STEP": "2",
            "KIMI_DISABLE_CRON": "1",
            "KIMI_DISABLE_TELEMETRY": "1",
            "KIMI_CODE_NO_AUTO_UPDATE": "1",
            "KIMI_CODE_WATCH": "0",
            "KIMI_MCP_STARTUP_WAIT_MS": "0",
            "KIMI_CODE_BACKGROUND_PRINT_BACKGROUND_MODE": "exit",
        }
        return scrub_subprocess_env(
            self.base_env,
            include_kimi_home=True,
            kimi_code_home=self.kimi_code_home,
            kimi_thinking_effort=effort,
            extra_env=extra,
        )

    def _stage_scoped_cwd(self, scoped_ro_files: Sequence[Union[str, Path]], target_dir: Path) -> None:
        used_names: set[str] = set()
        for raw_path in scoped_ro_files:
            src = Path(raw_path)
            if _is_forbidden_path(src):
                raise FailClosedAdapterError(
                    f"Refusing to stage forbidden path into Kimi tool-assisted cwd: {src.name}",
                    reason_code="forbidden_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            resolved = src.resolve()
            if _is_forbidden_path(resolved):
                raise FailClosedAdapterError(
                    f"Refusing to stage symlink resolving to forbidden path into Kimi tool-assisted cwd: {resolved.name}",
                    reason_code="forbidden_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            if not resolved.exists():
                raise FailClosedAdapterError(
                    f"Scoped read-only artifact does not exist: {raw_path}",
                    reason_code="missing_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            name = resolved.name
            if name in used_names:
                stem, suffix = resolved.stem, resolved.suffix
                counter = 1
                while f"{stem}_{counter}{suffix}" in used_names:
                    counter += 1
                name = f"{stem}_{counter}{suffix}"
            used_names.add(name)
            root_bound = resolved if resolved.is_dir() else resolved.parent
            try:
                _copy_sanitized_tree(resolved, target_dir / name, root_dir=root_bound)
            except ValueError as exc:
                raise FailClosedAdapterError(
                    str(exc),
                    reason_code="forbidden_scoped_ro_artifact",
                    adapter=self.adapter_name,
                ) from exc

        try:
            _scan_dir_for_forbidden_or_escaping_artifacts(target_dir, forbid_all_symlinks=True)
        except ValueError as exc:
            raise FailClosedAdapterError(
                str(exc),
                reason_code="forbidden_scoped_ro_artifact",
                adapter=self.adapter_name,
            ) from exc

    def _run_subprocess(
        self,
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        input_text: str,
        timeout_s: float,
    ) -> subprocess.CompletedProcess[str]:
        return run_subprocess_isolated(
            cmd,
            cwd=cwd,
            env=env,
            timeout=timeout_s,
            input_text=input_text,
            subprocess_module=subprocess,
        )

    def invoke(self, request: ModelRequest) -> ModelResponse:
        """Execute bounded tool-assisted `kimi -p --stdin --output-format stream-json` inside scoped_ro_dir."""
        if request.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL:
            return super().invoke(request)
        if request.profile != AdapterProfile.SCOPED_READ_ONLY_INSPECTION:
            raise FailClosedAdapterError(
                f"Unsupported AdapterProfile for ToolAssistedKimiCliAdapter: {request.profile}",
                reason_code="profile_permission_violation",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )
        if not request.interactive_human_initiated:
            raise FailClosedAdapterError(
                "ToolAssistedKimiCliAdapter is restricted to interactive human-initiated runs by Kimi Code "
                "Community Guidelines; route unattended/batch workloads to KimiPlatformApiAdapter.",
                reason_code="tos_interactive_only",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )

        validated_slug = self.validate_model_slug(request.model_slug)
        abs_agent_file = self.resolve_agent_file()

        full_prompt = request.prompt
        if request.system_prompt:
            full_prompt = f"{request.system_prompt.strip()}\n\n{request.prompt}"
        if not full_prompt.strip():
            raise FailClosedAdapterError(
                "Empty prompt passed to ToolAssistedKimiCliAdapter",
                reason_code="empty_prompt",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )

        payload_bytes = len(full_prompt.encode("utf-8"))
        if payload_bytes >= KIMI_MAX_PAYLOAD_BYTES:
            raise FailClosedAdapterError(
                f"Prompt payload ({payload_bytes} UTF-8 bytes) exceeds Kimi Code 2 MB hard ceiling "
                f"({KIMI_MAX_PAYLOAD_BYTES} bytes)",
                reason_code="payload_exceeds_2mb",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )
        if request.enforce_packet_cap_bytes is not None and payload_bytes > request.enforce_packet_cap_bytes:
            raise FailClosedAdapterError(
                f"Prompt payload ({payload_bytes} bytes) exceeds packet cap {request.enforce_packet_cap_bytes} bytes",
                reason_code="packet_cap_exceeded",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )

        env = self.build_env(thinking_effort=request.effort)
        cwd_path = Path(tempfile.mkdtemp(prefix="kimi_tools_cwd_"))
        skills_dir = Path(tempfile.mkdtemp(prefix="kimi_tools_skills_"))
        try:
            if request.scoped_ro_files:
                self._stage_scoped_cwd(request.scoped_ro_files, cwd_path)

            cmd = self.build_command(
                validated_slug,
                abs_agent_file=abs_agent_file,
                empty_skills_dir=skills_dir,
            )

            t0 = time.monotonic()
            with self._semaphore:
                try:
                    proc = self._run_subprocess(
                        cmd,
                        cwd=str(cwd_path),
                        env=env,
                        input_text=full_prompt,
                        timeout_s=request.timeout_s,
                    )
                except subprocess.TimeoutExpired as exc:
                    return ModelResponse(
                        text="",
                        model_family=ModelFamily.KIMI,
                        model_slug=validated_slug,
                        adapter=self.adapter_name,
                        status="TIMEOUT",
                        usage=TokenUsage(),
                        duration_seconds=max(0.0, time.monotonic() - t0),
                        raw_metadata={"timeout_expired": True, "error": str(exc)},
                    )
                except OSError as exc:
                    raise FailClosedAdapterError(
                        f"Failed to spawn kimi binary '{self.kimi_bin}': {exc}",
                        reason_code="spawn_failed",
                        adapter=self.adapter_name,
                        model_slug=validated_slug,
                        raw_error=str(exc),
                    ) from exc

            elapsed = max(0.0, time.monotonic() - t0)
            parsed = parse_kimi_stream_json(
                proc.stdout or "",
                fail_on_tool_calls=False,
                model_slug=validated_slug,
            )

            # Audit every invoked tool name against the strict 4-tool read-only allowlist (fail closed on malformed calls).
            allowed_tool_set = set(KIMI_TOOL_ASSISTED_ALLOWED_TOOLS)
            invoked_tools: list[str] = []
            disallowed_tools: list[str] = []
            for ev in parsed.raw_events:
                role = ev.get("role")
                if role == "assistant":
                    if isinstance(ev.get("tool_calls"), list):
                        for tc in ev["tool_calls"]:
                            fn_name = ""
                            if isinstance(tc, Mapping):
                                fn = tc.get("function")
                                if isinstance(fn, Mapping):
                                    fn_name = str(fn.get("name") or "").strip()
                                else:
                                    fn_name = str(tc.get("name") or "").strip()
                            if not fn_name:
                                disallowed_tools.append("<unknown_tool>")
                            else:
                                invoked_tools.append(fn_name)
                                if fn_name not in allowed_tool_set:
                                    disallowed_tools.append(fn_name)
                    if isinstance(ev.get("content"), list):
                        for block in ev["content"]:
                            if not isinstance(block, Mapping):
                                continue
                            btype = str(block.get("type") or "").strip().lower()
                            if btype in {"tool_use", "tool_call"}:
                                fn_name = str(block.get("name") or "").strip()
                                if not fn_name:
                                    disallowed_tools.append("<unknown_tool>")
                                else:
                                    invoked_tools.append(fn_name)
                                    if fn_name not in allowed_tool_set:
                                        disallowed_tools.append(fn_name)
                elif role == "tool":
                    tool_name = str(ev.get("name") or ev.get("tool_name") or "").strip()
                    if tool_name:
                        if tool_name not in allowed_tool_set:
                            disallowed_tools.append(tool_name)
                    elif not invoked_tools:
                        disallowed_tools.append("<untracked_tool>")

            if disallowed_tools:
                raise FailClosedAdapterError(
                    f"Kimi tool-assisted run attempted disallowed tool(s): {sorted(set(disallowed_tools))}",
                    reason_code="disallowed_tool_call",
                    adapter=self.adapter_name,
                    model_slug=validated_slug,
                )

            classified = self.classifier.classify(
                proc.returncode,
                proc.stderr or "",
                parsed.raw_events,
                model_slug=validated_slug,
            )
            if classified is not None:
                raise classified

            structured = None
            if request.json_schema is not None:
                structured = extract_json_from_text(parsed.text)

            if not parsed.text and structured is None:
                raise FailClosedAdapterError(
                    "Kimi tool-assisted run returned rc=0 with empty assistant response and no structured_output",
                    reason_code="kimi_empty_response",
                    adapter=self.adapter_name,
                    model_slug=validated_slug,
                    raw_error=(proc.stderr or "").strip()[:1000],
                )

            return ModelResponse(
                text=parsed.text,
                structured_output=structured,
                model_family=ModelFamily.KIMI,
                model_slug=validated_slug,
                adapter=self.adapter_name,
                status="SUCCESS",
                usage=parsed.usage,
                conversation_id=parsed.session_id,
                duration_seconds=elapsed,
                retry_events=parsed.retry_events,
                raw_metadata={
                    "returncode": proc.returncode,
                    "tool_assisted": True,
                    "invoked_tools": invoked_tools,
                    "tool_call_count": len(invoked_tools),
                },
            )
        finally:
            _make_tree_writable(cwd_path)
            shutil.rmtree(cwd_path, ignore_errors=True)
            shutil.rmtree(skills_dir, ignore_errors=True)


__all__ = [
    "KIMI_TOOL_ASSISTED_ALLOWED_TOOLS",
    "KIMI_TOOL_ASSISTED_DISABLED_TOOLS",
    "KIMI_TOOL_ASSISTED_DISABLED_VALUE",
    "KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN",
    "ToolAssistedAgyCliAdapter",
    "ToolAssistedKimiCliAdapter",
    "build_tool_assisted_agy_settings",
    "build_tool_assisted_system_prompt",
    "resolve_harness_bin",
    "stage_sanitized_scoped_ro_dir",
]
