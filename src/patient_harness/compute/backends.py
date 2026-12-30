"""Stage 2C Compute Backend Router (`local` | `colab` | `gcp-batch`).

Strictly honors Phase 1 verified CLI/cloud rules in `config/models.yaml`:
  - `local`: enforces `check_local_disk_preflight(work_dir, input_size_bytes)`
    (`free >= max(20 GiB, 3.5 * input_size)`) before running local BAM forensics.
  - `colab`: honors `google-colab-cli` v0.8.1 quirks — NEVER passes `--gpu none`
    (omits `--gpu` when `colab_gpu == "none"`; allowlists `T4|L4|G4|H100|A100`),
    ALWAYS passes `--timeout 0` on `colab run`, enforces `max_upload_download_mb = 50`
    (routing >50 MB raw files over SSH `rsync`/`scp` with `ed25519`/`ecdsa` key check),
    and honors `NO_NETWORK=1` cleanly.
  - `gcp-batch`: emits validated `gcloud batch jobs submit` Spot VM JSON job spec
    (`provisioningModel: "SPOT"`, preemption retry exit code `50001`, `maxRetryCount: 3`,
    375 GB local SSD, machine types `n2-highmem-8|16|32`), supports dry-run and injectable
    `runner`, verifies teardown (`0` active VMs / terminal job state) in `finally`, and
    honors `NO_NETWORK=1` cleanly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator
import yaml

from patient_harness.compute.bam_forensics import (
    ALIGNMENT_SUFFIXES,
    BamLocusQuery,
    CommandRunner,
    RAW_SEQUENCING_SUFFIXES,
    Stage2CBamReport,
    check_bioinformatics_tools,
    generate_remote_stage2c_script,
    invoke_subprocess_runner,
    run_local_bam_forensics,
)
from patient_harness.core.io_utils import atomic_write_json, atomic_write_text
from patient_harness.core.log_redactor import redact_text
from patient_harness.core.policy import (
    PolicyViolationError,
    check_local_disk_preflight,
    validate_compute_backend,
)
from patient_harness.ingest.clinical_folder_adapter import is_junk_file
from patient_harness.schemas.contracts import CasePolicyMode, ComputeBackend

DEFAULT_COLAB_MAX_UPLOAD_MB: int = 50
DEFAULT_COLAB_MANDATORY_TIMEOUT_SEC: int = 0
DEFAULT_COLAB_SSH_KEY_TYPES: tuple[str, ...] = ("ed25519", "ecdsa")
DEFAULT_CLOUD_CLI_TIMEOUT_SEC: int = 600

DEFAULT_GCP_PROVISIONING_MODEL: str = "SPOT"
DEFAULT_GCP_PREEMPTION_EXIT_CODES: tuple[int, ...] = (50001,)
DEFAULT_GCP_MAX_RETRY_COUNT: int = 3
DEFAULT_GCP_LOCAL_SSD_GB: int = 375
DEFAULT_GCP_MACHINE_TYPES: tuple[str, ...] = (
    "n2-highmem-8",
    "n2-highmem-16",
    "n2-highmem-32",
)
DEFAULT_GCP_CONTAINER_IMAGE: str = "quay.io/biocontainers/samtools:1.21--h50ea8bc_0"

_GCP_MACHINE_RESOURCES: dict[str, tuple[int, int]] = {
    "n2-highmem-8": (8_000, 65_536),
    "n2-highmem-16": (16_000, 131_072),
    "n2-highmem-32": (32_000, 262_144),
}
_SAFE_GCP_TOKEN_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,62}$")
_TERMINAL_GCP_JOB_STATES: frozenset[str] = frozenset(
    {"SUCCEEDED", "FAILED", "CANCELLED", "DELETION_IN_PROGRESS", "DELETED"}
)

_PHI_RG_STRIP_TAGS: frozenset[str] = frozenset({"DS", "CN", "PI", "FO", "KS", "PG"})


def _normalize_case_policy_mode(
    policy_mode: Optional[CasePolicyMode | str],
) -> Optional[CasePolicyMode]:
    """Normalize optional `CasePolicyMode` enum or string name."""
    if policy_mode is None:
        return None
    if isinstance(policy_mode, CasePolicyMode):
        return policy_mode
    raw = str(policy_mode).strip().upper()
    if not raw:
        return None
    if raw == "PRIVATE_CASE":
        return CasePolicyMode.PRIVATE_CASE
    if raw == "OPEN_BOARD_CASE":
        return CasePolicyMode.OPEN_BOARD_CASE
    raise ValueError(f"Unsupported policy_mode {policy_mode!r}")


def sanitize_sam_header_phi(sam_text: str, *, redacted_sample_id: str = "REDACTED_SAMPLE") -> str:
    """Strip patient/institution PHI from SAM `@RG` (`SM:`, `DS:`, `CN:`) and `@CO` comment lines."""
    out_lines: list[str] = []
    for raw_line in (sam_text or "").splitlines():
        if raw_line.startswith("@CO"):
            continue
        if raw_line.startswith("@RG\t"):
            kept_fields = ["@RG"]
            for tok in raw_line.split("\t")[1:]:
                if ":" not in tok:
                    continue
                tag = tok.split(":", 1)[0]
                if tag == "SM":
                    kept_fields.append(f"SM:{redacted_sample_id}")
                elif tag in _PHI_RG_STRIP_TAGS:
                    continue
                else:
                    kept_fields.append(tok)
            out_lines.append("\t".join(kept_fields))
        else:
            out_lines.append(raw_line)
    return "\n".join(out_lines) + ("\n" if sam_text.endswith("\n") else "")


def _collect_padded_target_regions(
    loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]],
    *,
    pad_bp: int = 500,
) -> list[str]:
    """Extract deduplicated `chrom:start-end` target regions from Stage 2C `loci_specs` for mini-BAM slicing."""
    regions: list[str] = []
    seen: set[str] = set()
    for item in loci_specs:
        q = item if isinstance(item, BamLocusQuery) else BamLocusQuery.model_validate(item)
        bounds: list[int] = []
        if q.pos_1b is not None:
            bounds.extend([q.pos_1b, q.pos_1b])
        if q.start_1b is not None and q.end_1b is not None:
            bounds.extend([q.start_1b, q.end_1b])
        if q.repeat_start_1b is not None and q.repeat_end_1b is not None:
            bounds.extend([q.repeat_start_1b, q.repeat_end_1b])
        for a, b, _ in q.exon_pairs:
            bounds.extend([int(a), int(b)])
        for ex in q.exon_regions:
            if "start" in ex and "end" in ex:
                bounds.extend([int(ex["start"]), int(ex["end"])])
        if not bounds:
            continue
        lo = max(1, min(bounds) - pad_bp)
        hi = max(bounds) + pad_bp
        reg = f"{q.chrom}:{lo}-{hi}"
        if reg not in seen:
            seen.add(reg)
            regions.append(reg)
    return regions


def slice_target_loci_mini_bams(
    genomics_dir: Path | str,
    sliced_out_dir: Path | str,
    loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]],
    *,
    strip_phi_headers: bool = True,
    reference_fasta: Optional[Path | str] = None,
    pad_bp: int = 500,
    runner: Optional[CommandRunner] = None,
) -> tuple[list[Path], list[str]]:
    """Locally slice indexed BAM/CRAMs strictly around `loci_specs` and strip `@RG` `SM:`/`DS:`/`@CO` PHI before cloud staging."""
    regions = _collect_padded_target_regions(loci_specs, pad_bp=pad_bp)
    if not regions:
        return [], ["No coordinate intervals in loci_specs for local target-locus mini-BAM slicing."]

    gen_root = Path(genomics_dir).resolve()
    out_root = Path(sliced_out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_files, _, _ = discover_raw_sequencing_files(gen_root)

    sliced_files: list[Path] = []
    notes: list[str] = []
    for rf in raw_files:
        if rf.suffix.lower() not in ALIGNMENT_SUFFIXES:
            continue
        idx_candidates = (
            (Path(f"{rf}.bai"), rf.with_suffix(".bai"))
            if rf.suffix.lower() == ".bam"
            else (Path(f"{rf}.crai"), rf.with_suffix(".crai"))
        )
        if not any(c.is_file() for c in idx_candidates):
            notes.append(f"Cannot slice {rf.name} locally without .bai/.crai index.")
            continue
        rel = rf.resolve().relative_to(gen_root) if rf.resolve().is_relative_to(gen_root) else Path(rf.name)
        dest_bam = (out_root / rel).with_suffix(".bam")
        dest_bam.parent.mkdir(parents=True, exist_ok=True)

        view_cmd = ["samtools", "view", "-h"]
        if reference_fasta is not None:
            view_cmd.extend(["-T", str(reference_fasta)])
        view_cmd.extend([str(rf), *regions])
        view_proc = invoke_subprocess_runner(view_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC)
        if view_proc.returncode != 0:
            notes.append(f"Local samtools view slice failed for {rf.name}: {redact_text(view_proc.stderr.strip())}")
            continue
        sam_payload = sanitize_sam_header_phi(view_proc.stdout or "") if strip_phi_headers else (view_proc.stdout or "")
        tmp_sam = dest_bam.with_suffix(".sliced.sam")
        atomic_write_text(tmp_sam, sam_payload)
        try:
            bam_proc = invoke_subprocess_runner(
                ["samtools", "view", "-b", "-o", str(dest_bam), str(tmp_sam)],
                runner=runner,
                timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC,
            )
            if bam_proc.returncode != 0:
                notes.append(
                    f"Local samtools BAM conversion failed for {dest_bam.name}: {redact_text(bam_proc.stderr.strip())}"
                )
                continue
            idx_proc = invoke_subprocess_runner(
                ["samtools", "index", str(dest_bam)],
                runner=runner,
                timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC,
            )
            if idx_proc.returncode != 0:
                notes.append(
                    f"Local samtools index failed for {dest_bam.name}: {redact_text(idx_proc.stderr.strip())}"
                )
                continue
            sliced_files.append(dest_bam)
        finally:
            try:
                tmp_sam.unlink(missing_ok=True)
            except OSError:
                pass
    return sliced_files, notes

ComputeStatus = Literal[
    "COMPLETED",
    "SKIPPED_NO_RAW_FILES",
    "SKIPPED_MISSING_TOOLS",
    "FAILED",
]


def _is_no_network_active() -> bool:
    """Return True when `NO_NETWORK=1` (or true/yes) disables live cloud/network calls."""
    return os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}


def _default_models_config_path() -> Optional[Path]:
    candidate = Path(__file__).resolve().parents[3] / "config" / "models.yaml"
    return candidate if candidate.is_file() else None


def load_compute_config(config_path: Optional[Path | str] = None) -> dict[str, Any]:
    """Load the `compute:` section from `config/models.yaml` with verified Phase 1 defaults."""
    defaults: dict[str, Any] = {
        "default_backend": "local",
        "allowed_backends": ["local", "colab", "gcp-batch"],
        "local": {
            "min_free_disk_gib": 20.0,
            "input_size_multiplier": 3.5,
            "allowed_runtimes": ["native", "docker"],
            "default_runtime": "native",
        },
        "colab": {
            "min_verified_version": "0.8.1",
            "max_upload_download_mb": DEFAULT_COLAB_MAX_UPLOAD_MB,
            "mandatory_timeout_sec": DEFAULT_COLAB_MANDATORY_TIMEOUT_SEC,
            "default_gpu": "none",
            "harness_gpu_choices": ["none", "T4", "L4", "G4", "H100", "A100"],
            "colab_cli_gpu_whitelist": ["T4", "L4", "G4", "H100", "A100"],
            "omit_gpu_flag_when_none": True,
            "required_ssh_key_types": list(DEFAULT_COLAB_SSH_KEY_TYPES),
        },
        "gcp_batch": {
            "provisioning_model": DEFAULT_GCP_PROVISIONING_MODEL,
            "preemption_retry_exit_codes": list(DEFAULT_GCP_PREEMPTION_EXIT_CODES),
            "max_retry_count": DEFAULT_GCP_MAX_RETRY_COUNT,
            "local_ssd_gb": DEFAULT_GCP_LOCAL_SSD_GB,
            "machine_types": list(DEFAULT_GCP_MACHINE_TYPES),
        },
    }
    path = Path(config_path) if config_path is not None else _default_models_config_path()
    if path is not None and path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, Mapping) and isinstance(loaded.get("compute"), Mapping):
            raw_compute = loaded["compute"]
            for section in ("local", "colab", "gcp_batch"):
                if isinstance(raw_compute.get(section), Mapping):
                    defaults[section] = {**defaults[section], **dict(raw_compute[section])}
            for top_k in ("default_backend", "allowed_backends"):
                if top_k in raw_compute:
                    defaults[top_k] = raw_compute[top_k]
    return defaults


def _is_raw_sequencing_file(path: Path) -> bool:
    name_low = path.name.lower()
    return any(name_low.endswith(sfx) for sfx in RAW_SEQUENCING_SUFFIXES)


def discover_raw_sequencing_files(
    genomics_dir: Path | str,
) -> tuple[list[Path], int, int]:
    """Discover raw BAM/CRAM/FASTQ files under `genomics_dir`, excluding OS junk like `.DS_Store`.

    Returns `(files, total_size_bytes, excluded_junk_count)`.
    """
    root = Path(genomics_dir)
    if not root.exists():
        return [], 0, 0
    if root.is_file():
        if is_junk_file(root):
            return [], 0, 1
        if _is_raw_sequencing_file(root):
            return [root], root.stat().st_size, 0
        return [], 0, 0

    files: list[Path] = []
    excluded_junk = 0
    total_size = 0
    for child in sorted(root.rglob("*")):
        if not child.is_file():
            continue
        if is_junk_file(child):
            excluded_junk += 1
            continue
        if _is_raw_sequencing_file(child):
            files.append(child)
            total_size += child.stat().st_size
    return files, total_size, excluded_junk


def _format_cmd_preview(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


class ComputeExecutionResult(BaseModel):
    """Typed execution outcome returned by Stage 2C compute backends."""

    model_config = ConfigDict(allow_inf_nan=False)

    backend: Literal["local", "colab", "gcp-batch"]
    status: ComputeStatus
    metrics_json_path: Optional[str] = None
    command_preview: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    teardown_verified: bool = False
    job_spec: Optional[dict[str, Any]] = None
    script_path: Optional[str] = None
    disk_preflight: Optional[dict[str, Any]] = None
    report: Optional[Stage2CBamReport] = None

    @field_validator("backend", mode="before")
    @classmethod
    def _coerce_backend(cls, value: Any) -> Any:
        if isinstance(value, ComputeBackend):
            return value.value
        return value


class LocalComputeBackend:
    """Local Stage 2C compute backend enforcing disk preflight (`>= max(20 GiB, 3.5x input)`)."""

    def __init__(
        self,
        *,
        min_free_disk_gib: Optional[float] = None,
        input_size_multiplier: Optional[float] = None,
        runtime: Literal["native", "docker"] = "native",
        min_mapq_clean: int = 60,
        reference_fasta: Optional[Path | str] = None,
        reference_assembly: str = "unspecified",
        config_path: Optional[Path | str] = None,
    ) -> None:
        cfg = load_compute_config(config_path)["local"]
        self.min_free_disk_gib = float(
            cfg["min_free_disk_gib"] if min_free_disk_gib is None else min_free_disk_gib
        )
        self.input_size_multiplier = float(
            cfg["input_size_multiplier"] if input_size_multiplier is None else input_size_multiplier
        )
        if runtime not in ("native", "docker"):
            raise ValueError(f"Unsupported local runtime {runtime!r}; allowed: ('native', 'docker')")
        self.runtime = runtime
        self.min_mapq_clean = int(min_mapq_clean)
        self.reference_fasta = reference_fasta
        self.reference_assembly = reference_assembly

    def execute(
        self,
        *,
        genomics_dir: Path | str,
        work_dir: Path | str,
        loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]] = (),
        runner: Optional[CommandRunner] = None,
        which_fn: Optional[Callable[[str], Optional[str]]] = None,
        disk_preflight_fn: Optional[Callable[..., tuple[bool, int, int]]] = None,
    ) -> ComputeExecutionResult:
        """Run Stage 2C locally after enforcing disk preflight and tool checks."""
        raw_files, total_bytes, _ = discover_raw_sequencing_files(genomics_dir)
        if not raw_files:
            return ComputeExecutionResult(
                backend="local",
                status="SKIPPED_NO_RAW_FILES",
                warnings=["No raw BAM/CRAM/FASTQ files discovered in genomics_dir."],
                teardown_verified=True,
            )

        work_path = Path(work_dir)
        preflight_checker = disk_preflight_fn or check_local_disk_preflight
        ok, free_bytes, required_bytes = preflight_checker(
            work_path,
            total_bytes,
            min_free_gib=self.min_free_disk_gib,
            multiplier=self.input_size_multiplier,
        )
        preflight_info = {
            "ok": ok,
            "free_bytes": free_bytes,
            "required_bytes": required_bytes,
            "input_size_bytes": total_bytes,
            "min_free_disk_gib": self.min_free_disk_gib,
            "input_size_multiplier": self.input_size_multiplier,
        }
        if not ok:
            return ComputeExecutionResult(
                backend="local",
                status="FAILED",
                warnings=[
                    f"Local disk preflight failed: free={free_bytes:,} bytes < "
                    f"required={required_bytes:,} bytes "
                    f"(requires >= max({self.min_free_disk_gib:g} GiB, {self.input_size_multiplier:g}x input))."
                ],
                teardown_verified=True,
                disk_preflight=preflight_info,
            )

        tools = check_bioinformatics_tools(which_fn=which_fn)
        has_alignments = any(p.suffix.lower() in ALIGNMENT_SUFFIXES for p in raw_files)
        if not has_alignments:
            return ComputeExecutionResult(
                backend="local",
                status="SKIPPED_NO_RAW_FILES",
                warnings=[
                    "Discovered FASTQ file(s) only; Stage 2C local extractor requires aligned .bam/.cram files."
                ],
                teardown_verified=True,
                disk_preflight=preflight_info,
            )
        if runner is None and self.runtime == "docker":
            return ComputeExecutionResult(
                backend="local",
                status="FAILED",
                warnings=[
                    "Docker runtime execution is not implemented in LocalComputeBackend; use runtime='native'."
                ],
                teardown_verified=True,
                disk_preflight=preflight_info,
            )
        if runner is None and has_alignments and not tools.get("samtools"):
            return ComputeExecutionResult(
                backend="local",
                status="SKIPPED_MISSING_TOOLS",
                warnings=["Required local bioinformatics binary 'samtools' was not found on PATH."],
                teardown_verified=True,
                disk_preflight=preflight_info,
            )

        work_path.mkdir(parents=True, exist_ok=True)
        out_json = work_path / "raw_bam_metrics_neutral.json"
        cmd_preview = [
            f"samtools mpileup -q 0 / -q {self.min_mapq_clean} ({len(loci_specs)} locus spec(s), "
            f"{len(raw_files)} raw file(s), runtime={self.runtime})"
        ]

        try:
            report = run_local_bam_forensics(
                genomics_dir,
                loci_specs,
                output_json_path=out_json,
                min_mapq_clean=self.min_mapq_clean,
                runner=runner,
                reference_fasta=self.reference_fasta,
                reference_assembly=self.reference_assembly,
                which_fn=which_fn,
            )
        except Exception as exc:
            return ComputeExecutionResult(
                backend="local",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=[f"Local BAM forensics failed: {redact_text(str(exc))}"],
                teardown_verified=True,
                disk_preflight=preflight_info,
            )

        return ComputeExecutionResult(
            backend="local",
            status="COMPLETED",
            metrics_json_path=report.output_json_path,
            command_preview=cmd_preview,
            warnings=list(report.warnings),
            teardown_verified=True,
            disk_preflight=preflight_info,
            report=report,
        )


def check_ssh_key_compatibility(
    ssh_dir: Optional[Path | str] = None,
    *,
    required_key_types: Sequence[str] = DEFAULT_COLAB_SSH_KEY_TYPES,
) -> tuple[bool, Optional[str], Optional[Path], list[str]]:
    """Verify presence of an `ed25519` or `ecdsa` SSH key without reading private key material."""
    target_dir = Path(ssh_dir) if ssh_dir is not None else (Path.home() / ".ssh")
    req_norm = tuple(k.strip().lower() for k in required_key_types)
    if not target_dir.is_dir():
        return (
            False,
            None,
            None,
            [f"SSH directory not found; expected one of {req_norm} key types for >50 MB Colab SSH transfer."],
        )

    # 1. Standard key filenames first (never read private key content!); keep pub-only as fallback
    pub_only_fallback: Optional[tuple[bool, str, Optional[Path], list[str]]] = None
    for key_type in req_norm:
        pub_cand = target_dir / f"id_{key_type}.pub"
        priv_cand = target_dir / f"id_{key_type}"
        if priv_cand.is_file():
            return True, key_type, priv_cand, []
        if pub_cand.is_file() and pub_only_fallback is None:
            pub_only_fallback = (
                True,
                key_type,
                None,
                [
                    f"Found only public SSH key '{pub_cand.name}' without matching private key; "
                    f"omitting `-i` so OpenSSH can use ssh-agent/default identity."
                ],
            )

    # 2. Any *.pub header matching ssh-ed25519 / ecdsa-sha2-*
    for pub_file in sorted(target_dir.glob("*.pub")):
        try:
            header = pub_file.read_text(encoding="utf-8", errors="ignore").strip().split()
        except OSError:
            continue
        if not header:
            continue
        key_algo = header[0].lower()
        for key_type in req_norm:
            if key_type == "ed25519" and key_algo == "ssh-ed25519":
                priv_guess = pub_file.with_suffix("")
                if priv_guess.is_file():
                    return True, "ed25519", priv_guess, []
                if pub_only_fallback is None:
                    pub_only_fallback = (
                        True,
                        "ed25519",
                        None,
                        [
                            f"Found only public SSH key '{pub_file.name}' without matching private key; "
                            f"omitting `-i` so OpenSSH can use ssh-agent/default identity."
                        ],
                    )
            if key_type == "ecdsa" and key_algo.startswith("ecdsa-sha2-"):
                priv_guess = pub_file.with_suffix("")
                if priv_guess.is_file():
                    return True, "ecdsa", priv_guess, []
                if pub_only_fallback is None:
                    pub_only_fallback = (
                        True,
                        "ecdsa",
                        None,
                        [
                            f"Found only public SSH key '{pub_file.name}' without matching private key; "
                            f"omitting `-i` so OpenSSH can use ssh-agent/default identity."
                        ],
                    )

    if pub_only_fallback is not None:
        return pub_only_fallback

    return (
        False,
        None,
        None,
        [
            f"No compatible SSH key ({', '.join(req_norm)}) found for >50 MB raw file transfer; "
            f"generate an ed25519 key (e.g. `ssh-keygen -t ed25519`) before using Colab SSH transfer."
        ],
    )


class ColabComputeBackend:
    """Google Colab CLI (`google-colab-cli` v0.8.1) Stage 2C compute backend."""

    def __init__(
        self,
        *,
        colab_gpu: str = "none",
        max_upload_download_mb: Optional[int] = None,
        ssh_host: str = "colab",
        remote_work_dir: str = "/content/stage2c",
        transfer_tool: Literal["rsync", "scp"] = "rsync",
        min_mapq_clean: int = 60,
        reference_assembly: str = "unspecified",
        ssh_dir: Optional[Path | str] = None,
        policy_mode: Optional[CasePolicyMode | str] = None,
        config_path: Optional[Path | str] = None,
    ) -> None:
        resolved_policy = _normalize_case_policy_mode(policy_mode)
        if resolved_policy == CasePolicyMode.PRIVATE_CASE:
            raise PolicyViolationError(
                "ComputeBackend.COLAB is strictly forbidden in PRIVATE_CASE: consumer Google Colab "
                "runtimes lack a HIPAA BAA and cannot process raw patient BAM/CRAM/FASTQ data."
            )
        self.policy_mode = resolved_policy
        cfg = load_compute_config(config_path)["colab"]
        _, cli_gpu = validate_compute_backend(ComputeBackend.COLAB, colab_gpu=colab_gpu)
        self.colab_gpu = colab_gpu
        self.cli_gpu: Optional[str] = cli_gpu  # None when colab_gpu == "none" -> NEVER pass `--gpu none`
        self.max_upload_download_mb = int(
            cfg["max_upload_download_mb"] if max_upload_download_mb is None else max_upload_download_mb
        )
        self.mandatory_timeout_sec = int(cfg.get("mandatory_timeout_sec", DEFAULT_COLAB_MANDATORY_TIMEOUT_SEC))
        self.required_ssh_key_types: tuple[str, ...] = tuple(
            cfg.get("required_ssh_key_types") or DEFAULT_COLAB_SSH_KEY_TYPES
        )
        if transfer_tool not in ("rsync", "scp"):
            raise ValueError(f"Unsupported transfer_tool {transfer_tool!r}; expected 'rsync' or 'scp'")
        clean_host = (ssh_host or "").strip()
        if not clean_host or clean_host.startswith("-") or any(ch.isspace() for ch in clean_host):
            raise ValueError(f"Invalid ssh_host {ssh_host!r}")
        clean_rdir = (remote_work_dir or "").strip().rstrip("/")
        if not clean_rdir or clean_rdir.startswith("-") or any(ch in clean_rdir for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"Invalid remote_work_dir {remote_work_dir!r}")
        self.ssh_host = clean_host
        self.remote_work_dir = clean_rdir
        self.transfer_tool = transfer_tool
        self.min_mapq_clean = int(min_mapq_clean)
        self.reference_assembly = reference_assembly
        self.ssh_dir = ssh_dir

    def build_colab_run_command(
        self,
        remote_script_or_cmd: str,
        *,
        remote_genomics_dir: Optional[str] = None,
        remote_output_json: Optional[str] = None,
    ) -> list[str]:
        """Build `colab run` argv: ALWAYS `--timeout 0`, NEVER `--gpu none`."""
        cmd: list[str] = ["colab", "run", "--timeout", str(self.mandatory_timeout_sec)]
        if self.cli_gpu is not None:
            cmd.extend(["--gpu", self.cli_gpu])
        if remote_genomics_dir and remote_output_json:
            shell_snippet = (
                f"python3 {shlex.quote(remote_script_or_cmd)} "
                f"--genomics-dir {shlex.quote(remote_genomics_dir)} "
                f"--output-json {shlex.quote(remote_output_json)}"
            )
            cmd.append(shell_snippet)
        else:
            cmd.append(remote_script_or_cmd)
        return cmd

    def plan_file_transfers(
        self,
        files: Sequence[Path],
        *,
        ssh_key_path: Optional[Path] = None,
        base_dir: Optional[Path | str] = None,
    ) -> list[dict[str, Any]]:
        """Plan file uploads: `colab upload` for <=50 MB, `rsync`/`scp` over SSH for >50 MB."""
        max_bytes = self.max_upload_download_mb * 1_000_000
        remote_data_dir = f"{self.remote_work_dir}/data"
        base_resolved = Path(base_dir).resolve() if base_dir is not None else None
        used_targets: set[str] = set()
        plan: list[dict[str, Any]] = []
        for fp in files:
            size_bytes = fp.stat().st_size
            rel_name = fp.name
            if base_resolved is not None:
                try:
                    rel_name = fp.resolve().relative_to(base_resolved).as_posix()
                except ValueError:
                    rel_name = fp.name
            remote_target = f"{remote_data_dir}/{rel_name}"
            if remote_target in used_targets:
                stem_parent = Path(rel_name).parent.as_posix()
                prefix = "" if stem_parent == "." else f"{stem_parent}/"
                idx = 2
                while f"{remote_data_dir}/{prefix}{idx}_{fp.name}" in used_targets:
                    idx += 1
                remote_target = f"{remote_data_dir}/{prefix}{idx}_{fp.name}"
            used_targets.add(remote_target)
            if size_bytes <= max_bytes:
                cmd = ["colab", "upload", str(fp), remote_target]
                method = "colab_upload"
            else:
                if self.transfer_tool == "rsync":
                    ssh_cmd = f"ssh -i {shlex.quote(str(ssh_key_path))}" if ssh_key_path else "ssh"
                    cmd = ["rsync", "-avz", "-s", "-e", ssh_cmd, str(fp), f"{self.ssh_host}:{remote_target}"]
                    method = "ssh_rsync"
                else:
                    cmd = ["scp"]
                    if ssh_key_path:
                        cmd.extend(["-i", str(ssh_key_path)])
                    cmd.extend([str(fp), f"{self.ssh_host}:{shlex.quote(remote_target)}"])
                    method = "ssh_scp"
            plan.append(
                {
                    "filename": fp.name,
                    "remote_target": remote_target,
                    "size_bytes": size_bytes,
                    "exceeds_colab_limit": size_bytes > max_bytes,
                    "method": method,
                    "command": cmd,
                }
            )
        return plan

    def execute(
        self,
        *,
        genomics_dir: Path | str,
        work_dir: Path | str,
        loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]] = (),
        runner: Optional[CommandRunner] = None,
        dry_run: bool = False,
        which_fn: Optional[Callable[[str], Optional[str]]] = None,
        policy_mode: Optional[CasePolicyMode | str] = None,
    ) -> ComputeExecutionResult:
        """Prepare worker script, route file transfers, run Colab job, and verify runtime teardown."""
        eff_policy = _normalize_case_policy_mode(policy_mode) or self.policy_mode
        if eff_policy == CasePolicyMode.PRIVATE_CASE:
            raise PolicyViolationError(
                "ComputeBackend.COLAB is strictly forbidden in PRIVATE_CASE: consumer Google Colab "
                "runtimes lack a HIPAA BAA and cannot process raw patient BAM/CRAM/FASTQ data."
            )
        raw_files, _, _ = discover_raw_sequencing_files(genomics_dir)
        if not raw_files:
            return ComputeExecutionResult(
                backend="colab",
                status="SKIPPED_NO_RAW_FILES",
                warnings=["No raw BAM/CRAM/FASTQ files discovered in genomics_dir."],
                teardown_verified=True,
            )

        work_path = Path(work_dir)
        work_path.mkdir(parents=True, exist_ok=True)
        script_path = work_path / "stage2c_colab_worker.py"
        script_src = generate_remote_stage2c_script(
            loci_specs,
            min_mapq_clean=self.min_mapq_clean,
            reference_assembly=self.reference_assembly,
        )
        atomic_write_text(script_path, script_src, mode=0o755)

        # Include paired .bai/.crai indices alongside alignment files BEFORE sizing SSH requirements
        transfer_files: list[Path] = list(raw_files)
        for fp in raw_files:
            for idx_ext in (".bai", ".crai"):
                for cand in (Path(f"{fp}{idx_ext}"), fp.with_suffix(idx_ext)):
                    if cand.is_file() and cand not in transfer_files:
                        transfer_files.append(cand)

        max_bytes = self.max_upload_download_mb * 1_000_000
        needs_ssh = any(fp.stat().st_size > max_bytes for fp in transfer_files)
        warnings: list[str] = []
        ssh_key_ok = True
        ssh_key_type: Optional[str] = None
        ssh_key_path: Optional[Path] = None
        if needs_ssh:
            ssh_key_ok, ssh_key_type, ssh_key_path, key_warnings = check_ssh_key_compatibility(
                self.ssh_dir,
                required_key_types=self.required_ssh_key_types,
            )
            warnings.extend(key_warnings)

        transfer_plan = self.plan_file_transfers(
            transfer_files,
            ssh_key_path=ssh_key_path,
            base_dir=genomics_dir,
        )
        remote_script = f"{self.remote_work_dir}/stage2c_colab_worker.py"
        remote_data = f"{self.remote_work_dir}/data"
        remote_output = f"{self.remote_work_dir}/raw_bam_metrics_neutral.json"
        local_output = work_path / "raw_bam_metrics_neutral.json"

        upload_script_cmd = ["colab", "upload", str(script_path), remote_script]
        run_cmd = self.build_colab_run_command(
            remote_script,
            remote_genomics_dir=remote_data,
            remote_output_json=remote_output,
        )
        download_cmd = ["colab", "download", remote_output, str(local_output)]
        teardown_cmd = ["colab", "runtime", "stop"]

        all_cmds: list[list[str]] = [
            upload_script_cmd,
            *[entry["command"] for entry in transfer_plan],
            run_cmd,
            download_cmd,
            teardown_cmd,
        ]
        cmd_preview = [_format_cmd_preview(c) for c in all_cmds]
        plan_payload = {
            "backend": "colab",
            "colab_gpu": self.colab_gpu,
            "cli_gpu_flag_omitted": self.cli_gpu is None,
            "mandatory_timeout_sec": self.mandatory_timeout_sec,
            "max_upload_download_mb": self.max_upload_download_mb,
            "needs_ssh_transfer": needs_ssh,
            "ssh_key_compatible": ssh_key_ok,
            "ssh_key_type": ssh_key_type,
            "transfers": [
                {
                    "filename": t["filename"],
                    "size_bytes": t["size_bytes"],
                    "exceeds_colab_limit": t["exceeds_colab_limit"],
                    "method": t["method"],
                }
                for t in transfer_plan
            ],
        }

        if needs_ssh and not ssh_key_ok and not dry_run:
            return ComputeExecutionResult(
                backend="colab",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=plan_payload,
                script_path=str(script_path),
            )

        if dry_run:
            warnings.append("Dry-run mode: generated Colab worker script and command preview without execution.")
            return ComputeExecutionResult(
                backend="colab",
                status="COMPLETED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=plan_payload,
                script_path=str(script_path),
            )

        if runner is None and _is_no_network_active():
            warnings.append("NO_NETWORK=1 active: refusing live Google Colab CLI cloud execution.")
            return ComputeExecutionResult(
                backend="colab",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=plan_payload,
                script_path=str(script_path),
            )

        resolver = which_fn or shutil.which
        if runner is None and not resolver("colab"):
            warnings.append("Required CLI 'colab' (google-colab-cli >= 0.8.1) not found on PATH.")
            return ComputeExecutionResult(
                backend="colab",
                status="SKIPPED_MISSING_TOOLS",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=plan_payload,
                script_path=str(script_path),
            )

        teardown_verified = False
        exec_error: Optional[str] = None
        try:
            for step_cmd in (upload_script_cmd, *[t["command"] for t in transfer_plan], run_cmd, download_cmd):
                proc = invoke_subprocess_runner(
                    step_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                )
                if proc.returncode != 0:
                    exec_error = (
                        f"Colab step failed (exit {proc.returncode}): {redact_text(proc.stderr.strip())}"
                    )
                    break
        except Exception as exc:
            exec_error = f"Colab execution error: {redact_text(str(exc))}"
        finally:
            try:
                td_proc = invoke_subprocess_runner(
                    teardown_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                )
                teardown_verified = td_proc.returncode == 0
                if not teardown_verified:
                    warnings.append(
                        f"Colab runtime teardown returned exit {td_proc.returncode}: "
                        f"{redact_text(td_proc.stderr.strip())}"
                    )
            except Exception as td_exc:
                teardown_verified = False
                warnings.append(f"Colab runtime teardown check failed: {redact_text(str(td_exc))}")

        if exec_error is not None:
            warnings.append(exec_error)
            return ComputeExecutionResult(
                backend="colab",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=teardown_verified,
                job_spec=plan_payload,
                script_path=str(script_path),
            )

        metrics_path: Optional[str] = str(local_output) if local_output.is_file() else None
        if metrics_path is None:
            warnings.append(
                f"Colab execution completed but expected output JSON was not found locally at {local_output.name}."
            )
        return ComputeExecutionResult(
            backend="colab",
            status="COMPLETED",
            metrics_json_path=metrics_path,
            command_preview=cmd_preview,
            warnings=warnings,
            teardown_verified=teardown_verified,
            job_spec=plan_payload,
            script_path=str(script_path),
        )


class GcpBatchComputeBackend:
    """GCP Batch Spot VM Stage 2C compute backend with exit-50001 retry & `finally` teardown check."""

    def __init__(
        self,
        *,
        gcp_project: Optional[str] = None,
        gcp_region: str = "us-central1",
        machine_type: str = "n2-highmem-8",
        container_image: str = DEFAULT_GCP_CONTAINER_IMAGE,
        gcs_bucket: Optional[str] = None,
        max_run_duration_sec: int = 14_400,
        min_mapq_clean: int = 60,
        reference_assembly: str = "unspecified",
        policy_mode: Optional[CasePolicyMode | str] = None,
        hipaa_baa_confirmed: bool = False,
        no_external_ip: bool = True,
        slice_target_loci_locally: bool = False,
        cleanup_staged_gcs: Optional[bool] = None,
        reference_fasta: Optional[Path | str] = None,
        config_path: Optional[Path | str] = None,
    ) -> None:
        resolved_policy = _normalize_case_policy_mode(policy_mode)
        if resolved_policy == CasePolicyMode.PRIVATE_CASE and not hipaa_baa_confirmed:
            raise PolicyViolationError(
                "GcpBatchComputeBackend in PRIVATE_CASE requires hipaa_baa_confirmed=True "
                "(signed Google Cloud HIPAA BAA + private VPC / bucket controls verified)."
            )
        self.policy_mode = resolved_policy
        self.hipaa_baa_confirmed = bool(hipaa_baa_confirmed)
        self.no_external_ip = bool(no_external_ip)
        self.slice_target_loci_locally = bool(slice_target_loci_locally)
        self.cleanup_staged_gcs = cleanup_staged_gcs
        self.reference_fasta = reference_fasta
        cfg = load_compute_config(config_path)["gcp_batch"]
        self.allowed_machine_types: tuple[str, ...] = tuple(
            cfg.get("machine_types") or DEFAULT_GCP_MACHINE_TYPES
        )
        if machine_type not in self.allowed_machine_types:
            raise ValueError(
                f"Unsupported GCP Batch machine_type {machine_type!r}; "
                f"allowed: {self.allowed_machine_types}"
            )
        self.provisioning_model = str(cfg.get("provisioning_model") or DEFAULT_GCP_PROVISIONING_MODEL)
        self.preemption_retry_exit_codes: tuple[int, ...] = tuple(
            int(c) for c in (cfg.get("preemption_retry_exit_codes") or DEFAULT_GCP_PREEMPTION_EXIT_CODES)
        )
        self.max_retry_count = int(cfg.get("max_retry_count", DEFAULT_GCP_MAX_RETRY_COUNT))
        self.local_ssd_gb = int(cfg.get("local_ssd_gb", DEFAULT_GCP_LOCAL_SSD_GB))
        self.gcp_project = gcp_project
        self.gcp_region = gcp_region
        self.machine_type = machine_type
        self.container_image = container_image
        self.gcs_bucket = gcs_bucket
        self.max_run_duration_sec = int(max_run_duration_sec)
        self.min_mapq_clean = int(min_mapq_clean)
        self.reference_assembly = reference_assembly

    def _validate_gcp_identifiers(self) -> tuple[str, str]:
        project = (self.gcp_project or "").strip()
        region = (self.gcp_region or "").strip()
        if not project or not _SAFE_GCP_TOKEN_RE.match(project):
            raise ValueError(
                f"Valid gcp_project is required for gcp-batch backend, got {self.gcp_project!r}"
            )
        if not region or not _SAFE_GCP_TOKEN_RE.match(region):
            raise ValueError(
                f"Valid gcp_region is required for gcp-batch backend, got {self.gcp_region!r}"
            )
        return project, region

    def _validate_job_name(self, job_name: str) -> str:
        cleaned = (job_name or "").strip()
        if not cleaned or not _SAFE_GCP_TOKEN_RE.match(cleaned):
            raise ValueError(
                f"Invalid GCP Batch job_name {job_name!r}; must match {_SAFE_GCP_TOKEN_RE.pattern}"
            )
        return cleaned

    def build_spot_job_spec(
        self,
        *,
        job_name: str,
        worker_script_mount_path: Optional[str] = None,
        genomics_mount_path: Optional[str] = None,
        output_json_mount_path: Optional[str] = None,
        gcs_remote_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Construct and validate a GCP Batch Spot VM JSON job specification."""
        safe_job_name = self._validate_job_name(job_name)
        default_root = "/mnt/disks/gcs" if self.gcs_bucket else "/mnt/disks/local_ssd"
        worker_path = worker_script_mount_path or f"{default_root}/stage2c_gcp_worker.py"
        genomics_path = genomics_mount_path or f"{default_root}/genomics"
        output_path = output_json_mount_path or f"{default_root}/raw_bam_metrics_neutral.json"
        cpu_milli, memory_mib = _GCP_MACHINE_RESOURCES.get(self.machine_type, (8_000, 65_536))
        worker_cmd = (
            f"python3 {shlex.quote(worker_path)} "
            f"--genomics-dir {shlex.quote(genomics_path)} "
            f"--output-json {shlex.quote(output_path)}"
        )
        volumes: list[dict[str, Any]] = [
            {
                "deviceName": "local-ssd-0",
                "mountPath": "/mnt/disks/local_ssd",
            }
        ]
        if self.gcs_bucket:
            remote_path = (
                gcs_remote_path.strip().removeprefix("gs://").strip("/")
                if gcs_remote_path
                else self.gcs_bucket.strip().removeprefix("gs://").lstrip("/")
            )
            volumes.append(
                {
                    "gcs": {"remotePath": remote_path},
                    "mountPath": "/mnt/disks/gcs",
                }
            )

        spec: dict[str, Any] = {
            "taskGroups": [
                {
                    "taskSpec": {
                        "runnables": [
                            {
                                "container": {
                                    "imageUri": self.container_image,
                                    "entrypoint": "/bin/bash",
                                    "commands": ["-c", worker_cmd],
                                }
                            }
                        ],
                        "computeResource": {
                            "cpuMilli": cpu_milli,
                            "memoryMib": memory_mib,
                            "bootDiskMib": 51_200,
                        },
                        "maxRetryCount": self.max_retry_count,
                        "maxRunDuration": f"{self.max_run_duration_sec}s",
                        "lifecyclePolicies": [
                            {
                                "action": "RETRY_TASK",
                                "actionCondition": {
                                    "exitCodes": list(self.preemption_retry_exit_codes),
                                },
                            }
                        ],
                        "volumes": volumes,
                    },
                    "taskCount": 1,
                    "parallelism": 1,
                }
            ],
            "allocationPolicy": {
                "instances": [
                    {
                        "policy": {
                            "machineType": self.machine_type,
                            "provisioningModel": self.provisioning_model,
                            "disks": [
                                {
                                    "newDisk": {
                                        "type": "local-ssd",
                                        "sizeGb": self.local_ssd_gb,
                                    },
                                    "deviceName": "local-ssd-0",
                                }
                            ],
                        }
                    }
                ],
                "labels": {
                    "second-look-stage": "stage2c-bam-forensics",
                    "second-look-job": re.sub(r"[^a-z0-9_-]", "-", safe_job_name.lower())[:63],
                },
                **(
                    {
                        "network": {
                            "networkInterfaces": [
                                {
                                    "noExternalIpAddress": True,
                                }
                            ]
                        }
                    }
                    if self.no_external_ip
                    else {}
                ),
            },
            "logsPolicy": {
                "destination": "CLOUD_LOGGING",
            },
        }
        return spec

    def _verify_teardown(
        self,
        *,
        job_name: str,
        project: str,
        region: str,
        runner: Optional[CommandRunner],
        warnings: list[str],
        gcs_job_uri: Optional[str] = None,
        cleanup_gcs: bool = False,
    ) -> bool:
        """Verify job reached terminal state (deleting if active) and 0 active VMs remain."""
        safe_name = self._validate_job_name(job_name)
        describe_cmd = [
            "gcloud",
            "batch",
            "jobs",
            "describe",
            safe_name,
            "--project",
            project,
            "--location",
            region,
            "--format",
            "json",
        ]
        delete_cmd = [
            "gcloud",
            "batch",
            "jobs",
            "delete",
            safe_name,
            "--project",
            project,
            "--location",
            region,
            "--quiet",
        ]
        safe_job_label = re.sub(r"[^a-z0-9_-]", "-", safe_name.lower())[:63]
        safe_name_regex = re.escape(safe_name)
        vm_list_cmd = [
            "gcloud",
            "compute",
            "instances",
            "list",
            "--project",
            project,
            "--filter",
            f"labels.second-look-job={safe_job_label} OR name~{safe_name_regex}",
            "--format",
            "json",
        ]

        job_terminal = False
        try:
            desc_proc = invoke_subprocess_runner(
                describe_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
            )
            if desc_proc.returncode == 0 and (desc_proc.stdout or "").strip():
                try:
                    desc_obj = json.loads(desc_proc.stdout)
                except ValueError:
                    desc_obj = {}
                state = str(
                    (desc_obj.get("status") or {}).get("state")
                    if isinstance(desc_obj, Mapping) and isinstance(desc_obj.get("status"), Mapping)
                    else desc_obj.get("state", "")
                    if isinstance(desc_obj, Mapping)
                    else ""
                ).upper()
                if state in _TERMINAL_GCP_JOB_STATES:
                    job_terminal = True
                else:
                    del_proc = invoke_subprocess_runner(
                        delete_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                    )
                    job_terminal = del_proc.returncode == 0
                    if not job_terminal:
                        warnings.append(
                            f"GCP Batch teardown delete failed for {safe_name} (state={state or 'UNKNOWN'}): "
                            f"{redact_text(del_proc.stderr.strip())}"
                        )
            else:
                desc_err_low = (desc_proc.stderr or "").lower()
                is_not_found = any(
                    tok in desc_err_low
                    for tok in ("not found", "not_found", "was not found", "does not exist", "404")
                )
                if is_not_found:
                    job_terminal = True
                else:
                    job_terminal = False
                    warnings.append(
                        f"GCP Batch job describe failed during teardown (exit {desc_proc.returncode}): "
                        f"{redact_text((desc_proc.stderr or '').strip())}"
                    )
        except Exception as exc:
            warnings.append(f"GCP Batch job state teardown check failed: {redact_text(str(exc))}")
            job_terminal = False

        zero_active_vms = False
        try:
            vm_proc = invoke_subprocess_runner(
                vm_list_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
            )
            if vm_proc.returncode == 0:
                raw_out = (vm_proc.stdout or "").strip() or "[]"
                parsed = json.loads(raw_out)
                if isinstance(parsed, list):
                    active = [
                        vm
                        for vm in parsed
                        if not isinstance(vm, Mapping)
                        or str(vm.get("status", "RUNNING")).upper() not in {"TERMINATED", "STOPPED"}
                    ]
                    zero_active_vms = len(active) == 0
                    if not zero_active_vms:
                        warnings.append(
                            f"GCP Batch teardown verification found {len(active)} active VM(s) remaining for {job_name}."
                        )
                else:
                    warnings.append("Unexpected non-list JSON from gcloud compute instances list during teardown.")
            else:
                warnings.append(
                    f"GCP Batch VM teardown check failed (exit {vm_proc.returncode}): "
                    f"{redact_text(vm_proc.stderr.strip())}"
                )
        except Exception as exc:
            warnings.append(f"GCP Batch VM teardown check error: {redact_text(str(exc))}")

        gcs_cleaned = True
        if cleanup_gcs and gcs_job_uri:
            rm_cmd = ["gcloud", "storage", "rm", "--recursive", gcs_job_uri]
            try:
                rm_proc = invoke_subprocess_runner(
                    rm_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                )
                if rm_proc.returncode != 0:
                    rm_err = (rm_proc.stderr or "").lower()
                    if not any(tok in rm_err for tok in ("not found", "matched no objects", "404")):
                        gcs_cleaned = False
                        warnings.append(
                            f"GCP Batch teardown failed to delete staged GCS objects at {gcs_job_uri} "
                            f"(exit {rm_proc.returncode}): {redact_text((rm_proc.stderr or '').strip())}"
                        )
            except Exception as rm_exc:
                gcs_cleaned = False
                warnings.append(
                    f"GCP Batch teardown error while deleting staged GCS objects at {gcs_job_uri}: "
                    f"{redact_text(str(rm_exc))}"
                )

        return bool(job_terminal and zero_active_vms and gcs_cleaned)

    def execute(
        self,
        *,
        genomics_dir: Path | str,
        work_dir: Path | str,
        loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]] = (),
        runner: Optional[CommandRunner] = None,
        dry_run: bool = False,
        job_name: Optional[str] = None,
        which_fn: Optional[Callable[[str], Optional[str]]] = None,
        policy_mode: Optional[CasePolicyMode | str] = None,
        hipaa_baa_confirmed: Optional[bool] = None,
    ) -> ComputeExecutionResult:
        """Emit Spot VM Batch job spec, submit via `gcloud`, and verify 0-VM + GCS teardown in `finally`."""
        eff_policy = _normalize_case_policy_mode(policy_mode) or self.policy_mode
        eff_baa = self.hipaa_baa_confirmed if hipaa_baa_confirmed is None else bool(hipaa_baa_confirmed)
        if eff_policy == CasePolicyMode.PRIVATE_CASE and not eff_baa:
            raise PolicyViolationError(
                "GcpBatchComputeBackend in PRIVATE_CASE requires hipaa_baa_confirmed=True "
                "(signed Google Cloud HIPAA BAA + private VPC / bucket controls verified)."
            )
        raw_files, _, _ = discover_raw_sequencing_files(genomics_dir)
        if not raw_files:
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="SKIPPED_NO_RAW_FILES",
                warnings=["No raw BAM/CRAM/FASTQ files discovered in genomics_dir."],
                teardown_verified=True,
            )

        project, region = self._validate_gcp_identifiers()
        resolved_job_name = self._validate_job_name(job_name or f"stage2c-bam-{uuid.uuid4().hex[:10]}")

        work_path = Path(work_dir)
        work_path.mkdir(parents=True, exist_ok=True)
        script_path = work_path / "stage2c_gcp_worker.py"
        job_spec_path = work_path / "gcp_batch_job_spec.json"
        local_output = work_path / "raw_bam_metrics_neutral.json"

        script_src = generate_remote_stage2c_script(
            loci_specs,
            min_mapq_clean=self.min_mapq_clean,
            reference_assembly=self.reference_assembly,
        )
        atomic_write_text(script_path, script_src, mode=0o755)

        gcs_remote_prefix: Optional[str] = None
        gcs_job_uri: Optional[str] = None
        stage_cmds: list[list[str]] = []
        download_cmd: Optional[list[str]] = None
        slicing_notes: list[str] = []
        effective_stage_root = Path(genomics_dir).resolve()
        effective_raw_files = list(raw_files)

        resolver_early = which_fn or shutil.which
        should_slice_mini_bams = (
            self.slice_target_loci_locally
            or (
                eff_policy == CasePolicyMode.PRIVATE_CASE
                and bool(loci_specs)
                and not dry_run
                and (runner is None and bool(resolver_early("samtools")))
            )
        )
        if should_slice_mini_bams and loci_specs and not dry_run:
            sliced_dir = work_path / "sliced_mini_bams"
            sliced_bams, slice_msgs = slice_target_loci_mini_bams(
                genomics_dir,
                sliced_dir,
                loci_specs,
                strip_phi_headers=True,
                reference_fasta=self.reference_fasta,
                runner=runner,
            )
            slicing_notes.extend(slice_msgs)
            if sliced_bams:
                effective_stage_root = sliced_dir.resolve()
                effective_raw_files = sliced_bams
            elif eff_policy == CasePolicyMode.PRIVATE_CASE and self.slice_target_loci_locally:
                return ComputeExecutionResult(
                    backend="gcp-batch",
                    status="FAILED",
                    warnings=[
                        "PRIVATE_CASE local target-locus mini-BAM slicing produced 0 sliced BAMs; "
                        "refusing to upload unsliced whole-genome alignment files.",
                        *slicing_notes,
                    ],
                    teardown_verified=True,
                )

        if self.gcs_bucket:
            bucket_clean = self.gcs_bucket.strip().removeprefix("gs://").strip("/")
            gcs_remote_prefix = f"{bucket_clean}/stage2c/{resolved_job_name}"
            gcs_job_uri = f"gs://{gcs_remote_prefix}"
            stage_cmds.append(
                ["gcloud", "storage", "cp", str(script_path), f"{gcs_job_uri}/stage2c_gcp_worker.py"]
            )
            gen_root_resolved = effective_stage_root
            files_to_stage: list[Path] = []
            seen_stage: set[Path] = set()
            for rf in effective_raw_files:
                rf_resolved = rf.resolve()
                if rf_resolved not in seen_stage:
                    files_to_stage.append(rf)
                    seen_stage.add(rf_resolved)
                for idx_ext in (".bai", ".crai", ".csi", ".tbi"):
                    cand_idx = Path(f"{rf}{idx_ext}")
                    if cand_idx.is_file() and cand_idx.resolve() not in seen_stage:
                        files_to_stage.append(cand_idx)
                        seen_stage.add(cand_idx.resolve())
            for fp in files_to_stage:
                fp_resolved = fp.resolve()
                rel_p = (
                    fp_resolved.relative_to(gen_root_resolved).as_posix()
                    if fp_resolved.is_relative_to(gen_root_resolved)
                    else fp.name
                )
                stage_cmds.append(
                    ["gcloud", "storage", "cp", str(fp), f"{gcs_job_uri}/genomics/{rel_p}"]
                )
            download_cmd = [
                "gcloud",
                "storage",
                "cp",
                f"{gcs_job_uri}/raw_bam_metrics_neutral.json",
                str(local_output),
            ]

        job_spec = self.build_spot_job_spec(
            job_name=resolved_job_name,
            gcs_remote_path=gcs_remote_prefix,
        )
        atomic_write_json(job_spec_path, job_spec)

        submit_cmd = [
            "gcloud",
            "batch",
            "jobs",
            "submit",
            resolved_job_name,
            "--project",
            project,
            "--location",
            region,
            "--config",
            str(job_spec_path),
            "--format",
            "json",
        ]
        describe_cmd = [
            "gcloud",
            "batch",
            "jobs",
            "describe",
            resolved_job_name,
            "--project",
            project,
            "--location",
            region,
            "--format",
            "json",
        ]
        safe_job_label = re.sub(r"[^a-z0-9_-]", "-", resolved_job_name.lower())[:63]
        safe_name_regex = re.escape(resolved_job_name)
        vm_check_cmd = [
            "gcloud",
            "compute",
            "instances",
            "list",
            "--project",
            project,
            "--filter",
            f"labels.second-look-job={safe_job_label} OR name~{safe_name_regex}",
            "--format",
            "json",
        ]
        cmd_preview = [
            *[_format_cmd_preview(c) for c in stage_cmds],
            _format_cmd_preview(submit_cmd),
            _format_cmd_preview(describe_cmd),
            *([_format_cmd_preview(download_cmd)] if download_cmd is not None else []),
            _format_cmd_preview(vm_check_cmd),
        ]
        warnings: list[str] = list(slicing_notes)

        if dry_run:
            warnings.append("Dry-run mode: generated validated GCP Batch Spot VM JSON spec without submission.")
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="COMPLETED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=job_spec,
                script_path=str(script_path),
            )

        if runner is None and _is_no_network_active():
            warnings.append("NO_NETWORK=1 active: refusing live GCP Batch cloud job submission.")
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=job_spec,
                script_path=str(script_path),
            )

        if not self.gcs_bucket:
            warnings.append(
                "gcs_bucket is required for gcp-batch execution so the worker script and genome "
                "files can be staged to the VM and output JSON retrieved; refusing to submit an empty job."
            )
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=job_spec,
                script_path=str(script_path),
            )

        resolver = which_fn or shutil.which
        if runner is None and not resolver("gcloud"):
            warnings.append("Required CLI 'gcloud' not found on PATH for gcp-batch backend.")
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="SKIPPED_MISSING_TOOLS",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=True,
                job_spec=job_spec,
                script_path=str(script_path),
            )

        teardown_verified = False
        exec_error: Optional[str] = None
        submitted_or_attempted = False
        staged_any_object = False
        effective_cleanup_gcs = (
            self.cleanup_staged_gcs
            if self.cleanup_staged_gcs is not None
            else (runner is None or eff_policy == CasePolicyMode.PRIVATE_CASE)
        )
        try:
            for sc in stage_cmds:
                stage_proc = invoke_subprocess_runner(
                    sc, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                )
                if stage_proc.returncode != 0:
                    exec_error = (
                        f"gcloud storage staging failed (exit {stage_proc.returncode}): "
                        f"{redact_text(stage_proc.stderr.strip())}"
                    )
                    break
                staged_any_object = True

            if exec_error is None:
                submitted_or_attempted = True
                submit_proc = invoke_subprocess_runner(
                    submit_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                )
                if submit_proc.returncode != 0:
                    exec_error = (
                        f"gcloud batch jobs submit failed (exit {submit_proc.returncode}): "
                        f"{redact_text(submit_proc.stderr.strip())}"
                    )
                elif runner is None:
                    # Poll async GCP Batch job until terminal state so finally teardown does not kill a newly submitted job.
                    max_polls = max(1, self.max_run_duration_sec // 10)
                    for poll_idx in range(max_polls):
                        poll_proc = invoke_subprocess_runner(
                            describe_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                        )
                        if poll_proc.returncode != 0:
                            exec_error = (
                                f"gcloud batch jobs describe failed while waiting for completion "
                                f"(exit {poll_proc.returncode}): {redact_text(poll_proc.stderr.strip())}"
                            )
                            break
                        try:
                            poll_obj = json.loads(poll_proc.stdout or "{}")
                        except ValueError:
                            poll_obj = {}
                        state = str(
                            (poll_obj.get("status") or {}).get("state")
                            if isinstance(poll_obj, Mapping) and isinstance(poll_obj.get("status"), Mapping)
                            else poll_obj.get("state", "")
                            if isinstance(poll_obj, Mapping)
                            else ""
                        ).upper()
                        if state in _TERMINAL_GCP_JOB_STATES:
                            if state != "SUCCEEDED":
                                exec_error = f"GCP Batch job {resolved_job_name} ended in state {state}."
                            break
                        if poll_idx + 1 < max_polls:
                            time.sleep(10.0)
                    else:
                        exec_error = f"Timed out waiting for GCP Batch job {resolved_job_name} to reach terminal state."

            if exec_error is None and download_cmd is not None:
                dl_proc = invoke_subprocess_runner(
                    download_cmd, runner=runner, timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC
                )
                if dl_proc.returncode != 0:
                    exec_error = (
                        f"gcloud storage output retrieval failed (exit {dl_proc.returncode}): "
                        f"{redact_text(dl_proc.stderr.strip())}"
                    )
        except Exception as exc:
            exec_error = f"GCP Batch submission raised error: {redact_text(str(exc))}"
        finally:
            if submitted_or_attempted:
                teardown_verified = self._verify_teardown(
                    job_name=resolved_job_name,
                    project=project,
                    region=region,
                    runner=runner,
                    warnings=warnings,
                    gcs_job_uri=gcs_job_uri,
                    cleanup_gcs=effective_cleanup_gcs,
                )
            elif staged_any_object and effective_cleanup_gcs and gcs_job_uri:
                rm_proc = invoke_subprocess_runner(
                    ["gcloud", "storage", "rm", "--recursive", gcs_job_uri],
                    runner=runner,
                    timeout_sec=DEFAULT_CLOUD_CLI_TIMEOUT_SEC,
                )
                teardown_verified = rm_proc.returncode == 0
                if not teardown_verified:
                    warnings.append(
                        f"GCP Batch staging rollback failed to delete {gcs_job_uri} "
                        f"(exit {rm_proc.returncode}): {redact_text((rm_proc.stderr or '').strip())}"
                    )
            else:
                teardown_verified = True

        if exec_error is not None:
            warnings.append(exec_error)
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=teardown_verified,
                job_spec=job_spec,
                script_path=str(script_path),
            )

        if not local_output.is_file():
            warnings.append(
                f"GCP Batch execution finished but output JSON was not retrieved at {local_output.name}; "
                "refusing to mark COMPLETED."
            )
            return ComputeExecutionResult(
                backend="gcp-batch",
                status="FAILED",
                command_preview=cmd_preview,
                warnings=warnings,
                teardown_verified=teardown_verified,
                job_spec=job_spec,
                script_path=str(script_path),
            )
        return ComputeExecutionResult(
            backend="gcp-batch",
            status="COMPLETED",
            metrics_json_path=str(local_output),
            command_preview=cmd_preview,
            warnings=warnings,
            teardown_verified=teardown_verified,
            job_spec=job_spec,
            script_path=str(script_path),
        )


def dispatch_stage2c_compute(
    compute_backend: str | ComputeBackend,
    *,
    genomics_dir: Path | str,
    work_dir: Path | str,
    loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]] = (),
    colab_gpu: str = "none",
    gcp_project: Optional[str] = None,
    gcp_region: str = "us-central1",
    gcs_bucket: Optional[str] = None,
    runner: Optional[CommandRunner] = None,
    dry_run: bool = False,
    machine_type: str = "n2-highmem-8",
    min_mapq_clean: int = 60,
    reference_fasta: Optional[Path | str] = None,
    reference_assembly: str = "unspecified",
    ssh_dir: Optional[Path | str] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
    disk_preflight_fn: Optional[Callable[..., tuple[bool, int, int]]] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    hipaa_baa_confirmed: bool = False,
    slice_target_loci_locally: bool = False,
    cleanup_staged_gcs: Optional[bool] = None,
) -> ComputeExecutionResult:
    """Route Stage 2C BAM/FASTQ forensics across `local`, `colab`, and `gcp-batch`."""
    resolved_backend, _ = validate_compute_backend(compute_backend, colab_gpu=colab_gpu)
    resolved_policy = _normalize_case_policy_mode(policy_mode)

    if resolved_backend == ComputeBackend.LOCAL:
        backend = LocalComputeBackend(
            min_mapq_clean=min_mapq_clean,
            reference_fasta=reference_fasta,
            reference_assembly=reference_assembly,
        )
        return backend.execute(
            genomics_dir=genomics_dir,
            work_dir=work_dir,
            loci_specs=loci_specs,
            runner=runner,
            which_fn=which_fn,
            disk_preflight_fn=disk_preflight_fn,
        )

    if resolved_backend == ComputeBackend.COLAB:
        colab_backend = ColabComputeBackend(
            colab_gpu=colab_gpu,
            min_mapq_clean=min_mapq_clean,
            reference_assembly=reference_assembly,
            ssh_dir=ssh_dir,
            policy_mode=resolved_policy,
        )
        return colab_backend.execute(
            genomics_dir=genomics_dir,
            work_dir=work_dir,
            loci_specs=loci_specs,
            runner=runner,
            dry_run=dry_run,
            which_fn=which_fn,
            policy_mode=resolved_policy,
        )

    gcp_backend = GcpBatchComputeBackend(
        gcp_project=gcp_project,
        gcp_region=gcp_region,
        gcs_bucket=gcs_bucket,
        machine_type=machine_type,
        min_mapq_clean=min_mapq_clean,
        reference_assembly=reference_assembly,
        policy_mode=resolved_policy,
        hipaa_baa_confirmed=hipaa_baa_confirmed,
        slice_target_loci_locally=slice_target_loci_locally,
        cleanup_staged_gcs=cleanup_staged_gcs,
        reference_fasta=reference_fasta,
    )
    return gcp_backend.execute(
        genomics_dir=genomics_dir,
        work_dir=work_dir,
        loci_specs=loci_specs,
        runner=runner,
        dry_run=dry_run,
        which_fn=which_fn,
        policy_mode=resolved_policy,
        hipaa_baa_confirmed=hipaa_baa_confirmed,
    )
