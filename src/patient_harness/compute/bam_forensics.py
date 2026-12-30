"""Stage 2C deterministic 0-token BAM/CRAM/FASTQ forensics extractors.

Provides pure-Python, offline-testable bioinformatics parsers alongside
injectable-runner `samtools` wrappers that emit strictly neutral
`raw_bam_metrics_neutral.json` payloads directly consumable by Stage 2B
(`patient_harness.forensics.local_omics_forensics`).

Zero network calls, zero hardcoded case/gene rules, zero secrets or home paths
written into neutral outputs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import inspect
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_text
from patient_harness.ingest.clinical_folder_adapter import is_junk_file

NEUTRAL_MEASUREMENT_POLICY: str = (
    "Raw coordinate-indexed sequencing read counts, MAPQ strata, "
    "exon depths, splice junction counts, and repeat lengths only."
)

ALIGNMENT_SUFFIXES: frozenset[str] = frozenset({".bam", ".cram"})
RAW_SEQUENCING_SUFFIXES: tuple[str, ...] = (
    ".bam",
    ".cram",
    ".fastq.gz",
    ".fq.gz",
    ".fastq",
    ".fq",
)
DEFAULT_GC_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 45.0),
    (45.0, 55.0),
    (55.0, 65.0),
    (65.0, 100.0),
)

_CIGAR_TOKEN_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_VALID_BASES: tuple[str, ...] = ("A", "C", "G", "T", "N")
DEFAULT_SAMTOOLS_TIMEOUT_SEC: int = 1800

CommandRunner = Callable[..., Any]


def check_bioinformatics_tools(
    *,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> dict[str, Optional[str]]:
    """Locate bioinformatics CLI tools (`samtools`, `bcftools`, `minimap2`, `bedtools`, `bgzip`/`htslib`)."""
    resolver = which_fn or shutil.which
    samtools = resolver("samtools")
    bcftools = resolver("bcftools")
    minimap2 = resolver("minimap2")
    bedtools = resolver("bedtools")
    bgzip = resolver("bgzip")
    tabix = resolver("tabix")
    htsfile = resolver("htsfile")
    return {
        "samtools": samtools,
        "bcftools": bcftools,
        "minimap2": minimap2,
        "bedtools": bedtools,
        "bgzip": bgzip,
        "tabix": tabix,
        "htslib": htsfile or bgzip or tabix,
    }


def invoke_subprocess_runner(
    cmd: Sequence[str],
    *,
    runner: Optional[CommandRunner] = None,
    timeout_sec: Optional[int] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a CLI command via `subprocess.run` or an injectable offline test runner."""
    argv = [str(part) for part in cmd]
    if runner is None:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )

    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(runner)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw or "capture_output" in params:
            kwargs["capture_output"] = True
        if has_var_kw or "text" in params:
            kwargs["text"] = True
        if has_var_kw or "check" in params:
            kwargs["check"] = False
        if timeout_sec is not None and (has_var_kw or "timeout" in params):
            kwargs["timeout"] = timeout_sec
    except (TypeError, ValueError):
        kwargs = {"capture_output": True, "text": True, "check": False}

    result = runner(argv, **kwargs)
    if isinstance(result, subprocess.CompletedProcess):
        return result
    if isinstance(result, tuple) and len(result) == 3:
        return subprocess.CompletedProcess(argv, int(result[0]), str(result[1]), str(result[2]))
    if isinstance(result, str):
        return subprocess.CompletedProcess(argv, 0, result, "")
    raise TypeError(f"Unsupported runner return type: {type(result).__name__}")


class BamLocusQuery(BaseModel):
    """Typed specification for a coordinate-indexed Stage 2C BAM/CRAM locus measurement."""

    model_config = ConfigDict(allow_inf_nan=False)

    gene: str = Field(min_length=1)
    locus_id: Optional[str] = None
    chrom: str = Field(min_length=1)
    pos_1b: Optional[int] = Field(default=None, ge=1)
    start_1b: Optional[int] = Field(default=None, ge=1)
    end_1b: Optional[int] = Field(default=None, ge=1)
    ref: Optional[str] = None
    alt: Optional[str] = None
    query_kind: Literal[
        "snv_mapq",
        "splice_junctions",
        "tandem_repeat",
        "exon_depth",
        "structural_sv",
        "multi",
    ] = "snv_mapq"
    tracks: list[str] = Field(default_factory=list)
    exon_pairs: list[tuple[int, int, str]] = Field(default_factory=list)
    junction_tolerance_bp: int = Field(default=5, ge=0)
    repeat_unit: Optional[str] = None
    repeat_start_1b: Optional[int] = Field(default=None, ge=1)
    repeat_end_1b: Optional[int] = Field(default=None, ge=1)
    exon_regions: list[dict[str, Any]] = Field(default_factory=list)
    gc_bins: list[tuple[float, float]] = Field(default_factory=lambda: [tuple(b) for b in DEFAULT_GC_BINS])
    control_baseline_ratio: Optional[float] = Field(default=None, gt=0.0)
    tumor_purity: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    reference_assembly: str = "unspecified"

    @model_validator(mode="after")
    def validate_intervals(self) -> "BamLocusQuery":
        if self.start_1b is not None and self.end_1b is not None and self.end_1b < self.start_1b:
            raise ValueError(f"end_1b ({self.end_1b}) must be >= start_1b ({self.start_1b})")
        if (
            self.repeat_start_1b is not None
            and self.repeat_end_1b is not None
            and self.repeat_end_1b < self.repeat_start_1b
        ):
            raise ValueError(
                f"repeat_end_1b ({self.repeat_end_1b}) must be >= repeat_start_1b ({self.repeat_start_1b})"
            )
        return self

    def resolved_locus_id(self) -> str:
        if self.locus_id and self.locus_id.strip():
            return self.locus_id.strip()
        if self.pos_1b is not None:
            return f"{self.gene}_{self.chrom}_{self.pos_1b}"
        if self.start_1b is not None and self.end_1b is not None:
            return f"{self.gene}_{self.chrom}_{self.start_1b}_{self.end_1b}"
        return self.gene.strip()


class BamLocusResult(BaseModel):
    """Strictly neutral numerical Stage 2C measurements for a single locus query."""

    model_config = ConfigDict(allow_inf_nan=False)

    gene: str
    locus_id: str
    chrom: str
    pos_1b: Optional[int] = None
    ref: Optional[str] = None
    alt: Optional[str] = None
    track_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    by_mapq: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    mapq_stratification: dict[str, dict[str, Any]] = Field(default_factory=dict)
    splice_junction_counts: dict[str, int] = Field(default_factory=dict)
    top_splice_junctions: list[dict[str, Any]] = Field(default_factory=list)
    tandem_repeat_alleles: dict[str, dict[str, int]] = Field(default_factory=dict)
    gc_normalized_exons: list[dict[str, Any]] = Field(default_factory=list)
    transcript_exon_dna_rna_depths: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    structural_read_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class Stage2CBamReport(BaseModel):
    """Complete deterministic Stage 2C BAM/CRAM forensics report."""

    model_config = ConfigDict(allow_inf_nan=False)

    schema_version: str = "2.0.0"
    measurement_policy: str = NEUTRAL_MEASUREMENT_POLICY
    reference_assembly: str = "unspecified"
    tools_detected: dict[str, Optional[str]] = Field(default_factory=dict)
    discovered_files: list[dict[str, Any]] = Field(default_factory=list)
    missing_indices: list[str] = Field(default_factory=list)
    excluded_junk_count: int = Field(default=0, ge=0)
    locus_results: list[BamLocusResult] = Field(default_factory=list)
    neutral_metrics: dict[str, Any] = Field(default_factory=dict)
    output_json_path: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


def _extract_pileup_base_strings(mpileup_text: str, ref_base: str) -> tuple[str, list[str]]:
    """Extract read-base columns from raw mpileup text (either full tab lines or bare bases string)."""
    resolved_ref = (ref_base or "").strip().upper()
    base_chunks: list[str] = []
    for raw_line in (mpileup_text or "").splitlines():
        line = raw_line.strip("\r\n")
        if not line.strip():
            continue
        if "\t" in line:
            cols = line.split("\t")
            if len(cols) >= 5 and cols[1].isdigit() and cols[3].isdigit():
                if not resolved_ref or resolved_ref == "N":
                    cand_ref = cols[2].strip().upper()
                    if cand_ref:
                        resolved_ref = cand_ref
                # Support single-BAM (col 4) and multi-BAM (cols 4, 7, 10, ...); skip 0-depth samples individually
                # because `samtools mpileup -a` writes `*` as a placeholder at depth 0.
                for idx in range(4, len(cols), 3):
                    depth_col = cols[idx - 1]
                    if depth_col.isdigit() and int(depth_col) == 0:
                        continue
                    base_chunks.append(cols[idx])
                continue
        base_chunks.append(line.strip())
    return resolved_ref or "N", base_chunks


def parse_mpileup_base_counts(mpileup_text: str, ref_base: str) -> dict[str, Any]:
    """Parse `samtools mpileup` pileup strings into exact A/C/G/T/del/ins counts and strand balance.

    Correctly handles `.` (forward ref), `,` (reverse ref), `^<mq>` (read start + 1-char MQ),
    `$` (read end), `+N<seq>` (insertions), `-N<seq>` (anchored deletions), `*`/`#` (spanning
    deletions), and `>`/`<` (intron reference skips) without double-counting indel bases or MQ chars.
    """
    ref_u, chunks = _extract_pileup_base_strings(mpileup_text, ref_base)
    if ref_u not in _VALID_BASES:
        ref_u = ref_u[0] if ref_u and ref_u[0] in _VALID_BASES else "N"

    counts: dict[str, int] = {"A": 0, "C": 0, "G": 0, "T": 0, "N": 0, "del": 0, "ins": 0}
    strand_counts: dict[str, dict[str, int]] = {
        key: {"+": 0, "-": 0} for key in ("A", "C", "G", "T", "N", "del", "ins")
    }
    indel_counts: Counter[str] = Counter()
    indel_strands: dict[str, dict[str, int]] = defaultdict(lambda: {"+": 0, "-": 0})
    spanning_del = 0
    anchored_del = 0
    skip_n = 0

    for bases in chunks:
        i = 0
        n = len(bases)
        while i < n:
            ch = bases[i]
            if ch == "^":
                # Read segment start marker followed by 1 ASCII mapping-quality byte
                i += 2
                continue
            if ch == "$":
                # Read segment end marker
                i += 1
                continue
            if ch in "+-":
                sign = ch
                i += 1
                num_start = i
                while i < n and bases[i].isdigit():
                    i += 1
                if i == num_start:
                    continue
                indel_len = int(bases[num_start:i])
                indel_seq = bases[i : i + indel_len]
                i += indel_len
                if not indel_seq:
                    continue
                strand = "-" if indel_seq.islower() else "+"
                key = f"{sign}{indel_seq.upper()}"
                indel_counts[key] += 1
                indel_strands[key][strand] += 1
                if sign == "+":
                    counts["ins"] += 1
                    strand_counts["ins"][strand] += 1
                else:
                    anchored_del += 1
                    counts["del"] += 1
                    strand_counts["del"][strand] += 1
                continue
            if ch == ".":
                counts[ref_u] += 1
                strand_counts[ref_u]["+"] += 1
                i += 1
                continue
            if ch == ",":
                counts[ref_u] += 1
                strand_counts[ref_u]["-"] += 1
                i += 1
                continue
            if ch == "*":
                spanning_del += 1
                counts["del"] += 1
                strand_counts["del"]["+"] += 1
                i += 1
                continue
            if ch == "#":
                spanning_del += 1
                counts["del"] += 1
                strand_counts["del"]["-"] += 1
                i += 1
                continue
            if ch in "><":
                skip_n += 1
                i += 1
                continue
            up = ch.upper()
            if up in _VALID_BASES:
                strand = "+" if ch.isupper() else "-"
                counts[up] += 1
                strand_counts[up][strand] += 1
            i += 1

    depth = counts["A"] + counts["C"] + counts["G"] + counts["T"] + counts["N"] + spanning_del
    # Base-level forward/reverse totals over aligned bases (A/C/G/T/N)
    fwd_total = sum(strand_counts[b]["+"] for b in _VALID_BASES)
    rev_total = sum(strand_counts[b]["-"] for b in _VALID_BASES)

    strand_bias: dict[str, dict[str, Any]] = {}
    for allele_key in ("A", "C", "G", "T", "N", "del", "ins"):
        f_cnt = strand_counts[allele_key]["+"]
        r_cnt = strand_counts[allele_key]["-"]
        tot = f_cnt + r_cnt
        if tot > 0:
            strand_bias[allele_key] = {
                "+": f_cnt,
                "-": r_cnt,
                "forward_fraction": round(f_cnt / tot, 6),
                "ratio_str": f"{f_cnt}+/{r_cnt}-",
            }
    for indel_key, tot in sorted(indel_counts.items()):
        f_cnt = indel_strands[indel_key]["+"]
        r_cnt = indel_strands[indel_key]["-"]
        strand_bias[indel_key] = {
            "+": f_cnt,
            "-": r_cnt,
            "forward_fraction": round(f_cnt / tot, 6) if tot > 0 else None,
            "ratio_str": f"{f_cnt}+/{r_cnt}-",
        }

    return {
        "ref_base": ref_u,
        "depth": depth,
        "counts": dict(counts),
        "A": counts["A"],
        "C": counts["C"],
        "G": counts["G"],
        "T": counts["T"],
        "N": counts["N"],
        "del": counts["del"],
        "ins": counts["ins"],
        "spanning_del": spanning_del,
        "anchored_del": anchored_del,
        "skip_N": skip_n,
        "indels": dict(sorted(indel_counts.items())),
        "strand_counts": strand_counts,
        "strand_totals": {"+": fwd_total, "-": rev_total},
        "strand_bias": strand_bias,
    }


def _resolve_allele_count(parsed: Mapping[str, Any], ref: str, alt: str) -> tuple[int, str]:
    """Resolve SNV or simple indel alternate allele read count and strand-bias key."""
    ref_u = (ref or "N").strip().upper()
    alt_u = (alt or "N").strip().upper()
    if len(ref_u) == 1 and len(alt_u) == 1 and alt_u in _VALID_BASES:
        return int(parsed.get(alt_u, 0)), alt_u
    indels = parsed.get("indels") if isinstance(parsed.get("indels"), Mapping) else {}
    if len(alt_u) > len(ref_u) and alt_u.startswith(ref_u):
        ins_key = f"+{alt_u[len(ref_u):]}"
        if ins_key in indels:
            return int(indels[ins_key]), ins_key
        return 0, ins_key
    if len(ref_u) > len(alt_u) and ref_u.startswith(alt_u):
        del_key = f"-{ref_u[len(alt_u):]}"
        if del_key in indels:
            return int(indels[del_key]), del_key
        return 0, del_key
    if alt_u in parsed and isinstance(parsed[alt_u], int):
        return int(parsed[alt_u]), alt_u
    return 0, alt_u


def _allele_map_from_parsed(parsed: Mapping[str, Any], *, ref: str, alt: str) -> dict[str, int]:
    """Extract non-zero allele counts suitable for neutral `by_mapq` strata."""
    out: dict[str, int] = {}
    for base in _VALID_BASES:
        cnt = int(parsed.get(base, 0))
        if cnt > 0:
            out[base] = cnt
    indels = parsed.get("indels") if isinstance(parsed.get("indels"), Mapping) else {}
    for ikey, icnt in indels.items():
        if int(icnt) > 0:
            out[str(ikey)] = int(icnt)
    alt_cnt, alt_key = _resolve_allele_count(parsed, ref, alt)
    if alt_cnt > 0 and alt_key not in out:
        out[alt_key] = alt_cnt
    return out


def stratify_locus_by_mapq(
    bam_path: Path | str,
    chrom: str,
    pos_1b: int,
    ref: str,
    alt: str,
    *,
    min_mapq_clean: int = 60,
    min_baseq: int = 0,
    min_baseq_clean: int = 20,
    reference_fasta: Optional[Path | str] = None,
    runner: Optional[CommandRunner] = None,
) -> dict[str, Any]:
    """Compare `samtools mpileup -q 0` vs `-q <min_mapq_clean> -Q <min_baseq_clean>` to stratify raw vs clean high-MAPQ reads."""
    if pos_1b < 1:
        raise ValueError(f"pos_1b must be >= 1, got {pos_1b}")
    if min_mapq_clean < 0:
        raise ValueError(f"min_mapq_clean must be >= 0, got {min_mapq_clean}")

    region = f"{chrom}:{pos_1b}-{pos_1b}"
    ref_args = ["-f", str(reference_fasta)] if reference_fasta is not None else []
    eff_clean_bq = max(int(min_baseq), int(min_baseq_clean))

    raw_cmd = ["samtools", "mpileup", "-q", "0", "-Q", str(int(min_baseq)), "-r", region, *ref_args, str(bam_path)]
    clean_cmd = [
        "samtools",
        "mpileup",
        "-q",
        str(min_mapq_clean),
        "-Q",
        str(eff_clean_bq),
        "-r",
        region,
        *ref_args,
        str(bam_path),
    ]

    raw_proc = invoke_subprocess_runner(raw_cmd, runner=runner, timeout_sec=DEFAULT_SAMTOOLS_TIMEOUT_SEC)
    if raw_proc.returncode != 0:
        raise RuntimeError(
            f"samtools mpileup -q 0 failed (exit {raw_proc.returncode}) at {region}: "
            f"{redact_text(raw_proc.stderr.strip())}"
        )

    clean_proc = invoke_subprocess_runner(clean_cmd, runner=runner, timeout_sec=DEFAULT_SAMTOOLS_TIMEOUT_SEC)
    if clean_proc.returncode != 0:
        raise RuntimeError(
            f"samtools mpileup -q {min_mapq_clean} failed (exit {clean_proc.returncode}) at {region}: "
            f"{redact_text(clean_proc.stderr.strip())}"
        )

    ref_u = (ref or "N").strip().upper()
    alt_u = (alt or "N").strip().upper()
    ref_base_1 = ref_u[0] if ref_u else "N"

    raw_counts = parse_mpileup_base_counts(raw_proc.stdout or "", ref_base_1)
    clean_counts = parse_mpileup_base_counts(clean_proc.stdout or "", ref_base_1)

    raw_alt, alt_key = _resolve_allele_count(raw_counts, ref_u, alt_u)
    clean_alt, _ = _resolve_allele_count(clean_counts, ref_u, alt_u)
    low_mapq_alt = max(0, raw_alt - clean_alt)

    resolved_ref_key = str(raw_counts.get("ref_base") or ref_base_1)
    if resolved_ref_key == "N":
        resolved_ref_key = str(clean_counts.get("ref_base") or "N")
    raw_ref = int(raw_counts.get(resolved_ref_key, 0))
    clean_ref = int(clean_counts.get(resolved_ref_key, 0))
    low_mapq_ref = max(0, raw_ref - clean_ref)

    raw_map = _allele_map_from_parsed(raw_counts, ref=ref_u, alt=alt_u)
    clean_map = _allele_map_from_parsed(clean_counts, ref=ref_u, alt=alt_u)
    low_map: dict[str, int] = {}
    for key in sorted(set(raw_map) | set(clean_map)):
        diff = max(0, raw_map.get(key, 0) - clean_map.get(key, 0))
        if diff > 0:
            low_map[key] = diff

    high_bucket = f"MQ>={min_mapq_clean}"
    low_bucket = f"MQ<{min_mapq_clean}"
    by_mapq: dict[str, dict[str, int]] = {
        high_bucket: clean_map,
        low_bucket: low_map,
    }

    default_sb = {"+": 0, "-": 0, "forward_fraction": None, "ratio_str": "0+/0-"}
    raw_depth = int(raw_counts["depth"])
    clean_depth = int(clean_counts["depth"])

    return {
        "chrom": str(chrom),
        "pos_1b": int(pos_1b),
        "ref": ref_u,
        "alt": alt_u,
        "min_mapq_clean": int(min_mapq_clean),
        "raw_depth": raw_depth,
        "raw_ref": raw_ref,
        "raw_alt": raw_alt,
        "raw_vaf": round(raw_alt / raw_depth, 6) if raw_depth > 0 else 0.0,
        "clean_depth": clean_depth,
        "clean_ref": clean_ref,
        "clean_alt": clean_alt,
        "clean_vaf": round(clean_alt / clean_depth, 6) if clean_depth > 0 else 0.0,
        "low_mapq_ref": low_mapq_ref,
        "low_mapq_alt": low_mapq_alt,
        "by_mapq": by_mapq,
        "raw_counts": raw_counts,
        "clean_counts": clean_counts,
        "strand_bias_raw": raw_counts["strand_bias"].get(alt_key, default_sb),
        "strand_bias_clean": clean_counts["strand_bias"].get(alt_key, default_sb),
    }


def _iter_sam_introns(
    sam_lines: Iterable[str],
    *,
    skip_duplicates: bool = True,
) -> Iterable[tuple[int, int]]:
    """Yield 1-based closed `(intron_start_1b, intron_end_1b)` spans from SAM CIGAR `N` ops."""
    skip_mask = 0x4 | 0x100 | 0x200 | 0x800 | (0x400 if skip_duplicates else 0)
    for raw_line in sam_lines:
        line = raw_line.strip()
        if not line or line.startswith("@"):
            continue
        fields = line.split("\t")
        if len(fields) < 6:
            continue
        try:
            flag = int(fields[1])
            pos_1b = int(fields[3])
        except ValueError:
            continue
        if flag & skip_mask or pos_1b < 1:
            continue
        cigar = fields[5]
        if not cigar or cigar == "*" or "N" not in cigar:
            continue
        ref_pos = pos_1b
        for length_s, op in _CIGAR_TOKEN_RE.findall(cigar):
            length = int(length_s)
            if op in ("M", "=", "X", "D"):
                ref_pos += length
            elif op == "N":
                intron_start_1b = ref_pos
                intron_end_1b = ref_pos + length - 1
                yield intron_start_1b, intron_end_1b
                ref_pos += length


def extract_all_splice_junctions_from_sam(
    sam_lines: Iterable[str],
    *,
    skip_duplicates: bool = True,
    top_n: int = 50,
) -> list[dict[str, Any]]:
    """Extract all CIGAR `N` splice junctions in neutral format compatible with Stage 2B."""
    junc_counts: Counter[tuple[int, int]] = Counter()
    for intron_start_1b, intron_end_1b in _iter_sam_introns(sam_lines, skip_duplicates=skip_duplicates):
        junc_counts[(intron_start_1b, intron_end_1b)] += 1
    rows: list[dict[str, Any]] = []
    for (istart, iend), reads in sorted(junc_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:top_n]:
        rows.append(
            {
                "intron_start1": istart,
                "intron_end1": iend,
                "intron_len": iend - istart + 1,
                "reads": reads,
            }
        )
    return rows


def count_splice_junctions_from_sam(
    sam_lines: Iterable[str],
    exon_pairs: Sequence[tuple[int, int, str]],
    *,
    tolerance_bp: int = 5,
    skip_duplicates: bool = True,
) -> dict[str, int]:
    """Count exact canonical split-read splice junctions matching `exon_pairs` from SAM CIGAR `N` ops.

    Each entry in `exon_pairs` is `(coord_a_1b, coord_b_1b, label)` (either 1-based closed intron
    bounds or flanking exon boundary coordinates; reverse-strand ordering `coord_a > coord_b` is
    normalized cleanly). All provided labels are initialized to `0`.
    """
    if tolerance_bp < 0:
        raise ValueError(f"tolerance_bp must be >= 0, got {tolerance_bp}")

    normalized_pairs: list[tuple[int, int, str]] = []
    counts: dict[str, int] = {}
    for coord_a, coord_b, label in exon_pairs:
        lo, hi = (int(coord_a), int(coord_b)) if int(coord_a) <= int(coord_b) else (int(coord_b), int(coord_a))
        normalized_pairs.append((lo, hi, str(label)))
        counts.setdefault(str(label), 0)

    for intron_start_1b, intron_end_1b in _iter_sam_introns(sam_lines, skip_duplicates=skip_duplicates):
        left_exon_end_1b = intron_start_1b - 1
        right_exon_start_1b = intron_end_1b + 1
        for target_lo, target_hi, label in normalized_pairs:
            intron_match = (
                abs(intron_start_1b - target_lo) <= tolerance_bp
                and abs(intron_end_1b - target_hi) <= tolerance_bp
            )
            exact_exon_boundary_match = (
                left_exon_end_1b == target_lo and right_exon_start_1b == target_hi
            )
            if intron_match or exact_exon_boundary_match:
                counts[label] += 1

    return counts


def measure_tandem_repeat_alleles(
    sam_lines: Iterable[str],
    repeat_unit: str,
    repeat_start_1b: int,
    repeat_end_1b: int,
    *,
    flank_bp: int = 1,
    skip_duplicates: bool = True,
) -> dict[str, int]:
    """Count tandem-repeat copy-number alleles from reads fully spanning `[repeat_start_1b, repeat_end_1b]`.

    Reconstructs each spanning read's local sequence across the repeat interval (including CIGAR
    insertions `I` at or inside the repeat and deletions `D` removing repeat units) and reports
    counts keyed by `<UNIT><COPIES>` (e.g., `{"TA6": 71, "TA7": 70}`).
    """
    unit = (repeat_unit or "").strip().upper()
    if not unit:
        raise ValueError("repeat_unit must be a non-empty nucleotide motif")
    if repeat_start_1b < 1 or repeat_end_1b < repeat_start_1b:
        raise ValueError(
            f"Invalid repeat interval [{repeat_start_1b}, {repeat_end_1b}]: require 1 <= start <= end"
        )
    if flank_bp < 0:
        raise ValueError(f"flank_bp must be >= 0, got {flank_bp}")

    repeat_re = re.compile(f"(?:{re.escape(unit)})+")
    skip_mask = 0x4 | 0x100 | 0x200 | 0x800 | (0x400 if skip_duplicates else 0)
    allele_counts: Counter[str] = Counter()

    for raw_line in sam_lines:
        line = raw_line.strip()
        if not line or line.startswith("@"):
            continue
        fields = line.split("\t")
        if len(fields) < 10:
            continue
        try:
            flag = int(fields[1])
            pos_1b = int(fields[3])
        except ValueError:
            continue
        if flag & skip_mask or pos_1b < 1:
            continue
        cigar = fields[5]
        seq = fields[9].upper()
        if not cigar or cigar == "*" or not seq or seq == "*":
            continue

        ops = [(int(length_s), op) for length_s, op in _CIGAR_TOKEN_RE.findall(cigar)]
        if not ops:
            continue

        # First determine aligned reference span [aln_start_1b, aln_end_1b]
        ref_consumed = sum(length for length, op in ops if op in ("M", "=", "X", "D", "N"))
        if ref_consumed <= 0:
            continue
        aln_start_1b = pos_1b
        aln_end_1b = pos_1b + ref_consumed - 1

        # Require the alignment to span strictly across both repeat flanks
        if aln_start_1b > repeat_start_1b - flank_bp or aln_end_1b < repeat_end_1b + flank_bp:
            continue

        # Walk CIGAR to extract exact read bases aligned within [repeat_start_1b, repeat_end_1b]
        ref_pos = pos_1b
        read_idx = 0
        extracted: list[str] = []
        valid_read = True
        for length, op in ops:
            if op in ("M", "=", "X"):
                if read_idx + length > len(seq):
                    valid_read = False
                    break
                seg_start = ref_pos
                seg_end = ref_pos + length - 1
                ov_start = max(seg_start, repeat_start_1b)
                ov_end = min(seg_end, repeat_end_1b)
                if ov_start <= ov_end:
                    local_s = read_idx + (ov_start - seg_start)
                    local_e = read_idx + (ov_end - seg_start) + 1
                    extracted.append(seq[local_s:local_e])
                ref_pos += length
                read_idx += length
            elif op == "I":
                if read_idx + length > len(seq):
                    valid_read = False
                    break
                # Include insertions anchored at the left boundary, interior, or right boundary of the repeat
                if repeat_start_1b <= ref_pos <= repeat_end_1b + 1:
                    extracted.append(seq[read_idx : read_idx + length])
                read_idx += length
            elif op in ("D", "N"):
                ref_pos += length
            elif op == "S":
                if read_idx + length > len(seq):
                    valid_read = False
                    break
                read_idx += length
            # H and P consume neither reference nor SEQ

        if not valid_read:
            continue

        repeat_seq = "".join(extracted)
        matches = list(repeat_re.finditer(repeat_seq))
        copies = max((len(m.group(0)) // len(unit) for m in matches), default=0)
        allele_counts[f"{unit}{copies}"] += 1

    return dict(
        sorted(
            allele_counts.items(),
            key=lambda kv: (int(kv[0][len(unit) :]), kv[0]),
        )
    )


def _format_gc_bin_label(lo: float, hi: float, idx: int, total_bins: int) -> str:
    if idx == 0 and lo <= 0.0:
        return f"<{hi:g}%"
    if idx == total_bins - 1 and hi >= 100.0:
        return f">={lo:g}%"
    return f"{lo:g}-{hi:g}%"


def _assign_gc_bin(gc_pct: float, gc_bins: Sequence[tuple[float, float]]) -> tuple[int, str]:
    total = len(gc_bins)
    for idx, (lo, hi) in enumerate(gc_bins):
        is_last = idx == total - 1
        if (lo <= gc_pct < hi) or (is_last and lo <= gc_pct <= hi):
            return idx, _format_gc_bin_label(lo, hi, idx, total)
    # Clamp out-of-range GC% to nearest boundary bin
    if gc_pct < gc_bins[0][0]:
        return 0, _format_gc_bin_label(gc_bins[0][0], gc_bins[0][1], 0, total)
    return total - 1, _format_gc_bin_label(gc_bins[-1][0], gc_bins[-1][1], total - 1, total)


_ILLUMINA_ADAPTER_MOTIFS: tuple[str, ...] = (
    "AGATCGGAAGAGC",      # TruSeq Universal / Index
    "CTGTCTCTTATACACATCT",  # Nextera Transposase
    "TGGAATTCTCGG",       # Illumina Small RNA 3'
)


def summarize_sam_structural_metrics(
    sam_lines: Iterable[str],
    *,
    min_soft_clip_bp: int = 5,
    discordant_abs_tlen_cutoff: int = 1000,
    skip_duplicates: bool = True,
) -> dict[str, Any]:
    """Extract strictly neutral soft-clip, `SA:` split-alignment, mate-discordance, and `TLEN` counts from SAM lines."""
    skip_mask = 0x4 | 0x100 | 0x200 | 0x800 | (0x400 if skip_duplicates else 0)
    primary_reads = 0
    soft_clipped_reads = 0
    chimeric_sa_reads = 0
    discordant_mate_reads = 0
    improper_pair_reads = 0
    abs_tlens: list[int] = []

    for raw_line in sam_lines:
        line = raw_line.strip()
        if not line or line.startswith("@"):
            continue
        cols = line.split("\t")
        if len(cols) < 9:
            continue
        try:
            flag = int(cols[1])
            tlen = int(cols[8])
        except ValueError:
            continue
        if flag & skip_mask:
            continue
        primary_reads += 1
        cigar = cols[5]
        if cigar and cigar != "*":
            sc_max = max((int(l_s) for l_s, op in _CIGAR_TOKEN_RE.findall(cigar) if op == "S"), default=0)
            if sc_max >= min_soft_clip_bp:
                soft_clipped_reads += 1
        if any(tok.startswith("SA:Z:") for tok in cols[11:]):
            chimeric_sa_reads += 1
        is_paired = bool(flag & 0x1)
        mate_unmapped = bool(flag & 0x8)
        if is_paired and not mate_unmapped:
            rnext = cols[6]
            if not (flag & 0x2):
                improper_pair_reads += 1
            if rnext not in {"=", cols[2]} or abs(tlen) > discordant_abs_tlen_cutoff:
                discordant_mate_reads += 1
            elif abs(tlen) > 0:
                abs_tlens.append(abs(tlen))

    median_tlen = round(float(statistics.median(abs_tlens)), 2) if abs_tlens else None
    return {
        "primary_reads": primary_reads,
        "soft_clipped_reads": soft_clipped_reads,
        "chimeric_sa_reads": chimeric_sa_reads,
        "discordant_mate_reads": discordant_mate_reads,
        "improper_pair_reads": improper_pair_reads,
        "median_abs_tlen": median_tlen,
    }


def preflight_fastq_file(
    fastq_path: Path | str,
    *,
    max_reads: int = 10_000,
) -> dict[str, Any]:
    """Perform neutral streaming QC preflight on `.fastq` / `.fastq.gz` files (headers, Phred, Q30, GC%, adapters)."""
    path = Path(fastq_path)
    if not path.is_file():
        raise FileNotFoundError(f"FASTQ file not found: {path}")
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    reads_sampled = 0
    total_bases = 0
    gc_bases = 0
    q30_bases = 0
    phred_sum = 0
    min_ascii = 255
    max_ascii = 0
    adapter_reads = 0
    format_valid = True

    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            while reads_sampled < max_reads:
                hdr = fh.readline()
                if not hdr:
                    break
                seq = fh.readline()
                plus = fh.readline()
                qual = fh.readline()
                if not (seq and plus and qual):
                    format_valid = False
                    break
                hdr_s = hdr.rstrip("\r\n")
                seq_s = seq.rstrip("\r\n").upper()
                plus_s = plus.rstrip("\r\n")
                qual_s = qual.rstrip("\r\n")
                if not hdr_s.startswith("@") or not plus_s.startswith("+") or len(seq_s) != len(qual_s) or len(seq_s) == 0:
                    format_valid = False
                    break
                reads_sampled += 1
                total_bases += len(seq_s)
                gc_bases += seq_s.count("G") + seq_s.count("C")
                if any(motif in seq_s for motif in _ILLUMINA_ADAPTER_MOTIFS):
                    adapter_reads += 1
                for ch in qual_s:
                    code = ord(ch)
                    if code < min_ascii:
                        min_ascii = code
                    if code > max_ascii:
                        max_ascii = code
                    phred_sum += code
                    if (code - 33) >= 30:
                        q30_bases += 1
    except (OSError, EOFError):
        format_valid = False

    if reads_sampled == 0 or total_bases == 0:
        return {
            "filename": path.name,
            "format_valid": False,
            "reads_sampled": 0,
            "phred_encoding": "unknown",
            "mean_read_length": 0.0,
            "mean_phred_q": None,
            "q30_base_fraction": None,
            "gc_pct": None,
            "illumina_adapter_read_fraction": None,
        }

    # Distinguish Sanger/Illumina 1.8+ Phred+33 vs legacy Phred+64
    phred_offset = 64 if (min_ascii >= 59 and max_ascii > 75) else 33
    phred_encoding = "Phred+64" if phred_offset == 64 else "Phred+33"
    mean_phred = round((phred_sum / total_bases) - phred_offset, 3)
    if phred_offset == 64:
        # Re-adjust Q30 estimate for Phred+64 if detected
        q30_frac = round(max(0.0, min(1.0, (mean_phred - 15.0) / 25.0)), 6)
    else:
        q30_frac = round(q30_bases / total_bases, 6)

    return {
        "filename": path.name,
        "format_valid": format_valid,
        "reads_sampled": reads_sampled,
        "phred_encoding": phred_encoding,
        "mean_read_length": round(total_bases / reads_sampled, 2),
        "mean_phred_q": mean_phred,
        "q30_base_fraction": q30_frac,
        "gc_pct": round((100.0 * gc_bases) / total_bases, 2),
        "illumina_adapter_read_fraction": round(adapter_reads / reads_sampled, 6),
    }


def compute_gc_normalized_exon_depth(
    normal_depths: Sequence[float],
    tumor_depths: Sequence[float],
    exon_gc_pcts: Sequence[float],
    *,
    gc_bins: Sequence[tuple[float, float]] = DEFAULT_GC_BINS,
    exon_labels: Optional[Sequence[str]] = None,
    diploid_mask: Optional[Sequence[bool]] = None,
    control_baseline_ratio: Optional[float] = None,
    tumor_purity: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Compute GC-bin-normalized tumor/normal copy-number ratios per exon.

    Prevents single-gene whole-locus self-cancellation: when `diploid_mask` is omitted and all
    exons in a single-gene query shift concordantly (`median(T/N) < 0.65` whole-gene deletion or
    `> 1.45` whole-gene amplification with low relative dispersion), anchors to `1.0` (or caller
    `control_baseline_ratio`) instead of dividing the deleted/amplified gene by its own shifted median.
    """
    n = len(normal_depths)
    if len(tumor_depths) != n or len(exon_gc_pcts) != n:
        raise ValueError(
            f"Input sequences must have equal length (normal={n}, tumor={len(tumor_depths)}, gc={len(exon_gc_pcts)})"
        )
    if exon_labels is not None and len(exon_labels) != n:
        raise ValueError(f"exon_labels length ({len(exon_labels)}) must match exon count ({n})")
    if diploid_mask is not None and len(diploid_mask) != n:
        raise ValueError(f"diploid_mask length ({len(diploid_mask)}) must match exon count ({n})")
    if control_baseline_ratio is not None and (not math.isfinite(control_baseline_ratio) or control_baseline_ratio <= 0.0):
        raise ValueError(f"control_baseline_ratio must be finite and > 0, got {control_baseline_ratio!r}")
    if tumor_purity is not None and (not math.isfinite(tumor_purity) or not (0.0 < tumor_purity <= 1.0)):
        raise ValueError(f"tumor_purity must be in (0.0, 1.0], got {tumor_purity!r}")
    if not gc_bins:
        raise ValueError("gc_bins must contain at least one (low, high) interval")
    if n == 0:
        return []

    bin_ratios_all: dict[int, list[float]] = defaultdict(list)
    bin_ratios_diploid: dict[int, list[float]] = defaultdict(list)
    global_ratios: list[float] = []
    parsed_rows: list[tuple[int, str, float, float, float, int, str, Optional[float]]] = []

    for i in range(n):
        n_d = float(normal_depths[i])
        t_d = float(tumor_depths[i])
        gc = float(exon_gc_pcts[i])
        if not (math.isfinite(n_d) and math.isfinite(t_d) and math.isfinite(gc)):
            raise ValueError(f"Non-finite depth or GC value at exon index {i}")
        bin_idx, bin_label = _assign_gc_bin(gc, gc_bins)
        raw_ratio = (t_d / n_d) if (n_d > 0.0 and t_d >= 0.0) else None
        if raw_ratio is not None:
            bin_ratios_all[bin_idx].append(raw_ratio)
            if diploid_mask is None or bool(diploid_mask[i]):
                bin_ratios_diploid[bin_idx].append(raw_ratio)
                global_ratios.append(raw_ratio)
        label = str(exon_labels[i]) if exon_labels is not None else f"exon_{i + 1}"
        parsed_rows.append((i, label, n_d, t_d, gc, bin_idx, bin_label, raw_ratio))

    global_median = statistics.median(global_ratios) if global_ratios else None

    # Detect whole-gene concordant CNV shift when no diploid control exons were supplied
    use_unit_baseline_for_concordant_shift = False
    if diploid_mask is None and control_baseline_ratio is None and global_median is not None and len(global_ratios) >= 1:
        if global_median < 0.65 or global_median > 1.45:
            mad = statistics.median([abs(r - global_median) for r in global_ratios])
            rel_mad = mad / max(global_median, 0.05)
            if rel_mad <= 0.35:
                use_unit_baseline_for_concordant_shift = True

    bin_medians: dict[int, Optional[float]] = {}
    for bin_idx in range(len(gc_bins)):
        if control_baseline_ratio is not None:
            bin_medians[bin_idx] = float(control_baseline_ratio)
        elif use_unit_baseline_for_concordant_shift:
            bin_medians[bin_idx] = 1.0
        elif bin_ratios_diploid[bin_idx]:
            bin_medians[bin_idx] = statistics.median(bin_ratios_diploid[bin_idx])
        elif diploid_mask is not None and global_median is not None:
            bin_medians[bin_idx] = global_median
        elif bin_ratios_all[bin_idx]:
            bin_medians[bin_idx] = statistics.median(bin_ratios_all[bin_idx])
        else:
            bin_medians[bin_idx] = global_median

    results: list[dict[str, Any]] = []
    for i, label, n_d, t_d, gc, bin_idx, bin_label, raw_ratio in parsed_rows:
        baseline = bin_medians.get(bin_idx)
        if raw_ratio is not None and baseline is not None and baseline > 0.0:
            norm_ratio: Optional[float] = raw_ratio / baseline
            est_cn: Optional[float] = 2.0 * norm_ratio
            log2_ratio: Optional[float] = math.log2(norm_ratio) if norm_ratio > 0.0 else None
            purity_cn: Optional[float] = (
                round(max(0.0, (2.0 * norm_ratio - 2.0 * (1.0 - float(tumor_purity))) / float(tumor_purity)), 4)
                if tumor_purity is not None
                else None
            )
        else:
            norm_ratio = None
            est_cn = None
            log2_ratio = None
            purity_cn = None

        row_dict: dict[str, Any] = {
            "exon_index": i,
            "exon": label,
            "normal_depth": round(n_d, 4),
            "tumor_depth": round(t_d, 4),
            "gc_pct": round(gc, 2),
            "gc_bin": bin_label,
            "raw_t_n_ratio": round(raw_ratio, 6) if raw_ratio is not None else None,
            "gc_bin_baseline_median": round(baseline, 6) if baseline is not None else None,
            "gc_normalized_ratio": round(norm_ratio, 6) if norm_ratio is not None else None,
            "log2_ratio": round(log2_ratio, 6) if log2_ratio is not None else None,
            "estimated_copy_number": round(est_cn, 4) if est_cn is not None else None,
        }
        if purity_cn is not None:
            row_dict["purity_adjusted_copy_number"] = purity_cn
        results.append(row_dict)
    return results


def _find_alignment_index(aln_path: Path) -> Optional[Path]:
    """Locate `.bai`/`.crai` sidecar index (supporting both `foo.bam.bai` and `foo.bai`)."""
    suffix = aln_path.suffix.lower()
    if suffix == ".bam":
        candidates = (Path(f"{aln_path}.bai"), aln_path.with_suffix(".bai"))
    elif suffix == ".cram":
        candidates = (Path(f"{aln_path}.crai"), aln_path.with_suffix(".crai"))
    else:
        return None
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _infer_track_label(aln_path: Path, existing_tracks: set[str]) -> str:
    """Infer a generic track label (`dna_N`, `dna_T`, `rna_T`, `rna_N`, or stem) from filename."""
    stem_low = aln_path.stem.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem_low) if t]
    is_rna = "rna" in tokens or "rnaseq" in tokens or "transcriptome" in tokens
    is_normal = (
        "normal" in tokens
        or "germline" in tokens
        or "blood" in tokens
        or "n" in tokens
        or stem_low.endswith("_n")
    )
    is_tumor = "tumor" in tokens or "tumour" in tokens or "somatic" in tokens or "t" in tokens or stem_low.endswith("_t")

    if is_rna:
        base = "rna_N" if (is_normal and not is_tumor) else "rna_T"
    elif is_normal and not is_tumor:
        base = "dna_N"
    elif is_tumor:
        base = "dna_T"
    else:
        sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", aln_path.stem).strip("_") or "sample"
        base = f"dna_{sanitized}"

    if base not in existing_tracks:
        return base
    idx = 2
    while f"{base}_{idx}" in existing_tracks:
        idx += 1
    return f"{base}_{idx}"


def discover_alignment_files(
    bam_dir_or_files: Path | str | Sequence[Path | str],
) -> tuple[list[tuple[Path, dict[str, Any]]], int]:
    """Discover `.bam`/`.cram` files (ignoring OS junk like `.DS_Store`) and check `.bai`/`.crai` indices."""
    raw_inputs: list[Path]
    if isinstance(bam_dir_or_files, (str, Path)):
        raw_inputs = [Path(bam_dir_or_files)]
    else:
        raw_inputs = [Path(p) for p in bam_dir_or_files]

    candidate_paths: list[Path] = []
    excluded_junk_count = 0
    seen_resolved: set[Path] = set()

    for inp in raw_inputs:
        if inp.is_dir():
            for child in sorted(inp.rglob("*")):
                if not child.is_file():
                    continue
                if is_junk_file(child):
                    excluded_junk_count += 1
                    continue
                if child.suffix.lower() in ALIGNMENT_SUFFIXES:
                    res = child.resolve()
                    if res not in seen_resolved:
                        seen_resolved.add(res)
                        candidate_paths.append(child)
        elif inp.is_file():
            if is_junk_file(inp):
                excluded_junk_count += 1
                continue
            if inp.suffix.lower() in ALIGNMENT_SUFFIXES:
                res = inp.resolve()
                if res not in seen_resolved:
                    seen_resolved.add(res)
                    candidate_paths.append(inp)

    candidate_paths.sort(key=lambda p: p.name.lower())
    discovered: list[tuple[Path, dict[str, Any]]] = []
    used_tracks: set[str] = set()
    for aln_path in candidate_paths:
        idx_path = _find_alignment_index(aln_path)
        track = _infer_track_label(aln_path, used_tracks)
        used_tracks.add(track)
        info = {
            "filename": aln_path.name,
            "format": aln_path.suffix.lstrip(".").upper(),
            "track": track,
            "size_bytes": aln_path.stat().st_size,
            "index_present": idx_path is not None,
            "index_filename": idx_path.name if idx_path is not None else None,
        }
        discovered.append((aln_path, info))

    return discovered, excluded_junk_count


def _parse_mean_depth_output(depth_stdout: str, start_1b: int, end_1b: int) -> float:
    """Compute mean depth across `[start_1b, end_1b]` from `samtools depth -a` output."""
    span = max(1, end_1b - start_1b + 1)
    total = 0
    for raw_line in (depth_stdout or "").splitlines():
        cols = raw_line.strip().split("\t")
        if len(cols) >= 3 and cols[2].isdigit():
            total += int(cols[2])
    return round(total / span, 4)


def run_local_bam_forensics(
    bam_dir_or_files: Path | str | Sequence[Path | str],
    loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]],
    *,
    output_json_path: Optional[Path | str] = None,
    min_mapq_clean: int = 60,
    runner: Optional[CommandRunner] = None,
    reference_fasta: Optional[Path | str] = None,
    reference_assembly: str = "unspecified",
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Stage2CBamReport:
    """Discover local `.bam`/`.cram` files, verify indices, run locus extractors, and emit neutral JSON.

    Output schema matches `raw_bam_metrics_neutral.json` and is directly consumable by Stage 2B
    (`patient_harness.forensics.local_omics_forensics.scan_bam_locus_forensic_flags`).
    """
    tools = check_bioinformatics_tools(which_fn=which_fn)
    discovered_pairs, excluded_junk_count = discover_alignment_files(bam_dir_or_files)

    discovered_meta = [meta for _, meta in discovered_pairs]
    missing_indices = [meta["filename"] for meta in discovered_meta if not meta["index_present"]]
    warnings: list[str] = []
    if missing_indices:
        warnings.append(
            f"Missing alignment index (.bai/.crai) for: {', '.join(missing_indices)}"
        )

    queries: list[BamLocusQuery] = [
        item if isinstance(item, BamLocusQuery) else BamLocusQuery.model_validate(item)
        for item in loci_specs
    ]

    locus_results: list[BamLocusResult] = []
    loci_neutral: dict[str, dict[str, Any]] = {}

    for query in queries:
        res_warnings: list[str] = []
        selected_tracks = [
            (aln_path, meta)
            for aln_path, meta in discovered_pairs
            if (not query.tracks or meta["track"] in query.tracks)
        ]

        track_results: dict[str, dict[str, Any]] = {}
        by_mapq_all: dict[str, dict[str, dict[str, int]]] = {}
        mapq_strat_all: dict[str, dict[str, Any]] = {}
        splice_counts: dict[str, int] = {}
        top_junctions: list[dict[str, Any]] = []
        repeat_alleles_all: dict[str, dict[str, int]] = {}
        gc_norm_exons: list[dict[str, Any]] = []
        tx_exon_depths: dict[str, list[dict[str, Any]]] = {}
        structural_metrics_all: dict[str, dict[str, Any]] = {}

        # 1. SNV / Indel MAPQ stratification
        if query.pos_1b is not None and query.query_kind in ("snv_mapq", "multi"):
            for aln_path, meta in selected_tracks:
                if not meta["index_present"]:
                    res_warnings.append(
                        f"Skipped indexed mpileup on {meta['filename']} (missing .bai/.crai index)."
                    )
                    continue
                strat = stratify_locus_by_mapq(
                    aln_path,
                    query.chrom,
                    query.pos_1b,
                    query.ref or "N",
                    query.alt or "N",
                    min_mapq_clean=min_mapq_clean,
                    reference_fasta=reference_fasta,
                    runner=runner,
                )
                track = meta["track"]
                mapq_strat_all[track] = strat
                by_mapq_all[track] = strat["by_mapq"]
                track_results[track] = {
                    "chrom": strat["chrom"],
                    "pos1": strat["pos_1b"],
                    "ref": strat["ref"],
                    "alt": strat["alt"],
                    "depth": strat["raw_depth"],
                    "ref_count": strat["raw_ref"],
                    "alt_count": strat["raw_alt"],
                    "vaf": strat["raw_vaf"],
                    "clean_depth": strat["clean_depth"],
                    "clean_alt": strat["clean_alt"],
                    "clean_vaf": strat["clean_vaf"],
                    "low_mapq_alt": strat["low_mapq_alt"],
                    "strand_bias_raw": strat["strand_bias_raw"],
                    "strand_bias_clean": strat["strand_bias_clean"],
                }

        # 2. Split-read splice junction counting (CIGAR N)
        if query.exon_pairs and query.query_kind in ("splice_junctions", "multi"):
            rna_tracks = [pair for pair in selected_tracks if pair[1]["track"].lower().startswith("rna")]
            target_tracks = rna_tracks or selected_tracks
            reg_start = query.start_1b or min(min(a, b) for a, b, _ in query.exon_pairs)
            reg_end = query.end_1b or max(max(a, b) for a, b, _ in query.exon_pairs)
            region = f"{query.chrom}:{reg_start}-{reg_end}"
            combined_sam: list[str] = []
            for aln_path, meta in target_tracks:
                if not meta["index_present"]:
                    res_warnings.append(
                        f"Skipped indexed splice-junction view on {meta['filename']} (missing index)."
                    )
                    continue
                cmd = ["samtools", "view"]
                if reference_fasta is not None:
                    cmd.extend(["-T", str(reference_fasta)])
                cmd.extend([str(aln_path), region])
                proc = invoke_subprocess_runner(cmd, runner=runner, timeout_sec=DEFAULT_SAMTOOLS_TIMEOUT_SEC)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"samtools view failed (exit {proc.returncode}) at {region}: "
                        f"{redact_text(proc.stderr.strip())}"
                    )
                combined_sam.extend((proc.stdout or "").splitlines())
            splice_counts = count_splice_junctions_from_sam(
                combined_sam,
                query.exon_pairs,
                tolerance_bp=query.junction_tolerance_bp,
            )
            top_junctions = extract_all_splice_junctions_from_sam(combined_sam)

        # 3. Tandem-repeat allele spanning counts
        if (
            query.repeat_unit
            and query.repeat_start_1b is not None
            and query.repeat_end_1b is not None
            and query.query_kind in ("tandem_repeat", "multi")
        ):
            region = f"{query.chrom}:{query.repeat_start_1b}-{query.repeat_end_1b}"
            for aln_path, meta in selected_tracks:
                if not meta["index_present"]:
                    res_warnings.append(
                        f"Skipped indexed tandem-repeat view on {meta['filename']} (missing index)."
                    )
                    continue
                cmd = ["samtools", "view"]
                if reference_fasta is not None:
                    cmd.extend(["-T", str(reference_fasta)])
                cmd.extend([str(aln_path), region])
                proc = invoke_subprocess_runner(cmd, runner=runner, timeout_sec=DEFAULT_SAMTOOLS_TIMEOUT_SEC)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"samtools view failed (exit {proc.returncode}) at {region}: "
                        f"{redact_text(proc.stderr.strip())}"
                    )
                alleles = measure_tandem_repeat_alleles(
                    (proc.stdout or "").splitlines(),
                    query.repeat_unit,
                    query.repeat_start_1b,
                    query.repeat_end_1b,
                )
                repeat_alleles_all[meta["track"]] = alleles

        # 4. Exon depth & GC normalization (and optional transcript exon RNA/DNA table)
        if query.exon_regions and query.query_kind in ("exon_depth", "multi"):
            dna_n_pair = next((p for p in selected_tracks if p[1]["track"] == "dna_N" and p[1]["index_present"]), None)
            dna_t_pair = next((p for p in selected_tracks if p[1]["track"] == "dna_T" and p[1]["index_present"]), None)
            rna_t_pair = (
                next((p for p in selected_tracks if p[1]["track"] == "rna_T" and p[1]["index_present"]), None)
                or next((p for p in selected_tracks if p[1]["track"].startswith("rna_T") and p[1]["index_present"]), None)
            )

            norm_depths: list[float] = []
            tum_depths: list[float] = []
            gc_pcts: list[float] = []
            ex_labels: list[str] = []

            for idx, ex in enumerate(query.exon_regions):
                ex_start = int(ex["start"])
                ex_end = int(ex["end"])
                ex_label = str(ex.get("exon") or f"exon_{idx + 1}")
                ex_gc = float(ex.get("gc_pct", 50.0))
                ex_region = f"{query.chrom}:{ex_start}-{ex_end}"

                def _measure_depth(pair: Optional[tuple[Path, dict[str, Any]]]) -> Optional[float]:
                    if pair is None:
                        return None
                    cmd = ["samtools", "depth", "-a", "-s", "-r", ex_region]
                    if reference_fasta is not None:
                        cmd.extend(["--reference", str(reference_fasta)])
                    cmd.append(str(pair[0]))
                    proc = invoke_subprocess_runner(cmd, runner=runner, timeout_sec=DEFAULT_SAMTOOLS_TIMEOUT_SEC)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"samtools depth failed (exit {proc.returncode}) at {ex_region}: "
                            f"{redact_text(proc.stderr.strip())}"
                        )
                    return _parse_mean_depth_output(proc.stdout or "", ex_start, ex_end)

                dn_val = _measure_depth(dna_n_pair)
                dt_val = _measure_depth(dna_t_pair)
                rt_val = _measure_depth(rna_t_pair)

                if dn_val is not None and dt_val is not None:
                    norm_depths.append(dn_val)
                    tum_depths.append(dt_val)
                    gc_pcts.append(ex_gc)
                    ex_labels.append(ex_label)

                tx_name = ex.get("transcript")
                if tx_name and rt_val is not None:
                    tx_exon_depths.setdefault(str(tx_name), []).append(
                        {
                            "tx_exon_num": int(ex.get("tx_exon_num", idx + 1)),
                            "exon": ex_label,
                            "start": ex_start,
                            "end": ex_end,
                            "len": ex_end - ex_start + 1,
                            "dna_N_mean_depth": dn_val,
                            "dna_T_mean_depth": dt_val,
                            "rna_mean_depth": rt_val,
                        }
                    )

            if norm_depths:
                gc_norm_exons = compute_gc_normalized_exon_depth(
                    norm_depths,
                    tum_depths,
                    gc_pcts,
                    gc_bins=query.gc_bins or DEFAULT_GC_BINS,
                    exon_labels=ex_labels,
                    control_baseline_ratio=query.control_baseline_ratio,
                    tumor_purity=query.tumor_purity,
                )

        # 5. Structural / chimeric / insert-size metrics (`soft_clipped_reads`, `chimeric_sa_reads`, `median_abs_tlen`)
        if (
            query.query_kind == "structural_sv"
            and query.start_1b is not None
            and query.end_1b is not None
        ):
            sv_region = f"{query.chrom}:{query.start_1b}-{query.end_1b}"
            for aln_path, meta in selected_tracks:
                if not meta["index_present"]:
                    continue
                cmd = ["samtools", "view"]
                if reference_fasta is not None:
                    cmd.extend(["-T", str(reference_fasta)])
                cmd.extend([str(aln_path), sv_region])
                proc = invoke_subprocess_runner(cmd, runner=runner, timeout_sec=DEFAULT_SAMTOOLS_TIMEOUT_SEC)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"samtools view failed (exit {proc.returncode}) at {sv_region}: "
                        f"{redact_text(proc.stderr.strip())}"
                    )
                structural_metrics_all[meta["track"]] = summarize_sam_structural_metrics(
                    (proc.stdout or "").splitlines()
                )

        l_res = BamLocusResult(
            gene=query.gene,
            locus_id=query.resolved_locus_id(),
            chrom=query.chrom,
            pos_1b=query.pos_1b,
            ref=query.ref,
            alt=query.alt,
            track_results=track_results,
            by_mapq=by_mapq_all,
            mapq_stratification=mapq_strat_all,
            splice_junction_counts=splice_counts,
            top_splice_junctions=top_junctions,
            tandem_repeat_alleles=repeat_alleles_all,
            gc_normalized_exons=gc_norm_exons,
            transcript_exon_dna_rna_depths=tx_exon_depths,
            structural_read_metrics=structural_metrics_all,
            warnings=res_warnings,
        )
        locus_results.append(l_res)
        warnings.extend(res_warnings)

        # Populate strictly neutral `loci[gene]` block consumable by Stage 2B
        gene_bucket = loci_neutral.setdefault(query.gene, {})
        if query.pos_1b is not None and (by_mapq_all or track_results):
            sites_bucket = gene_bucket.setdefault("sites", {})
            site_key = f"{query.chrom}_{query.pos_1b}"
            sites_bucket[site_key] = {
                "chrom": query.chrom,
                "pos1": query.pos_1b,
                "ref": query.ref,
                "alt": query.alt,
                "by_mapq": by_mapq_all,
                "tracks": track_results,
            }
        if splice_counts or top_junctions:
            existing_sj = gene_bucket.get("rna_splice_junctions")
            if isinstance(existing_sj, dict):
                merged_jc = dict(existing_sj.get("junction_counts") or {})
                for k, v in splice_counts.items():
                    merged_jc[k] = merged_jc.get(k, 0) + v
                merged_top_map: dict[tuple[int, int], dict[str, Any]] = {}
                for row in (*(existing_sj.get("top_junctions") or ()), *top_junctions):
                    key = (int(row["intron_start1"]), int(row["intron_end1"]))
                    prev = merged_top_map.get(key)
                    if prev is None or int(row["reads"]) > int(prev["reads"]):
                        merged_top_map[key] = row
                merged_top = sorted(
                    merged_top_map.values(),
                    key=lambda r: (-int(r["reads"]), int(r["intron_start1"]), int(r["intron_end1"])),
                )[:50]
                gene_bucket["rna_splice_junctions"] = {
                    "junction_counts": merged_jc,
                    "top_junctions": merged_top,
                }
            else:
                gene_bucket["rna_splice_junctions"] = {
                    "junction_counts": splice_counts,
                    "top_junctions": top_junctions,
                }
        if repeat_alleles_all:
            rep_bucket = gene_bucket.setdefault("tandem_repeat_spanning_reads", {})
            lid = query.resolved_locus_id()
            for track, allele_map in repeat_alleles_all.items():
                rep_key = track if track not in rep_bucket else f"{track}:{lid}"
                rep_bucket[rep_key] = {
                    "repeat_unit": query.repeat_unit,
                    "repeat_start_1b": query.repeat_start_1b,
                    "repeat_end_1b": query.repeat_end_1b,
                    "total_spanning_reads": sum(allele_map.values()),
                    "allele_counts": allele_map,
                }
        if gc_norm_exons:
            gene_bucket.setdefault("gc_normalized_dna_exons", []).extend(gc_norm_exons)
        if tx_exon_depths:
            tx_bucket = gene_bucket.setdefault("transcript_exon_dna_rna_depths", {})
            for tx_name, rows in tx_exon_depths.items():
                tx_bucket.setdefault(tx_name, []).extend(rows)
        if structural_metrics_all:
            sv_bucket = gene_bucket.setdefault("structural_read_metrics", {})
            sv_bucket.update(structural_metrics_all)

    # Optional streaming FASTQ preflight if `.fastq` / `.fastq.gz` files reside in input dir(s)
    fastq_qc: dict[str, dict[str, Any]] = {}
    raw_scan_inputs = [Path(bam_dir_or_files)] if isinstance(bam_dir_or_files, (str, Path)) else [Path(p) for p in bam_dir_or_files]
    for fq_root in raw_scan_inputs:
        fq_candidates = sorted(fq_root.rglob("*")) if fq_root.is_dir() else ([fq_root] if fq_root.is_file() else [])
        for fq_p in fq_candidates:
            if not fq_p.is_file() or is_junk_file(fq_p):
                continue
            low_n = fq_p.name.lower()
            if low_n.endswith((".fastq.gz", ".fq.gz", ".fastq", ".fq")):
                fastq_qc[fq_p.name] = preflight_fastq_file(fq_p)

    alignment_qc_block: dict[str, Any] = {
        "reference_assembly": reference_assembly,
        "bams": {
            meta["filename"]: {
                "format": meta["format"],
                "track": meta["track"],
                "size_bytes": meta["size_bytes"],
                "index_present": meta["index_present"],
                "index_filename": meta["index_filename"],
            }
            for meta in discovered_meta
        },
        "excluded_junk_count": excluded_junk_count,
    }
    if fastq_qc:
        alignment_qc_block["fastqs"] = fastq_qc

    neutral_metrics: dict[str, Any] = {
        "schema_version": "2.0.0",
        "measurement_policy": NEUTRAL_MEASUREMENT_POLICY,
        "alignment_qc": alignment_qc_block,
        "loci": loci_neutral,
    }

    written_path: Optional[str] = None
    if output_json_path is not None:
        out_p = atomic_write_json(output_json_path, neutral_metrics)
        written_path = str(out_p)

    return Stage2CBamReport(
        reference_assembly=reference_assembly,
        tools_detected=tools,
        discovered_files=discovered_meta,
        missing_indices=missing_indices,
        excluded_junk_count=excluded_junk_count,
        locus_results=locus_results,
        neutral_metrics=neutral_metrics,
        output_json_path=written_path,
        warnings=warnings,
    )


def generate_remote_stage2c_script(
    loci_specs: Sequence[BamLocusQuery | Mapping[str, Any]],
    *,
    min_mapq_clean: int = 60,
    reference_assembly: str = "unspecified",
) -> str:
    """Emit a clean, self-contained Python 3 worker script for `colab` or `gcp-batch` execution.

    Uses Python stdlib + `samtools` only (zero external Python dependencies) and writes a strictly
    neutral `raw_bam_metrics_neutral.json` compatible with Stage 2B.
    """
    normalized_specs = [
        (item if isinstance(item, BamLocusQuery) else BamLocusQuery.model_validate(item)).model_dump(mode="json")
        for item in loci_specs
    ]
    specs_json = json.dumps(normalized_specs, indent=2, sort_keys=True)
    ref_asm_json = json.dumps(str(reference_assembly))
    policy_json = json.dumps(NEUTRAL_MEASUREMENT_POLICY)

    return f'''#!/usr/bin/env python3
"""Self-contained Stage 2C remote BAM/CRAM neutral forensics worker (stdlib + samtools only)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

MEASUREMENT_POLICY = {policy_json}
REFERENCE_ASSEMBLY = {ref_asm_json}
MIN_MAPQ_CLEAN = {int(min_mapq_clean)}
LOCI_SPECS = json.loads({json.dumps(specs_json)})

CIGAR_RE = re.compile(r"(\\d+)([MIDNSHP=X])")
VALID_BASES = ("A", "C", "G", "T", "N")
JUNK_NAMES = {{".ds_store", "thumbs.db", "desktop.ini"}}


def is_junk(path: Path) -> bool:
    return path.name.lower() in JUNK_NAMES or path.name.startswith("._") or "__MACOSX" in path.parts


def parse_mpileup_base_counts(mpileup_text: str, ref_base: str) -> dict:
    ref_u = (ref_base or "").strip().upper()
    chunks = []
    for raw_line in (mpileup_text or "").splitlines():
        line = raw_line.strip("\\r\\n")
        if not line.strip():
            continue
        if "\\t" in line:
            cols = line.split("\\t")
            if len(cols) >= 5 and cols[1].isdigit() and cols[3].isdigit():
                if not ref_u or ref_u == "N":
                    cand_ref = cols[2].strip().upper()
                    if cand_ref:
                        ref_u = cand_ref
                for idx in range(4, len(cols), 3):
                    dcol = cols[idx - 1]
                    if dcol.isdigit() and int(dcol) == 0:
                        continue
                    chunks.append(cols[idx])
                continue
        chunks.append(line.strip())
    ref_u = (ref_u or "N")[:1]
    if ref_u not in VALID_BASES:
        ref_u = "N"
    counts = {{"A": 0, "C": 0, "G": 0, "T": 0, "N": 0, "del": 0, "ins": 0}}
    strand_counts = {{k: {{"+": 0, "-": 0}} for k in counts}}
    indels = Counter()
    spanning_del = 0
    for bases in chunks:
        i = 0
        n = len(bases)
        while i < n:
            ch = bases[i]
            if ch == "^":
                i += 2
                continue
            if ch == "$":
                i += 1
                continue
            if ch in "+-":
                sign = ch
                i += 1
                ns = i
                while i < n and bases[i].isdigit():
                    i += 1
                if i == ns:
                    continue
                ilen = int(bases[ns:i])
                iseq = bases[i : i + ilen]
                i += ilen
                if iseq:
                    strand = "-" if iseq.islower() else "+"
                    indels[f"{{sign}}{{iseq.upper()}}"] += 1
                    key = "ins" if sign == "+" else "del"
                    counts[key] += 1
                    strand_counts[key][strand] += 1
                continue
            if ch == ".":
                counts[ref_u] += 1
                strand_counts[ref_u]["+"] += 1
            elif ch == ",":
                counts[ref_u] += 1
                strand_counts[ref_u]["-"] += 1
            elif ch in "*#":
                spanning_del += 1
                counts["del"] += 1
                strand_counts["del"]["+" if ch == "*" else "-"] += 1
            elif ch.upper() in VALID_BASES:
                up = ch.upper()
                counts[up] += 1
                strand_counts[up]["+" if ch.isupper() else "-"] += 1
            i += 1
    depth = sum(counts[b] for b in VALID_BASES) + spanning_del
    return {{"depth": depth, "counts": counts, "indels": dict(sorted(indels.items())), "strand_counts": strand_counts, **counts}}


def run_samtools(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout={DEFAULT_SAMTOOLS_TIMEOUT_SEC})
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {{proc.returncode}}): {{proc.stderr.strip()}}")
    return proc.stdout


def infer_track_label(path: Path, existing_tracks: set[str]) -> str:
    stem_low = path.stem.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem_low) if t]
    is_rna = "rna" in tokens or "rnaseq" in tokens or "transcriptome" in tokens
    is_normal = (
        "normal" in tokens
        or "germline" in tokens
        or "blood" in tokens
        or "n" in tokens
        or stem_low.endswith("_n")
    )
    is_tumor = "tumor" in tokens or "tumour" in tokens or "somatic" in tokens or "t" in tokens or stem_low.endswith("_t")
    if is_rna:
        base = "rna_N" if (is_normal and not is_tumor) else "rna_T"
    elif is_normal and not is_tumor:
        base = "dna_N"
    elif is_tumor:
        base = "dna_T"
    else:
        sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).strip("_") or "sample"
        base = f"dna_{{sanitized}}"
    if base not in existing_tracks:
        return base
    idx = 2
    while f"{{base}}_{{idx}}" in existing_tracks:
        idx += 1
    return f"{{base}}_{{idx}}"


def count_splice_junctions(sam_lines: list[str], exon_pairs: list, tolerance_bp: int) -> tuple[dict[str, int], list[dict]]:
    norm_pairs = [(min(int(a), int(b)), max(int(a), int(b)), str(lbl)) for a, b, lbl in exon_pairs]
    counts = {{lbl: 0 for _, _, lbl in norm_pairs}}
    all_juncs = Counter()
    for raw in sam_lines:
        if not raw or raw.startswith("@"):
            continue
        cols = raw.split("\\t")
        if len(cols) < 6:
            continue
        try:
            flag = int(cols[1])
            ref_pos = int(cols[3])
        except ValueError:
            continue
        if flag & (0x4 | 0x100 | 0x200 | 0x400 | 0x800):
            continue
        cigar = cols[5]
        if "N" not in cigar:
            continue
        for l_s, op in CIGAR_RE.findall(cigar):
            length = int(l_s)
            if op in ("M", "=", "X", "D"):
                ref_pos += length
            elif op == "N":
                istart = ref_pos
                iend = ref_pos + length - 1
                all_juncs[(istart, iend)] += 1
                for lo, hi, lbl in norm_pairs:
                    if (abs(istart - lo) <= tolerance_bp and abs(iend - hi) <= tolerance_bp) or (
                        istart - 1 == lo and iend + 1 == hi
                    ):
                        counts[lbl] += 1
                ref_pos += length
    top = [
        {{"intron_start1": s, "intron_end1": e, "intron_len": e - s + 1, "reads": r}}
        for (s, e), r in sorted(all_juncs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:50]
    ]
    return counts, top


def measure_repeat(sam_lines: list[str], unit: str, rstart: int, rend: int) -> dict[str, int]:
    unit_u = unit.strip().upper()
    pat = re.compile(f"(?:{{re.escape(unit_u)}})+")
    out = Counter()
    for raw in sam_lines:
        if not raw or raw.startswith("@"):
            continue
        cols = raw.split("\\t")
        if len(cols) < 10:
            continue
        try:
            if int(cols[1]) & (0x4 | 0x100 | 0x200 | 0x400 | 0x800):
                continue
            pos = int(cols[3])
        except ValueError:
            continue
        cigar = cols[5]
        seq = cols[9].upper()
        if not cigar or cigar == "*" or not seq or seq == "*":
            continue
        ops = [(int(l_s), op) for l_s, op in CIGAR_RE.findall(cigar)]
        if not ops:
            continue
        span = sum(l for l, op in ops if op in ("M", "=", "X", "D", "N"))
        if span <= 0 or pos > rstart - 1 or (pos + span - 1) < rend + 1:
            continue
        ref_pos = pos
        ridx = 0
        buf = []
        valid = True
        for length, op in ops:
            if op in ("M", "=", "X"):
                if ridx + length > len(seq):
                    valid = False
                    break
                ov_s = max(ref_pos, rstart)
                ov_e = min(ref_pos + length - 1, rend)
                if ov_s <= ov_e:
                    buf.append(seq[ridx + (ov_s - ref_pos) : ridx + (ov_e - ref_pos) + 1])
                ref_pos += length
                ridx += length
            elif op == "I":
                if ridx + length > len(seq):
                    valid = False
                    break
                if rstart <= ref_pos <= rend + 1:
                    buf.append(seq[ridx : ridx + length])
                ridx += length
            elif op in ("D", "N"):
                ref_pos += length
            elif op == "S":
                if ridx + length > len(seq):
                    valid = False
                    break
                ridx += length
        if not valid:
            continue
        copies = max((len(m.group(0)) // len(unit_u) for m in pat.finditer("".join(buf))), default=0)
        out[f"{{unit_u}}{{copies}}"] += 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][len(unit_u) :])))


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2C remote BAM/CRAM neutral forensics worker")
    parser.add_argument("--genomics-dir", required=True, help="Directory containing BAM/CRAM files")
    parser.add_argument("--output-json", required=True, help="Destination raw_bam_metrics_neutral.json path")
    parser.add_argument("--reference-fasta", default=None, help="Optional reference FASTA for CRAM")
    args = parser.parse_args()

    if not shutil.which("samtools"):
        print("Error: samtools binary not found on PATH", file=sys.stderr)
        return 2

    root = Path(args.genomics_dir)
    alns = []
    excluded_junk = 0
    for child in sorted(root.rglob("*")):
        if not child.is_file():
            continue
        if is_junk(child):
            excluded_junk += 1
            continue
        if child.suffix.lower() in {{".bam", ".cram"}}:
            alns.append(child)

    bams_qc = {{}}
    tracks = []
    used_tracks = set()
    for p in alns:
        track = infer_track_label(p, used_tracks)
        used_tracks.add(track)
        idx_ext = ".bai" if p.suffix.lower() == ".bam" else ".crai"
        idx = Path(f"{{p}}{{idx_ext}}") if Path(f"{{p}}{{idx_ext}}").is_file() else p.with_suffix(idx_ext)
        has_idx = idx.is_file()
        bams_qc[p.name] = {{
            "format": p.suffix.lstrip(".").upper(),
            "track": track,
            "size_bytes": p.stat().st_size,
            "index_present": has_idx,
            "index_filename": idx.name if has_idx else None,
        }}
        if has_idx:
            tracks.append((p, track))

    loci_out = {{}}
    for spec in LOCI_SPECS:
        gene = spec["gene"]
        chrom = spec["chrom"]
        wanted_tracks = set(spec.get("tracks") or [])
        sel_tracks = [t for t in tracks if (not wanted_tracks or t[1] in wanted_tracks)]
        bucket = loci_out.setdefault(gene, {{}})
        if spec.get("pos_1b") and spec.get("query_kind", "snv_mapq") in ("snv_mapq", "multi"):
            pos = int(spec["pos_1b"])
            ref = str(spec.get("ref") or "N")
            alt = str(spec.get("alt") or "N")
            region = f"{{chrom}}:{{pos}}-{{pos}}"
            by_mapq = {{}}
            track_stats = {{}}
            for aln_p, trk in sel_tracks:
                extra = ["-f", args.reference_fasta] if args.reference_fasta else []
                raw_txt = run_samtools(["samtools", "mpileup", "-q", "0", "-Q", "0", "-r", region, *extra, str(aln_p)])
                cln_txt = run_samtools(["samtools", "mpileup", "-q", str(MIN_MAPQ_CLEAN), "-Q", "20", "-r", region, *extra, str(aln_p)])
                raw_c = parse_mpileup_base_counts(raw_txt, ref)
                cln_c = parse_mpileup_base_counts(cln_txt, ref)
                high_m = {{b: cln_c[b] for b in VALID_BASES if cln_c[b] > 0}}
                for ik, ic in cln_c["indels"].items():
                    if ic > 0:
                        high_m[ik] = int(ic)
                raw_m = {{b: raw_c[b] for b in VALID_BASES if raw_c[b] > 0}}
                for ik, ic in raw_c["indels"].items():
                    if ic > 0:
                        raw_m[ik] = int(ic)
                low_m = {{k: max(0, raw_m.get(k, 0) - high_m.get(k, 0)) for k in sorted(set(raw_m) | set(high_m)) if max(0, raw_m.get(k, 0) - high_m.get(k, 0)) > 0}}
                by_mapq[trk] = {{f"MQ>={{MIN_MAPQ_CLEAN}}": high_m, f"MQ<{{MIN_MAPQ_CLEAN}}": low_m}}
                track_stats[trk] = {{"depth": raw_c["depth"], "clean_depth": cln_c["depth"], "ref": ref, "alt": alt}}
            bucket.setdefault("sites", {{}})[f"{{chrom}}_{{pos}}"] = {{
                "chrom": chrom,
                "pos1": pos,
                "ref": ref,
                "alt": alt,
                "by_mapq": by_mapq,
                "tracks": track_stats,
            }}
        if spec.get("exon_pairs") and spec.get("query_kind") in ("splice_junctions", "multi"):
            pairs = spec["exon_pairs"]
            rstart = spec.get("start_1b") or min(min(a, b) for a, b, _ in pairs)
            rend = spec.get("end_1b") or max(max(a, b) for a, b, _ in pairs)
            region = f"{{chrom}}:{{rstart}}-{{rend}}"
            sam_all = []
            for aln_p, trk in [t for t in sel_tracks if t[1].startswith("rna")] or sel_tracks:
                view_cmd = ["samtools", "view"]
                if args.reference_fasta:
                    view_cmd.extend(["-T", args.reference_fasta])
                view_cmd.extend([str(aln_p), region])
                sam_all.extend(run_samtools(view_cmd).splitlines())
            jc, top_j = count_splice_junctions(sam_all, pairs, int(spec.get("junction_tolerance_bp", 5)))
            ex_sj = bucket.get("rna_splice_junctions")
            if isinstance(ex_sj, dict):
                m_jc = dict(ex_sj.get("junction_counts") or {{}})
                for k, v in jc.items():
                    m_jc[k] = m_jc.get(k, 0) + v
                m_top_map = {{}}
                for row in (*(ex_sj.get("top_junctions") or ()), *top_j):
                    tk = (int(row["intron_start1"]), int(row["intron_end1"]))
                    pv = m_top_map.get(tk)
                    if pv is None or int(row["reads"]) > int(pv["reads"]):
                        m_top_map[tk] = row
                m_top = sorted(m_top_map.values(), key=lambda r: (-int(r["reads"]), int(r["intron_start1"]), int(r["intron_end1"])))[:50]
                bucket["rna_splice_junctions"] = {{"junction_counts": m_jc, "top_junctions": m_top}}
            else:
                bucket["rna_splice_junctions"] = {{"junction_counts": jc, "top_junctions": top_j}}
        if spec.get("repeat_unit") and spec.get("repeat_start_1b") and spec.get("repeat_end_1b") and spec.get("query_kind") in ("tandem_repeat", "multi"):
            rs = int(spec["repeat_start_1b"])
            re_pos = int(spec["repeat_end_1b"])
            region = f"{{chrom}}:{{rs}}-{{re_pos}}"
            rep_bucket = bucket.setdefault("tandem_repeat_spanning_reads", {{}})
            lid = spec.get("locus_id") or f"{{gene}}:{{chrom}}:{{rs}}-{{re_pos}}"
            for aln_p, trk in sel_tracks:
                view_cmd = ["samtools", "view"]
                if args.reference_fasta:
                    view_cmd.extend(["-T", args.reference_fasta])
                view_cmd.extend([str(aln_p), region])
                sam_lines = run_samtools(view_cmd).splitlines()
                al_map = measure_repeat(sam_lines, spec["repeat_unit"], rs, re_pos)
                rk = trk if trk not in rep_bucket else f"{{trk}}:{{lid}}"
                rep_bucket[rk] = {{
                    "repeat_unit": spec["repeat_unit"],
                    "repeat_start_1b": rs,
                    "repeat_end_1b": re_pos,
                    "total_spanning_reads": sum(al_map.values()),
                    "allele_counts": al_map,
                }}
        if spec.get("exon_regions") and spec.get("query_kind") in ("exon_depth", "multi"):
            dna_n = next((p for p, t in sel_tracks if t == "dna_N"), None)
            dna_t = next((p for p, t in sel_tracks if t == "dna_T"), None)
            rna_t = (
                next((p for p, t in sel_tracks if t == "rna_T"), None)
                or next((p for p, t in sel_tracks if t.startswith("rna_T")), None)
            )
            depth_extra = ["--reference", args.reference_fasta] if args.reference_fasta else []
            tx_depths = defaultdict(list)
            raw_bins = spec.get("gc_bins") or [[0.0, 45.0], [45.0, 55.0], [55.0, 65.0], [65.0, 100.0]]
            def _pick_gc_bin(gc_val: float) -> str:
                for b_i, (lo, hi) in enumerate(raw_bins):
                    if b_i == len(raw_bins) - 1:
                        if lo <= gc_val <= hi:
                            return f"{{lo:g}}-{{hi:g}}%"
                    elif lo <= gc_val < hi:
                        return f"{{lo:g}}-{{hi:g}}%"
                return f"{{raw_bins[-1][0]:g}}-{{raw_bins[-1][1]:g}}%"
            if dna_n is not None and dna_t is not None:
                ex_rows = []
                by_bin = defaultdict(list)
                for idx, ex in enumerate(spec["exon_regions"]):
                    es, ee = int(ex["start"]), int(ex["end"])
                    reg = f"{{chrom}}:{{es}}-{{ee}}"
                    span = max(1, ee - es + 1)
                    dn_lines = run_samtools(["samtools", "depth", "-a", "-r", reg, *depth_extra, str(dna_n)]).splitlines()
                    dt_lines = run_samtools(["samtools", "depth", "-a", "-r", reg, *depth_extra, str(dna_t)]).splitlines()
                    dn = sum(int(ln.split("\\t")[2]) for ln in dn_lines if len(ln.split("\\t")) >= 3 and ln.split("\\t")[2].isdigit()) / span
                    dt = sum(int(ln.split("\\t")[2]) for ln in dt_lines if len(ln.split("\\t")) >= 3 and ln.split("\\t")[2].isdigit()) / span
                    rt = None
                    if rna_t is not None and ex.get("transcript"):
                        rt_lines = run_samtools(["samtools", "depth", "-a", "-r", reg, *depth_extra, str(rna_t)]).splitlines()
                        rt = sum(int(ln.split("\\t")[2]) for ln in rt_lines if len(ln.split("\\t")) >= 3 and ln.split("\\t")[2].isdigit()) / span
                        tx_depths[str(ex["transcript"])].append({{
                            "tx_exon_num": int(ex.get("tx_exon_num", idx + 1)),
                            "exon": str(ex.get("exon") or f"exon_{{idx + 1}}"),
                            "start": es,
                            "end": ee,
                            "len": span,
                            "dna_N_mean_depth": round(dn, 4),
                            "dna_T_mean_depth": round(dt, 4),
                            "rna_mean_depth": round(rt, 4),
                        }})
                    gc = float(ex.get("gc_pct", 50.0))
                    b_lbl = _pick_gc_bin(gc)
                    ratio = (dt / dn) if dn > 0 else None
                    if ratio is not None:
                        by_bin[b_lbl].append(ratio)
                    ex_rows.append((idx, str(ex.get("exon") or f"exon_{{idx + 1}}"), dn, dt, gc, b_lbl, ratio))
                all_ratios = [r[6] for r in ex_rows if r[6] is not None]
                g_med = statistics.median(all_ratios) if all_ratios else None
                ctrl_base = spec.get("control_baseline_ratio")
                unit_shift = False
                if ctrl_base is None and g_med is not None and (g_med < 0.65 or g_med > 1.45):
                    mad = statistics.median([abs(v - g_med) for v in all_ratios])
                    if (mad / max(g_med, 0.05)) <= 0.35:
                        unit_shift = True
                out_exons = []
                for idx, lbl, dn, dt, gc, b_lbl, ratio in ex_rows:
                    med = float(ctrl_base) if ctrl_base else (1.0 if unit_shift else (statistics.median(by_bin[b_lbl]) if by_bin[b_lbl] else None))
                    n_ratio = (ratio / med) if (ratio is not None and med and med > 0) else None
                    out_exons.append({{
                        "exon_index": idx,
                        "exon": lbl,
                        "normal_depth": round(dn, 4),
                        "tumor_depth": round(dt, 4),
                        "gc_pct": round(gc, 2),
                        "gc_bin": b_lbl,
                        "raw_t_n_ratio": round(ratio, 6) if ratio is not None else None,
                        "gc_bin_baseline_median": round(med, 6) if med is not None else None,
                        "gc_normalized_ratio": round(n_ratio, 6) if n_ratio is not None else None,
                        "log2_ratio": round(math.log2(n_ratio), 6) if (n_ratio is not None and n_ratio > 0) else None,
                        "estimated_copy_number": round(2.0 * n_ratio, 4) if n_ratio is not None else None,
                    }})
                bucket.setdefault("gc_normalized_dna_exons", []).extend(out_exons)
            elif rna_t is not None:
                for idx, ex in enumerate(spec["exon_regions"]):
                    if not ex.get("transcript"):
                        continue
                    es, ee = int(ex["start"]), int(ex["end"])
                    reg = f"{{chrom}}:{{es}}-{{ee}}"
                    span = max(1, ee - es + 1)
                    dn_val = None
                    if dna_n is not None:
                        dn_lines = run_samtools(["samtools", "depth", "-a", "-r", reg, *depth_extra, str(dna_n)]).splitlines()
                        dn_val = round(sum(int(ln.split("\\t")[2]) for ln in dn_lines if len(ln.split("\\t")) >= 3 and ln.split("\\t")[2].isdigit()) / span, 4)
                    dt_val = None
                    if dna_t is not None:
                        dt_lines = run_samtools(["samtools", "depth", "-a", "-r", reg, *depth_extra, str(dna_t)]).splitlines()
                        dt_val = round(sum(int(ln.split("\\t")[2]) for ln in dt_lines if len(ln.split("\\t")) >= 3 and ln.split("\\t")[2].isdigit()) / span, 4)
                    rt_lines = run_samtools(["samtools", "depth", "-a", "-r", reg, *depth_extra, str(rna_t)]).splitlines()
                    rt = sum(int(ln.split("\\t")[2]) for ln in rt_lines if len(ln.split("\\t")) >= 3 and ln.split("\\t")[2].isdigit()) / span
                    tx_depths[str(ex["transcript"])].append({{
                        "tx_exon_num": int(ex.get("tx_exon_num", idx + 1)),
                        "exon": str(ex.get("exon") or f"exon_{{idx + 1}}"),
                        "start": es,
                        "end": ee,
                        "len": span,
                        "dna_N_mean_depth": dn_val,
                        "dna_T_mean_depth": dt_val,
                        "rna_mean_depth": round(rt, 4),
                    }})
            if tx_depths:
                tx_bucket = bucket.setdefault("transcript_exon_dna_rna_depths", {{}})
                for tx_k, tx_rows in tx_depths.items():
                    tx_bucket.setdefault(tx_k, []).extend(tx_rows)

    payload = {{
        "schema_version": "2.0.0",
        "measurement_policy": MEASUREMENT_POLICY,
        "alignment_qc": {{
            "reference_assembly": REFERENCE_ASSEMBLY,
            "bams": bams_qc,
            "excluded_junk_count": excluded_junk,
        }},
        "loci": loci_out,
    }}
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{{out_path.name}}.{{os.getpid()}}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
