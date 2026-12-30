"""Stage 1 local genomics archive ingestion, VCF 4.2 parsing, MD5/SHA-256 checks & GRCh37<->GRCh38 liftover.

Provides deterministic zero-network VCF 4.2 parsing (`FILTER`, `INFO`, `FORMAT`
`GT:AD:DP:AF`), `.DS_Store` exclusion, `.md5`/`.sha256` verification, genome-build
detection, and verified local `GRCh37 <-> GRCh38` coordinate liftover asserting
exact `ref == seq[pos_1b]` (`ref_base_verified`) against local reference sequences.
"""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import gzip
import io
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, Field, ValidationError, model_validator
import yaml

from patient_harness.ingest.clinical_folder_adapter import (
    MANIFEST_FILENAMES,
    SIDECAR_EXTENSIONS,
    _verify_file_checksums,
    is_junk_file,
    merge_manifest_digests,
)
from patient_harness.schemas.contracts import CoverageManifest

GENOMICS_ARCHIVE_SUFFIXES: tuple[str, ...] = (
    ".vcf",
    ".vcf.gz",
    ".bam",
    ".bai",
    ".cram",
    ".crai",
    ".fastq",
    ".fastq.gz",
    ".fq",
    ".fq.gz",
    ".tar.gz",
    ".cnv.tsv",
    ".cnv.csv",
)

_CONTIG_RE = re.compile(r"^##contig=<(.*)>$")
_DNA_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    """Return DNA reverse complement preserving case."""
    return seq.translate(_DNA_COMPLEMENT)[::-1]


def normalize_chrom(chrom: str, target_build: Literal["GRCh37", "GRCh38"]) -> str:
    """Normalize chromosome prefix for GRCh37 (bare `1..22,X,Y,MT`) vs GRCh38 (`chr1..chr22,chrX,chrY,chrM`)."""
    raw = chrom.strip()
    bare = raw[3:] if raw.lower().startswith("chr") else raw
    if bare.upper() in {"M", "MT"}:
        return "MT" if target_build == "GRCh37" else "chrM"
    if target_build == "GRCh38":
        return f"chr{bare}"
    return bare


class SampleCallMetrics(BaseModel):
    """Parsed VCF FORMAT/sample genotype metrics (`GT:AD:DP:AF`)."""

    sample_name: str
    gt: Optional[str] = None
    ref_ad: Optional[int] = Field(default=None, ge=0)
    alt_ad: Optional[int] = Field(default=None, ge=0)
    ad: list[int] = Field(default_factory=list)
    dp: Optional[int] = Field(default=None, ge=0)
    af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    raw_fields: dict[str, str] = Field(default_factory=dict)


class VcfVariantRecord(BaseModel):
    """Single parsed VCF 4.2 variant call with typed FILTER, INFO, and FORMAT metrics."""

    chrom: str
    pos: int = Field(ge=1)
    variant_id: str = "."
    ref: str
    alt: str
    alts: list[str] = Field(default_factory=list)
    qual: Optional[float] = None
    filter_raw: str
    filter_tokens: list[str] = Field(default_factory=list)
    is_pass: bool
    info: dict[str, Any] = Field(default_factory=dict)
    format_keys: list[str] = Field(default_factory=list)
    samples: dict[str, SampleCallMetrics] = Field(default_factory=dict)
    genome_build: Literal["GRCh37", "GRCh38", "UNKNOWN"] = "UNKNOWN"
    tumor_sample_name: Optional[str] = None
    normal_sample_name: Optional[str] = None
    csq_fields: list[str] = Field(default_factory=list)
    ann_fields: list[str] = Field(default_factory=list)
    bcsq_fields: list[str] = Field(default_factory=list)

    @property
    def coord_str(self) -> str:
        return f"{self.chrom}:{self.pos}:{self.ref}>{self.alt}"


class ParsedVcfFile(BaseModel):
    """Complete parsed VCF 4.2 header metadata and variant records."""

    source_path: Optional[str] = None
    fileformat: str = "VCFv4.2"
    genome_build: Literal["GRCh37", "GRCh38", "UNKNOWN"] = "UNKNOWN"
    reference_header: Optional[str] = None
    contigs: dict[str, Optional[int]] = Field(default_factory=dict)
    sample_names: list[str] = Field(default_factory=list)
    tumor_sample_name: Optional[str] = None
    normal_sample_name: Optional[str] = None
    csq_fields: list[str] = Field(default_factory=list)
    ann_fields: list[str] = Field(default_factory=list)
    bcsq_fields: list[str] = Field(default_factory=list)
    variants: list[VcfVariantRecord] = Field(default_factory=list)


class ParsedCnvRecord(BaseModel):
    """Structured copy-number alteration row parsed from `.cnv.tsv` / `.cnv.csv` tables."""

    gene: str
    chrom: Optional[str] = None
    start_1b: Optional[int] = Field(default=None, ge=1)
    end_1b: Optional[int] = Field(default=None, ge=1)
    copy_number: float = Field(ge=0.0)
    log2_ratio: Optional[float] = None
    call_type: Literal["AMP", "GAIN", "HOMDEL", "HETLOSS", "LOH", "NEUTRAL"] = "NEUTRAL"
    baf: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    loh: Optional[bool] = None
    pipeline: Optional[str] = None
    source_path: Optional[str] = None


class LiftoverInterval(BaseModel):
    """Deterministic 1-based closed interval liftover block between GRCh37 and GRCh38."""

    grch37_chrom: str
    grch37_start: int = Field(ge=1)
    grch37_end: int = Field(ge=1)
    grch38_chrom: str
    grch38_start: int = Field(ge=1)
    grch38_end: int = Field(ge=1)
    strand: Literal["+", "-"] = "+"
    locus_label: Optional[str] = None

    @model_validator(mode="after")
    def validate_interval_bounds(self) -> "LiftoverInterval":
        if self.grch37_end < self.grch37_start:
            raise ValueError(
                f"grch37_end ({self.grch37_end}) must be >= grch37_start ({self.grch37_start})"
            )
        if self.grch38_end < self.grch38_start:
            raise ValueError(
                f"grch38_end ({self.grch38_end}) must be >= grch38_start ({self.grch38_start})"
            )
        len37 = self.grch37_end - self.grch37_start
        len38 = self.grch38_end - self.grch38_start
        if len37 != len38:
            raise ValueError(
                f"LiftoverInterval length mismatch: GRCh37 span={len37 + 1}, GRCh38 span={len38 + 1}"
            )
        return self

    def contains(self, build: Literal["GRCh37", "GRCh38"], chrom: str, pos: int) -> bool:
        if build == "GRCh37":
            c = normalize_chrom(chrom, "GRCh37")
            return c == normalize_chrom(self.grch37_chrom, "GRCh37") and self.grch37_start <= pos <= self.grch37_end
        c = normalize_chrom(chrom, "GRCh38")
        return c == normalize_chrom(self.grch38_chrom, "GRCh38") and self.grch38_start <= pos <= self.grch38_end


# Minimal OFFLINE FALLBACK CACHE of verified GRCh37 <-> GRCh38 intervals for zero-network unit tests.
# Precedence in `liftover_coordinate()`:
#   1. Already target build -> return directly
#   2. Caller-supplied `intervals`, config overrides in `config/oncology_multiomic.yaml`, and this
#      10-locus offline fallback cache (zero network for verified loci)
#   3. Optional live / full-genome `assembly_mapper` callback (e.g., Ensembl REST assembly map or
#      UCSC chain/`pyliftover`) with strict target coordinate validation
#   4. Fail-closed `ValueError` when no interval or valid mapper covers the coordinate.
DEFAULT_LIFTOVER_INTERVALS: tuple[LiftoverInterval, ...] = (
    # IDH1 exon 4 (p.R132C: GRCh37 2:209113113 -> GRCh38 chr2:208248389, offset -864724)
    LiftoverInterval(
        grch37_chrom="2",
        grch37_start=209100000,
        grch37_end=209130000,
        grch38_chrom="chr2",
        grch38_start=208235276,
        grch38_end=208265276,
        locus_label="IDH1",
    ),
    # TP53 locus (c.685T>C p.Cys229Arg: GRCh37 17:7577580 -> GRCh38 chr17:7674262, offset +96682)
    LiftoverInterval(
        grch37_chrom="17",
        grch37_start=7565000,
        grch37_end=7591000,
        grch38_chrom="chr17",
        grch38_start=7661682,
        grch38_end=7687682,
        locus_label="TP53",
    ),
    # ATRX locus (GRCh37 X:76760000..77045000 -> GRCh38 chrX:77504500..77789500, offset +744500)
    LiftoverInterval(
        grch37_chrom="X",
        grch37_start=76760000,
        grch37_end=77045000,
        grch38_chrom="chrX",
        grch38_start=77504500,
        grch38_end=77789500,
        locus_label="ATRX",
    ),
    # HLA-B locus (GRCh37 6:31321649..31324989 -> GRCh38 chr6:31353872..31357212, offset +32223)
    LiftoverInterval(
        grch37_chrom="6",
        grch37_start=31320000,
        grch37_end=31330000,
        grch38_chrom="chr6",
        grch38_start=31352223,
        grch38_end=31362223,
        locus_label="HLA-B",
    ),
    # RYR1 c.6178G>T (VID 93279: GRCh37 19:38982807 -> GRCh38 chr19:38492205, offset -490602)
    LiftoverInterval(
        grch37_chrom="19",
        grch37_start=38920000,
        grch37_end=39080000,
        grch38_chrom="chr19",
        grch38_start=38429398,
        grch38_end=38589398,
        locus_label="RYR1",
    ),
    # PTEN locus (c.154+1delT ref-minor: GRCh37 10:89620000..89740000 -> GRCh38 chr10:87860243..87980243, offset -1759757)
    LiftoverInterval(
        grch37_chrom="10",
        grch37_start=89620000,
        grch37_end=89740000,
        grch38_chrom="chr10",
        grch38_start=87860243,
        grch38_end=87980243,
        locus_label="PTEN",
    ),
    # TDG locus (GRCh37 12:104350000..104390000 -> GRCh38 chr12:103956222..103996222, offset -393778)
    LiftoverInterval(
        grch37_chrom="12",
        grch37_start=104350000,
        grch37_end=104390000,
        grch38_chrom="chr12",
        grch38_start=103956222,
        grch38_end=103996222,
        locus_label="TDG",
    ),
    # CYP2C19 *17 (rs12248560: GRCh37 10:96521657 -> GRCh38 chr10:94761900, offset -1759757)
    LiftoverInterval(
        grch37_chrom="10",
        grch37_start=96515000,
        grch37_end=96620000,
        grch38_chrom="chr10",
        grch38_start=94755243,
        grch38_end=94860243,
        locus_label="CYP2C19",
    ),
    # CYP2B6 locus (GRCh37 19:41495000..41530000 -> GRCh38 chr19:40990848..41025848, offset -504152)
    LiftoverInterval(
        grch37_chrom="19",
        grch37_start=41495000,
        grch37_end=41530000,
        grch38_chrom="chr19",
        grch38_start=40990848,
        grch38_end=41025848,
        locus_label="CYP2B6",
    ),
    # MET locus (GRCh37 7:116310000..116450000 -> GRCh38 chr7:116669946..116809946, offset +359946)
    LiftoverInterval(
        grch37_chrom="7",
        grch37_start=116310000,
        grch37_end=116450000,
        grch38_chrom="chr7",
        grch38_start=116669946,
        grch38_end=116809946,
        locus_label="MET",
    ),
)


def load_liftover_intervals(
    config_path: Optional[Path | str] = None,
    *,
    extra_intervals: Sequence[LiftoverInterval] = (),
) -> tuple[LiftoverInterval, ...]:
    """Merge caller intervals, YAML config overrides, and the minimal offline fallback liftover cache."""
    resolved: list[LiftoverInterval] = list(extra_intervals)
    path = (
        Path(config_path)
        if config_path is not None
        else (Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml")
    )
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        caches = loaded.get("offline_fallback_caches") if isinstance(loaded, Mapping) else None
        raw_ivs = caches.get("liftover_intervals") if isinstance(caches, Mapping) else None
        if isinstance(raw_ivs, list):
            for entry in raw_ivs:
                if isinstance(entry, Mapping):
                    try:
                        resolved.append(LiftoverInterval.model_validate(entry))
                    except (ValidationError, TypeError, ValueError):
                        continue
    resolved.extend(DEFAULT_LIFTOVER_INTERVALS)
    return tuple(resolved)


class RefBaseVerificationResult(BaseModel):
    """Result of verifying `ref == seq[pos_1b]` against a local reference sequence."""

    chrom: str
    pos_1b: int = Field(ge=1)
    expected_ref: str
    observed_ref: Optional[str] = None
    ref_base_verified: bool
    failure_reason: Optional[str] = None


class LiftoverResult(BaseModel):
    """Verified local GRCh37 <-> GRCh38 coordinate liftover outcome."""

    source_build: Literal["GRCh37", "GRCh38"]
    target_build: Literal["GRCh37", "GRCh38"]
    source_coord: str
    target_chrom: str
    target_pos_1b: int = Field(ge=1)
    target_ref: str
    target_alt: str
    target_coord: str
    ref_base_verified: bool
    observed_target_ref: Optional[str] = None
    failure_reason: Optional[str] = None
    reanchored_5prime: bool = False
    reanchored_5prime_coord: Optional[str] = None


class GenomicsArchiveScanResult(BaseModel):
    """Outcome of scanning a local genomics archive folder with MD5/SHA-256 verification."""

    case_id: str
    root_dir: str
    archive_files: list[str] = Field(default_factory=list)
    vcf_files: list[str] = Field(default_factory=list)
    cnv_files: list[str] = Field(default_factory=list)
    parsed_cnv_records: list[ParsedCnvRecord] = Field(default_factory=list)
    excluded_junk_files: list[str] = Field(default_factory=list)
    checksum_status: dict[str, Literal["PASS", "FAIL", "UNCHECKED"]] = Field(default_factory=dict)
    checksum_failures: list[str] = Field(default_factory=list)
    detected_builds: dict[str, str] = Field(default_factory=dict)
    coverage_manifest: CoverageManifest


def _parse_info_field(raw_info: str) -> dict[str, Any]:
    if not raw_info or raw_info == ".":
        return {}
    out: dict[str, Any] = {}
    for token in raw_info.split(";"):
        if not token:
            continue
        if "=" not in token:
            out[token] = True
            continue
        key, val = token.split("=", 1)
        # Try clean numeric conversion for single scalar numbers
        if "," not in val:
            try:
                if "." in val or "e" in val.lower():
                    fval = float(val)
                    if not math.isfinite(fval):
                        out[key] = val
                        continue
                    out[key] = fval
                else:
                    out[key] = int(val)
                continue
            except ValueError:
                pass
        out[key] = val
    return out


def _parse_sample_column(
    sample_name: str,
    format_keys: list[str],
    raw_sample: str,
) -> SampleCallMetrics:
    values = raw_sample.split(":") if raw_sample and raw_sample != "." else []
    raw_fields = {
        k: (values[i] if i < len(values) else ".") for i, k in enumerate(format_keys)
    }
    gt = raw_fields.get("GT")
    if gt == ".":
        gt = None

    ad_positional: list[Optional[int]] = []
    ad_list: list[int] = []
    if "AD" in raw_fields and raw_fields["AD"] not in {".", ""}:
        for part in raw_fields["AD"].split(","):
            token = part.strip()
            if token in {".", ""}:
                ad_positional.append(None)
                continue
            try:
                parsed_ad = int(token)
            except ValueError:
                ad_positional.append(None)
                continue
            if parsed_ad < 0:
                ad_positional.append(None)
                continue
            ad_positional.append(parsed_ad)
            ad_list.append(parsed_ad)

    ref_ad = ad_positional[0] if len(ad_positional) >= 1 else None
    alt_ad = ad_positional[1] if len(ad_positional) >= 2 else None

    dp: Optional[int] = None
    if "DP" in raw_fields and raw_fields["DP"] not in {".", ""}:
        try:
            parsed_dp = int(raw_fields["DP"])
            if parsed_dp >= 0:
                dp = parsed_dp
        except ValueError:
            dp = None
    if dp is None and ad_list:
        dp = sum(ad_list)

    af: Optional[float] = None
    for af_key in ("AF", "VAF", "FA"):
        if af_key in raw_fields and raw_fields[af_key] not in {".", ""}:
            first_af = raw_fields[af_key].split(",")[0]
            try:
                parsed = float(first_af)
                if 0.0 <= parsed <= 1.0:
                    af = parsed
                    break
            except ValueError:
                pass
    if af is None and alt_ad is not None and dp and dp > 0:
        af = round(min(1.0, max(0.0, alt_ad / dp)), 6)

    return SampleCallMetrics(
        sample_name=sample_name,
        gt=gt,
        ref_ad=ref_ad,
        alt_ad=alt_ad,
        ad=ad_list,
        dp=dp,
        af=af,
        raw_fields=raw_fields,
    )


_GRCH38_CHROM_LENGTHS: dict[str, int] = {
    "1": 248956422,
    "2": 242193529,
    "3": 198295559,
    "4": 190214555,
    "5": 181538259,
    "6": 170805979,
    "7": 159345973,
    "8": 145138636,
    "9": 138394717,
    "10": 133797422,
    "11": 135086622,
    "12": 133275309,
    "13": 114364328,
    "14": 107043718,
    "15": 101991189,
    "16": 90338345,
    "17": 83257441,
    "18": 80373285,
    "19": 58617616,
    "20": 64444167,
    "21": 46709983,
    "22": 50818468,
    "X": 156040895,
    "Y": 57227415,
}
_GRCH37_CHROM_LENGTHS: dict[str, int] = {
    "1": 249250621,
    "2": 243199373,
    "3": 198022430,
    "4": 191154276,
    "5": 180915260,
    "6": 171115067,
    "7": 159138663,
    "8": 146364022,
    "9": 141213431,
    "10": 135534747,
    "11": 135006516,
    "12": 133851895,
    "13": 115169878,
    "14": 107349540,
    "15": 102531392,
    "16": 90354753,
    "17": 81195210,
    "18": 78077248,
    "19": 59128983,
    "20": 63025520,
    "21": 48129895,
    "22": 51304566,
    "X": 155270560,
    "Y": 59373566,
}
_BUILD38_HEADER_RE = re.compile(r"(?<![a-z0-9])(?:grch38|hg38|b38)(?![0-9])", re.IGNORECASE)
_BUILD37_HEADER_RE = re.compile(r"(?<![a-z0-9])(?:grch37|hg19|b37|hs37d5)(?![0-9])", re.IGNORECASE)


def detect_genome_build(
    reference_header: Optional[str],
    contigs: Mapping[str, Optional[int]],
    chroms_seen: Sequence[str],
) -> Literal["GRCh37", "GRCh38", "UNKNOWN"]:
    """Infer GRCh37 vs GRCh38 from VCF reference header, contig lengths, or bare chromosome names."""
    ref_low = (reference_header or "").lower()
    if _BUILD38_HEADER_RE.search(ref_low):
        return "GRCh38"
    if _BUILD37_HEADER_RE.search(ref_low):
        return "GRCh37"

    # Canonical chromosome length check across autosomes + X/Y
    for cid, length in contigs.items():
        if length is None:
            continue
        bare = cid[3:] if cid.lower().startswith("chr") else cid
        bare_u = bare.upper()
        if bare_u in _GRCH38_CHROM_LENGTHS and length == _GRCH38_CHROM_LENGTHS[bare_u]:
            return "GRCh38"
        if bare_u in _GRCH37_CHROM_LENGTHS and length == _GRCH37_CHROM_LENGTHS[bare_u]:
            return "GRCh37"

    all_names = list(contigs.keys()) + list(chroms_seen)
    # `chr` prefix is shared by hg19 and hg38/GRCh38, so without build metadata or contig lengths it is ambiguous
    if any(c.startswith("chr") for c in all_names):
        return "UNKNOWN"
    bare_grch37_chroms = {*(str(i) for i in range(1, 23)), "X", "Y", "MT"}
    if any(c in bare_grch37_chroms for c in all_names):
        return "GRCh37"
    return "UNKNOWN"


_INFO_PIPE_FORMAT_RE = re.compile(r"Format:\s*([A-Za-z0-9_|\s]+)", re.IGNORECASE)
_INFO_SNPEFF_FORMAT_RE = re.compile(
    r"Functional annotations:\s*['\"]?([A-Za-z0-9_.|\s/]+)['\"]?",
    re.IGNORECASE,
)


def parse_vcf_text(
    vcf_text: str,
    *,
    source_path: Optional[str] = None,
) -> ParsedVcfFile:
    """Parse standard VCF 4.2 text including headers, FILTER, INFO, and FORMAT/sample calls."""
    fileformat = "VCFv4.2"
    reference_header: Optional[str] = None
    contigs: dict[str, Optional[int]] = {}
    sample_names: list[str] = []
    tumor_sample_name: Optional[str] = None
    normal_sample_name: Optional[str] = None
    csq_fields: list[str] = []
    ann_fields: list[str] = []
    bcsq_fields: list[str] = []
    raw_rows: list[tuple[str, int, str, str, str, Optional[float], str, dict[str, Any], list[str], dict[str, SampleCallMetrics]]] = []
    chroms_seen: list[str] = []

    for raw_line in vcf_text.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            continue
        if line.startswith("##"):
            low_hdr = line.lower()
            if line.startswith("##fileformat="):
                fileformat = line.split("=", 1)[1].strip()
            elif line.startswith("##reference="):
                reference_header = line.split("=", 1)[1].strip()
            elif low_hdr.startswith("##tumor_sample="):
                tumor_sample_name = line.split("=", 1)[1].strip().strip('"')
            elif low_hdr.startswith("##normal_sample="):
                normal_sample_name = line.split("=", 1)[1].strip().strip('"')
            elif low_hdr.startswith("##sample=<") and line.endswith(">"):
                inner = line[len("##SAMPLE=<") : -1]
                s_id_m = re.search(r"(?:^|,)ID=([^,>]+)", inner)
                if s_id_m:
                    s_id = s_id_m.group(1).strip().strip('"')
                    low_inner = inner.lower()
                    if any(tok in low_inner for tok in ("normal", "germline", "blood", "control")) and not normal_sample_name:
                        normal_sample_name = s_id
                    elif any(tok in low_inner for tok in ("tumor", "tumour", "somatic", "neoplasm")) and not tumor_sample_name:
                        tumor_sample_name = s_id
            elif low_hdr.startswith("##info=<"):
                if "id=csq," in low_hdr:
                    fm = _INFO_PIPE_FORMAT_RE.search(line)
                    if fm:
                        csq_fields = [tok.strip().rstrip('">') for tok in fm.group(1).split("|") if tok.strip()]
                elif "id=ann," in low_hdr:
                    fm = _INFO_SNPEFF_FORMAT_RE.search(line) or _INFO_PIPE_FORMAT_RE.search(line)
                    if fm:
                        ann_fields = [tok.strip().rstrip("'\">") for tok in fm.group(1).split("|") if tok.strip()]
                elif "id=bcsq," in low_hdr:
                    fm = _INFO_PIPE_FORMAT_RE.search(line)
                    if fm:
                        bcsq_fields = [tok.strip().rstrip('">') for tok in fm.group(1).split("|") if tok.strip()]
            else:
                m = _CONTIG_RE.match(line)
                if m:
                    attrs: dict[str, str] = {}
                    for part in m.group(1).split(","):
                        if "=" in part:
                            k, v = part.split("=", 1)
                            attrs[k.strip()] = v.strip()
                    cid = attrs.get("ID")
                    if cid:
                        clen: Optional[int] = None
                        if "length" in attrs:
                            try:
                                clen = int(attrs["length"])
                            except ValueError:
                                clen = None
                        contigs[cid] = clen
            continue

        if line.startswith("#"):
            if line.upper().startswith("#CHROM"):
                cols = line.split("\t")
                if len(cols) > 9:
                    sample_names = cols[9:]
            continue

        cols = line.split("\t")
        if len(cols) < 8:
            continue
        chrom = cols[0]
        try:
            pos = int(cols[1])
        except ValueError:
            continue
        if pos < 1:
            continue
        vid = cols[2]
        ref = cols[3].upper()
        alt_field = cols[4].upper()
        qual_raw = cols[5]
        qual: Optional[float] = None
        if qual_raw not in {".", ""}:
            try:
                parsed_qual = float(qual_raw)
                qual = parsed_qual if math.isfinite(parsed_qual) else None
            except ValueError:
                qual = None
        flt_raw = cols[6]
        info_dict = _parse_info_field(cols[7])

        format_keys: list[str] = []
        samples_map: dict[str, SampleCallMetrics] = {}
        if len(cols) >= 10:
            format_keys = cols[8].split(":")
            for idx, s_val in enumerate(cols[9:]):
                s_name = sample_names[idx] if idx < len(sample_names) else f"SAMPLE_{idx + 1}"
                samples_map[s_name] = _parse_sample_column(s_name, format_keys, s_val)

        chroms_seen.append(chrom)
        raw_rows.append(
            (chrom, pos, vid, ref, alt_field, qual, flt_raw, info_dict, format_keys, samples_map)
        )

    build = detect_genome_build(reference_header, contigs, chroms_seen)
    variants: list[VcfVariantRecord] = []
    for chrom, pos, vid, ref, alt_field, qual, flt_raw, info_dict, fmt_keys, samples_map in raw_rows:
        alts = [a for a in alt_field.split(",") if a]
        primary_alt = alts[0] if alts else alt_field
        tokens = [t.strip() for t in flt_raw.split(";") if t.strip()]
        is_pass = flt_raw.strip() == "PASS"
        variants.append(
            VcfVariantRecord(
                chrom=chrom,
                pos=pos,
                variant_id=vid,
                ref=ref,
                alt=primary_alt,
                alts=alts,
                qual=qual,
                filter_raw=flt_raw,
                filter_tokens=tokens,
                is_pass=is_pass,
                info=info_dict,
                format_keys=fmt_keys,
                samples=samples_map,
                genome_build=build,
                tumor_sample_name=tumor_sample_name,
                normal_sample_name=normal_sample_name,
                csq_fields=list(csq_fields),
                ann_fields=list(ann_fields),
                bcsq_fields=list(bcsq_fields),
            )
        )

    return ParsedVcfFile(
        source_path=source_path,
        fileformat=fileformat,
        genome_build=build,
        reference_header=reference_header,
        contigs=contigs,
        sample_names=sample_names,
        tumor_sample_name=tumor_sample_name,
        normal_sample_name=normal_sample_name,
        csq_fields=csq_fields,
        ann_fields=ann_fields,
        bcsq_fields=bcsq_fields,
        variants=variants,
    )


def parse_vcf_file(vcf_path: Path | str) -> ParsedVcfFile:
    """Parse a local `.vcf` or `.vcf.gz` file."""
    path = Path(vcf_path)
    if not path.is_file():
        raise FileNotFoundError(f"VCF file not found: {path}")
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return parse_vcf_text(text, source_path=str(path))


ReferenceWindowValue = tuple[int, str] | str | Sequence[tuple[int, str] | str]


def load_fasta_sequences(
    fasta_path: Path | str,
) -> dict[str, tuple[int, str] | list[tuple[int, str]]]:
    """Load a local FASTA file into `{chrom: (start_1b, seq)}` (or list when multiple windows share a chrom).

    Also parses optional 1-based start offset if header is formatted `>chr2:208248380-208248410`.
    """
    raw_windows: dict[str, list[tuple[int, str]]] = {}
    current_key: Optional[str] = None
    current_start = 1
    chunks: list[str] = []

    with Path(fasta_path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_key is not None:
                    raw_windows.setdefault(current_key, []).append(
                        (current_start, "".join(chunks).upper())
                    )
                header_tok = line[1:].split()[0]
                m = re.match(r"^([^:]+):(\d+)-\d+(?:\([+-]\))?$", header_tok)
                if m:
                    current_key = m.group(1)
                    current_start = int(m.group(2))
                else:
                    current_key = header_tok
                    current_start = 1
                chunks = []
            else:
                chunks.append(line)
        if current_key is not None:
            raw_windows.setdefault(current_key, []).append(
                (current_start, "".join(chunks).upper())
            )
    sequences: dict[str, tuple[int, str] | list[tuple[int, str]]] = {}
    for chrom_key, win_list in raw_windows.items():
        sequences[chrom_key] = win_list[0] if len(win_list) == 1 else win_list
    return sequences


def _chrom_lookup_candidates(chrom: str) -> tuple[str, ...]:
    raw = chrom.strip()
    bare = raw[3:] if raw.lower().startswith("chr") else raw
    if bare.upper() in {"M", "MT"}:
        return tuple(dict.fromkeys((raw, "chrM", "MT", "M", "chrMT")))
    return tuple(dict.fromkeys((raw, f"chr{bare}", bare)))


def _unpack_reference_windows(entry: ReferenceWindowValue) -> list[tuple[int, str]]:
    if isinstance(entry, str):
        return [(1, entry.upper())]
    if (
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[0], int)
        and not isinstance(entry[0], bool)
        and isinstance(entry[1], str)
    ):
        return [(int(entry[0]), entry[1].upper())]
    windows: list[tuple[int, str]] = []
    for item in entry:
        if isinstance(item, str):
            windows.append((1, item.upper()))
        else:
            windows.append((int(item[0]), str(item[1]).upper()))
    return windows


def verify_ref_base(
    chrom: str,
    pos_1b: int,
    expected_ref: str,
    reference_windows: Mapping[str, ReferenceWindowValue],
) -> RefBaseVerificationResult:
    """Verify exact 1-based closed `ref == seq[pos_1b]` invariant against local reference sequence.

    `reference_windows` maps `chrom` (with or without `chr`, including `chrM`<->`MT`) to either:
      - `(window_start_1b, sequence_str)`
      - `sequence_str` (assumed 1-based from position 1)
      - a sequence of multiple windows `[(start_1b, seq), ...]` for the same chromosome
    """
    exp = expected_ref.strip().upper()
    if pos_1b < 1 or not exp:
        return RefBaseVerificationResult(
            chrom=chrom,
            pos_1b=max(1, pos_1b),
            expected_ref=exp,
            observed_ref=None,
            ref_base_verified=False,
            failure_reason="Invalid 1-based position or empty REF allele",
        )

    windows: list[tuple[int, str]] = []
    for cand_key in _chrom_lookup_candidates(chrom):
        if cand_key in reference_windows:
            windows.extend(_unpack_reference_windows(reference_windows[cand_key]))
    if not windows:
        return RefBaseVerificationResult(
            chrom=chrom,
            pos_1b=pos_1b,
            expected_ref=exp,
            observed_ref=None,
            ref_base_verified=False,
            failure_reason=f"Chromosome '{chrom}' not present in local reference sequence store",
        )

    covering: Optional[tuple[int, str]] = None
    for start_1b, seq in windows:
        offset = pos_1b - start_1b
        if 0 <= offset and offset + len(exp) <= len(seq):
            covering = (start_1b, seq)
            break

    if covering is None:
        ranges_desc = ", ".join(f"{s}..{s + len(sq) - 1}" for s, sq in windows)
        return RefBaseVerificationResult(
            chrom=chrom,
            pos_1b=pos_1b,
            expected_ref=exp,
            observed_ref=None,
            ref_base_verified=False,
            failure_reason=(
                f"Coordinate {chrom}:{pos_1b}..{pos_1b + len(exp) - 1} outside local window "
                f"{ranges_desc}"
            ),
        )

    start_1b, seq = covering
    offset = pos_1b - start_1b
    observed = seq[offset : offset + len(exp)]
    matched = observed == exp
    return RefBaseVerificationResult(
        chrom=chrom,
        pos_1b=pos_1b,
        expected_ref=exp,
        observed_ref=observed,
        ref_base_verified=matched,
        failure_reason=(
            None
            if matched
            else f"REF mismatch at {chrom}:{pos_1b}: expected '{exp}', reference has '{observed}'"
        ),
    )


_VALID_MAPPED_CHROM_RE = re.compile(r"^(?:chr)?[A-Za-z0-9._-]{1,40}$")


def _parse_assembly_mapper_result(
    mapped: Any,
    *,
    target_build: Literal["GRCh37", "GRCh38"],
) -> Optional[tuple[str, int, Literal["+", "-"]]]:
    """Safely validate and normalize the return value of an `assembly_mapper` callback."""
    if mapped is None:
        return None

    raw_chrom: Any
    raw_pos: Any
    raw_strand: Any = "+"

    if isinstance(mapped, Mapping):
        if mapped.get("mapped") is False:
            return None
        raw_chrom = (
            mapped.get("target_chrom")
            if mapped.get("target_chrom") is not None
            else (mapped.get("chrom") if mapped.get("chrom") is not None else mapped.get("seq_region_name"))
        )
        raw_pos = (
            mapped.get("target_pos")
            if mapped.get("target_pos") is not None
            else (
                mapped.get("target_pos_1b")
                if mapped.get("target_pos_1b") is not None
                else (mapped.get("pos") if mapped.get("pos") is not None else mapped.get("start"))
            )
        )
        if mapped.get("strand") is not None:
            raw_strand = mapped.get("strand")
    elif isinstance(mapped, (tuple, list)):
        if len(mapped) == 2:
            raw_chrom, raw_pos = mapped
        elif len(mapped) == 3:
            raw_chrom, raw_pos, raw_strand = mapped
        else:
            raise ValueError(
                f"assembly_mapper returned sequence of length {len(mapped)}; expected (chrom, pos) or (chrom, pos, strand)"
            )
    else:
        raise ValueError(
            f"assembly_mapper returned unsupported type {type(mapped).__name__}; expected tuple, mapping, or None"
        )

    if not isinstance(raw_chrom, str) or not raw_chrom.strip() or not _VALID_MAPPED_CHROM_RE.fullmatch(raw_chrom.strip()):
        raise ValueError(f"assembly_mapper returned invalid target chromosome: {raw_chrom!r}")

    if isinstance(raw_pos, bool):
        raise ValueError(f"assembly_mapper returned boolean position: {raw_pos!r}")
    if isinstance(raw_pos, int):
        pos_int = raw_pos
    elif isinstance(raw_pos, str) and raw_pos.strip().isdigit():
        pos_int = int(raw_pos.strip())
    else:
        raise ValueError(f"assembly_mapper returned non-integer target position: {raw_pos!r}")
    if pos_int < 1:
        raise ValueError(f"assembly_mapper returned target position < 1: {pos_int}")

    norm_chrom = normalize_chrom(raw_chrom.strip(), target_build)
    bare_u = (norm_chrom[3:] if norm_chrom.lower().startswith("chr") else norm_chrom).upper()
    chrom_lengths = _GRCH38_CHROM_LENGTHS if target_build == "GRCh38" else _GRCH37_CHROM_LENGTHS
    max_len = chrom_lengths.get(bare_u)
    if max_len is not None and pos_int > max_len:
        raise ValueError(
            f"assembly_mapper returned out-of-bounds {target_build} coordinate "
            f"{norm_chrom}:{pos_int} (chromosome length {max_len})"
        )

    strand_str = str(raw_strand).strip()
    if strand_str in {"+", "1", "+1"}:
        norm_strand: Literal["+", "-"] = "+"
    elif strand_str in {"-", "-1"}:
        norm_strand = "-"
    else:
        raise ValueError(f"assembly_mapper returned invalid strand {raw_strand!r}; expected '+', '-', 1, or -1")

    return norm_chrom, pos_int, norm_strand


def _reanchor_minus_strand_indel(
    *,
    tgt_chrom: str,
    target_of_src_pos: int,
    src_ref_u: str,
    src_alt_u: str,
    reference_windows: Optional[Mapping[str, ReferenceWindowValue]],
    target_sequence_fetcher: Optional[Callable[[str, int, int], Optional[str]]],
) -> tuple[int, str, str, bool, Optional[str], bool, Optional[str]]:
    """Re-anchor a minus-strand lifted VCF indel onto its true 5' target-strand padding base.

    Returns `(tgt_pos, tgt_ref, tgt_alt, ref_base_verified, observed_ref, reanchored_5prime, failure_reason)`.
    """
    # Strip shared 5' source-strand padding prefix (leaving pure deleted/inserted event alleles)
    max_prefix = min(len(src_ref_u), len(src_alt_u))
    prefix_len = 0
    while prefix_len < max_prefix and src_ref_u[prefix_len] == src_alt_u[prefix_len]:
        prefix_len += 1

    if prefix_len == 0:
        # Complex delins with no shared 5' padding base: whole span inverts cleanly
        tgt_pos = target_of_src_pos - (len(src_ref_u) - 1)
        if tgt_pos < 1:
            raise ValueError(
                f"Minus-strand liftover yielded invalid 1-based target coordinate {tgt_chrom}:{tgt_pos}"
            )
        tgt_ref = reverse_complement(src_ref_u)
        tgt_alt = reverse_complement(src_alt_u)
        if reference_windows is not None:
            ver = verify_ref_base(tgt_chrom, tgt_pos, tgt_ref, reference_windows)
            return tgt_pos, tgt_ref, tgt_alt, ver.ref_base_verified, ver.observed_ref, False, ver.failure_reason
        if target_sequence_fetcher is not None:
            fetched = target_sequence_fetcher(tgt_chrom, tgt_pos, tgt_pos + len(tgt_ref) - 1)
            if fetched:
                obs = fetched.strip().upper()
                ok = obs == tgt_ref
                return (
                    tgt_pos,
                    tgt_ref,
                    tgt_alt,
                    ok,
                    obs,
                    False,
                    None if ok else f"REF mismatch at {tgt_chrom}:{tgt_pos}: expected '{tgt_ref}', reference has '{obs}'",
                )
        return (
            tgt_pos,
            tgt_ref,
            tgt_alt,
            False,
            None,
            False,
            "Minus-strand complex indel liftover requires target reference sequence verification",
        )

    trimmed_ref = src_ref_u[prefix_len:]
    trimmed_alt = src_alt_u[prefix_len:]
    rc_trimmed_ref = reverse_complement(trimmed_ref)
    rc_trimmed_alt = reverse_complement(trimmed_alt)
    event_tgt_start = target_of_src_pos - prefix_len - len(trimmed_ref) + 1
    anchor_pos = event_tgt_start - 1

    if anchor_pos < 1:
        raise ValueError(
            f"Minus-strand indel liftover yielded invalid 5' anchor position {tgt_chrom}:{anchor_pos}"
        )

    needed_end = anchor_pos + len(rc_trimmed_ref)
    # Try local reference_windows first (fetching slightly upstream to enable left-normalization if present)
    effective_windows: dict[str, ReferenceWindowValue] = {}
    if reference_windows is not None:
        effective_windows = dict(reference_windows)
    elif target_sequence_fetcher is not None:
        fetch_start = max(1, anchor_pos - 16)
        fetched_seq = target_sequence_fetcher(tgt_chrom, fetch_start, needed_end)
        if fetched_seq:
            effective_windows = {tgt_chrom: (fetch_start, fetched_seq.strip().upper())}

    if effective_windows:
        anchor_check = verify_ref_base(tgt_chrom, anchor_pos, "N", effective_windows)
        if anchor_check.observed_ref and len(anchor_check.observed_ref) == 1:
            anchor_base = anchor_check.observed_ref
            tgt_pos = anchor_pos
            tgt_ref = anchor_base + rc_trimmed_ref
            tgt_alt = anchor_base + rc_trimmed_alt
            # Left-normalize across homopolymers while upstream base is covered in local window
            while tgt_pos > 1 and len(tgt_ref) > 0 and len(tgt_alt) > 0 and tgt_ref[-1] == tgt_alt[-1]:
                prev_check = verify_ref_base(tgt_chrom, tgt_pos - 1, "N", effective_windows)
                if not prev_check.observed_ref:
                    break
                prev_base = prev_check.observed_ref
                tgt_ref = prev_base + tgt_ref[:-1]
                tgt_alt = prev_base + tgt_alt[:-1]
                tgt_pos -= 1
            ver = verify_ref_base(tgt_chrom, tgt_pos, tgt_ref, effective_windows)
            return (
                tgt_pos,
                tgt_ref,
                tgt_alt,
                ver.ref_base_verified,
                ver.observed_ref,
                True,
                ver.failure_reason,
            )

    # Without target sequence at `anchor_pos`, fail closed (`ref_base_verified=False`) rather than
    # silently emitting a right-padded / 1-bp-shifted VCF indel.
    fallback_pos = max(1, target_of_src_pos - (len(src_ref_u) - 1))
    return (
        fallback_pos,
        reverse_complement(src_ref_u),
        reverse_complement(src_alt_u),
        False,
        None,
        False,
        (
            f"Minus-strand indel liftover at {tgt_chrom}:{anchor_pos} requires target reference sequence "
            "to re-anchor the 5' VCF padding base; ref_base_verified=False"
        ),
    )


def liftover_coordinate(
    chrom: str,
    pos_1b: int,
    ref: str,
    alt: str,
    *,
    source_build: Literal["GRCh37", "GRCh38"] = "GRCh37",
    target_build: Literal["GRCh37", "GRCh38"] = "GRCh38",
    reference_windows: Optional[Mapping[str, ReferenceWindowValue]] = None,
    target_sequence_fetcher: Optional[Callable[[str, int, int], Optional[str]]] = None,
    reanchor_minus_strand_indels: bool = False,
    intervals: Optional[Sequence[LiftoverInterval]] = None,
    assembly_mapper: Optional[Callable[..., Any]] = None,
    config_path: Optional[Path | str] = None,
) -> LiftoverResult:
    """Perform `GRCh37 <-> GRCh38` liftover with `ref == seq[pos_1b]` verification.

    Coordinate mapping precedence:
      1. Already target build -> return directly.
      2. Explicit `intervals`, `config/oncology_multiomic.yaml` overrides, and built-in
         10-locus offline fallback cache `DEFAULT_LIFTOVER_INTERVALS`.
      3. Optional live/chain-file `assembly_mapper(chrom, pos_1b, source_build, target_build)`
         returning `(target_chrom, target_pos_1b[, strand])` or a mapping with validated coordinates.
      4. Fail-closed `ValueError` when no interval or valid mapper covers the coordinate.
    """
    ref_u = ref.strip().upper()
    alt_u = alt.strip().upper()
    is_indel = len(ref_u) != len(alt_u)
    src_chrom_norm = normalize_chrom(chrom, source_build)
    src_coord = f"{src_chrom_norm}:{pos_1b}:{ref_u}>{alt_u}"

    if source_build == target_build:
        tgt_chrom = normalize_chrom(chrom, target_build)
        tgt_pos = pos_1b
        tgt_ref = ref_u
        tgt_alt = alt_u
        mapped_strand: Literal["+", "-"] = "+"
        target_of_src_pos = pos_1b
    else:
        effective_intervals = (
            tuple(intervals)
            if intervals is not None
            else load_liftover_intervals(config_path=config_path)
        )
        matched_interval: Optional[LiftoverInterval] = None
        for iv in effective_intervals:
            if iv.contains(source_build, chrom, pos_1b):
                matched_interval = iv
                break

        if matched_interval is not None:
            mapped_strand = matched_interval.strand
            if source_build == "GRCh37":
                tgt_chrom = normalize_chrom(matched_interval.grch38_chrom, "GRCh38")
                if matched_interval.strand == "+":
                    target_of_src_pos = matched_interval.grch38_start + (pos_1b - matched_interval.grch37_start)
                    tgt_pos = target_of_src_pos
                    tgt_ref, tgt_alt = ref_u, alt_u
                else:
                    target_of_src_pos = matched_interval.grch38_end - (pos_1b - matched_interval.grch37_start)
                    tgt_pos = target_of_src_pos - (len(ref_u) - 1)
                    tgt_ref, tgt_alt = reverse_complement(ref_u), reverse_complement(alt_u)
            else:
                tgt_chrom = normalize_chrom(matched_interval.grch37_chrom, "GRCh37")
                if matched_interval.strand == "+":
                    target_of_src_pos = matched_interval.grch37_start + (pos_1b - matched_interval.grch38_start)
                    tgt_pos = target_of_src_pos
                    tgt_ref, tgt_alt = ref_u, alt_u
                else:
                    target_of_src_pos = matched_interval.grch37_end - (pos_1b - matched_interval.grch38_start)
                    tgt_pos = target_of_src_pos - (len(ref_u) - 1)
                    tgt_ref, tgt_alt = reverse_complement(ref_u), reverse_complement(alt_u)
        elif assembly_mapper is not None:
            raw_mapped = assembly_mapper(src_chrom_norm, pos_1b, source_build, target_build)
            validated = _parse_assembly_mapper_result(raw_mapped, target_build=target_build)
            if validated is None:
                raise ValueError(
                    f"assembly_mapper could not map {source_build} {src_chrom_norm}:{pos_1b} to {target_build}"
                )
            tgt_chrom, raw_tgt_pos, mapped_strand = validated
            target_of_src_pos = raw_tgt_pos
            if mapped_strand == "-":
                tgt_pos = raw_tgt_pos - (len(ref_u) - 1)
                if not is_indel and tgt_pos < 1:
                    raise ValueError(
                        f"Minus-strand liftover yielded invalid 1-based target coordinate {tgt_chrom}:{tgt_pos}"
                    )
                tgt_ref, tgt_alt = reverse_complement(ref_u), reverse_complement(alt_u)
            else:
                tgt_pos = raw_tgt_pos
                tgt_ref, tgt_alt = ref_u, alt_u
        else:
            raise ValueError(
                f"No local liftover interval covers {source_build} {src_chrom_norm}:{pos_1b}; "
                f"supply a live/chain-file `assembly_mapper`, custom `intervals`, or "
                f"`offline_fallback_caches.liftover_intervals` in config/oncology_multiomic.yaml"
            )

    if source_build != target_build and mapped_strand == "-" and is_indel:
        (
            re_pos,
            re_ref,
            re_alt,
            re_verified_ok,
            re_observed_ref,
            reanchored,
            fail_reason,
        ) = _reanchor_minus_strand_indel(
            tgt_chrom=tgt_chrom,
            target_of_src_pos=target_of_src_pos,
            src_ref_u=ref_u,
            src_alt_u=alt_u,
            reference_windows=reference_windows,
            target_sequence_fetcher=target_sequence_fetcher,
        )
        re_coord = f"{tgt_chrom}:{re_pos}:{re_ref}>{re_alt}" if reanchored else None
        if reanchor_minus_strand_indels or target_sequence_fetcher is not None or reference_windows is None:
            return LiftoverResult(
                source_build=source_build,
                target_build=target_build,
                source_coord=src_coord,
                target_chrom=tgt_chrom,
                target_pos_1b=re_pos,
                target_ref=re_ref,
                target_alt=re_alt,
                target_coord=f"{tgt_chrom}:{re_pos}:{re_ref}>{re_alt}",
                ref_base_verified=re_verified_ok,
                observed_target_ref=re_observed_ref,
                failure_reason=fail_reason,
                reanchored_5prime=reanchored,
                reanchored_5prime_coord=re_coord,
            )
        ver_span = verify_ref_base(tgt_chrom, tgt_pos, tgt_ref, reference_windows)
        return LiftoverResult(
            source_build=source_build,
            target_build=target_build,
            source_coord=src_coord,
            target_chrom=tgt_chrom,
            target_pos_1b=tgt_pos,
            target_ref=tgt_ref,
            target_alt=tgt_alt,
            target_coord=f"{tgt_chrom}:{tgt_pos}:{tgt_ref}>{tgt_alt}",
            ref_base_verified=ver_span.ref_base_verified,
            observed_target_ref=ver_span.observed_ref,
            failure_reason=ver_span.failure_reason,
            reanchored_5prime=False,
            reanchored_5prime_coord=re_coord,
        )

    tgt_coord = f"{tgt_chrom}:{tgt_pos}:{tgt_ref}>{tgt_alt}"

    if reference_windows is None and target_sequence_fetcher is not None:
        fetched_seq = target_sequence_fetcher(tgt_chrom, tgt_pos, tgt_pos + len(tgt_ref) - 1)
        if fetched_seq:
            reference_windows = {tgt_chrom: (tgt_pos, fetched_seq.strip().upper())}

    if reference_windows is None:
        return LiftoverResult(
            source_build=source_build,
            target_build=target_build,
            source_coord=src_coord,
            target_chrom=tgt_chrom,
            target_pos_1b=tgt_pos,
            target_ref=tgt_ref,
            target_alt=tgt_alt,
            target_coord=tgt_coord,
            ref_base_verified=False,
            observed_target_ref=None,
            failure_reason="No local target reference sequence provided for ref_base_verified check",
        )

    ver = verify_ref_base(tgt_chrom, tgt_pos, tgt_ref, reference_windows)
    return LiftoverResult(
        source_build=source_build,
        target_build=target_build,
        source_coord=src_coord,
        target_chrom=tgt_chrom,
        target_pos_1b=tgt_pos,
        target_ref=tgt_ref,
        target_alt=tgt_alt,
        target_coord=tgt_coord,
        ref_base_verified=ver.ref_base_verified,
        observed_target_ref=ver.observed_ref,
        failure_reason=ver.failure_reason,
    )


def _infer_cnv_call_type(
    raw_call: Optional[str],
    copy_number: float,
    loh_flag: Optional[bool],
) -> Literal["AMP", "GAIN", "HOMDEL", "HETLOSS", "LOH", "NEUTRAL"]:
    tok = re.sub(r"[^A-Z0-9]+", "_", (raw_call or "").strip().upper()).strip("_")
    if tok in {"HOMDEL", "HOM_DEL", "HOMOZYGOUS_DELETION", "DEEP_DELETION", "DEL_HOM", "BIALLELIC_LOSS"}:
        return "HOMDEL"
    if tok in {"AMP", "AMPLIFICATION", "HIGH_AMP", "FOCAL_AMP"}:
        return "AMP"
    if tok in {"GAIN", "LOW_GAIN", "DUP", "DUPLICATION"}:
        return "GAIN"
    if tok in {"LOH", "CN_LOH", "CNLOH", "COPY_NEUTRAL_LOH"}:
        return "LOH"
    if tok in {"HETLOSS", "HET_LOSS", "LOSS", "HEMI_DEL", "HETEROZYGOUS_DELETION", "SHALLOW_DELETION"}:
        return "HOMDEL" if copy_number < 0.8 else "HETLOSS"
    if copy_number < 0.8:
        return "HOMDEL"
    if copy_number < 1.5:
        return "HETLOSS"
    if copy_number >= 6.0:
        return "AMP"
    if copy_number >= 3.0:
        return "GAIN"
    if loh_flag:
        return "LOH"
    return "NEUTRAL"


def parse_cnv_table_text(
    text: str,
    *,
    delimiter: Optional[str] = None,
    source_path: Optional[str] = None,
) -> list[ParsedCnvRecord]:
    """Parse `.cnv.tsv` / `.cnv.csv` text into typed `ParsedCnvRecord` rows."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    delim = delimiter
    if delim is None:
        if source_path and str(source_path).lower().endswith(".csv"):
            delim = ","
        elif "\t" in lines[0]:
            delim = "\t"
        else:
            delim = ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    records: list[ParsedCnvRecord] = []
    for raw_row in reader:
        if not raw_row:
            continue
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw_row.items() if k is not None}
        gene = (
            row.get("gene")
            or row.get("gene_symbol")
            or row.get("hugo_symbol")
            or row.get("symbol")
            or row.get("target")
            or ""
        ).strip()
        if not gene or gene == ".":
            continue

        log2_val: Optional[float] = None
        for l2_key in ("log2", "log2_ratio", "log2_copy_ratio", "logr"):
            if row.get(l2_key) not in {None, "", ".", "NA", "nan", "NaN"}:
                try:
                    parsed_l2 = float(row[l2_key])
                    if math.isfinite(parsed_l2):
                        log2_val = parsed_l2
                        break
                except ValueError:
                    pass

        cn_val: Optional[float] = None
        for cn_key in ("copy_number", "cn", "total_cn", "tcn", "estimated_copy_number", "abs_cn"):
            if row.get(cn_key) not in {None, "", ".", "NA", "nan", "NaN"}:
                try:
                    parsed_cn = float(row[cn_key])
                    if math.isfinite(parsed_cn) and parsed_cn >= 0.0:
                        cn_val = parsed_cn
                        break
                except ValueError:
                    pass
        if cn_val is None and log2_val is not None:
            cn_val = round(2.0 * (2.0 ** log2_val), 4)
        if cn_val is None:
            continue

        baf_val: Optional[float] = None
        for baf_key in ("baf", "b_allele_freq", "maf"):
            if row.get(baf_key) not in {None, "", ".", "NA", "nan", "NaN"}:
                try:
                    parsed_baf = float(row[baf_key])
                    if 0.0 <= parsed_baf <= 1.0:
                        baf_val = parsed_baf
                        break
                except ValueError:
                    pass

        loh_val: Optional[bool] = None
        raw_loh = row.get("loh") or row.get("is_loh") or ""
        if raw_loh.lower() in {"true", "1", "yes", "loh", "cnloh"}:
            loh_val = True
        elif raw_loh.lower() in {"false", "0", "no"}:
            loh_val = False
        elif baf_val is not None and (baf_val >= 0.85 or baf_val <= 0.15) and cn_val >= 1.5:
            loh_val = True

        chrom_val = row.get("chrom") or row.get("chromosome") or row.get("chr") or None
        start_val: Optional[int] = None
        end_val: Optional[int] = None
        for sk in ("start", "start_1b", "loc.start", "pos_start"):
            if row.get(sk, "").isdigit() and int(row[sk]) >= 1:
                start_val = int(row[sk])
                break
        for ek in ("end", "end_1b", "loc.end", "pos_end"):
            if row.get(ek, "").isdigit() and int(row[ek]) >= 1:
                end_val = int(row[ek])
                break

        raw_call = row.get("call_type") or row.get("call") or row.get("status") or row.get("alteration") or None
        call_type = _infer_cnv_call_type(raw_call, cn_val, loh_val)
        pipeline_val = row.get("pipeline") or row.get("caller") or row.get("source") or None

        records.append(
            ParsedCnvRecord(
                gene=gene.upper(),
                chrom=chrom_val,
                start_1b=start_val,
                end_1b=end_val,
                copy_number=cn_val,
                log2_ratio=log2_val,
                call_type=call_type,
                baf=baf_val,
                loh=loh_val,
                pipeline=pipeline_val,
                source_path=source_path,
            )
        )
    return records


def parse_cnv_table_file(cnv_path: Path | str) -> list[ParsedCnvRecord]:
    """Parse a local `.cnv.tsv` or `.cnv.csv` file into structured `ParsedCnvRecord` records."""
    path = Path(cnv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CNV table file not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_cnv_table_text(text, source_path=str(path))


def pair_cnv_records_with_rna(
    cnv_records: Sequence[ParsedCnvRecord],
    *,
    rna_tpm_by_gene: Optional[Mapping[str, float]] = None,
    rna_read_count_by_gene: Optional[Mapping[str, int]] = None,
    gtex_normal_tpm_by_gene: Optional[Mapping[str, float]] = None,
) -> list[dict[str, Any]]:
    """Convert parsed `ParsedCnvRecord` entries into `CnvExpressionInput`-compatible dicts."""
    tpm_norm = {k.strip().upper(): float(v) for k, v in (rna_tpm_by_gene or {}).items()}
    rc_norm = {k.strip().upper(): int(v) for k, v in (rna_read_count_by_gene or {}).items()}
    gtex_norm = {k.strip().upper(): float(v) for k, v in (gtex_normal_tpm_by_gene or {}).items()}
    paired: list[dict[str, Any]] = []
    for rec in cnv_records:
        g = rec.gene.strip().upper()
        if g not in tpm_norm:
            continue
        paired.append(
            {
                "gene": g,
                "copy_number": rec.copy_number,
                "call_type": rec.call_type,
                "pipeline": rec.pipeline or "cnv_table",
                "rna_read_count": rc_norm.get(g),
                "approx_tpm": tpm_norm[g],
                "gtex_normal_brain_tpm": gtex_norm.get(g),
                "baf": rec.baf,
                "loh": rec.loh,
            }
        )
    return paired


def _is_genomics_archive(path: Path) -> bool:
    low = path.name.lower()
    return any(low.endswith(sfx) for sfx in GENOMICS_ARCHIVE_SUFFIXES)


def scan_genomics_archive(
    archive_dir: Path | str,
    *,
    case_id: str,
    captured_at_utc: Optional[datetime] = None,
) -> GenomicsArchiveScanResult:
    """Scan local genomics archive directory, exclude `.DS_Store`, verify MD5/SHA-256, and detect builds."""
    root = Path(archive_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Genomics archive directory not found: {root}")
    root_resolved = root.resolve()

    excluded_junk: list[str] = []
    manifest_digests: dict[str, tuple[str, Literal["md5", "sha256"]]] = {}
    root_basename_digests: dict[str, tuple[str, Literal["md5", "sha256"]]] = {}
    candidate_files: list[Path] = []
    unread_items: list[str] = []

    def _is_safe_archive_file(fpath: Path, rel: str) -> bool:
        if fpath.is_symlink():
            try:
                resolved = fpath.resolve(strict=False)
            except OSError as exc:
                unread_items.append(f"symlink_error:{rel}:{type(exc).__name__}:{exc}")
                return False
            if not resolved.is_relative_to(root_resolved):
                unread_items.append(f"symlink_escape:{rel}")
                return False
            if not fpath.exists():
                unread_items.append(f"broken_symlink:{rel}")
                return False
        return True

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX" and not d.startswith("."))
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            if is_junk_file(fpath):
                excluded_junk.append(rel)
                continue
            if not _is_safe_archive_file(fpath, rel):
                continue
            if fname.lower() in MANIFEST_FILENAMES:
                merge_manifest_digests(fpath, root, manifest_digests, root_basename_digests)
                continue
            if fpath.suffix.lower() in SIDECAR_EXTENSIONS:
                continue
            if _is_genomics_archive(fpath):
                candidate_files.append(fpath)

    archive_files: list[str] = []
    vcf_files: list[str] = []
    cnv_files: list[str] = []
    parsed_cnv_records: list[ParsedCnvRecord] = []
    checksum_status: dict[str, Literal["PASS", "FAIL", "UNCHECKED"]] = {}
    checksum_failures: list[str] = []
    detected_builds: dict[str, str] = {}
    cnv_parsed_ok = 0

    for fpath in candidate_files:
        rel = fpath.relative_to(root).as_posix()
        archive_files.append(rel)

        status = _verify_file_checksums(fpath, rel, manifest_digests, root_basename_digests)
        checksum_status[rel] = status
        if status == "FAIL":
            checksum_failures.append(rel)
            unread_items.append(f"checksum_fail:{rel}")

        low = fpath.name.lower()
        if low.endswith(".vcf") or low.endswith(".vcf.gz"):
            vcf_files.append(rel)
            try:
                parsed = parse_vcf_file(fpath)
                detected_builds[rel] = parsed.genome_build
            except Exception as exc:
                unread_items.append(f"vcf_parse_error:{rel}:{exc}")
        elif low.endswith(".cnv.tsv") or low.endswith(".cnv.csv"):
            cnv_files.append(rel)
            try:
                recs = parse_cnv_table_file(fpath)
                for cnv_rec in recs:
                    cnv_rec.source_path = rel
                parsed_cnv_records.extend(recs)
                cnv_parsed_ok += 1
            except Exception as exc:
                unread_items.append(f"cnv_parse_error:{rel}:{exc}")

    modalities_present: list[str] = []
    modalities_absent: list[str] = []
    has_vcf = bool(vcf_files)
    has_bam = any(f.lower().endswith((".bam", ".cram")) for f in archive_files)
    has_fastq = any(f.lower().endswith((".fastq", ".fastq.gz", ".fq", ".fq.gz", ".tar.gz")) for f in archive_files)
    for mod, present in (("vcf", has_vcf), ("bam_cram", has_bam), ("fastq_archive", has_fastq)):
        (modalities_present if present else modalities_absent).append(mod)
    if cnv_files:
        modalities_present.append("cnv")

    manifest = CoverageManifest(
        case_id=case_id,
        captured_at_utc=captured_at_utc or datetime.now(timezone.utc),
        docs_total=len(vcf_files),
        docs_extracted=len([v for v in vcf_files if v in detected_builds]),
        docs_ocr_fallback=0,
        tables_total=len(cnv_files),
        tables_downloaded=cnv_parsed_ok,
        tables_413_capped=[],
        raw_archives_md5_verified=checksum_status,
        fallback_mappings={},
        modalities_present=modalities_present,
        modalities_absent=modalities_absent,
        unread_items=unread_items,
    )

    return GenomicsArchiveScanResult(
        case_id=case_id,
        root_dir=str(root),
        archive_files=archive_files,
        vcf_files=vcf_files,
        cnv_files=cnv_files,
        parsed_cnv_records=parsed_cnv_records,
        excluded_junk_files=excluded_junk,
        checksum_status=checksum_status,
        checksum_failures=checksum_failures,
        detected_builds=detected_builds,
        coverage_manifest=manifest,
    )
