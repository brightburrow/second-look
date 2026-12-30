"""Phase 2 Stage 2C tests: deterministic BAM/CRAM forensics and compute backends (`local`, `colab`, `gcp-batch`).

Runs 100% offline under `NO_NETWORK=1` with zero external bioinformatics binaries or cloud calls.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Any

import pytest

from patient_harness.compute import (
    BamLocusQuery,
    ColabComputeBackend,
    ComputeExecutionResult,
    GcpBatchComputeBackend,
    LocalComputeBackend,
    Stage2CBamReport,
    check_bioinformatics_tools,
    check_ssh_key_compatibility,
    compute_gc_normalized_exon_depth,
    count_splice_junctions_from_sam,
    dispatch_stage2c_compute,
    generate_remote_stage2c_script,
    load_compute_config,
    measure_tandem_repeat_alleles,
    parse_mpileup_base_counts,
    run_local_bam_forensics,
    stratify_locus_by_mapq,
)
from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.forensics.local_omics_forensics import (
    detect_paralog_mapq_drop,
    scan_bam_locus_forensic_flags,
)
from patient_harness.schemas.contracts import ComputeBackend

NEUTRAL_FORBIDDEN_INTERPRETATION_WORDS: tuple[str, ...] = (
    "brightburrow",
    "debunk",
    "artifact",
    "false_positive",
    "false positive",
    "silenced",
    "benign",
    "pathogenic",
    "recommend",
    "pseudogene",
    "contraindicated",
    "ineligible",
)


def _sam_line(
    qname: str,
    flag: int,
    chrom: str,
    pos_1b: int,
    mapq: int,
    cigar: str,
    seq: str = "*",
) -> str:
    qual = "*" if seq == "*" else "I" * len(seq)
    return f"{qname}\t{flag}\t{chrom}\t{pos_1b}\t{mapq}\t{cigar}\t*\t0\t0\t{seq}\t{qual}"


# ---------------------------------------------------------------------------
# 1. Bioinformatics Tool Discovery & Pure-Python Pileup Parser
# ---------------------------------------------------------------------------


def test_check_bioinformatics_tools_reports_paths_and_htslib() -> None:
    fake_bins = {
        "samtools": "/usr/local/bin/samtools",
        "bcftools": "/usr/local/bin/bcftools",
        "minimap2": None,
        "bedtools": "/usr/local/bin/bedtools",
        "bgzip": "/usr/local/bin/bgzip",
        "tabix": None,
        "htsfile": None,
    }
    found = check_bioinformatics_tools(which_fn=lambda name: fake_bins.get(name))
    assert found["samtools"] == "/usr/local/bin/samtools"
    assert found["bcftools"] == "/usr/local/bin/bcftools"
    assert found["minimap2"] is None
    assert found["bedtools"] == "/usr/local/bin/bedtools"
    assert found["bgzip"] == "/usr/local/bin/bgzip"
    assert found["htslib"] == "/usr/local/bin/bgzip"


def test_parse_mpileup_base_counts_handles_complex_tokens_and_strand_bias() -> None:
    # Complex pileup covering:
    #   ^A.      -> read start with MQ byte 'A' (must NOT count as A!) + forward ref (A)
    #   ^+.      -> read start with MQ byte '+' (must NOT start insertion!) + forward ref (A)
    #   ,        -> reverse ref (A)
    #   G$       -> forward G + read end
    #   g        -> reverse G
    #   .+2CT    -> forward ref (A) + 2bp forward insertion CT (C/T must NOT count as SNVs!)
    #   ,+12ACGTACGTACGT -> reverse ref (A) + 12bp multi-digit insertion (must NOT count as SNVs!)
    #   .-3ttc   -> forward ref (A) + 3bp reverse anchored deletion ttc
    #   *        -> forward spanning deletion
    #   #        -> reverse spanning deletion
    #   ><       -> forward/reverse intron reference skips (not base depth)
    #   c$       -> reverse C + read end
    bases = "^A.^+.G$,g.+2CT,+12acgtacgtacgt.-3ttc*#><c$"
    res = parse_mpileup_base_counts(bases, ref_base="A")

    assert res["ref_base"] == "A"
    assert res["A"] == 6  # 4 '.' + 2 ',' (MQ 'A' and indel bases excluded)
    assert res["G"] == 2  # 'G' + 'g'
    assert res["C"] == 1  # 'c' only (inserted CT / acgt excluded)
    assert res["T"] == 0
    assert res["ins"] == 2  # +2CT, +12acgtacgtacgt
    assert res["spanning_del"] == 2  # '*', '#'
    assert res["anchored_del"] == 1  # -3ttc
    assert res["del"] == 3  # 2 spanning + 1 anchored
    assert res["skip_N"] == 2  # '>' + '<'
    assert res["depth"] == 11  # 6 A + 2 G + 1 C + 2 spanning del
    assert res["indels"] == {"+ACGTACGTACGT": 1, "+CT": 1, "-TTC": 1}

    assert res["strand_counts"]["A"] == {"+": 4, "-": 2}
    assert res["strand_counts"]["G"] == {"+": 1, "-": 1}
    assert res["strand_counts"]["C"] == {"+": 0, "-": 1}
    assert res["strand_counts"]["ins"] == {"+": 1, "-": 1}
    assert res["strand_counts"]["del"] == {"+": 1, "-": 2}
    assert res["strand_bias"]["G"]["ratio_str"] == "1+/1-"
    assert res["strand_bias"]["G"]["forward_fraction"] == pytest.approx(0.5)
    assert res["strand_bias"]["C"]["ratio_str"] == "0+/1-"
    assert res["strand_bias"]["C"]["forward_fraction"] == pytest.approx(0.0)


def test_parse_mpileup_base_counts_full_line_and_zero_depth_placeholder() -> None:
    zero_line = "chr1\t1000\tG\t0\t*\t*\n"
    zero_res = parse_mpileup_base_counts(zero_line, ref_base="G")
    assert zero_res["depth"] == 0
    assert zero_res["del"] == 0

    full_line = "chr7\t55249071\tC\t10\t....,,^]T^~tT$t\tIIIIIIIIII\n"
    full_res = parse_mpileup_base_counts(full_line, ref_base="C")
    assert full_res["depth"] == 10
    assert full_res["C"] == 6
    assert full_res["T"] == 4
    assert full_res["strand_counts"]["T"] == {"+": 2, "-": 2}


# ---------------------------------------------------------------------------
# 2. MAPQ Stratification (Paralog Cross-Mapping Drop)
# ---------------------------------------------------------------------------


def test_stratify_locus_by_mapq_catches_paralog_drop_to_zero_at_mq60() -> None:
    calls: list[list[str]] = []

    def fake_samtools(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        mq_idx = cmd.index("-q") + 1
        mq_val = int(cmd[mq_idx])
        if mq_val == 0:
            # 74 ref A + 11 alt G across all MAPQ
            bases = "." * 38 + "," * 36 + "G" * 6 + "g" * 5
            stdout = f"chr19\t41515263\tA\t85\t{bases}\t{'I' * 85}\n"
        else:
            # At MAPQ >= 60: 60 ref A, 0 alt G (100% of alt reads were MQ < 60!)
            bases = "." * 31 + "," * 29
            stdout = f"chr19\t41515263\tA\t60\t{bases}\t{'I' * 60}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout, "")

    res = stratify_locus_by_mapq(
        "dna_N.bam",
        "chr19",
        41515263,
        "A",
        "G",
        min_mapq_clean=60,
        runner=fake_samtools,
    )

    assert len(calls) == 2
    assert "-q" in calls[0] and calls[0][calls[0].index("-q") + 1] == "0"
    assert "-q" in calls[1] and calls[1][calls[1].index("-q") + 1] == "60"

    assert res["raw_depth"] == 85
    assert res["raw_alt"] == 11
    assert res["clean_depth"] == 60
    assert res["clean_alt"] == 0
    assert res["low_mapq_alt"] == 11
    assert res["by_mapq"]["MQ>=60"] == {"A": 60}
    assert res["by_mapq"]["MQ<60"] == {"A": 14, "G": 11}

    # Directly verify Stage 2B forensic detector consumes this neutral `by_mapq` output!
    flag = detect_paralog_mapq_drop(
        gene="PARALOG_TEST_GENE",
        locus="chr19:41515263",
        by_mapq=res["by_mapq"],
    )
    assert flag is not None
    assert flag.flag_code == "PARALOG_MAPQ_CROSSMAPPING"
    assert flag.metrics["alt_mq_lt60"] == 11
    assert flag.metrics["alt_mq_ge60"] == 0


def test_stratify_locus_by_mapq_true_het_survives_mq60() -> None:
    def fake_samtools(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        mq_val = int(cmd[cmd.index("-q") + 1])
        if mq_val == 0:
            bases = "." * 25 + "," * 25 + "T" * 24 + "t" * 26
            return subprocess.CompletedProcess(cmd, 0, f"chr2\t1000\tC\t100\t{bases}\t{'I' * 100}\n", "")
        bases = "." * 24 + "," * 24 + "T" * 23 + "t" * 25
        return subprocess.CompletedProcess(cmd, 0, f"chr2\t1000\tC\t96\t{bases}\t{'I' * 96}\n", "")

    res = stratify_locus_by_mapq("dna_T.bam", "chr2", 1000, "C", "T", runner=fake_samtools)
    assert res["raw_alt"] == 50
    assert res["clean_alt"] == 48
    assert res["low_mapq_alt"] == 2
    assert detect_paralog_mapq_drop(gene="CLEAN_GENE", locus="chr2:1000", by_mapq=res["by_mapq"]) is None


# ---------------------------------------------------------------------------
# 3. Splice Junction Split-Read Counting (CIGAR N)
# ---------------------------------------------------------------------------


def test_count_splice_junctions_from_sam_detects_alternative_exon_split() -> None:
    # Isoform A intron: 1001..2000 (0 reads — silenced)
    # Isoform B intron: 1001..5000 (4 reads — expressed, including soft-clip + 2bp wobble)
    # Shared intron:    5201..6000 (2 reads)
    # Out-of-tolerance: 1007..5000 (offset +6 > tolerance_bp=5 -> rejected)
    # Unmapped / secondary reads -> ignored
    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr9\tLN:138394717",
        _sam_line("r1", 0, "chr9", 951, 50, "50M4000N50M"),          # intron 1001..5000 (exact)
        _sam_line("r2", 16, "chr9", 961, 50, "10S40M4000N50M"),      # intron 1001..5000 (soft-clipped)
        _sam_line("r3", 0, "chr9", 953, 50, "50M3998N50M"),          # intron 1003..5000 (+2bp wobble <= 5)
        _sam_line("r4", 0, "chr9", 951, 50, "50M4000N200M800N50M"),  # spans BOTH 1001..5000 and 5201..6000
        _sam_line("r5", 0, "chr9", 5151, 50, "50M800N50M"),          # intron 5201..6000
        _sam_line("r6", 0, "chr9", 957, 50, "50M3994N50M"),          # intron 1007..5000 (+6bp > tolerance 5)
        _sam_line("r_unmapped", 4, "chr9", 951, 0, "50M1000N50M"),   # unmapped -> ignored
        _sam_line("r_secondary", 256, "chr9", 951, 50, "50M1000N50M"),  # secondary -> ignored
    ]

    exon_pairs = [
        (2000, 1001, "isoform_A_ex1_to_ex2"),  # intentionally reversed order to verify minus-strand handling
        (1001, 5000, "isoform_B_ex1_to_ex2"),
        (5201, 6000, "shared_ex2_to_ex3"),
    ]
    counts = count_splice_junctions_from_sam(sam_lines, exon_pairs, tolerance_bp=5)
    assert counts == {
        "isoform_A_ex1_to_ex2": 0,
        "isoform_B_ex1_to_ex2": 4,
        "shared_ex2_to_ex3": 2,
    }


# ---------------------------------------------------------------------------
# 4. Tandem-Repeat Allele Spanning Reads
# ---------------------------------------------------------------------------


def test_measure_tandem_repeat_alleles_ta6_vs_ta7_and_flank_filtering() -> None:
    # Reference repeat at 101..112 (12 bp = TA * 6)
    flank_l = "CGCGCGCGCG"  # 10 bp covering 91..100
    flank_r = "CCGGCCGGCC"  # 10 bp covering 113..122
    ta6 = "TA" * 6

    read_ta6 = flank_l + ta6 + flank_r                      # 32M at pos 91
    read_ta7_left = flank_l + "TA" + ta6 + flank_r          # 10M2I22M at pos 91 (left-aligned insertion)
    read_ta7_right = flank_l + ta6 + "TA" + flank_r         # 22M2I10M at pos 91 (right-aligned insertion)
    read_ta5_del = flank_l + ("TA" * 5) + flank_r           # 10M2D20M at pos 91 (2bp deletion)
    read_ta7_softclip = "GGGG" + read_ta7_left + "AAAA"     # 4S10M2I22M4S at pos 91
    read_non_spanning = "TATATATATA" + flank_r              # starts at 103 (inside repeat) -> MUST exclude!
    read_ends_inside = flank_l + "TATATATA"                 # ends at 108 (inside repeat) -> MUST exclude!

    sam_lines = [
        "@SQ\tSN:chr2\tLN:242193529",
        _sam_line("ta6_1", 0, "chr2", 91, 60, "32M", read_ta6),
        _sam_line("ta6_2", 16, "chr2", 91, 60, "32M", read_ta6),
        _sam_line("ta7_left", 0, "chr2", 91, 60, "10M2I22M", read_ta7_left),
        _sam_line("ta7_right", 16, "chr2", 91, 60, "22M2I10M", read_ta7_right),
        _sam_line("ta7_sc", 0, "chr2", 91, 60, "4S10M2I22M4S", read_ta7_softclip),
        _sam_line("ta5_del", 0, "chr2", 91, 60, "10M2D20M", read_ta5_del),
        _sam_line("partial_left", 0, "chr2", 103, 60, "20M", read_non_spanning),
        _sam_line("partial_right", 0, "chr2", 91, 60, "18M", read_ends_inside),
        _sam_line("unmapped", 4, "chr2", 91, 0, "32M", read_ta6),
    ]

    alleles = measure_tandem_repeat_alleles(sam_lines, "TA", 101, 112)
    assert alleles == {"TA5": 1, "TA6": 2, "TA7": 3}


# ---------------------------------------------------------------------------
# 5. GC-Normalized Exon Depth
# ---------------------------------------------------------------------------


def test_compute_gc_normalized_exon_depth_corrects_gc_dropout_bias() -> None:
    # Low-GC bin (<45%): tumor depth inflated 1.4x (diploid baseline ratio = 1.4)
    # High-GC bin (>=65%): tumor depth dropped to 0.8x on diploid controls, 0.4x on hemizygous-loss exon
    normal_depths = [100.0, 100.0, 100.0, 100.0, 100.0]
    tumor_depths = [140.0, 140.0, 80.0, 80.0, 40.0]
    gc_pcts = [38.0, 42.0, 68.0, 72.0, 71.0]
    labels = ["low_gc_ctrl_1", "low_gc_ctrl_2", "high_gc_ctrl_1", "high_gc_ctrl_2", "high_gc_loss_ex"]
    diploid_mask = [True, True, True, True, False]

    rows = compute_gc_normalized_exon_depth(
        normal_depths,
        tumor_depths,
        gc_pcts,
        exon_labels=labels,
        diploid_mask=diploid_mask,
    )
    assert len(rows) == 5
    # Low-GC diploid exons normalize cleanly to ratio=1.0, CN=2.0
    assert rows[0]["gc_bin"] == "<45%"
    assert rows[0]["gc_normalized_ratio"] == pytest.approx(1.0)
    assert rows[0]["estimated_copy_number"] == pytest.approx(2.0)

    # High-GC diploid exon (raw T/N = 0.8) normalizes to ratio=1.0, CN=2.0 (not a false deletion!)
    assert rows[2]["gc_bin"] == ">=65%"
    assert rows[2]["raw_t_n_ratio"] == pytest.approx(0.8)
    assert rows[2]["gc_normalized_ratio"] == pytest.approx(1.0)
    assert rows[2]["estimated_copy_number"] == pytest.approx(2.0)
    assert rows[2]["log2_ratio"] == pytest.approx(0.0, abs=1e-6)

    # True hemizygous loss exon (raw T/N = 0.4 against 0.8 baseline) -> ratio=0.5, CN=1.0, log2=-1.0
    assert rows[4]["exon"] == "high_gc_loss_ex"
    assert rows[4]["gc_normalized_ratio"] == pytest.approx(0.5)
    assert rows[4]["estimated_copy_number"] == pytest.approx(1.0)
    assert rows[4]["log2_ratio"] == pytest.approx(-1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 6. End-to-End Local Forensics, Neutral JSON Schema, Stage 2B Interop & Script
# ---------------------------------------------------------------------------


def test_run_local_bam_forensics_writes_neutral_json_consumed_by_stage2b(tmp_path: Path) -> None:
    bam_dir = tmp_path / "genomics"
    bam_dir.mkdir()
    # Create synthetic BAM/CRAM + indices + OS junk (.DS_Store) + one unindexed BAM
    (bam_dir / "sample_normal.bam").write_bytes(b"BAM\x01")
    (bam_dir / "sample_normal.bam.bai").write_bytes(b"BAI\x01")
    (bam_dir / "sample_rna_tumor.bam").write_bytes(b"BAM\x01")
    (bam_dir / "sample_rna_tumor.bai").write_bytes(b"BAI\x01")
    (bam_dir / "unindexed.cram").write_bytes(b"CRAM")
    (bam_dir / ".DS_Store").write_bytes(b"junk")

    loci = [
        BamLocusQuery(
            gene="LOCUS_MAPQ",
            chrom="chr19",
            pos_1b=41515263,
            ref="A",
            alt="G",
            query_kind="snv_mapq",
            tracks=["dna_N"],
        ),
        BamLocusQuery(
            gene="LOCUS_ISOFORM",
            chrom="chr9",
            start_1b=21970000,
            end_1b=21995000,
            query_kind="multi",
            tracks=["rna_T"],
            exon_pairs=[
                (21971208, 21974676, "isoform_A_ex1_to_ex2"),
                (21971208, 21994137, "isoform_B_ex1_to_ex2"),
            ],
            exon_regions=[
                {
                    "exon": "ex1a",
                    "transcript": "ENST_ISOFORM_A",
                    "tx_exon_num": 1,
                    "start": 21974677,
                    "end": 21974776,
                    "gc_pct": 70.0,
                },
                {
                    "exon": "ex1b",
                    "transcript": "ENST_ISOFORM_B",
                    "tx_exon_num": 1,
                    "start": 21994138,
                    "end": 21994237,
                    "gc_pct": 62.0,
                },
            ],
        ),
    ]

    def fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        sub = cmd[1]
        if sub == "mpileup":
            mq = int(cmd[cmd.index("-q") + 1])
            if mq == 0:
                bases = "." * 30 + "," * 30 + "G" * 5 + "g" * 4
                return subprocess.CompletedProcess(cmd, 0, f"chr19\t41515263\tA\t69\t{bases}\t{'I' * 69}\n", "")
            bases = "." * 30 + "," * 30
            return subprocess.CompletedProcess(cmd, 0, f"chr19\t41515263\tA\t60\t{bases}\t{'I' * 60}\n", "")
        if sub == "view":
            # 12 split reads across 21971208..21994137 (isoform B), 0 across isoform A
            sam = "\n".join(
                _sam_line(f"rna_{i}", 0, "chr9", 21971158, 50, "50M22930N50M")
                for i in range(12)
            )
            return subprocess.CompletedProcess(cmd, 0, sam + "\n", "")
        if sub == "depth":
            region = cmd[cmd.index("-r") + 1]
            if "21974677" in region:
                # 0x RNA depth on isoform A exon 1
                lines = "\n".join(f"chr9\t{p}\t0" for p in range(21974677, 21974777))
                return subprocess.CompletedProcess(cmd, 0, lines + "\n", "")
            # 25x RNA depth on isoform B exon 1
            lines = "\n".join(f"chr9\t{p}\t25" for p in range(21994138, 21994238))
            return subprocess.CompletedProcess(cmd, 0, lines + "\n", "")
        raise AssertionError(f"Unexpected command: {cmd}")

    out_path = tmp_path / "out" / "raw_bam_metrics_neutral.json"
    report = run_local_bam_forensics(
        bam_dir,
        loci,
        output_json_path=out_path,
        runner=fake_runner,
    )

    assert isinstance(report, Stage2CBamReport)
    assert out_path.is_file()
    assert report.excluded_junk_count == 1
    assert report.missing_indices == ["unindexed.cram"]
    assert ".DS_Store" not in out_path.read_text(encoding="utf-8")

    # Strict neutrality + zero-leak check on emitted raw_bam_metrics_neutral.json
    raw_text = out_path.read_text(encoding="utf-8")
    raw_low = raw_text.lower()
    for word in NEUTRAL_FORBIDDEN_INTERPRETATION_WORDS:
        assert word not in raw_low, f"Forbidden interpretation word '{word}' leaked into neutral JSON"
    assert scan_text_for_leaks(raw_text, source="raw_bam_metrics_neutral.json") == []

    # Direct Stage 2B compatibility check!
    loaded = json.loads(raw_text)
    mapq_flags = scan_bam_locus_forensic_flags("LOCUS_MAPQ", loaded["loci"]["LOCUS_MAPQ"])
    assert any(f.flag_code == "PARALOG_MAPQ_CROSSMAPPING" for f in mapq_flags)

    iso_flags = scan_bam_locus_forensic_flags("LOCUS_ISOFORM", loaded["loci"]["LOCUS_ISOFORM"])
    assert any(f.flag_code == "ISOFORM_EXON_SILENCING_SPLIT" for f in iso_flags)


def test_generate_remote_stage2c_script_compiles_cleanly() -> None:
    specs = [
        BamLocusQuery(gene="GENE_X", chrom="chr1", pos_1b=12345, ref="C", alt="T", query_kind="snv_mapq"),
        BamLocusQuery(
            gene="GENE_REP",
            chrom="chr2",
            repeat_unit="TA",
            repeat_start_1b=101,
            repeat_end_1b=112,
            query_kind="tandem_repeat",
        ),
    ]
    script = generate_remote_stage2c_script(specs, min_mapq_clean=60, reference_assembly="GRCh38")
    assert script.startswith("#!/usr/bin/env python3")
    assert "MIN_MAPQ_CLEAN = 60" in script
    assert "GENE_X" in script
    assert "GENE_REP" in script
    # Must be 100% syntactically valid Python 3
    compile(script, "<stage2c_remote_worker>", "exec")
    assert scan_text_for_leaks(script, source="stage2c_remote_worker.py") == []


# ---------------------------------------------------------------------------
# 7. LocalComputeBackend (Disk Preflight >= max(20 GiB, 3.5x input))
# ---------------------------------------------------------------------------


def test_local_compute_backend_disk_preflight_and_skips(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    work_dir = tmp_path / "work"

    # 1. No raw files -> SKIPPED_NO_RAW_FILES
    res_empty = LocalComputeBackend().execute(genomics_dir=empty_dir, work_dir=work_dir)
    assert res_empty.status == "SKIPPED_NO_RAW_FILES"
    assert res_empty.teardown_verified is True

    # 2. Disk preflight failure (free < max(20 GiB, 3.5 * input))
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "dna_T.bam").write_bytes(b"BAM\x01" * 10)
    (raw_dir / "dna_T.bam.bai").write_bytes(b"BAI\x01")

    res_low_disk = LocalComputeBackend().execute(
        genomics_dir=raw_dir,
        work_dir=work_dir,
        disk_preflight_fn=lambda target, sz, **kw: (False, 5 * 1024**3, 20 * 1024**3),
    )
    assert res_low_disk.status == "FAILED"
    assert res_low_disk.disk_preflight is not None
    assert res_low_disk.disk_preflight["ok"] is False
    assert any("disk preflight" in w.lower() for w in res_low_disk.warnings)

    # 3. Missing samtools (when runner is None) -> SKIPPED_MISSING_TOOLS
    res_no_tools = LocalComputeBackend().execute(
        genomics_dir=raw_dir,
        work_dir=work_dir,
        which_fn=lambda name: None,
        disk_preflight_fn=lambda target, sz, **kw: (True, 100 * 1024**3, 20 * 1024**3),
    )
    assert res_no_tools.status == "SKIPPED_MISSING_TOOLS"

    # 4. Success with sufficient disk + injected runner
    def ok_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, "chr1\t500\tA\t20\t..........,.,.,.,.,.\t" + "I" * 20 + "\n", "")

    res_ok = dispatch_stage2c_compute(
        ComputeBackend.LOCAL,
        genomics_dir=raw_dir,
        work_dir=work_dir,
        loci_specs=[{"gene": "TP53_TEST", "chrom": "chr1", "pos_1b": 500, "ref": "A", "alt": "G"}],
        runner=ok_runner,
        disk_preflight_fn=lambda target, sz, **kw: (True, 100 * 1024**3, 20 * 1024**3),
    )
    assert res_ok.status == "COMPLETED"
    assert res_ok.metrics_json_path is not None
    assert Path(res_ok.metrics_json_path).is_file()
    assert res_ok.teardown_verified is True


# ---------------------------------------------------------------------------
# 8. ColabComputeBackend (v0.8.1 rules: --timeout 0, NO --gpu none, >50 MB SSH)
# ---------------------------------------------------------------------------


def test_colab_compute_backend_cli_quirks_and_50mb_ssh_routing(tmp_path: Path) -> None:
    cfg = load_compute_config()
    assert cfg["colab"]["max_upload_download_mb"] == 50
    assert cfg["colab"]["mandatory_timeout_sec"] == 0
    assert cfg["colab"]["omit_gpu_flag_when_none"] is True

    # Invalid GPU rejected immediately
    with pytest.raises(ValueError, match="Invalid --colab-gpu"):
        ColabComputeBackend(colab_gpu="RTX9090")

    # `colab_gpu="none"` MUST omit `--gpu` completely (NEVER `--gpu none`) and ALWAYS pass `--timeout 0`
    cb_cpu = ColabComputeBackend(colab_gpu="none")
    cpu_cmd = cb_cpu.build_colab_run_command("/content/stage2c/worker.py")
    assert "--timeout" in cpu_cmd and cpu_cmd[cpu_cmd.index("--timeout") + 1] == "0"
    assert "--gpu" not in cpu_cmd
    assert "none" not in [tok.lower() for tok in cpu_cmd]

    # Valid GPU (`L4`) passes `--gpu L4` + `--timeout 0`
    cb_l4 = ColabComputeBackend(colab_gpu="L4")
    l4_cmd = cb_l4.build_colab_run_command("/content/stage2c/worker.py")
    assert l4_cmd[l4_cmd.index("--timeout") + 1] == "0"
    assert l4_cmd[l4_cmd.index("--gpu") + 1] == "L4"

    # Build genomics dir with 1 small file (1 KB) and 1 large sparse BAM (60 MB > 50 MB limit)
    gen_dir = tmp_path / "genomics"
    gen_dir.mkdir()
    small_bam = gen_dir / "small_panel.bam"
    small_bam.write_bytes(b"BAM\x01" * 256)
    big_bam = gen_dir / "whole_exome.bam"
    with big_bam.open("wb") as fh:
        fh.truncate(60 * 1024 * 1024)  # 60 MiB sparse file

    # SSH dir with ONLY RSA key -> rejected for >50 MB transfer!
    rsa_ssh_dir = tmp_path / "ssh_rsa_only"
    rsa_ssh_dir.mkdir()
    (rsa_ssh_dir / "id_rsa.pub").write_text("ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQ test@local\n", encoding="utf-8")
    ok_rsa, _, _, rsa_warns = check_ssh_key_compatibility(rsa_ssh_dir)
    assert ok_rsa is False
    assert rsa_warns

    res_bad_ssh = ColabComputeBackend(colab_gpu="none", ssh_dir=rsa_ssh_dir).execute(
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work_bad_ssh",
        loci_specs=[],
        runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    assert res_bad_ssh.status == "FAILED"
    assert any("ed25519" in w.lower() for w in res_bad_ssh.warnings)

    # SSH dir with ed25519 key -> routes <=50 MB via `colab upload` and >50 MB via `rsync` over SSH!
    ed_ssh_dir = tmp_path / "ssh_ed25519"
    ed_ssh_dir.mkdir()
    (ed_ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA test@local\n", encoding="utf-8")

    executed_cmds: list[list[str]] = []

    def fake_colab_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        executed_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    res_colab = dispatch_stage2c_compute(
        "colab",
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work_colab",
        loci_specs=[{"gene": "GENE_A", "chrom": "chr1", "pos_1b": 100, "ref": "A", "alt": "T"}],
        colab_gpu="none",
        ssh_dir=ed_ssh_dir,
        runner=fake_colab_runner,
    )
    assert res_colab.status == "COMPLETED"
    assert res_colab.teardown_verified is True
    assert res_colab.job_spec is not None
    assert res_colab.job_spec["cli_gpu_flag_omitted"] is True
    assert res_colab.job_spec["ssh_key_type"] == "ed25519"

    # Verify small file used `colab upload`, large 60MB file used `rsync` over SSH,
    # `colab run` passed `--timeout 0` and NEVER `--gpu none`, and teardown ran!
    assert any(c[:2] == ["colab", "upload"] and "small_panel.bam" in c[2] for c in executed_cmds)
    assert any(c[0] == "rsync" and "whole_exome.bam" in " ".join(c) for c in executed_cmds)
    assert not any(c[:2] == ["colab", "upload"] and "whole_exome.bam" in c[2] for c in executed_cmds)
    run_calls = [c for c in executed_cmds if c[:2] == ["colab", "run"]]
    assert len(run_calls) == 1
    assert "--timeout" in run_calls[0] and run_calls[0][run_calls[0].index("--timeout") + 1] == "0"
    assert "--gpu" not in run_calls[0]
    assert executed_cmds[-1] == ["colab", "runtime", "stop"]


def test_colab_honors_no_network_without_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    (gen_dir / "dna_N.bam").write_bytes(b"BAM\x01")

    res = ColabComputeBackend(colab_gpu="T4").execute(
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work",
        loci_specs=[],
        runner=None,
    )
    assert res.status == "FAILED"
    assert res.teardown_verified is True
    assert any("NO_NETWORK=1" in w for w in res.warnings)
    assert any("--gpu T4" in line and "--timeout 0" in line for line in res.command_preview)


# ---------------------------------------------------------------------------
# 9. GcpBatchComputeBackend (Spot VM JSON Spec, 50001 Retry, 375 GB SSD, finally Teardown)
# ---------------------------------------------------------------------------


def test_gcp_batch_spot_spec_and_dry_run(tmp_path: Path) -> None:
    # Invalid machine type rejected
    with pytest.raises(ValueError, match="Unsupported GCP Batch machine_type"):
        GcpBatchComputeBackend(gcp_project="demo-proj-123", machine_type="e2-micro")

    gen_dir = tmp_path / "genomics"
    gen_dir.mkdir()
    (gen_dir / "dna_T.bam").write_bytes(b"BAM\x01")

    res = dispatch_stage2c_compute(
        "gcp-batch",
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work_gcp_dry",
        loci_specs=[{"gene": "GENE_B", "chrom": "chr7", "pos_1b": 200, "ref": "G", "alt": "A"}],
        gcp_project="bio-compute-demo",
        gcp_region="us-central1",
        machine_type="n2-highmem-16",
        dry_run=True,
    )
    assert res.status == "COMPLETED"
    assert res.teardown_verified is True
    assert res.job_spec is not None

    task_spec = res.job_spec["taskGroups"][0]["taskSpec"]
    assert task_spec["maxRetryCount"] == 3
    assert task_spec["lifecyclePolicies"] == [
        {
            "action": "RETRY_TASK",
            "actionCondition": {"exitCodes": [50001]},
        }
    ]
    inst_policy = res.job_spec["allocationPolicy"]["instances"][0]["policy"]
    assert inst_policy["provisioningModel"] == "SPOT"
    assert inst_policy["machineType"] == "n2-highmem-16"
    assert inst_policy["disks"][0]["newDisk"] == {"type": "local-ssd", "sizeGb": 375}
    assert any("gcloud batch jobs submit" in c for c in res.command_preview)

    # Verify spec file written to work_dir matches returned job_spec
    spec_file = tmp_path / "work_gcp_dry" / "gcp_batch_job_spec.json"
    assert spec_file.is_file()
    assert json.loads(spec_file.read_text(encoding="utf-8")) == res.job_spec


def test_gcp_batch_finally_teardown_runs_on_success_failure_and_lingering_vm(tmp_path: Path) -> None:
    gen_dir = tmp_path / "genomics"
    gen_dir.mkdir()
    (gen_dir / "dna_N.bam").write_bytes(b"BAM\x01")

    # Case A: Clean upload -> submit -> describe SUCCEEDED -> download -> 0 active VMs => COMPLETED & teardown_verified=True
    calls_ok: list[list[str]] = []
    work_ok = tmp_path / "work_ok"

    def runner_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_ok.append(list(cmd))
        if cmd[1:3] == ["storage", "cp"]:
            if cmd[-1].endswith("raw_bam_metrics_neutral.json"):
                Path(cmd[-1]).write_text('{"neutral_metrics": {}}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "copied\n", "")
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            return subprocess.CompletedProcess(cmd, 0, '{"name": "job-1"}', "")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, '{"status": {"state": "SUCCEEDED"}}', "")
        if cmd[1:4] == ["compute", "instances", "list"]:
            return subprocess.CompletedProcess(cmd, 0, "[]", "")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    res_ok = GcpBatchComputeBackend(
        gcp_project="bio-compute-demo",
        gcp_region="us-central1",
        machine_type="n2-highmem-8",
        gcs_bucket="gs://test-stage2c-bucket",
    ).execute(genomics_dir=gen_dir, work_dir=work_ok, runner=runner_ok, job_name="stage2c-ok")
    assert res_ok.status == "COMPLETED"
    assert res_ok.metrics_json_path is not None and Path(res_ok.metrics_json_path).is_file()
    assert res_ok.teardown_verified is True
    assert [c[1:4] for c in calls_ok] == [
        ["storage", "cp", str(work_ok / "stage2c_gcp_worker.py")],
        ["storage", "cp", str(gen_dir / "dna_N.bam")],
        ["batch", "jobs", "submit"],
        ["storage", "cp", "gs://test-stage2c-bucket/stage2c/stage2c-ok/raw_bam_metrics_neutral.json"],
        ["batch", "jobs", "describe"],
        ["compute", "instances", "list"],
    ]

    # Case B: Submit raises exception while job is RUNNING -> `finally` deletes job & verifies 0 active VMs!
    calls_fail: list[list[str]] = []

    def runner_crash_then_cleanup(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_fail.append(list(cmd))
        if cmd[1:3] == ["storage", "cp"]:
            return subprocess.CompletedProcess(cmd, 0, "copied\n", "")
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            raise RuntimeError("Simulated preemption/CLI interrupt")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, '{"status": {"state": "RUNNING"}}', "")
        if cmd[1:4] == ["batch", "jobs", "delete"]:
            return subprocess.CompletedProcess(cmd, 0, '{"done": true}', "")
        if cmd[1:4] == ["compute", "instances", "list"]:
            return subprocess.CompletedProcess(cmd, 0, "[]", "")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    res_fail = GcpBatchComputeBackend(
        gcp_project="bio-compute-demo",
        gcp_region="us-central1",
        machine_type="n2-highmem-32",
        gcs_bucket="gs://test-stage2c-bucket",
    ).execute(
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work_fail",
        runner=runner_crash_then_cleanup,
        job_name="stage2c-crash",
    )
    assert res_fail.status == "FAILED"
    assert res_fail.teardown_verified is True
    assert [c[1:4] for c in calls_fail][2:] == [
        ["batch", "jobs", "submit"],
        ["batch", "jobs", "describe"],
        ["batch", "jobs", "delete"],
        ["compute", "instances", "list"],
    ]

    # Case C: Lingering active VM detected in `finally` -> teardown_verified=False + warning!
    def runner_lingering_vm(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["storage", "cp"]:
            if cmd[-1].endswith("raw_bam_metrics_neutral.json"):
                Path(cmd[-1]).write_text('{"neutral_metrics": {}}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "copied\n", "")
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            return subprocess.CompletedProcess(cmd, 0, '{"name": "job-leak"}', "")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, '{"status": {"state": "SUCCEEDED"}}', "")
        if cmd[1:4] == ["compute", "instances", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps([{"name": "stage2c-leak-vm-0", "status": "RUNNING"}]),
                "",
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    res_leak = GcpBatchComputeBackend(
        gcp_project="bio-compute-demo",
        gcp_region="us-central1",
        gcs_bucket="gs://test-stage2c-bucket",
    ).execute(
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work_leak",
        runner=runner_lingering_vm,
        job_name="stage2c-leak",
    )
    assert res_leak.teardown_verified is False
    assert any("1 active vm" in w.lower() for w in res_leak.warnings)


def test_gcp_batch_honors_no_network_without_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    (gen_dir / "dna_T.bam").write_bytes(b"BAM\x01")

    res = GcpBatchComputeBackend(gcp_project="bio-compute-demo").execute(
        genomics_dir=gen_dir,
        work_dir=tmp_path / "work",
        runner=None,
    )
    assert res.status == "FAILED"
    assert res.teardown_verified is True
    assert any("NO_NETWORK=1" in w for w in res.warnings)


def test_mpileup_mq_byte_dot_dollar_and_indel_mapq_stratification() -> None:
    # `^.` has MQ byte '.' (must NOT count as ref match!); `^$` has MQ byte '$'
    res = parse_mpileup_base_counts("^.,^$G$", ref_base="A")
    assert res["A"] == 1
    assert res["G"] == 1
    assert res["depth"] == 2

    # Indel MAPQ stratification (G -> GA insertion present only at MQ < 60)
    def fake_indel_samtools(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        mq = int(cmd[cmd.index("-q") + 1])
        if mq == 0:
            bases = ".+1A.+1A,+1a,+1a.+1A.....,,,,,"
            return subprocess.CompletedProcess(cmd, 0, f"chr12\t104373728\tG\t15\t{bases}\t{'I' * 15}\n", "")
        bases = ".....,,,,,"
        return subprocess.CompletedProcess(cmd, 0, f"chr12\t104373728\tG\t10\t{bases}\t{'I' * 10}\n", "")

    strat = stratify_locus_by_mapq("dna_N.bam", "chr12", 104373728, "G", "GA", runner=fake_indel_samtools)
    assert strat["raw_alt"] == 5
    assert strat["clean_alt"] == 0
    assert strat["low_mapq_alt"] == 5
    flag = detect_paralog_mapq_drop(gene="INDEL_PARALOG", locus="chr12:104373728", by_mapq=strat["by_mapq"])
    assert flag is not None
    assert flag.flag_code == "PARALOG_MAPQ_CROSSMAPPING"


def test_gc_normalized_exon_depth_homdel_and_zero_normal_safety() -> None:
    rows = compute_gc_normalized_exon_depth(
        normal_depths=[100.0, 100.0, 0.0],
        tumor_depths=[100.0, 0.0, 50.0],
        exon_gc_pcts=[50.0, 52.0, 51.0],
        diploid_mask=[True, False, False],
    )
    # Exon 1 diploid baseline = 1.0
    assert rows[0]["estimated_copy_number"] == pytest.approx(2.0)
    # Exon 2 homozygous deletion -> CN = 0.0, log2 safely None (no math domain error)
    assert rows[1]["estimated_copy_number"] == pytest.approx(0.0)
    assert rows[1]["log2_ratio"] is None
    # Exon 3 zero normal depth -> ratios safely None (no ZeroDivisionError)
    assert rows[2]["raw_t_n_ratio"] is None
    assert rows[2]["estimated_copy_number"] is None


def test_local_backend_enforces_3_5x_input_disk_scaling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import shutil
    from collections import namedtuple

    gen_dir = tmp_path / "big_genomics"
    gen_dir.mkdir()
    big_bam = gen_dir / "wgs_tumor.bam"
    ten_gib = 10 * 1024**3
    with big_bam.open("wb") as fh:
        fh.truncate(ten_gib)
    (gen_dir / "wgs_tumor.bam.bai").write_bytes(b"BAI\x01")

    Usage = namedtuple("Usage", ["total", "used", "free"])
    # 30 GiB free satisfies 20 GiB minimum, but FAILS 3.5 * 10 GiB = 35 GiB requirement!
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(100 * 1024**3, 70 * 1024**3, 30 * 1024**3))

    res = LocalComputeBackend().execute(genomics_dir=gen_dir, work_dir=tmp_path / "work")
    assert res.status == "FAILED"
    assert res.disk_preflight is not None
    assert res.disk_preflight["ok"] is False
    assert res.disk_preflight["required_bytes"] == int(ten_gib * 3.5)
    assert os.path.exists(big_bam)


def test_colab_scp_and_ecdsa_key_and_ds_store_only_skip(tmp_path: Path) -> None:
    # Directory with ONLY .DS_Store -> SKIPPED_NO_RAW_FILES across all backends
    junk_only = tmp_path / "junk_only"
    junk_only.mkdir()
    (junk_only / ".DS_Store").write_bytes(b"junk")
    assert ColabComputeBackend(colab_gpu="none").execute(genomics_dir=junk_only, work_dir=tmp_path / "w1").status == "SKIPPED_NO_RAW_FILES"
    assert GcpBatchComputeBackend(gcp_project="demo-proj").execute(genomics_dir=junk_only, work_dir=tmp_path / "w2").status == "SKIPPED_NO_RAW_FILES"

    # >50 MB transfer using `scp` + `ecdsa` SSH key in dry-run mode
    gen_dir = tmp_path / "gen_scp"
    gen_dir.mkdir()
    big_cram = gen_dir / "tumor.cram"
    with big_cram.open("wb") as fh:
        fh.truncate(55 * 1024 * 1024)
    ecdsa_dir = tmp_path / "ssh_ecdsa"
    ecdsa_dir.mkdir()
    (ecdsa_dir / "custom_key.pub").write_text("ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTI= user@host\n", encoding="utf-8")

    cb = ColabComputeBackend(colab_gpu="A100", transfer_tool="scp", ssh_dir=ecdsa_dir)
    res = cb.execute(genomics_dir=gen_dir, work_dir=tmp_path / "w_scp", dry_run=True)
    assert res.status == "COMPLETED"
    assert res.job_spec is not None
    assert res.job_spec["ssh_key_compatible"] is True
    assert res.job_spec["ssh_key_type"] == "ecdsa"
    assert any(line.startswith("scp ") and "tumor.cram" in line for line in res.command_preview)
    assert any("--gpu A100" in line and "--timeout 0" in line for line in res.command_preview)


def test_generated_remote_stage2c_script_executes_end_to_end(tmp_path: Path) -> None:
    import os
    import sys

    # Create a tiny fake `samtools` shim executable in tmp_path/bin
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "samtools"
    shim.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args[0] == 'mpileup':\n"
        "    mq = int(args[args.index('-q') + 1])\n"
        "    if mq == 0:\n"
        "        print('chr19\\t41515263\\tA\\t68\\t' + '.'*30 + ','*30 + 'G'*4 + 'g'*4 + '\\t' + 'I'*68)\n"
        "    else:\n"
        "        print('chr19\\t41515263\\tA\\t60\\t' + '.'*30 + ','*30 + '\\t' + 'I'*60)\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)

    gen_dir = tmp_path / "remote_genomics"
    gen_dir.mkdir()
    (gen_dir / "dna_normal.bam").write_bytes(b"BAM\x01")
    (gen_dir / "dna_normal.bam.bai").write_bytes(b"BAI\x01")
    (gen_dir / ".DS_Store").write_bytes(b"junk")

    script_src = generate_remote_stage2c_script(
        [BamLocusQuery(gene="REMOTE_LOCUS", chrom="chr19", pos_1b=41515263, ref="A", alt="G")],
        min_mapq_clean=60,
        reference_assembly="GRCh38",
    )
    script_file = tmp_path / "worker.py"
    script_file.write_text(script_src, encoding="utf-8")
    out_json = tmp_path / "remote_neutral.json"

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [sys.executable, str(script_file), "--genomics-dir", str(gen_dir), "--output-json", str(out_json)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["alignment_qc"]["excluded_junk_count"] == 1
    flags = scan_bam_locus_forensic_flags("REMOTE_LOCUS", payload["loci"]["REMOTE_LOCUS"])
    assert any(f.flag_code == "PARALOG_MAPQ_CROSSMAPPING" for f in flags)


def test_fc_slice3_bam_and_compute_regressions(tmp_path: Path) -> None:
    """Regression coverage for FC-05..FC-08, FC-12, FC-13, FC-21, FC-24, FC-25, FC-29."""
    import os
    import sys

    # FC-05: GCS bucket names starting with 'g' or 's' must preserve leading char
    gb = GcpBatchComputeBackend(gcp_project="demo-proj", gcs_bucket="gs://genomics-bucket/patient1")
    spec = gb.build_spot_job_spec(job_name="job-1")
    assert spec["taskGroups"][0]["taskSpec"]["volumes"][1]["gcs"]["remotePath"] == "genomics-bucket/patient1"
    gb2 = GcpBatchComputeBackend(gcp_project="demo-proj", gcs_bucket="gs://second-look-data")
    spec2 = gb2.build_spot_job_spec(job_name="job-2")
    assert spec2["taskGroups"][0]["taskSpec"]["volumes"][1]["gcs"]["remotePath"] == "second-look-data"
    # FC-08: When gcs_bucket is set, mount paths default to /mnt/disks/gcs
    cmd_str = " ".join(spec["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"])
    assert "/mnt/disks/gcs/stage2c_gcp_worker.py" in cmd_str

    # FC-06: describe HTTP 500 error MUST fail closed (teardown_verified=False), 404 may pass
    gdir = tmp_path / "gcp_g"
    gdir.mkdir()
    (gdir / "a.bam").write_bytes(b"BAM")

    def fail_desc_500(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            return subprocess.CompletedProcess(cmd, 0, "{}", "")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 500 internal error")
        return subprocess.CompletedProcess(cmd, 0, "[]", "")

    r_500 = gb.execute(genomics_dir=gdir, work_dir=tmp_path / "w_500", runner=fail_desc_500, job_name="valid-job")
    assert r_500.teardown_verified is False
    assert r_500.metrics_json_path is None  # FC-08: un-staged output JSON is never claimed present

    def fail_desc_404(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            return subprocess.CompletedProcess(cmd, 0, "{}", "")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 1, "", "ERROR: NOT_FOUND: job does not exist")
        return subprocess.CompletedProcess(cmd, 0, "[]", "")

    r_404 = gb.execute(genomics_dir=gdir, work_dir=tmp_path / "w_404", runner=fail_desc_404, job_name="valid-job")
    assert r_404.teardown_verified is True

    # FC-07: Invalid job_name rejected before interpolating into gcloud --filter
    with pytest.raises(ValueError, match="Invalid GCP Batch job_name"):
        gb.execute(
            genomics_dir=gdir,
            work_dir=tmp_path / "w_badname",
            runner=fail_desc_404,
            job_name="bad name OR status=TERMINATED",
        )
    # Valid dotted job_name escapes '.' in name~ filter regex
    r_dot = gb.execute(genomics_dir=gdir, work_dir=tmp_path / "w_dot", runner=fail_desc_404, job_name="job.v1")
    assert any(r"name~job\.v1" in c for c in r_dot.command_preview)

    # FC-13: all-non-diploid high-GC bin falls back to global_median (preserving CN=0.2 deletion)
    rows = compute_gc_normalized_exon_depth(
        normal_depths=[100.0, 100.0, 100.0, 100.0],
        tumor_depths=[100.0, 100.0, 10.0, 10.0],
        exon_gc_pcts=[50.0, 50.0, 70.0, 70.0],
        diploid_mask=[True, True, False, False],
    )
    assert rows[2]["estimated_copy_number"] == pytest.approx(0.2)
    assert rows[3]["estimated_copy_number"] == pytest.approx(0.2)

    # FC-21: .pub-only omits `-i *.pub`, real private key passes `-i <priv>`, subdirs don't collide,
    # and >50 MB index triggers SSH key check
    ssh_pub_only = tmp_path / "ssh_pub"
    ssh_pub_only.mkdir()
    (ssh_pub_only / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA test\n", encoding="utf-8")
    ok_pub, ktype_pub, kpath_pub, pub_warns = check_ssh_key_compatibility(ssh_pub_only)
    assert ok_pub is True and ktype_pub == "ed25519" and kpath_pub is None and pub_warns

    sub_g = tmp_path / "sub_g"
    (sub_g / "normal").mkdir(parents=True)
    (sub_g / "tumor").mkdir(parents=True)
    for sub in ("normal", "tumor"):
        p = sub_g / sub / "sample.bam"
        with p.open("wb") as fh:
            fh.truncate(55_000_000)
    res_pub = ColabComputeBackend(ssh_dir=ssh_pub_only).execute(
        genomics_dir=sub_g, work_dir=tmp_path / "w_pub", dry_run=True
    )
    rsync_lines = [c for c in res_pub.command_preview if c.startswith("rsync")]
    assert len(rsync_lines) == 2
    assert all("id_ed25519.pub" not in line for line in rsync_lines)
    assert any("data/normal/sample.bam" in line for line in rsync_lines)
    assert any("data/tumor/sample.bam" in line for line in rsync_lines)

    ssh_priv = tmp_path / "ssh_priv"
    ssh_priv.mkdir()
    (ssh_priv / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA test\n", encoding="utf-8")
    (ssh_priv / "id_ed25519").write_text("DUMMY_KEY_NOT_REAL\n", encoding="utf-8")
    res_priv = ColabComputeBackend(ssh_dir=ssh_priv).execute(
        genomics_dir=sub_g, work_dir=tmp_path / "w_priv", dry_run=True
    )
    assert any("-i " in c and "id_ed25519" in c and ".pub" not in c for c in res_priv.command_preview)

    idx_big_dir = tmp_path / "idx_big"
    idx_big_dir.mkdir()
    (idx_big_dir / "small.bam").write_bytes(b"BAM")
    with (idx_big_dir / "small.bam.bai").open("wb") as fh:
        fh.truncate(55_000_000)
    res_idx_big = ColabComputeBackend(ssh_dir=tmp_path / "no_ssh").execute(
        genomics_dir=idx_big_dir, work_dir=tmp_path / "w_idx_big", dry_run=True
    )
    assert res_idx_big.job_spec is not None and res_idx_big.job_spec["needs_ssh_transfer"] is True

    # FC-24: FASTQ-only returns SKIPPED_NO_RAW_FILES; docker runtime fails closed when runner is None
    fq_dir = tmp_path / "fq"
    fq_dir.mkdir()
    (fq_dir / "reads.fastq.gz").write_bytes(b"gz")
    res_fq = LocalComputeBackend().execute(
        genomics_dir=fq_dir,
        work_dir=tmp_path / "w_fq",
        disk_preflight_fn=lambda *a, **k: (True, 100 * 1024**3, 20 * 1024**3),
    )
    assert res_fq.status == "SKIPPED_NO_RAW_FILES"
    res_docker = LocalComputeBackend(runtime="docker").execute(
        genomics_dir=gdir,
        work_dir=tmp_path / "w_docker",
        disk_preflight_fn=lambda *a, **k: (True, 100 * 1024**3, 20 * 1024**3),
    )
    assert res_docker.status == "FAILED"
    assert any("docker" in w.lower() for w in res_docker.warnings)

    # FC-12 & FC-29: Remote worker track labels, indel by_mapq, CRAM -T/--reference, timeout, query_kind guard
    bin_d = tmp_path / "bin_fc12"
    bin_d.mkdir()
    shim = bin_d / "samtools"
    shim.write_text(
        "#!/usr/bin/env python3\nimport sys\na=sys.argv[1:]\n"
        "if a[0]=='mpileup':\n"
        "  mq=int(a[a.index('-q')+1])\n"
        "  print('chr12\\t100\\tG\\t15\\t.+1A.+1A,+1a,+1a.+1A.....,,,,,\\t'+'I'*15 if mq==0 else 'chr12\\t100\\tG\\t10\\t.....,,,,,\\t'+'I'*10)\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    rem_g = tmp_path / "rem_g"
    rem_g.mkdir()
    for fn in ("external_tumor.bam", "patient_germline.bam", "sample_rna_normal.bam"):
        (rem_g / fn).write_bytes(b"BAM")
        (rem_g / (fn + ".bai")).write_bytes(b"BAI")
    script = generate_remote_stage2c_script(
        [BamLocusQuery(gene="INDEL1", chrom="chr12", pos_1b=100, ref="G", alt="GA")],
        min_mapq_clean=60,
    )
    assert '"-T"' in script and '"--reference"' in script and "timeout=" in script
    assert 'spec.get("query_kind") in ("tandem_repeat", "multi")' in script
    sf = tmp_path / "w_fc12.py"
    sf.write_text(script, encoding="utf-8")
    out_fc12 = tmp_path / "out_fc12.json"
    env = dict(os.environ)
    env["PATH"] = f"{bin_d}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [sys.executable, str(sf), "--genomics-dir", str(rem_g), "--output-json", str(out_fc12)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_fc12.read_text(encoding="utf-8"))
    tracks = {k: v["track"] for k, v in data["alignment_qc"]["bams"].items()}
    assert tracks == {
        "external_tumor.bam": "dna_T",
        "patient_germline.bam": "dna_N",
        "sample_rna_normal.bam": "rna_N",
    }
    assert data["loci"]["INDEL1"]["sites"]["chr12_100"]["by_mapq"]["dna_N"]["MQ<60"].get("+A") == 5

    # FC-25: Multiple queries for same gene merge rather than overwrite; rna_T preferred over rna_N; local depth --reference
    multi_g = tmp_path / "multi_g"
    multi_g.mkdir()
    for fn in ("a_rna_normal.cram", "z_rna_tumor.cram"):
        (multi_g / fn).write_bytes(b"CRAM")
        (multi_g / (fn + ".crai")).write_bytes(b"CRAI")
    depth_cmds: list[list[str]] = []

    def multi_runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "view":
            pos = 100 if "100-200" in cmd[-1] else 500
            cigar = "10M90N10M" if pos == 100 else "10M80N10M"
            return subprocess.CompletedProcess(cmd, 0, _sam_line("r1", 0, "chr1", pos - 9, 50, cigar) + "\n", "")
        if cmd[1] == "depth":
            depth_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "chr1\t10\t12\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    rep_multi = run_local_bam_forensics(
        multi_g,
        [
            BamLocusQuery(
                gene="SAME_GENE",
                chrom="chr1",
                start_1b=100,
                end_1b=200,
                query_kind="splice_junctions",
                exon_pairs=[(101, 190, "j1")],
            ),
            BamLocusQuery(
                gene="SAME_GENE",
                chrom="chr1",
                start_1b=500,
                end_1b=600,
                query_kind="splice_junctions",
                exon_pairs=[(501, 580, "j2")],
            ),
            BamLocusQuery(
                gene="SAME_GENE",
                chrom="chr1",
                query_kind="exon_depth",
                exon_regions=[{"exon": "e1", "transcript": "T1", "start": 10, "end": 10}],
            ),
        ],
        reference_fasta=tmp_path / "ref.fa",
        runner=multi_runner,
    )
    jc = rep_multi.neutral_metrics["loci"]["SAME_GENE"]["rna_splice_junctions"]["junction_counts"]
    assert "j1" in jc and "j2" in jc
    assert depth_cmds and "--reference" in depth_cmds[0] and depth_cmds[0][-1].endswith("z_rna_tumor.cram")


def test_gcp_batch_requires_gcs_bucket_stages_indices_and_fails_without_output(tmp_path: Path) -> None:
    gen_dir = tmp_path / "genomics"
    (gen_dir / "tumor").mkdir(parents=True)
    bam = gen_dir / "tumor" / "sample.bam"
    bai = gen_dir / "tumor" / "sample.bam.bai"
    bam.write_bytes(b"BAM\x01")
    bai.write_bytes(b"BAI\x01")

    # 1. Missing gcs_bucket refuses non-dry-run submission even with a runner (no empty VM)
    res_no_bucket = dispatch_stage2c_compute(
        "gcp-batch",
        genomics_dir=gen_dir,
        work_dir=tmp_path / "w_nobucket",
        gcp_project="demo-proj",
        runner=lambda cmd, **kw: (_ for _ in ()).throw(AssertionError("should not invoke gcloud")),
    )
    assert res_no_bucket.status == "FAILED"
    assert any("gcs_bucket" in w for w in res_no_bucket.warnings)

    # 2. Missing output JSON after download must return FAILED, never COMPLETED
    staged_cmds: list[list[str]] = []

    def runner_no_output(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        staged_cmds.append(list(cmd))
        if cmd[1:3] == ["storage", "cp"]:
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            return subprocess.CompletedProcess(cmd, 0, '{"name": "job-no-out"}', "")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, '{"status": {"state": "SUCCEEDED"}}', "")
        if cmd[1:4] == ["compute", "instances", "list"]:
            return subprocess.CompletedProcess(cmd, 0, "[]", "")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    res_no_out = dispatch_stage2c_compute(
        "gcp-batch",
        genomics_dir=gen_dir,
        work_dir=tmp_path / "w_noout",
        gcp_project="demo-proj",
        gcs_bucket="gs://patient-genomics-bucket/case1",
        runner=runner_no_output,
    )
    assert res_no_out.status == "FAILED"
    assert res_no_out.metrics_json_path is None
    assert any("refusing to mark COMPLETED" in w for w in res_no_out.warnings)
    # Confirm worker + BAM + BAI were all staged under the per-job GCS prefix before submit
    upload_dests = [c[-1] for c in staged_cmds if c[1:3] == ["storage", "cp"] and c[-1].startswith("gs://")]
    assert any(d.endswith("/stage2c_gcp_worker.py") for d in upload_dests)
    assert any(d.endswith("/genomics/tumor/sample.bam") for d in upload_dests)
    assert any(d.endswith("/genomics/tumor/sample.bam.bai") for d in upload_dests)
    assert res_no_out.job_spec is not None
    gcs_mount = next(v["gcs"]["remotePath"] for v in res_no_out.job_spec["taskGroups"][0]["taskSpec"]["volumes"] if "gcs" in v)
    assert gcs_mount.startswith("patient-genomics-bucket/case1/stage2c/")

    # 3. Staging failure aborts before submitting the paid VM
    submit_called = False

    def runner_stage_fail(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal submit_called
        if cmd[1:3] == ["storage", "cp"]:
            return subprocess.CompletedProcess(cmd, 1, "", "permission denied")
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            submit_called = True
        raise AssertionError(f"Unexpected cmd: {cmd}")

    res_stage_fail = GcpBatchComputeBackend(
        gcp_project="demo-proj", gcs_bucket="gs://patient-genomics-bucket"
    ).execute(genomics_dir=gen_dir, work_dir=tmp_path / "w_stagefail", runner=runner_stage_fail)
    assert res_stage_fail.status == "FAILED"
    assert submit_called is False
    assert res_stage_fail.teardown_verified is True


