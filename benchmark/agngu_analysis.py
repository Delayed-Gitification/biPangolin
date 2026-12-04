"""Acceptor/donor discrimination at sequence-ambiguous (AGNGU-type) splice sites.

At most annotated splice sites the local sequence already says whether the site
is an acceptor (preceded by an intronic AG) or a donor (followed by an intronic
GU). At AGNGU-type sites, where N is the splice-site position, both signals are
present, so sequence context alone cannot assign the site type. This script
measures how well biPangolin's probes (and SpliceAI, for comparison) classify
acceptor vs donor at exactly those sites on the held-out test chromosomes.

It reuses the per-position benchmark scores (`bench_scores/<chrom>.parquet`,
written by `benchmark/bench_score.py`), so no model inference is needed. The
parquet files store genomic coordinates and gene IDs but not strand, so strand
is taken from a GENCODE GTF via the gene ID.

Coordinates and label offsets are not assumed. They are inferred from the data
by finding where the canonical AG (acceptor) and GT (donor) dinucleotides sit
relative to the labelled positions, and the inferred convention is printed.

Usage:
    python benchmark/agngu_analysis.py \
        --scores bench_scores \
        --fasta chr1=/path/chr1.fa.gz --fasta chr9=/path/chr9.fa.gz \
        --gtf /path/gencode.basic.annotation.gtf.gz \
        --out bench_metrics/agngu_summary.csv
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LABEL_ACC, LABEL_DON = 1, 2
KEEP_PCT = 0.9  # matches the "top 90%" rows of the A/D discrimination figure
COLS = ["label", "pos", "gene_id", "probe_none", "probe_acc", "probe_don",
        "spliceai_acc", "spliceai_don"]
COMP = str.maketrans("ACGTN", "TGCAN")


def read_fasta(path, chrom=None):
    """Read a single-chrom FASTA, or extract `chrom` from a multi-chrom FASTA."""
    opener = gzip.open if str(path).endswith(".gz") else open
    chunks = []
    taking = chrom is None
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if chrom is None:
                    continue
                if taking:
                    break
                name = line[1:].strip().split()[0]
                if name == chrom:
                    taking = True
            elif taking:
                chunks.append(line.strip())
    return "".join(chunks).upper()


def gene_strands(gtf_path):
    strands = {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 9)
            if len(fields) < 9 or fields[2] != "gene":
                continue
            gid = fields[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".")[0]
            strands[gid] = fields[6]
    return strands


def default_correction_k():
    path = Path(__file__).resolve().parents[1] / "src/bipangolin/data/probes/optimal_correction.json"
    with open(path) as f:
        return float(json.load(f)["empirical_sweep"]["best_k"])


def load_sites(scores_dir, chrom):
    t = pq.read_table(Path(scores_dir) / f"{chrom}.parquet", columns=COLS,
                      filters=[("label", "in", [LABEL_ACC, LABEL_DON])])
    df = t.to_pandas()
    df = df.drop_duplicates(subset=["pos"], keep="first").reset_index(drop=True)
    for c in COLS[3:]:
        df[c] = df[c].astype(np.float32)
    df["chrom"] = chrom
    return df


def tx_window(genome, pos, strand, base, flank):
    """Transcript-strand sequence from -flank..+flank around the labelled base.

    `base` is the coordinate system of `pos` (0 or 1)."""
    i = pos - base
    if strand == "+":
        return genome[i - flank:i + flank + 1]
    return genome[i - flank:i + flank + 1].translate(COMP)[::-1]


def infer_convention(df, genomes, flank=4):
    """Find the coordinate base and the AG/GT offsets that best fit the labels."""
    best = None
    for base in (0, 1):
        acc_hits, don_hits = Counter(), Counter()
        n_acc = n_don = 0
        for row in df.itertuples():
            w = tx_window(genomes[row.chrom], row.pos, row.strand, base, flank)
            if len(w) != 2 * flank + 1:
                continue
            target = acc_hits if row.label == LABEL_ACC else don_hits
            if row.label == LABEL_ACC:
                n_acc += 1
            else:
                n_don += 1
            for off in range(-flank, flank):
                di = w[flank + off:flank + off + 2]
                if row.label == LABEL_ACC and di == "AG":
                    target[off] += 1
                elif row.label == LABEL_DON and di == "GT":
                    target[off] += 1
        a_off, a_n = acc_hits.most_common(1)[0]
        d_off, d_n = don_hits.most_common(1)[0]
        score = a_n / n_acc + d_n / n_don
        if best is None or score > best[0]:
            best = (score, base, a_off, a_n / n_acc, d_off, d_n / n_don)
    return best[1:]


def summarise(df, mask, name):
    rows = []
    for method, acc_col, don_col in (("biPangolin", "probe_acc_k", "probe_don_k"),
                                     ("SpliceAI", "spliceai_acc", "spliceai_don")):
        acc_s = df[acc_col].to_numpy()
        don_s = df[don_col].to_numpy()
        label = df["label"].to_numpy()
        pred = np.where(acc_s > don_s, LABEL_ACC, LABEL_DON)
        conf = np.maximum(acc_s, don_s)
        # Cutoff from ALL true sites, as in the paper figure, then applied to the subset.
        cutoff = float(np.quantile(conf, 1.0 - KEEP_PCT))
        for subset, keep in (("all", mask), ("top90", mask & (conf >= cutoff))):
            for cls, cls_name in ((None, "both"), (LABEL_ACC, "acceptor"), (LABEL_DON, "donor")):
                sel = keep if cls is None else keep & (label == cls)
                n = int(sel.sum())
                n_correct = int((pred[sel] == label[sel]).sum())
                rows.append(dict(site_set=name, method=method, confidence=subset,
                                 true_class=cls_name, n=n, n_correct=n_correct,
                                 n_wrong=n - n_correct,
                                 accuracy=n_correct / n if n else np.nan,
                                 cutoff=cutoff))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", default="bench_scores")
    ap.add_argument("--fasta", action="append", required=True,
                    help="CHROM=PATH, repeat per chromosome")
    ap.add_argument("--gtf", required=True)
    ap.add_argument("--correction-k", type=float, default=None)
    ap.add_argument("--out", default="bench_metrics/agngu_summary.csv")
    args = ap.parse_args()

    fastas = dict(item.split("=", 1) for item in args.fasta)
    k = args.correction_k if args.correction_k is not None else default_correction_k()

    print(f"loading GTF strands from {args.gtf}")
    strands = gene_strands(args.gtf)

    frames, genomes = [], {}
    for chrom, path in fastas.items():
        print(f"loading {chrom}: sites from parquet, sequence from {path}")
        df = load_sites(args.scores, chrom)
        genomes[chrom] = read_fasta(path, chrom=chrom)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["strand"] = df["gene_id"].str.split(".").str[0].map(strands)
    n_missing = int(df["strand"].isna().sum())
    print(f"{len(df):,} true sites ({(df.label == LABEL_ACC).sum():,} acceptors, "
          f"{(df.label == LABEL_DON).sum():,} donors); {n_missing:,} without a strand in the GTF")

    # None-class correction (argmax is k-invariant; matters for the top-90% cutoff).
    s = np.maximum(df.probe_none * k + df.probe_acc + df.probe_don, 1e-12)
    df["probe_acc_k"] = (df.probe_acc / s).astype(np.float32)
    df["probe_don_k"] = (df.probe_don / s).astype(np.float32)

    stranded = df[df.strand.notna()]
    base, a_off, a_frac, d_off, d_frac = infer_convention(stranded, genomes)
    print(f"inferred convention: {base}-based coordinates; acceptor AG at offset "
          f"{a_off:+d} ({a_frac:.1%} of acceptors), donor GT at offset {d_off:+d} "
          f"({d_frac:.1%} of donors)")

    # A site is ambiguous from local sequence if BOTH the acceptor AG and the donor
    # GT are present at their canonical offsets relative to the labelled base.
    flank = 4
    amb = np.zeros(len(df), dtype=bool)
    motifs = Counter()
    for i, row in enumerate(df.itertuples()):
        if not isinstance(row.strand, str):
            continue
        w = tx_window(genomes[row.chrom], row.pos, row.strand, base, flank)
        if len(w) != 2 * flank + 1:
            continue
        has_ag = w[flank + a_off:flank + a_off + 2] == "AG"
        has_gt = w[flank + d_off:flank + d_off + 2] == "GT"
        if has_ag and has_gt:
            amb[i] = True
            lo = min(a_off, d_off)
            hi = max(a_off, d_off) + 2
            motifs[w[flank + lo:flank + hi]] += 1
    print(f"sequence-ambiguous sites: {amb.sum():,} "
          f"({(amb & (df.label == LABEL_ACC)).sum():,} acceptors, "
          f"{(amb & (df.label == LABEL_DON)).sum():,} donors); "
          f"top motifs: {motifs.most_common(4)}")

    rows = summarise(df, np.ones(len(df), dtype=bool), "all_true_sites")
    rows += summarise(df, amb, "AGNGU_ambiguous")
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    show = out[out.true_class == "both"][["site_set", "method", "confidence", "n",
                                          "n_wrong", "accuracy"]]
    print("\n" + show.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
