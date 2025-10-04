import pandas as pd
import numpy as np
from pyDESeq2.dds import DeseqDataSet
from pyDESeq2.ds import DeseqStats
import matplotlib.pyplot as plt
import os

# ---- 1) Load featureCounts table ----
# Assumes standard featureCounts format: first 6 columns = annotation
fc = pd.read_csv("counts.txt", sep="\t", comment="#")
fc = fc.loc[:, ~fc.columns.str.contains('^#')]  # drop comment cols if any
fc.index = fc["Geneid"]

# counts matrix = columns after the first 6 annotation columns
count_cols = fc.columns[6:]
counts = fc[count_cols].astype(int)

# ---- 2) Define sample metadata (EDIT THIS) ----
# Inspect your sample column names:
print("Samples:", list(count_cols))

# Example mapping: set your condition per column in the SAME order as count_cols.
# You need ≥2 samples total and ideally ≥2 per group for proper stats.
conditions = [
    # e.g., "CTRL","CTRL","TREAT","TREAT"
    # Put one label per column from count_cols, in that exact order.
]

if len(conditions) != len(count_cols):
    raise ValueError("Please fill the 'conditions' list to match your columns 1:1.")

coldata = pd.DataFrame({"condition": conditions}, index=count_cols)

# Basic checks
n_groups = len(set(conditions))
if counts.shape[1] < 2 or n_groups < 2:
    raise ValueError(
        f"You need ≥2 samples and ≥2 conditions. "
        f"Found {counts.shape[1]} samples and {n_groups} condition(s)."
    )

# ---- 3) Low-count filtering (light) ----
keep = (counts >= 10).sum(axis=1) >= 2
counts_f = counts.loc[keep].copy()
print(f"Kept {keep.sum()} genes after filtering out very low counts.")

# ---- 4) Build and run DESeq2 model ----
# Reference level = first level alphabetically unless specified; set it explicitly:
ref = sorted(set(conditions))[0]
dds = DeseqDataSet(
    counts=counts_f,
    clinical=coldata,
    design_factors="condition",
    ref=ref
)

dds.deseq2()  # size factors, dispersions, NB GLM

# ---- 5) Stats: last level vs ref (choose your contrast) ----
levels = list(dds.clinical["condition"].astype("category").cat.categories)
if len(levels) < 2:
    raise ValueError("Less than two condition levels after processing.")

contrast = ("condition", levels[-1], ref)  # compare last level vs reference
print("Contrast:", contrast)

stat_res = DeseqStats(dds, contrast=contrast)
stat_res.summary()
res = stat_res.results_df.copy()  # columns: baseMean, log2FoldChange, pvalue, padj, etc.

# ---- 6) Save results ----
res_sorted = res.sort_values("padj", na_values=np.inf)
res_sorted.to_csv("DESeq2_results_py.csv", index=True)

# Also save normalized counts
norm_counts = dds.norm_counts()
pd.DataFrame(norm_counts, index=counts_f.index, columns=counts_f.columns)\
  .to_csv("normalized_counts_py.csv")

print("Saved: DESeq2_results_py.csv, normalized_counts_py.csv")

# ---- 7) Volcano plot (matplotlib only) ----
# Safe defaults: highlight padj<0.05 and |LFC|>=1
def volcano(df, lfc_col="log2FoldChange", p_col="padj",
            p_cut=0.05, lfc_cut=1.0, title="Volcano plot"):
    x = df[lfc_col]
    y = -np.log10(df[p_col].replace(0, np.nan))
    plt.figure(figsize=(7,6))
    plt.scatter(x, y, s=6)  # do not specify colors per instructions
    # guide lines
    plt.axhline(-np.log10(p_cut), linestyle="--")
    plt.axvline(lfc_cut, linestyle="--")
    plt.axvline(-lfc_cut, linestyle="--")
    plt.xlabel("log2 fold change")
    plt.ylabel("-log10 adj p-value")
    plt.title(title)
    plt.tight_layout()
    out = "volcano.png"
    plt.savefig(out, dpi=200)
    print(f"Saved: {out}")

if res_sorted["padj"].notna().any():
    volcano(res_sorted, title=f"{contrast[2]} vs {contrast[1]} (PyDESeq2)")
else:
    print("No adjusted p-values computed (likely too few samples/replicates).")

print("Done.")
