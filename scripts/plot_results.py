"""Make the results table and the row-length plot from results/results.csv.

Usage (from the repo root):
    python scripts/plot_results.py
"""
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("results/results.csv")
print(df[["matrix", "rows", "nnz", "avg_len", "max_len", "kernel", "ms", "GBps", "GFLOPs", "check"]].to_string(index=False))

# Effect of row length: uniform matrices only (the 'len' matrices, not the size sweep)
u = df[df.matrix.str.contains("len") & ~df.matrix.str.contains("size")]
plt.figure(figsize=(7, 4))
for k in ["scalar", "vector", "cusparse"]:
    d = u[u.kernel == k].sort_values("avg_len")
    plt.plot(d.avg_len, d.GFLOPs, marker="o", label=k)
plt.xscale("log")
plt.xlabel("Average non-zeros per row")
plt.ylabel("GFLOP/s")
plt.title("Effect of row length on SpMV performance")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("results/row_length.png", dpi=200, bbox_inches="tight")
print("saved results/row_length.png")
