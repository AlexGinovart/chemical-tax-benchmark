import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 8.5, "figure.dpi": 300, "savefig.bbox": "tight"
})

DATASETS = [
    ("nci5k", "NCI (5k)", 5000),
    ("chembl100k", "ChEMBL (100k)", 100000),
    ("zinc250k", "ZINC (250k)", 250000),
    ("pubchem1m", "PubChem 3D (1M)", 1000000),
]

COLORS = {
    "RDKit (VF2)": "#1f77b4", "Whitehouse": "#2ca02c",
    "VF3": "#ff7f0e", "SIGMo": "#9467bd", "Glasgow": "#d62728",
}

SET_MAP = {
    "A1_piperidine": "Set A", "A2_cyclohexyl_amine": "Set A",
    "B1_indole_arom": "Set B", "B2_indole_kekule": "Set B",
    "B3_smarts_hetero_ring": "Set B (SMARTS)",
    "C1_chiral_secbutanol": "Set C", "C2_chiral_aminoacid": "Set C",
    "C3_trans_alkene": "Set C", "C4_cis_alkene": "Set C",
    "D1_adamantane": "Set D",
}

data = {}
for tag, label, n_mols in DATASETS:
    data[tag] = {
        "rdkit": pd.read_csv(f"results/rdkit_native_{tag}.csv"),
        "Whitehouse": pd.read_csv(f"results/whitehouse_benchmark_{tag}.csv"),
        "VF3": pd.read_csv(f"results/vf3_benchmark_{tag}.csv"),
        "SIGMo": pd.read_csv(f"results/sigmo_benchmark_{tag}.csv"),
        "Glasgow": pd.read_csv(f"results/glasgow_benchmark_{tag}.csv"),
    }

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
x_vals = [n for _, _, n in DATASETS]
x_labels = [lbl for _, lbl, _ in DATASETS]

rd_med = [data[t]["rdkit"].loc[data[t]["rdkit"]["Query"] != "B3_smarts_hetero_ring", "3D_chiral_median_ms"].median() for t, _, _ in DATASETS]
ax1.plot(x_vals, rd_med, marker="o", linewidth=2.2, color=COLORS["RDKit (VF2)"], label="RDKit (VF2 Native)")

for eng in ["Whitehouse", "VF3", "SIGMo", "Glasgow"]:
    hyb_med, spd_med = [], []
    for t, _, _ in DATASETS:
        df, rd = data[t][eng], data[t]["rdkit"]
        valid = df["Query"] != "B3_smarts_hetero_ring"
        hyb_med.append(df.loc[valid, "T_Hybrid_ms"].median())
        spd_med.append(np.median(rd.loc[valid, "3D_chiral_median_ms"].values / df.loc[valid, "T_Hybrid_ms"].values))
    ax1.plot(x_vals, hyb_med, marker="s", linewidth=2.0, color=COLORS[eng], label=f"{eng} (Hybrid)")
    ax2.plot(x_labels, spd_med, marker="s", linewidth=2.0, color=COLORS[eng], label=eng)

ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xticks(x_vals); ax1.set_xticklabels(["5k", "100k", "250k", "1M"])
ax1.set_xlabel("Database Size (Molecules, log scale)")
ax1.set_ylabel("Median Hybrid Query Latency (ms, log scale)")
ax1.set_title("(a) Multi-Scale End-to-End Query Latency")
ax1.grid(True, which="both", linestyle="--", alpha=0.35); ax1.legend(loc="upper left")

ax2.axhline(1.0, color=COLORS["RDKit (VF2)"], linestyle="--", linewidth=1.3, label="RDKit Baseline (1.0x)")
ax2.set_yscale("log")
ax2.set_ylabel("Median Speedup vs. RDKit (log scale)")
ax2.set_xlabel("Benchmark Dataset")
ax2.set_title("(b) Net Hybrid Speedup Across Datasets")
ax2.grid(True, which="both", linestyle="--", alpha=0.35); ax2.legend(loc="best")

plt.tight_layout()
plt.savefig("paper_assets/figures/fig1_scaling_latency.pdf")
plt.savefig("paper_assets/figures/fig1_scaling_latency.png")
plt.close()
print("Figura 1 lista.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
valid_q = [q for q in data["pubchem1m"]["Whitehouse"]["Query"] if q != "B3_smarts_hetero_ring"]
short_q = [q.split("_")[0] + "\n" + q.split("_")[1][:6] for q in valid_q]

wh_1m = data["pubchem1m"]["Whitehouse"].set_index("Query").loc[valid_q]
t_filt = wh_1m["T_Filter_ms"].values / 1000.0
t_ref = wh_1m["T_Refine_ms"].values / 1000.0
tax_pct = (t_ref / (t_filt + t_ref)) * 100.0

idx = np.arange(len(valid_q))
ax1.bar(idx, t_filt, width=0.58, color="#2ca02c", label="Graph Filter ($T_{\\mathrm{filter}}$)")
ax1.bar(idx, t_ref, width=0.58, bottom=t_filt, color="#ff7f0e", label="RDKit Chemical Tax ($T_{\\mathrm{refine}}$)")
for i, pct in enumerate(tax_pct):
    ax1.text(i, t_filt[i] + t_ref[i] + 0.3, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax1.set_xticks(idx); ax1.set_xticklabels(short_q, fontsize=8)
ax1.set_ylabel("Execution Time on 1M Molecules (s)")
ax1.set_title("(a) Whitehouse Hybrid Breakdown on PubChem 1M")
ax1.set_ylim(0, max(t_filt + t_ref) * 1.18)
ax1.grid(axis="y", linestyle="--", alpha=0.35); ax1.legend(loc="upper left")

sets_order = ["Set A", "Set B", "Set C", "Set D"]
x_s = np.arange(len(sets_order))
w = 0.19
for j, eng in enumerate(["Whitehouse", "SIGMo", "VF3", "Glasgow"]):
    df = data["pubchem1m"][eng].copy()
    df = df[df["Query"] != "B3_smarts_hetero_ring"]
    df["Set"] = df["Query"].map(SET_MAP)
    df["Tax"] = (df["T_Refine_ms"] / df["T_Hybrid_ms"]) * 100.0
    means = [df.loc[df["Set"] == s, "Tax"].mean() for s in sets_order]
    ax2.bar(x_s + (j - 1.5) * w, means, width=w, color=COLORS[eng], label=eng)

ax2.set_xticks(x_s)
ax2.set_xticklabels(["Set A\n(2D Rings)", "Set B\n(Arom/Kekule)", "Set C\n(3D Stereo)", "Set D\n(Symmetry)"], fontsize=8.5)
ax2.set_ylabel("Mean Chemical Tax $\\tau_{\\mathrm{chem}}$ (%)")
ax2.set_title("(b) Chemical Tax by Query Category (PubChem 1M)")
ax2.set_ylim(0, 108); ax2.grid(axis="y", linestyle="--", alpha=0.35); ax2.legend(loc="upper right")

plt.tight_layout()
plt.savefig("paper_assets/figures/fig2_chemical_tax_sets.pdf")
plt.savefig("paper_assets/figures/fig2_chemical_tax_sets.png")
plt.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
engs = ["Whitehouse", "Glasgow", "VF3", "SIGMo"]
pure_fp = [data["pubchem1m"][e].loc[data["pubchem1m"][e]["Query"] != "B3_smarts_hetero_ring", "Pure_FP"].sum() / 1000.0 for e in engs]
pure_fn = [data["pubchem1m"][e].loc[data["pubchem1m"][e]["Query"] != "B3_smarts_hetero_ring", "Pure_FN"].sum() / 1000.0 for e in engs]
hyb_fn = [data["pubchem1m"][e].loc[data["pubchem1m"][e]["Query"] != "B3_smarts_hetero_ring", "Hybrid_FN"].sum() for e in engs]

xe = np.arange(len(engs))
ax1.bar(xe - 0.18, pure_fp, width=0.35, color="#e377c2", label="False Positives (Stereochem Ignored)")
ax1.bar(xe + 0.18, pure_fn, width=0.35, color="#8c564b", label="False Negatives (Kekule / Encoding)")
ax1.set_xticks(xe); ax1.set_xticklabels(engs)
ax1.set_ylabel("Total Chemical Errors on 1M (Thousands)")
ax1.set_title("(a) Pure Graph Mode Errors (Without RDKit)")
ax1.grid(axis="y", linestyle="--", alpha=0.35); ax1.legend(loc="upper left")

bars = ax2.bar(xe, hyb_fn, width=0.45, color=[COLORS[e] for e in engs])
for b, val in zip(bars, hyb_fn):
    ax2.text(b.get_x() + b.get_width()/2, val + 4, f"{int(val)}", ha="center", va="bottom", fontweight="bold")
ax2.set_xticks(xe); ax2.set_xticklabels(engs)
ax2.set_ylabel("Residual False Negatives on 1M (Count)")
ax2.set_title("(b) Hybrid Mode: Monomorphism (0 FN) vs. Induced Subgraph")
ax2.set_ylim(0, max(hyb_fn) * 1.22); ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig("paper_assets/figures/fig3_pure_vs_hybrid_errors.pdf")
plt.savefig("paper_assets/figures/fig3_pure_vs_hybrid_errors.png")
plt.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
ds_names = [lbl for _, lbl, _ in DATASETS]
xd = np.arange(len(DATASETS))

for eng in ["Whitehouse", "VF3", "SIGMo", "Glasgow"]:
    norm_d1 = [data[t][eng].set_index("Query").loc["D1_adamantane", "T_Filter_ms"] * (100000.0 / n_mols) for t, _, n_mols in DATASETS]
    ax1.plot(ds_names, norm_d1, marker="o", linewidth=2.0, color=COLORS[eng], label=eng)

ax1.set_yscale("log")
ax1.set_ylabel("Normalized Filter Time per 100k Mols (ms, log)")
ax1.set_title("(a) Set D (Adamantane) Symmetry Stress Across Databases")
ax1.tick_params(axis="x", rotation=15)
ax1.grid(True, which="both", linestyle="--", alpha=0.35); ax1.legend(loc="best")

wh_tax_c, vf3_tax_c, sig_tax_c = [], [], []
for t, _, _ in DATASETS:
    for lst, eng in [(wh_tax_c, "Whitehouse"), (vf3_tax_c, "VF3"), (sig_tax_c, "SIGMo")]:
        sub = data[t][eng][data[t][eng]["Query"].str.startswith("C")]
        lst.append((sub["T_Refine_ms"] / sub["T_Hybrid_ms"] * 100.0).mean())

w2 = 0.24
ax2.bar(xd - w2, wh_tax_c, width=w2, color=COLORS["Whitehouse"], label="Whitehouse")
ax2.bar(xd, sig_tax_c, width=w2, color=COLORS["SIGMo"], label="SIGMo")
ax2.bar(xd + w2, vf3_tax_c, width=w2, color=COLORS["VF3"], label="VF3")
ax2.set_xticks(xd); ax2.set_xticklabels(ds_names, rotation=15)
ax2.set_ylabel("Mean Set C Chemical Tax $\\tau_{\\mathrm{chem}}$ (%)")
ax2.set_title("(b) Stereochemical Tax Across Chemical Spaces")
ax2.set_ylim(0, 105); ax2.grid(axis="y", linestyle="--", alpha=0.35); ax2.legend(loc="lower right")

plt.tight_layout()
plt.savefig("paper_assets/figures/fig4_dataset_heterogeneity.pdf")
plt.savefig("paper_assets/figures/fig4_dataset_heterogeneity.png")
plt.close()
print("Figuras 2, 3 y 4 listas.")

tex1 = [
    "\\begin{table}[htbp]", "\\centering",
    "\\caption{Cross-database performance summary across NCI (5k), ChEMBL (100k), ZINC (250k), and PubChem 3D (1M) excluding logical SMARTS query B3.}",
    "\\label{tab:cross_dataset_summary}", "\\small",
    "\\begin{tabular}{llrrrrrr}", "\\toprule",
    "Dataset & Engine & Pure FP & Pure FN & Hyb. FN & Med. Hybrid (ms) & Speedup & $\\tau_{\\mathrm{chem}}$ (\\%) \\\\",
    "\\midrule",
]
for tag, label, _ in DATASETS:
    rd = data[tag]["rdkit"]
    valid = rd["Query"] != "B3_smarts_hetero_ring"
    rd_med_val = rd.loc[valid, "3D_chiral_median_ms"].median()
    tex1.append(f"{label} & RDKit (VF2) & 0 & 0 & 0 & {rd_med_val:.2f} & 1.00$\\times$ & 0.0 \\\\")
    for eng in ["Whitehouse", "VF3", "SIGMo", "Glasgow"]:
        df = data[tag][eng][valid]
        rd_sub = rd[valid]
        pfp, pfn, hfn = int(df["Pure_FP"].sum()), int(df["Pure_FN"].sum()), int(df["Hybrid_FN"].sum())
        hmed = df["T_Hybrid_ms"].median()
        spd = np.median(rd_sub["3D_chiral_median_ms"].values / df["T_Hybrid_ms"].values)
        tax = np.mean(df["T_Refine_ms"].values / df["T_Hybrid_ms"].values * 100.0)
        tex1.append(f" & {eng} & {pfp:,} & {pfn:,} & {hfn:,} & {hmed:.2f} & {spd:.2f}$\\times$ & {tax:.1f} \\\\")
    if tag != "pubchem1m":
        tex1.append("\\midrule")
tex1.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
open("paper_assets/tables/tab1_cross_dataset_summary.tex", "w").write("\n".join(tex1))

tex2 = [
    "\\begin{table}[htbp]", "\\centering",
    "\\caption{Query-level breakdown on PubChem 3D (1,000,000 molecules) comparing RDKit native against Whitehouse and VF3 hybrid pipelines.}",
    "\\label{tab:pubchem1m_breakdown}", "\\small",
    "\\begin{tabular}{llrrrrrrr}", "\\toprule",
    "Set & Query & GT Hits & RDKit 3D (s) & WH Hyb. (s) & WH Speedup & WH $\\tau_{\\mathrm{chem}}$ (\\%) & VF3 Hyb. (s) & VF3 $\\tau_{\\mathrm{chem}}$ (\\%) \\\\",
    "\\midrule",
]
rd1m = data["pubchem1m"]["rdkit"].set_index("Query")
wh1m = data["pubchem1m"]["Whitehouse"].set_index("Query")
vf1m = data["pubchem1m"]["VF3"].set_index("Query")

for q in rd1m.index:
    s_lbl = SET_MAP[q]
    q_clean = q.replace("_", "\\_")
    gt_h = int(rd1m.loc[q, "3D_chiral_hits"])
    t_rd = rd1m.loc[q, "3D_chiral_median_ms"] / 1000.0
    t_wh = wh1m.loc[q, "T_Hybrid_ms"] / 1000.0
    spd_wh = t_rd / t_wh if t_wh > 0 else 0
    tax_wh = (wh1m.loc[q, "T_Refine_ms"] / wh1m.loc[q, "T_Hybrid_ms"] * 100.0) if t_wh > 0 else 0
    t_vf = vf1m.loc[q, "T_Hybrid_ms"] / 1000.0
    tax_vf = (vf1m.loc[q, "T_Refine_ms"] / vf1m.loc[q, "T_Hybrid_ms"] * 100.0) if t_vf > 0 else 0
    tex2.append(f"{s_lbl} & \\texttt{{{q_clean}}} & {gt_h:,} & {t_rd:.2f} & {t_wh:.2f} & {spd_wh:.2f}$\\times$ & {tax_wh:.1f} & {t_vf:.2f} & {tax_vf:.1f} \\\\")

tex2.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
open("paper_assets/tables/tab2_pubchem1m_breakdown.tex", "w").write("\n".join(tex2))
print("Tablas LaTeX listas en paper_assets/tables/")
