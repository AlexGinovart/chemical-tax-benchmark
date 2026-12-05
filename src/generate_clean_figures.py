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

data = {}
for tag, label, n_mols in DATASETS:
    data[tag] = {
        "rdkit": pd.read_csv(f"results/rdkit_native_{tag}.csv").set_index("Query"),
        "Whitehouse": pd.read_csv(f"results/whitehouse_benchmark_{tag}.csv").set_index("Query"),
        "VF3": pd.read_csv(f"results/vf3_benchmark_{tag}.csv").set_index("Query"),
        "SIGMo": pd.read_csv(f"results/sigmo_benchmark_{tag}.csv").set_index("Query"),
        "Glasgow": pd.read_csv(f"results/glasgow_benchmark_{tag}.csv").set_index("Query"),
    }

ds_labels = [lbl for _, lbl, _ in DATASETS]
x_ds = np.arange(len(DATASETS))

# ==============================================================================
# FIGURA 1: Escalado Global (5k -> 100k -> 250k -> 1M)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
x_vals = [n for _, _, n in DATASETS]

rd_med = [data[t]["rdkit"].drop("B3_smarts_hetero_ring")["3D_chiral_median_ms"].median() for t, _, _ in DATASETS]
ax1.plot(x_vals, rd_med, marker="o", linewidth=2.2, color=COLORS["RDKit (VF2)"], label="RDKit (VF2 Native)")

for eng in ["Whitehouse", "VF3", "SIGMo", "Glasgow"]:
    hyb_med, spd_med = [], []
    for t, _, _ in DATASETS:
        df = data[t][eng].drop("B3_smarts_hetero_ring")
        rd = data[t]["rdkit"].drop("B3_smarts_hetero_ring")
        hyb_med.append(df["T_Hybrid_ms"].median())
        spd_med.append(np.median(rd["3D_chiral_median_ms"].values / df["T_Hybrid_ms"].values))
    ax1.plot(x_vals, hyb_med, marker="s", linewidth=2.0, color=COLORS[eng], label=f"{eng} (Hybrid)")
    ax2.plot(ds_labels, spd_med, marker="s", linewidth=2.0, color=COLORS[eng], label=eng)

ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xticks(x_vals); ax1.set_xticklabels(["5k", "100k", "250k", "1M"])
ax1.set_xlabel("Database Size (Molecules, log scale)")
ax1.set_ylabel("Median Hybrid Latency (ms, log scale)")
ax1.set_title("(a) Global End-to-End Query Latency")
ax1.grid(True, which="both", linestyle="--", alpha=0.35); ax1.legend(loc="upper left")

ax2.axhline(1.0, color=COLORS["RDKit (VF2)"], linestyle="--", linewidth=1.3, label="RDKit Baseline (1.0x)")
ax2.set_yscale("log")
ax2.set_ylabel("Median Net Speedup vs. RDKit (log)")
ax2.set_xlabel("Chemical Database")
ax2.set_title("(b) Net Hybrid Speedup Across Databases")
ax2.grid(True, which="both", linestyle="--", alpha=0.35); ax2.legend(loc="best")

plt.tight_layout()
plt.savefig("paper_assets/figures/fig1_global_scaling.pdf")
plt.savefig("paper_assets/figures/fig1_global_scaling.png")
plt.close()

# ==============================================================================
# FIGURA 2: EXCLUSIVA SET A (Topología 2D y Semántica Inducida vs No Inducida)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
w = 0.16
for j, eng in enumerate(["RDKit (VF2)", "Whitehouse", "VF3", "SIGMo", "Glasgow"]):
    col_key = "rdkit" if eng == "RDKit (VF2)" else eng
    t_col = "3D_chiral_median_ms" if eng == "RDKit (VF2)" else "T_Hybrid_ms"
    norm_a1 = [data[t][col_key].loc["A1_piperidine", t_col] * (100000.0 / n) for t, _, n in DATASETS]
    ax1.bar(x_ds + (j - 2) * w, norm_a1, width=w, color=COLORS[eng], label=eng)

ax1.set_yscale("log")
ax1.set_xticks(x_ds); ax1.set_xticklabels(ds_labels, rotation=12)
ax1.set_ylabel("Normalized Latency per 100k Mols (ms, log)")
ax1.set_title("(a) Set A (A1_piperidine): Throughput Across Spaces")
ax1.grid(axis="y", which="both", linestyle="--", alpha=0.35); ax1.legend(loc="upper right", fontsize=7.5)

# Panel (b): Induced vs Non-Induced False Negatives on A2_cyclohexyl_amine
w2 = 0.20
for j, eng in enumerate(["Whitehouse", "Glasgow", "VF3", "SIGMo"]):
    fn_a2 = [data[t][eng].loc["A2_cyclohexyl_amine", "Hybrid_FN"] for t, _, _ in DATASETS]
    bars = ax2.bar(x_ds + (j - 1.5) * w2, fn_a2, width=w2, color=COLORS[eng], label=eng)
    for b, val in zip(bars, fn_a2):
        if val > 0:
            ax2.text(b.get_x() + b.get_width()/2, val + 25, f"{int(val)}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax2.set_xticks(x_ds); ax2.set_xticklabels(ds_labels, rotation=12)
ax2.set_ylabel("False Negatives on A2_cyclohexyl_amine")
ax2.set_title("(b) Set A (A2): Monomorphism (0 FN) vs. Induced Subgraph")
ax2.set_ylim(0, 1900)
ax2.grid(axis="y", linestyle="--", alpha=0.35); ax2.legend(loc="upper left")

plt.tight_layout()
plt.savefig("paper_assets/figures/fig2_setA_topology.pdf")
plt.savefig("paper_assets/figures/fig2_setA_topology.png")
plt.close()

# ==============================================================================
# FIGURA 3: EXCLUSIVA SET B (Aromaticidad, Tautomería Kekulé y SMARTS)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
# Panel (a): Recall (%) en B1_arom, B2_kekule (Pure vs Hybrid) y B3_smarts en PubChem 1M
q_b = ["B1_indole_arom\n(Pure Mode)", "B2_indole_kekule\n(Pure Mode)", "B2_indole_kekule\n(Hybrid Mode)", "B3_smarts\n(Hybrid Mode)"]
xb = np.arange(len(q_b))
wb = 0.19
for j, eng in enumerate(["Whitehouse", "Glasgow", "VF3", "SIGMo"]):
    df = data["pubchem1m"][eng]
    recalls = [
        100.0 * df.loc["B1_indole_arom", "Pure_Hits"] / df.loc["B1_indole_arom", "GT_hits"],
        100.0 * df.loc["B2_indole_kekule", "Pure_Hits"] / df.loc["B2_indole_kekule", "GT_hits"],
        100.0 * df.loc["B2_indole_kekule", "Hybrid_Hits"] / df.loc["B2_indole_kekule", "GT_hits"],
        100.0 * df.loc["B3_smarts_hetero_ring", "Hybrid_Hits"] / df.loc["B3_smarts_hetero_ring", "GT_hits"],
    ]
    ax1.bar(xb + (j - 1.5) * wb, recalls, width=wb, color=COLORS[eng], label=eng)

ax1.set_xticks(xb); ax1.set_xticklabels(q_b, fontsize=8)
ax1.set_ylabel("Chemical Recall (% of Ground Truth)")
ax1.set_title("(a) Set B: Kekulé & SMARTS Recall on PubChem 1M")
ax1.set_ylim(0, 115); ax1.grid(axis="y", linestyle="--", alpha=0.35); ax1.legend(loc="upper right", fontsize=7.5)

# Panel (b): Speedup híbrido en B2_indole_kekule a través de las 4 bases de datos
for eng in ["Whitehouse", "VF3", "SIGMo", "Glasgow"]:
    spd_b2 = [data[t]["rdkit"].loc["B2_indole_kekule", "3D_chiral_median_ms"] / data[t][eng].loc["B2_indole_kekule", "T_Hybrid_ms"] for t, _, _ in DATASETS]
    ax2.plot(ds_labels, spd_b2, marker="o", linewidth=2.0, color=COLORS[eng], label=eng)

ax2.axhline(1.0, color=COLORS["RDKit (VF2)"], linestyle="--", linewidth=1.2, label="RDKit Baseline (1.0x)")
ax2.set_yscale("log")
ax2.set_ylabel("Hybrid Speedup on B2_indole_kekule (log)")
ax2.set_title("(b) Set B: Hybrid Acceleration After Bond Relaxation")
ax2.tick_params(axis="x", rotation=12)
ax2.grid(True, which="both", linestyle="--", alpha=0.35); ax2.legend(loc="best", fontsize=7.5)

plt.tight_layout()
plt.savefig("paper_assets/figures/fig3_setB_representation.pdf")
plt.savefig("paper_assets/figures/fig3_setB_representation.png")
plt.close()
print("Figuras 1, 2 (Set A) y 3 (Set B) generadas.")

# ==============================================================================
# FIGURA 4: EXCLUSIVA SET C (Estereoquímica 3D R/S y Cis/Trans)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
c_queries = ["C1_chiral_secbutanol", "C2_chiral_aminoacid", "C3_trans_alkene", "C4_cis_alkene"]
c_short = ["C1\nsec-Butanol\n(R/S)", "C2\nAlanine\n(R/S)", "C3\ntrans-Alkene\n(E)", "C4\ncis-Alkene\n(Z)"]
xc = np.arange(len(c_queries))

# Panel (a): Pure-mode False Positives (%) across the 4 databases (Whitehouse/Glasgow monomorphism)
wc = 0.19
for j, (t, lbl, _) in enumerate(DATASETS):
    df = data[t]["Whitehouse"]
    fp_rates = [100.0 * df.loc[q, "Pure_FP"] / max(df.loc[q, "Pure_Hits"], 1) for q in c_queries]
    ax1.bar(xc + (j - 1.5) * wc, fp_rates, width=wc, label=lbl)

ax1.set_xticks(xc); ax1.set_xticklabels(c_short, fontsize=8.5)
ax1.set_ylabel("Pure-Mode False Positive Rate (%)")
ax1.set_title("(a) Set C: Stereochemical False Positives Without RDKit")
ax1.set_ylim(0, 112); ax1.grid(axis="y", linestyle="--", alpha=0.35); ax1.legend(loc="lower right", fontsize=7.5)

# Panel (b): Hybrid Time Breakdown (T_filter vs T_refine & Chemical Tax %) on PubChem 1M (Whitehouse)
wh_c = data["pubchem1m"]["Whitehouse"].loc[c_queries]
tf_c = wh_c["T_Filter_ms"].values / 1000.0
tr_c = wh_c["T_Refine_ms"].values / 1000.0
tax_c = (tr_c / (tf_c + tr_c)) * 100.0

ax2.bar(xc, tf_c, width=0.50, color="#2ca02c", label="Graph Filter ($T_{\\mathrm{filter}}$)")
ax2.bar(xc, tr_c, width=0.50, bottom=tf_c, color="#ff7f0e", label="RDKit Stereo Refinement ($T_{\\mathrm{refine}}$)")
for i, pct in enumerate(tax_c):
    ax2.text(i, tf_c[i] + tr_c[i] + 0.55, f"$\\tau_{{chem}}={pct:.1f}\\%$", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax2.set_xticks(xc); ax2.set_xticklabels(c_short, fontsize=8.5)
ax2.set_ylabel("Hybrid Execution Time on 1M (s)")
ax2.set_title("(b) Set C: Selectivity Cliff & Chemical Tax (PubChem 1M)")
ax2.set_ylim(0, max(tf_c + tr_c) * 1.22); ax2.grid(axis="y", linestyle="--", alpha=0.35); ax2.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("paper_assets/figures/fig4_setC_stereochemistry.pdf")
plt.savefig("paper_assets/figures/fig4_setC_stereochemistry.png")
plt.close()

# ==============================================================================
# FIGURA 5: EXCLUSIVA SET D (Simetría Combinatoria D1_adamantane)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
for eng in ["Whitehouse", "VF3", "SIGMo", "Glasgow"]:
    norm_d1 = [data[t][eng].loc["D1_adamantane", "T_Filter_ms"] * (100000.0 / n) for t, _, n in DATASETS]
    ax1.plot(ds_labels, norm_d1, marker="o", linewidth=2.0, color=COLORS[eng], label=eng)

ax1.set_yscale("log")
ax1.set_ylabel("Normalized Filter Time per 100k Mols (ms, log)")
ax1.set_title("(a) Set D (Adamantane): Symmetry Pruning Across Spaces")
ax1.tick_params(axis="x", rotation=12)
ax1.grid(True, which="both", linestyle="--", alpha=0.35); ax1.legend(loc="best")

# Panel (b): Pure vs Hybrid Latency on D1_adamantane (PubChem 1M)
engs_d = ["RDKit (VF2)", "Whitehouse", "VF3", "SIGMo", "Glasgow"]
xd = np.arange(len(engs_d))
pure_d = [
    data["pubchem1m"]["rdkit"].loc["D1_adamantane", "2D_median_ms"] / 1000.0,
    data["pubchem1m"]["Whitehouse"].loc["D1_adamantane", "T_Pure_ms"] / 1000.0,
    data["pubchem1m"]["VF3"].loc["D1_adamantane", "T_Pure_ms"] / 1000.0,
    data["pubchem1m"]["SIGMo"].loc["D1_adamantane", "T_Pure_ms"] / 1000.0,
    data["pubchem1m"]["Glasgow"].loc["D1_adamantane", "T_Pure_ms"] / 1000.0,
]
hyb_d = [
    data["pubchem1m"]["rdkit"].loc["D1_adamantane", "3D_chiral_median_ms"] / 1000.0,
    data["pubchem1m"]["Whitehouse"].loc["D1_adamantane", "T_Hybrid_ms"] / 1000.0,
    data["pubchem1m"]["VF3"].loc["D1_adamantane", "T_Hybrid_ms"] / 1000.0,
    data["pubchem1m"]["SIGMo"].loc["D1_adamantane", "T_Hybrid_ms"] / 1000.0,
    data["pubchem1m"]["Glasgow"].loc["D1_adamantane", "T_Hybrid_ms"] / 1000.0,
]

ax2.bar(xd - 0.18, pure_d, width=0.35, color="#7f7f7f", label="Pure Graph Mode")
ax2.bar(xd + 0.18, hyb_d, width=0.35, color=[COLORS[e] for e in engs_d], label="Hybrid Mode")
ax2.set_yscale("log")
ax2.set_xticks(xd); ax2.set_xticklabels(engs_d, rotation=12)
ax2.set_ylabel("Latency on PubChem 1M (s, log scale)")
ax2.set_title("(b) Set D: Negligible Chemical Tax on Sparse Symmetric Hits")
ax2.grid(True, which="both", linestyle="--", alpha=0.35); ax2.legend(loc="upper left")

plt.tight_layout()
plt.savefig("paper_assets/figures/fig5_setD_symmetry.pdf")
plt.savefig("paper_assets/figures/fig5_setD_symmetry.png")
plt.close()
print("Figuras 4 (Set C) y 5 (Set D) generadas.")
