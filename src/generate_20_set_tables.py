import pandas as pd
import numpy as np

DATASETS = [
    ("nci5k", "NCI (5k)"),
    ("chembl100k", "ChEMBL (100k)"),
    ("zinc250k", "ZINC (250k)"),
    ("pubchem1m", "PubChem (1M)"),
]

SETS = {
    "SetA": ("Set A: 2D Topology", ["A1_piperidine", "A2_cyclohexyl_amine"]),
    "SetB": ("Set B: Aromaticity, Kekul\\'e \\& SMARTS", ["B1_indole_arom", "B2_indole_kekule", "B3_smarts_hetero_ring"]),
    "SetC": ("Set C: 3D Chirality \\& Cis/Trans", ["C1_chiral_secbutanol", "C2_chiral_aminoacid", "C3_trans_alkene", "C4_cis_alkene"]),
    "SetD": ("Set D: Combinatorial Symmetry", ["D1_adamantane"]),
}

ENGINES = [
    ("RDKit", "rdkit_native", "RDKit (VF2 Native)"),
    ("Whitehouse", "whitehouse_benchmark", "Whitehouse Engine"),
    ("VF3", "vf3_benchmark", "VF3"),
    ("SIGMo", "sigmo_benchmark", "SIGMo"),
    ("Glasgow", "glasgow_benchmark", "Glasgow Subgraph Solver"),
]

dfs = {}
for tag, _ in DATASETS:
    dfs[tag] = {}
    for e_key, prefix, _ in ENGINES:
        dfs[tag][e_key] = pd.read_csv(f"results/{prefix}_{tag}.csv").set_index("Query")

appendix_lines = ["\\appendix", "\\section{Complete Per-Set and Per-Engine Benchmark Tables}"]

for s_key, (s_title, q_list) in SETS.items():
    appendix_lines.append(f"\\subsection{{{s_title}}}")
    for e_key, _, e_title in ENGINES:
        fname = f"paper_assets/tables/20_tables/tab_{s_key}_{e_key}.tex"
        appendix_lines.append(f"\\input{{tables/20_tables/tab_{s_key}_{e_key}.tex}}")

        if e_key == "RDKit":
            lines = [
                "\\begin{table}[htbp]", "\\centering",
                f"\\caption{{{s_title} --- {e_title} across all four databases.}}",
                f"\\label{{tab:{s_key}_{e_key}}}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\setlength{\\tabcolsep}{4pt}",
                "\\begin{tabular}{llrrrrrrr}", "\\toprule",
                "Database & Q & 2D Hits & 3D Hits & Diff & 2D Med. (ms) & 2D $p_{95}$ (ms) & 3D Med. (ms) & 3D $p_{95}$ (ms) \\\\",
                "\\midrule",
            ]
            for d_idx, (tag, d_lbl) in enumerate(DATASETS):
                df = dfs[tag]["RDKit"]
                for q_idx, q in enumerate(q_list):
                    r = df.loc[q]
                    d_str = d_lbl if q_idx == 0 else ""
                    q_short = next(iter(q.split("_")))
                    lines.append(
                        f"{d_str} & \\texttt{{{q_short}}} & {int(r['2D_hits']):,} & {int(r['3D_chiral_hits']):,} & {int(r['Chiral_diff_hits']):,} & "
                        f"{r['2D_median_ms']:.2f} & {r['2D_p95_ms']:.2f} & {r['3D_chiral_median_ms']:.2f} & {r['3D_chiral_p95_ms']:.2f} \\\\"
                    )
                if d_idx < len(DATASETS) - 1:
                    lines.append("\\midrule")
            lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
        else:
            lines = [
                "\\begin{table}[htbp]", "\\centering",
                f"\\caption{{{s_title} --- {e_title} full metrics across all four databases.}}",
                f"\\label{{tab:{s_key}_{e_key}}}",
                "\\resizebox{\\textwidth}{!}{%",
                "\\setlength{\\tabcolsep}{3.2pt}",
                "\\begin{tabular}{llrrrrrrrrrrrr}", "\\toprule",
                "Database & Q & GT & P.Hits & P.FP & P.FN & Cand. & H.Hits & H.FP & H.FN & $T_{\\mathrm{pure}}$ & $T_{\\mathrm{filt}}$ & $T_{\\mathrm{ref}}$ & $T_{\\mathrm{hyb}}$ \\\\",
                "\\midrule",
            ]
            for d_idx, (tag, d_lbl) in enumerate(DATASETS):
                df = dfs[tag][e_key]
                for q_idx, q in enumerate(q_list):
                    r = df.loc[q]
                    d_str = d_lbl if q_idx == 0 else ""
                    q_short = next(iter(q.split("_")))
                    lines.append(
                        f"{d_str} & \\texttt{{{q_short}}} & {int(r['GT_hits']):,} & {int(r['Pure_Hits']):,} & {int(r['Pure_FP']):,} & {int(r['Pure_FN']):,} & "
                        f"{int(r['Filter_Cand']):,} & {int(r['Hybrid_Hits']):,} & {int(r['Hybrid_FP']):,} & {int(r['Hybrid_FN']):,} & "
                        f"{r['T_Pure_ms']:.2f} & {r['T_Filter_ms']:.2f} & {r['T_Refine_ms']:.2f} & {r['T_Hybrid_ms']:.2f} \\\\"
                    )
                if d_idx < len(DATASETS) - 1:
                    lines.append("\\midrule")
            lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])

        open(fname, "w").write("\n".join(lines))

open("paper_assets/tables/appendix_20_tables.tex", "w").write("\n".join(appendix_lines))
print("20 tablas completas (con las 13 columnas + resizebox) generadas correctamente.")
