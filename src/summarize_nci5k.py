import pandas as pd
import numpy as np

# Cargar línea base de RDKit nativo
rdkit_df = pd.read_csv("results/rdkit_native_nci5k.csv")

engines = {
    "VF3": pd.read_csv("results/vf3_benchmark_nci5k.csv"),
    "Glasgow": pd.read_csv("results/glasgow_benchmark_nci5k.csv"),
    "SIGMo": pd.read_csv("results/sigmo_benchmark_nci5k.csv"),
    "Whitehouse": pd.read_csv("results/whitehouse_benchmark_nci5k.csv"),
}

# 1. TABLA MAESTRA POR CONSULTA (Tiempos en ms, Speedup vs RDKit y % Chemical Tax)
master = pd.DataFrame({
    "Query": rdkit_df["Query"],
    "GT_hits": rdkit_df["3D_chiral_hits"],
    "RDKit_2D_ms": rdkit_df["2D_median_ms"],
    "RDKit_3D_ms": rdkit_df["3D_chiral_median_ms"],
})

for name, df in engines.items():
    master[f"{name}_Hyb_ms"] = df["T_Hybrid_ms"]
    master[f"{name}_Speedup"] = (master["RDKit_3D_ms"] / df["T_Hybrid_ms"]).round(2)
    master[f"{name}_Tax_%"] = np.where(
        df["T_Hybrid_ms"] > 0,
        (df["T_Refine_ms"] / df["T_Hybrid_ms"] * 100).round(1),
        0.0
    )

master.to_csv("results/master_comparison_nci5k.csv", index=False)

print("=== 1. COMPARATIVA GLOBAL POR CONSULTA (NCI 5k) ===")
print(master.to_string(index=False))

# 2. RESUMEN POR MOTOR (Errores Pure vs Hybrid, Mediana de Tiempos y Chemical Tax)
# Excluimos B3 (SMARTS lógico no soportado sin expansión) para calcular métricas de resolución válidas
valid_mask = rdkit_df["Query"] != "B3_smarts_hetero_ring"

summary_rows = [{
    "Engine": "RDKit (VF2 nativo)",
    "Pure_FP_tot": 0,
    "Pure_FN_tot": 0,
    "Hybrid_FP_tot": 0,
    "Hybrid_FN_tot": 0,
    "Median_Pure_ms": round(float(rdkit_df.loc[valid_mask, "2D_median_ms"].median()), 2),
    "Median_Hybrid_ms": round(float(rdkit_df.loc[valid_mask, "3D_chiral_median_ms"].median()), 2),
    "Median_Speedup": 1.00,
    "Avg_ChemTax_%": 0.0,
}]

for name, df in engines.items():
    sub = df[valid_mask]
    rd_sub = rdkit_df[valid_mask]
    speedups = rd_sub["3D_chiral_median_ms"].values / sub["T_Hybrid_ms"].values
    chem_tax = (sub["T_Refine_ms"].values / sub["T_Hybrid_ms"].values) * 100.0

    summary_rows.append({
        "Engine": name,
        "Pure_FP_tot": int(sub["Pure_FP"].sum()),
        "Pure_FN_tot": int(sub["Pure_FN"].sum()),
        "Hybrid_FP_tot": int(sub["Hybrid_FP"].sum()),
        "Hybrid_FN_tot": int(sub["Hybrid_FN"].sum()),
        "Median_Pure_ms": round(float(sub["T_Pure_ms"].median()), 2),
        "Median_Hybrid_ms": round(float(sub["T_Hybrid_ms"].median()), 2),
        "Median_Speedup": round(float(np.median(speedups)), 2),
        "Avg_ChemTax_%": round(float(np.mean(chem_tax)), 1),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("results/summary_by_engine_nci5k.csv", index=False)

print("\n=== 2. RESUMEN EJECUTIVO POR ALGORITMO (Sin B3 SMARTS) ===")
print(summary_df.to_string(index=False))
