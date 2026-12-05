import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

SDF_PATH = "data/processed/nci5k_3d.sdf"
CACHE_MOLS = "data/processed/nci5k_mols.pkl"
GT_PATH = "data/processed/ground_truth_nci5k.pkl"
CSV_OUT = "results/rdkit_native_nci5k.csv"

def get_molecules():
    if Path(CACHE_MOLS).exists():
        with open(CACHE_MOLS, "rb") as f:
            return pickle.load(f)

    mols = []
    supplier = Chem.SDMolSupplier(SDF_PATH, sanitize=True, removeHs=False)
    for idx, mol in enumerate(supplier):
        if mol is not None:
            Chem.AssignStereochemistryFrom3D(mol)
            mol_no_h = Chem.RemoveHs(mol)
            mols.append((idx, mol_no_h))

    with open(CACHE_MOLS, "wb") as f:
        pickle.dump(mols, f)
    return mols

def build_queries():
    return {
        # Grupo A: Topología 2D básica
        "A1_piperidine": Chem.MolFromSmarts("[#6]1-[#6]-[#6]-[#7]-[#6]-[#6]-1"),
        "A2_cyclohexyl_amine": Chem.MolFromSmiles("NC1CCCCC1"),

        # Grupo B: Aromaticidad vs Kekulé vs SMARTS lógico
        "B1_indole_arom": Chem.MolFromSmiles("c1ccc2[nH]ccc2c1"),
        "B2_indole_kekule": Chem.MolFromSmiles("C1=CC=C2NC=CC2=C1"),
        "B3_smarts_hetero_ring": Chem.MolFromSmarts("[c,n;R]1:[c,n;R]:[c,n;R]:[c,n;R]:[c,n;R]:[c,n;R]:1"),

        # Grupo C: Quiralidad R/S y Cis/Trans (el núcleo del Chemical Tax)
        "C1_chiral_secbutanol": Chem.MolFromSmiles("CC[C@H](O)C"),
        "C2_chiral_aminoacid": Chem.MolFromSmiles("N[C@@H](C)C(=O)O"),
        "C3_trans_alkene": Chem.MolFromSmiles("C/C=C/C"),
        "C4_cis_alkene": Chem.MolFromSmiles("C/C=C\\C"),

        # Grupo D: Alta simetría (prueba de estrés combinatoria)
        "D1_adamantane": Chem.MolFromSmiles("C1C2CC3CC1CC(C2)C3"),
    }

def run_benchmark(mols, query, use_chirality: bool, runs: int = 10):
    # Warm-up
    _ = [mol.HasSubstructMatch(query, useChirality=use_chirality) for _, mol in mols]

    times_ms = []
    matched_ids = set()

    for r in range(runs):
        t0 = time.perf_counter()
        hits = [mid for mid, mol in mols if mol.HasSubstructMatch(query, useChirality=use_chirality)]
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        if r == 0:
            matched_ids = set(hits)

    return {
        "median_ms": round(float(np.median(times_ms)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "hits": len(matched_ids),
        "ids": matched_ids
    }

if __name__ == "__main__":
    mols = get_molecules()
    print(f"Dataset cargado: {len(mols)} moléculas válidas.\n")

    queries = build_queries()
    ground_truth = {}
    rows = []

    for name, query in queries.items():
        res_2d = run_benchmark(mols, query, use_chirality=False)
        res_3d = run_benchmark(mols, query, use_chirality=True)

        ground_truth[name] = {
            "2D_ids": res_2d["ids"],
            "3D_ids": res_3d["ids"],
        }

        rows.append({
            "Query": name,
            "2D_median_ms": res_2d["median_ms"],
            "2D_p95_ms": res_2d["p95_ms"],
            "2D_hits": res_2d["hits"],
            "3D_chiral_median_ms": res_3d["median_ms"],
            "3D_chiral_p95_ms": res_3d["p95_ms"],
            "3D_chiral_hits": res_3d["hits"],
            "Chiral_diff_hits": res_2d["hits"] - res_3d["hits"]
        })

    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUT, index=False)
    with open(GT_PATH, "wb") as f:
        pickle.dump(ground_truth, f)

    print(df.to_string(index=False))
    print(f"\nGround Truth definitivo guardado en {GT_PATH}")
