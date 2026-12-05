import ctypes
import time
import pickle
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

lib = ctypes.CDLL("./engines/libvf3_bench.so")
lib.create_graph.argtypes = [
    ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32),
    ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32),
    np.ctypeslib.ndpointer(dtype=np.int32), np.ctypeslib.ndpointer(dtype=np.int32)
]
lib.create_graph.restype = ctypes.c_void_p
lib.free_graph.argtypes = [ctypes.c_void_p]
lib.batch_match_vf3.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32)
]

def mol_to_vf3_ptr(mol, mode="relaxed"):
    n = mol.GetNumAtoms()
    nl = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    src, dst, el = [], [], []
    for b in mol.GetBonds():
        src.append(b.GetBeginAtomIdx())
        dst.append(b.GetEndAtomIdx())
        if mode == "strict":
            el.append(int(b.GetBondType()))
        else:
            el.append(1)
    m = len(src)
    es = np.array(src, dtype=np.int32) if m > 0 else np.zeros(1, dtype=np.int32)
    ed = np.array(dst, dtype=np.int32) if m > 0 else np.zeros(1, dtype=np.int32)
    el_arr = np.array(el, dtype=np.int32) if m > 0 else np.zeros(1, dtype=np.int32)
    return lib.create_graph(n, nl, m, es, ed, el_arr)

if __name__ == "__main__":
    with open("data/processed/nci5k_mols.pkl", "rb") as f:
        mols = pickle.load(f)

    mol_ids = [mid for mid, _ in mols]
    rdkit_mols = [m for _, m in mols]
    num_mols = len(mols)

    q_kekule_raw = Chem.MolFromSmiles("C1=CC=C2NC=CC2=C1", sanitize=False)
    q_kekule_raw.UpdatePropertyCache(strict=False)
    q_kekule_rdkit = Chem.MolFromSmiles("C1=CC=C2NC=CC2=C1")

    queries = {
        "A1_piperidine": (Chem.MolFromSmarts("[#6]1-[#6]-[#6]-[#7]-[#6]-[#6]-1"), Chem.MolFromSmarts("[#6]1-[#6]-[#6]-[#7]-[#6]-[#6]-1")),
        "A2_cyclohexyl_amine": (Chem.MolFromSmiles("NC1CCCCC1"), Chem.MolFromSmiles("NC1CCCCC1")),
        "B1_indole_arom": (Chem.MolFromSmiles("c1ccc2[nH]ccc2c1"), Chem.MolFromSmiles("c1ccc2[nH]ccc2c1")),
        "B2_indole_kekule": (q_kekule_raw, q_kekule_rdkit),
        "B3_smarts_hetero_ring": (Chem.MolFromSmarts("[c,n;R]1:[c,n;R]:[c,n;R]:[c,n;R]:[c,n;R]:[c,n;R]:1"), Chem.MolFromSmarts("[c,n;R]1:[c,n;R]:[c,n;R]:[c,n;R]:[c,n;R]:[c,n;R]:1")),
        "C1_chiral_secbutanol": (Chem.MolFromSmiles("CC[C@H](O)C"), Chem.MolFromSmiles("CC[C@H](O)C")),
        "C2_chiral_aminoacid": (Chem.MolFromSmiles("N[C@@H](C)C(=O)O"), Chem.MolFromSmiles("N[C@@H](C)C(=O)O")),
        "C3_trans_alkene": (Chem.MolFromSmiles("C/C=C/C"), Chem.MolFromSmiles("C/C=C/C")),
        "C4_cis_alkene": (Chem.MolFromSmiles("C/C=C\\C"), Chem.MolFromSmiles("C/C=C\\C")),
        "D1_adamantane": (Chem.MolFromSmiles("C1C2CC3CC1CC(C2)C3"), Chem.MolFromSmiles("C1C2CC3CC1CC(C2)C3")),
    }

    t0 = time.perf_counter()
    ptrs_strict = [mol_to_vf3_ptr(m, "strict") for m in rdkit_mols]
    arr_strict = (ctypes.c_void_p * num_mols)(*ptrs_strict)
    t_conv_strict_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ptrs_relaxed = [mol_to_vf3_ptr(m, "relaxed") for m in rdkit_mols]
    arr_relaxed = (ctypes.c_void_p * num_mols)(*ptrs_relaxed)
    t_conv_relaxed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Tiempo conversión DB (5.000 mols) -> Estricto: {t_conv_strict_ms:.2f} ms | Relajado: {t_conv_relaxed_ms:.2f} ms\n")

    rows = []
    res_buf = np.zeros(num_mols, dtype=np.int32)

    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = {mol_ids[i] for i in range(num_mols) if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}

        # 1. MODO PURO (VF3 estricto sin post-procesamiento)
        q_ptr_s = mol_to_vf3_ptr(q_graph, "strict")
        lib.batch_match_vf3(q_ptr_s, arr_strict, num_mols, res_buf)  # warm-up
        pure_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.batch_match_vf3(q_ptr_s, arr_strict, num_mols, res_buf)
            pure_times.append((time.perf_counter() - t0) * 1000.0)
        t_pure_ms = float(np.median(pure_times))
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}
        lib.free_graph(q_ptr_s)

        # 2. MODO HÍBRIDO (Paso 1: Filtro relajado VF3 + Paso 2: Refinamiento RDKit)
        q_ptr_r = mol_to_vf3_ptr(q_graph, "relaxed")
        lib.batch_match_vf3(q_ptr_r, arr_relaxed, num_mols, res_buf)  # warm-up
        filter_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.batch_match_vf3(q_ptr_r, arr_relaxed, num_mols, res_buf)
            filter_times.append((time.perf_counter() - t0) * 1000.0)
        t_filter_ms = float(np.median(filter_times))

        candidate_indices = [i for i in range(num_mols) if res_buf[i] == 1]

        ref_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            final_ids = {mol_ids[i] for i in candidate_indices if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}
            ref_times.append((time.perf_counter() - t0) * 1000.0)
        t_ref_ms = float(np.median(ref_times))
        lib.free_graph(q_ptr_r)

        rows.append({
            "Query": q_name,
            "GT_hits": len(gt_ids),
            "Pure_Hits": len(strict_hits),
            "Pure_FP": len(strict_hits - gt_ids),
            "Pure_FN": len(gt_ids - strict_hits),
            "Filter_Cand": len(candidate_indices),
            "Hybrid_Hits": len(final_ids),
            "Hybrid_FP": len(final_ids - gt_ids),
            "Hybrid_FN": len(gt_ids - final_ids),
            "T_Pure_ms": round(t_pure_ms, 3),
            "T_Filter_ms": round(t_filter_ms, 3),
            "T_Refine_ms": round(t_ref_ms, 3),
            "T_Hybrid_ms": round(t_filter_ms + t_ref_ms, 3),
        })

    for p in ptrs_strict: lib.free_graph(p)
    for p in ptrs_relaxed: lib.free_graph(p)

    df = pd.DataFrame(rows)
    df.to_csv("results/vf3_benchmark_nci5k.csv", index=False)
    print(df.to_string(index=False))
