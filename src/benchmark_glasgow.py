import ctypes
import time
import numpy as np
from bench_utils import load_dataset, get_standard_queries, save_and_print_results

lib = ctypes.CDLL("./engines/libglasgow_bench.so")
lib.create_graph.argtypes = [
    ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32),
    ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32),
    np.ctypeslib.ndpointer(dtype=np.int32), np.ctypeslib.ndpointer(dtype=np.int32)
]
lib.create_graph.restype = ctypes.c_void_p
lib.free_graph.argtypes = [ctypes.c_void_p]
lib.batch_match_glasgow.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32)
]

def mol_to_glasgow_ptr(mol, mode="relaxed"):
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
    mol_ids, rdkit_mols = load_dataset()
    num_mols = len(rdkit_mols)
    queries = get_standard_queries()

    t0 = time.perf_counter()
    ptrs_strict = [mol_to_glasgow_ptr(m, "strict") for m in rdkit_mols]
    arr_strict = (ctypes.c_void_p * num_mols)(*ptrs_strict)
    t_conv_strict_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ptrs_relaxed = [mol_to_glasgow_ptr(m, "relaxed") for m in rdkit_mols]
    arr_relaxed = (ctypes.c_void_p * num_mols)(*ptrs_relaxed)
    t_conv_relaxed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Tiempo conversión DB Glasgow (5.000 mols) -> Estricto: {t_conv_strict_ms:.2f} ms | Relajado: {t_conv_relaxed_ms:.2f} ms\n")

    rows = []
    res_buf = np.zeros(num_mols, dtype=np.int32)

    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = {mol_ids[i] for i in range(num_mols) if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}

        # 1. MODO PURO (Glasgow estricto sin post-procesamiento)
        q_ptr_s = mol_to_glasgow_ptr(q_graph, "strict")
        lib.batch_match_glasgow(q_ptr_s, arr_strict, num_mols, res_buf)  # warm-up
        pure_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.batch_match_glasgow(q_ptr_s, arr_strict, num_mols, res_buf)
            pure_times.append((time.perf_counter() - t0) * 1000.0)
        t_pure_ms = float(np.median(pure_times))
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}
        lib.free_graph(q_ptr_s)

        # 2. MODO HÍBRIDO (Paso 1: Filtro relajado Glasgow + Paso 2: Refinamiento RDKit)
        q_ptr_r = mol_to_glasgow_ptr(q_graph, "relaxed")
        lib.batch_match_glasgow(q_ptr_r, arr_relaxed, num_mols, res_buf)  # warm-up
        filter_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.batch_match_glasgow(q_ptr_r, arr_relaxed, num_mols, res_buf)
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

    save_and_print_results(rows, "results/glasgow_benchmark_nci5k.csv")
