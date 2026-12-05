import ctypes
import time
import numpy as np
from bench_utils import load_dataset, get_standard_queries, save_and_print_results

lib = ctypes.CDLL("./engines/libwhitehouse_bench.so")
lib.create_wh_graph.argtypes = [
    ctypes.c_int, np.ctypeslib.ndpointer(np.int32),
    ctypes.c_int, np.ctypeslib.ndpointer(np.int32),
    np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32)
]
lib.create_wh_graph.restype = ctypes.c_void_p
lib.free_wh_graph.argtypes = [ctypes.c_void_p]
lib.batch_match_whitehouse.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int, np.ctypeslib.ndpointer(np.int32)
]

ATOM_MAP = {6: 1, 7: 2, 8: 3, 16: 4, 15: 5, 9: 6, 17: 7, 35: 8, 53: 9}

def mol_to_wh_ptr(mol, mode="relaxed"):
    n = mol.GetNumAtoms()
    # Mapear número atómico a índice compacto 0..31 (0 si es comodín SMARTS)
    nl = np.array([0 if a.GetAtomicNum() == 0 else ATOM_MAP.get(a.GetAtomicNum(), 10) for a in mol.GetAtoms()], dtype=np.int32)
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
    return lib.create_wh_graph(n, nl, m, es, ed, el_arr)

if __name__ == "__main__":
    mol_ids, rdkit_mols = load_dataset()
    num_mols = len(rdkit_mols)
    queries = get_standard_queries()

    t0 = time.perf_counter()
    ptrs_strict = [mol_to_wh_ptr(m, "strict") for m in rdkit_mols]
    arr_strict = (ctypes.c_void_p * num_mols)(*ptrs_strict)
    t_conv_strict = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ptrs_relaxed = [mol_to_wh_ptr(m, "relaxed") for m in rdkit_mols]
    arr_relaxed = (ctypes.c_void_p * num_mols)(*ptrs_relaxed)
    t_conv_relaxed = (time.perf_counter() - t0) * 1000.0

    print(f"Tiempo conversión DB Whitehouse (5.000 mols) -> Estricto: {t_conv_strict:.2f} ms | Relajado: {t_conv_relaxed:.2f} ms\n")

    rows = []
    res_buf = np.zeros(num_mols, dtype=np.int32)

    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = {mol_ids[i] for i in range(num_mols) if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}

        # 1. MODO PURO (Estricto sin RDKit)
        q_ptr_s = mol_to_wh_ptr(q_graph, "strict")
        lib.batch_match_whitehouse(q_ptr_s, arr_strict, num_mols, res_buf)
        pure_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.batch_match_whitehouse(q_ptr_s, arr_strict, num_mols, res_buf)
            pure_times.append((time.perf_counter() - t0) * 1000.0)
        t_pure = float(np.median(pure_times))
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}
        lib.free_wh_graph(q_ptr_s)

        # 2. MODO HÍBRIDO (Filtro relajado + Refinamiento RDKit)
        q_ptr_r = mol_to_wh_ptr(q_graph, "relaxed")
        lib.batch_match_whitehouse(q_ptr_r, arr_relaxed, num_mols, res_buf)
        filter_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.batch_match_whitehouse(q_ptr_r, arr_relaxed, num_mols, res_buf)
            filter_times.append((time.perf_counter() - t0) * 1000.0)
        t_filter = float(np.median(filter_times))

        cands = [i for i in range(num_mols) if res_buf[i] == 1]

        ref_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            final_ids = {mol_ids[i] for i in cands if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}
            ref_times.append((time.perf_counter() - t0) * 1000.0)
        t_ref = float(np.median(ref_times))
        lib.free_wh_graph(q_ptr_r)

        rows.append({
            "Query": q_name,
            "GT_hits": len(gt_ids),
            "Pure_Hits": len(strict_hits),
            "Pure_FP": len(strict_hits - gt_ids),
            "Pure_FN": len(gt_ids - strict_hits),
            "Filter_Cand": len(cands),
            "Hybrid_Hits": len(final_ids),
            "Hybrid_FP": len(final_ids - gt_ids),
            "Hybrid_FN": len(gt_ids - final_ids),
            "T_Pure_ms": round(t_pure, 3),
            "T_Filter_ms": round(t_filter, 3),
            "T_Refine_ms": round(t_ref, 3),
            "T_Hybrid_ms": round(t_filter + t_ref, 3),
        })

    for p in ptrs_strict: lib.free_wh_graph(p)
    for p in ptrs_relaxed: lib.free_wh_graph(p)

    save_and_print_results(rows, "results/whitehouse_benchmark_nci5k.csv")
