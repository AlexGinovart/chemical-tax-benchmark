import ctypes
import time
import numpy as np
from bench_utils import load_dataset, get_standard_queries, save_and_print_results

lib = ctypes.CDLL("./engines/libsigmo_bench.so")
lib.create_sigmo_context.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32),
    np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32),
    np.ctypeslib.ndpointer(np.int32)
]
lib.create_sigmo_context.restype = ctypes.c_void_p
lib.free_sigmo_context.argtypes = [ctypes.c_void_p]
lib.batch_match_sigmo.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int, np.ctypeslib.ndpointer(np.int32),
    ctypes.c_int, np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32),
    np.ctypeslib.ndpointer(np.int32)
]

ATOM_MAP = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7}

def encode_node_label(atom, mode):
    z = atom.GetAtomicNum()
    if z == 0:
        return 15
    base = ATOM_MAP.get(z, 7)
    if mode == "relaxed":
        return base
    has_unsat = any(b.GetIsAromatic() or int(b.GetBondType()) >= 2 for b in atom.GetBonds())
    return base + (8 if has_unsat else 0)

def mol_to_arrays(mol, mode):
    n = mol.GetNumAtoms()
    nl = np.array([encode_node_label(a, mode) for a in mol.GetAtoms()], dtype=np.int32)
    src = [b.GetBeginAtomIdx() for b in mol.GetBonds()]
    dst = [b.GetEndAtomIdx() for b in mol.GetBonds()]
    m = len(src)
    es = np.array(src, dtype=np.int32) if m > 0 else np.zeros(1, dtype=np.int32)
    ed = np.array(dst, dtype=np.int32) if m > 0 else np.zeros(1, dtype=np.int32)
    return n, nl, m, es, ed

def build_batch_context(mols, mode):
    nc, ec, all_nl, all_es, all_ed = [], [], [], [], []
    for mol in mols:
        nc.append(mol.GetNumAtoms())
        all_nl.extend([encode_node_label(a, mode) for a in mol.GetAtoms()])
        bonds = list(mol.GetBonds())
        ec.append(len(bonds))
        for b in bonds:
            all_es.append(b.GetBeginAtomIdx())
            all_ed.append(b.GetEndAtomIdx())
    return lib.create_sigmo_context(
        len(mols),
        np.array(nc, dtype=np.int32),
        np.array(all_nl, dtype=np.int32),
        np.array(ec, dtype=np.int32),
        np.array(all_es, dtype=np.int32),
        np.array(all_ed, dtype=np.int32)
    )

def measure_batch(ctx, qn, qnl, qm, qes, qed, res_buf, runs=10):
    lib.batch_match_sigmo(ctx, qn, qnl, qm, qes, qed, res_buf)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        lib.batch_match_sigmo(ctx, qn, qnl, qm, qes, qed, res_buf)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))

if __name__ == "__main__":
    mol_ids, rdkit_mols = load_dataset()
    num_mols = len(rdkit_mols)
    queries = get_standard_queries()

    t0 = time.perf_counter()
    ctx_strict = build_batch_context(rdkit_mols, "strict")
    t_conv_strict = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ctx_relaxed = build_batch_context(rdkit_mols, "relaxed")
    t_conv_relaxed = (time.perf_counter() - t0) * 1000.0
    print(f"Tiempo conversión DB SIGMo -> Estricto: {t_conv_strict:.2f} ms | Relajado: {t_conv_relaxed:.2f} ms\n")

    rows = []
    res_buf = np.zeros(num_mols, dtype=np.int32)

    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = {mol_ids[i] for i in range(num_mols) if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}

        qn, qnl, qm, qes, qed = mol_to_arrays(q_graph, "strict")
        t_pure = measure_batch(ctx_strict, qn, qnl, qm, qes, qed, res_buf)
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}

        qn, qnl, qm, qes, qed = mol_to_arrays(q_graph, "relaxed")
        t_filter = measure_batch(ctx_relaxed, qn, qnl, qm, qes, qed, res_buf)
        cands = [i for i in range(num_mols) if res_buf[i] == 1]

        ref_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            final_ids = {mol_ids[i] for i in cands if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}
            ref_times.append((time.perf_counter() - t0) * 1000.0)
        t_ref = float(np.median(ref_times))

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

    lib.free_sigmo_context(ctx_strict)
    lib.free_sigmo_context(ctx_relaxed)
    save_and_print_results(rows, "results/sigmo_benchmark_nci5k.csv")
