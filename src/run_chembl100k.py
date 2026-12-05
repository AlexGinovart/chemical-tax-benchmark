import ctypes
import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from bench_utils import COLUMNS, get_standard_queries

RDLogger.DisableLog('rdApp.*')

SDF_PATH = "data/processed/chembl100k.sdf"
CACHE_PATH = "data/processed/chembl100k_mols.pkl"
RUNS = 10

def load_chembl_100k():
    if Path(CACHE_PATH).exists():
        print(f"Cargando caché {CACHE_PATH}...", flush=True)
        with open(CACHE_PATH, "rb") as f:
            mols = pickle.load(f)
        return [mid for mid, _ in mols], [m for _, m in mols]

    print(f"Parseando y asignando estereoquímica a {SDF_PATH}...", flush=True)
    t0 = time.perf_counter()
    mols = []
    supplier = Chem.SDMolSupplier(SDF_PATH, sanitize=True, removeHs=True)
    for idx, mol in enumerate(supplier):
        if mol is not None:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            mols.append((idx, mol))
            if len(mols) % 25000 == 0:
                print(f"  ... {len(mols)} moléculas cargadas ({time.perf_counter() - t0:.1f} s)", flush=True)

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(mols, f)
    print(f"Caché guardada en {CACHE_PATH} ({len(mols)} válidas en {time.perf_counter() - t0:.1f} s)\n", flush=True)
    return [mid for mid, _ in mols], [m for _, m in mols]

def run_rdkit_baseline(mol_ids, rdkit_mols, queries):
    print("=== [1/5] Ejecutando RDKit Nativo (VF2) en ChEMBL 100k ===", flush=True)
    gt = {}
    rows = []
    for q_name, (_, q_rdkit) in queries.items():
        # Warm-up + 2D
        _ = [m.HasSubstructMatch(q_rdkit, useChirality=False) for m in rdkit_mols]
        t2d = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            hits_2d = [mol_ids[i] for i, m in enumerate(rdkit_mols) if m.HasSubstructMatch(q_rdkit, useChirality=False)]
            t2d.append((time.perf_counter() - t0) * 1000.0)

        # Warm-up + 3D/Chiral
        _ = [m.HasSubstructMatch(q_rdkit, useChirality=True) for m in rdkit_mols]
        t3d = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            hits_3d = [mol_ids[i] for i, m in enumerate(rdkit_mols) if m.HasSubstructMatch(q_rdkit, useChirality=True)]
            t3d.append((time.perf_counter() - t0) * 1000.0)

        gt[q_name] = {"2D_ids": set(hits_2d), "3D_ids": set(hits_3d)}
        rows.append({
            "Query": q_name,
            "2D_median_ms": round(float(np.median(t2d)), 3),
            "2D_p95_ms": round(float(np.percentile(t2d, 95)), 3),
            "2D_hits": len(hits_2d),
            "3D_chiral_median_ms": round(float(np.median(t3d)), 3),
            "3D_chiral_p95_ms": round(float(np.percentile(t3d, 95)), 3),
            "3D_chiral_hits": len(hits_3d),
            "Chiral_diff_hits": len(hits_2d) - len(hits_3d)
        })
        print(f"  {q_name}: 3D={rows[-1]['3D_chiral_median_ms']} ms | Hits={len(hits_3d)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("results/rdkit_native_chembl100k.csv", index=False)
    with open("data/processed/ground_truth_chembl100k.pkl", "wb") as f:
        pickle.dump(gt, f)
    return df, gt

def run_ptr_engine(name, so_path, create_fn, free_fn, match_fn, atom_encoder, mol_ids, rdkit_mols, queries, gt, csv_out):
    print(f"\n=== Ejecutando {name} en ChEMBL 100k ===", flush=True)
    lib = ctypes.CDLL(so_path)
    c_create = getattr(lib, create_fn)
    c_free = getattr(lib, free_fn)
    c_match = getattr(lib, match_fn)

    c_create.argtypes = [
        ctypes.c_int, np.ctypeslib.ndpointer(np.int32),
        ctypes.c_int, np.ctypeslib.ndpointer(np.int32),
        np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32)
    ]
    c_create.restype = ctypes.c_void_p
    c_free.argtypes = [ctypes.c_void_p]
    c_match.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int, np.ctypeslib.ndpointer(np.int32)
    ]

    def build_ptr(mol, mode):
        n = mol.GetNumAtoms()
        nl = np.array([atom_encoder(a) for a in mol.GetAtoms()], dtype=np.int32)
        src = [b.GetBeginAtomIdx() for b in mol.GetBonds()]
        dst = [b.GetEndAtomIdx() for b in mol.GetBonds()]
        el = [int(b.GetBondType()) if mode == "strict" else 1 for b in mol.GetBonds()]
        m = len(src)
        es = np.array(src, dtype=np.int32) if m else np.zeros(1, dtype=np.int32)
        ed = np.array(dst, dtype=np.int32) if m else np.zeros(1, dtype=np.int32)
        el_a = np.array(el, dtype=np.int32) if m else np.zeros(1, dtype=np.int32)
        return c_create(n, nl, m, es, ed, el_a)

    num_mols = len(rdkit_mols)
    t0 = time.perf_counter()
    ptrs_s = [build_ptr(m, "strict") for m in rdkit_mols]
    arr_s = (ctypes.c_void_p * num_mols)(*ptrs_s)
    t_conv_s = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ptrs_r = [build_ptr(m, "relaxed") for m in rdkit_mols]
    arr_r = (ctypes.c_void_p * num_mols)(*ptrs_r)
    t_conv_r = (time.perf_counter() - t0) * 1000.0
    print(f"  Conversión DB ({num_mols} mols) -> Estricto: {t_conv_s:.1f} ms | Relajado: {t_conv_r:.1f} ms", flush=True)

    rows = []
    res_buf = np.zeros(num_mols, dtype=np.int32)

    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = gt[q_name]["3D_ids"]

        # Puro
        qp_s = build_ptr(q_graph, "strict")
        c_match(qp_s, arr_s, num_mols, res_buf)
        t_p = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            c_match(qp_s, arr_s, num_mols, res_buf)
            t_p.append((time.perf_counter() - t0) * 1000.0)
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}
        c_free(qp_s)

        # Híbrido
        qp_r = build_ptr(q_graph, "relaxed")
        c_match(qp_r, arr_r, num_mols, res_buf)
        t_f = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            c_match(qp_r, arr_r, num_mols, res_buf)
            t_f.append((time.perf_counter() - t0) * 1000.0)
        cands = [i for i in range(num_mols) if res_buf[i] == 1]

        t_ref = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            final_ids = {mol_ids[i] for i in cands if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}
            t_ref.append((time.perf_counter() - t0) * 1000.0)
        c_free(qp_r)

        t_pure_ms = round(float(np.median(t_p)), 3)
        t_filt_ms = round(float(np.median(t_f)), 3)
        t_ref_ms = round(float(np.median(t_ref)), 3)

        rows.append({
            "Query": q_name, "GT_hits": len(gt_ids),
            "Pure_Hits": len(strict_hits), "Pure_FP": len(strict_hits - gt_ids), "Pure_FN": len(gt_ids - strict_hits),
            "Filter_Cand": len(cands), "Hybrid_Hits": len(final_ids),
            "Hybrid_FP": len(final_ids - gt_ids), "Hybrid_FN": len(gt_ids - final_ids),
            "T_Pure_ms": t_pure_ms, "T_Filter_ms": t_filt_ms,
            "T_Refine_ms": t_ref_ms, "T_Hybrid_ms": round(t_filt_ms + t_ref_ms, 3),
        })
        print(f"  {q_name}: Hybrid={rows[-1]['T_Hybrid_ms']} ms (Filt={t_filt_ms}, Ref={t_ref_ms}) | Hits={len(final_ids)}/{len(gt_ids)}", flush=True)

    for p in ptrs_s: c_free(p)
    for p in ptrs_r: c_free(p)

    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(csv_out, index=False)
    return df

def run_sigmo_chembl(mol_ids, rdkit_mols, queries, gt):
    print("\n=== Ejecutando SIGMo en ChEMBL 100k ===", flush=True)
    lib = ctypes.CDLL("./engines/libsigmo_bench.so")
    lib.create_sigmo_context.argtypes = [
        ctypes.c_int, np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32),
        np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32)
    ]
    lib.create_sigmo_context.restype = ctypes.c_void_p
    lib.free_sigmo_context.argtypes = [ctypes.c_void_p]
    lib.batch_match_sigmo.argtypes = [
        ctypes.c_void_p, ctypes.c_int, np.ctypeslib.ndpointer(np.int32),
        ctypes.c_int, np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32), np.ctypeslib.ndpointer(np.int32)
    ]

    ATOM_MAP = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7}
    def enc(atom, mode):
        z = atom.GetAtomicNum()
        if z == 0: return 15
        base = ATOM_MAP.get(z, 7)
        if mode == "relaxed": return base
        has_unsat = any(b.GetIsAromatic() or int(b.GetBondType()) >= 2 for b in atom.GetBonds())
        return base + (8 if has_unsat else 0)

    def build_ctx(mode):
        nc, ec, all_nl, all_es, all_ed = [], [], [], [], []
        for mol in rdkit_mols:
            nc.append(mol.GetNumAtoms())
            all_nl.extend([enc(a, mode) for a in mol.GetAtoms()])
            bonds = list(mol.GetBonds())
            ec.append(len(bonds))
            for b in bonds:
                all_es.append(b.GetBeginAtomIdx())
                all_ed.append(b.GetEndAtomIdx())
        return lib.create_sigmo_context(
            len(rdkit_mols), np.array(nc, np.int32), np.array(all_nl, np.int32),
            np.array(ec, np.int32), np.array(all_es, np.int32), np.array(all_ed, np.int32)
        )

    t0 = time.perf_counter()
    ctx_s = build_ctx("strict")
    t_cs = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    ctx_r = build_ctx("relaxed")
    t_cr = (time.perf_counter() - t0) * 1000.0
    print(f"  Conversión + Firmas DB -> Estricto: {t_cs:.1f} ms | Relajado: {t_cr:.1f} ms", flush=True)

    num_mols = len(rdkit_mols)
    res_buf = np.zeros(num_mols, dtype=np.int32)
    rows = []

    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = gt[q_name]["3D_ids"]
        qn = q_graph.GetNumAtoms()
        qes = np.array([b.GetBeginAtomIdx() for b in q_graph.GetBonds()], dtype=np.int32) if q_graph.GetNumBonds() else np.zeros(1, np.int32)

        qed = np.array([b.GetEndAtomIdx() for b in q_graph.GetBonds()], dtype=np.int32) if q_graph.GetNumBonds() else np.zeros(1, np.int32)
        qm = q_graph.GetNumBonds()

        qnl_s = np.array([enc(a, "strict") for a in q_graph.GetAtoms()], dtype=np.int32)
        lib.batch_match_sigmo(ctx_s, qn, qnl_s, qm, qes, qed, res_buf)
        t_p = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            lib.batch_match_sigmo(ctx_s, qn, qnl_s, qm, qes, qed, res_buf)
            t_p.append((time.perf_counter() - t0) * 1000.0)
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}

        qnl_r = np.array([enc(a, "relaxed") for a in q_graph.GetAtoms()], dtype=np.int32)
        lib.batch_match_sigmo(ctx_r, qn, qnl_r, qm, qes, qed, res_buf)
        t_f = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            lib.batch_match_sigmo(ctx_r, qn, qnl_r, qm, qes, qed, res_buf)
            t_f.append((time.perf_counter() - t0) * 1000.0)
        cands = [i for i in range(num_mols) if res_buf[i] == 1]

        t_ref = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            final_ids = {mol_ids[i] for i in cands if rdkit_mols[i].HasSubstructMatch(q_rdkit, useChirality=True)}
            t_ref.append((time.perf_counter() - t0) * 1000.0)

        t_pure_ms = round(float(np.median(t_p)), 3)
        t_filt_ms = round(float(np.median(t_f)), 3)
        t_ref_ms = round(float(np.median(t_ref)), 3)

        rows.append({
            "Query": q_name, "GT_hits": len(gt_ids),
            "Pure_Hits": len(strict_hits), "Pure_FP": len(strict_hits - gt_ids), "Pure_FN": len(gt_ids - strict_hits),
            "Filter_Cand": len(cands), "Hybrid_Hits": len(final_ids),
            "Hybrid_FP": len(final_ids - gt_ids), "Hybrid_FN": len(gt_ids - final_ids),
            "T_Pure_ms": t_pure_ms, "T_Filter_ms": t_filt_ms,
            "T_Refine_ms": t_ref_ms, "T_Hybrid_ms": round(t_filt_ms + t_ref_ms, 3),
        })
        print(f"  {q_name}: Hybrid={rows[-1]['T_Hybrid_ms']} ms (Filt={t_filt_ms}, Ref={t_ref_ms}) | Hits={len(final_ids)}/{len(gt_ids)}", flush=True)

    lib.free_sigmo_context(ctx_s)
    lib.free_sigmo_context(ctx_r)
    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv("results/sigmo_benchmark_chembl100k.csv", index=False)
    return df

if __name__ == "__main__":
    mol_ids, rdkit_mols = load_chembl_100k()
    queries = get_standard_queries()

    if Path("results/rdkit_native_chembl100k.csv").exists() and Path("data/processed/ground_truth_chembl100k.pkl").exists():
        print("=== [1/5] Cargando RDKit Nativo ya guardado ===", flush=True)
        rdkit_df = pd.read_csv("results/rdkit_native_chembl100k.csv")
        with open("data/processed/ground_truth_chembl100k.pkl", "rb") as f: gt = pickle.load(f)
    else:
        rdkit_df, gt = run_rdkit_baseline(mol_ids, rdkit_mols, queries)

    wh_map = {6: 1, 7: 2, 8: 3, 16: 4, 15: 5, 9: 6, 17: 7, 35: 8, 53: 9}
    wh_df = run_ptr_engine(
        "[2/5] Whitehouse", "./engines/libwhitehouse_bench.so",
        "create_wh_graph", "free_wh_graph", "batch_match_whitehouse",
        lambda a: 0 if a.GetAtomicNum() == 0 else wh_map.get(a.GetAtomicNum(), 10),
        mol_ids, rdkit_mols, queries, gt, "results/whitehouse_benchmark_chembl100k.csv"
    )

    vf3_df = run_ptr_engine(
        "[3/5] VF3", "./engines/libvf3_bench.so",
        "create_graph", "free_graph", "batch_match_vf3",
        lambda a: a.GetAtomicNum(),
        mol_ids, rdkit_mols, queries, gt, "results/vf3_benchmark_chembl100k.csv"
    )

    sigmo_df = run_sigmo_chembl(mol_ids, rdkit_mols, queries, gt)

    glasgow_df = run_ptr_engine(
        "[5/5] Glasgow", "./engines/libglasgow_bench.so",
        "create_graph", "free_graph", "batch_match_glasgow",
        lambda a: a.GetAtomicNum(),
        mol_ids, rdkit_mols, queries, gt, "results/glasgow_benchmark_chembl100k.csv"
    )

    valid = rdkit_df["Query"] != "B3_smarts_hetero_ring"
    engines = {"VF3": vf3_df, "Glasgow": glasgow_df, "SIGMo": sigmo_df, "Whitehouse": wh_df}
    summary = [{
        "Engine": "RDKit (VF2 nativo)", "Pure_FP_tot": 0, "Pure_FN_tot": 0,
        "Hybrid_FP_tot": 0, "Hybrid_FN_tot": 0,
        "Median_Pure_ms": round(float(rdkit_df.loc[valid, "2D_median_ms"].median()), 2),
        "Median_Hybrid_ms": round(float(rdkit_df.loc[valid, "3D_chiral_median_ms"].median()), 2),
        "Median_Speedup": 1.00, "Avg_ChemTax_%": 0.0
    }]
    for name, df in engines.items():
        sub = df[valid]
        rd_sub = rdkit_df[valid]
        speedups = rd_sub["3D_chiral_median_ms"].values / sub["T_Hybrid_ms"].values
        tax = (sub["T_Refine_ms"].values / sub["T_Hybrid_ms"].values) * 100.0
        summary.append({
            "Engine": name,
            "Pure_FP_tot": int(sub["Pure_FP"].sum()), "Pure_FN_tot": int(sub["Pure_FN"].sum()),
            "Hybrid_FP_tot": int(sub["Hybrid_FP"].sum()), "Hybrid_FN_tot": int(sub["Hybrid_FN"].sum()),
            "Median_Pure_ms": round(float(sub["T_Pure_ms"].median()), 2),
            "Median_Hybrid_ms": round(float(sub["T_Hybrid_ms"].median()), 2),
            "Median_Speedup": round(float(np.median(speedups)), 2),
            "Avg_ChemTax_%": round(float(np.mean(tax)), 1)
        })

    sum_df = pd.DataFrame(summary)
    sum_df.to_csv("results/summary_by_engine_chembl100k.csv", index=False)
    print("\n=== RESUMEN EJECUTIVO CH-EMBL 100k ===")
    print(sum_df.to_string(index=False))
