import gc
import ctypes
import time
import signal
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from bench_utils import COLUMNS, get_standard_queries

RDLogger.DisableLog('rdApp.*')

RUNS = 10
BATCH_SIZE = 100000
TARGET_TOTAL = 1000000
CHUNK_DIR = Path("results/pubchem1m_100k_batches")
CHUNK_DIR.mkdir(parents=True, exist_ok=True)

class _MolTimeout(Exception): pass
def _alarm_handler(signum, frame): raise _MolTimeout()
signal.signal(signal.SIGALRM, _alarm_handler)

def stream_pubchem_batches():
    sdf_files = [Path(f"data/processed/pubchem1m_chunk{i}.sdf") for i in range(6)]
    batch_idx = 0
    total_yielded = 0
    mol_ids, rdkit_mols = [], []

    for sdf_path in sdf_files:
        if not sdf_path.exists():
            continue
        with open(sdf_path, "rb") as f:
            for mol in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
                if total_yielded >= TARGET_TOTAL:
                    break
                if mol is not None and mol.GetNumHeavyAtoms() <= 80:
                    signal.alarm(1)
                    try:
                        Chem.SanitizeMol(mol)
                        mol = Chem.RemoveHs(mol)
                        if len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)) <= 10:
                            Chem.AssignStereochemistryFrom3D(mol)
                            mol_ids.append(total_yielded)
                            rdkit_mols.append(mol)
                            total_yielded += 1
                            if len(rdkit_mols) % 25000 == 0:
                                print(f"  ... bloque {batch_idx}: {len(rdkit_mols)}/{BATCH_SIZE} mols (total {total_yielded}/{TARGET_TOTAL})", flush=True)
                    except Exception:
                        pass
                    finally:
                        signal.alarm(0)

                if len(rdkit_mols) == BATCH_SIZE:
                    yield batch_idx, mol_ids, rdkit_mols
                    batch_idx += 1
                    mol_ids, rdkit_mols = [], []
                    gc.collect()

def run_rdkit_batch(b_idx, mol_ids, rdkit_mols, queries):
    csv_out = CHUNK_DIR / f"b{b_idx}_rdkit.csv"
    gt_out = CHUNK_DIR / f"b{b_idx}_gt.pkl"
    if csv_out.exists() and gt_out.exists():
        print(f"  [1/5] RDKit bloque {b_idx} ya guardado, cargando...", flush=True)
        with open(gt_out, "rb") as f:
            return pd.read_csv(csv_out), pickle.load(f)

    print(f"  [1/5] Ejecutando RDKit Nativo en bloque {b_idx} ({len(rdkit_mols)} mols)...", flush=True)
    gt, rows = {}, []
    for q_name, (_, q_rdkit) in queries.items():
        _ = [m.HasSubstructMatch(q_rdkit, useChirality=False) for m in rdkit_mols]
        t2d = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            hits_2d = [mol_ids[i] for i, m in enumerate(rdkit_mols) if m.HasSubstructMatch(q_rdkit, useChirality=False)]
            t2d.append((time.perf_counter() - t0) * 1000.0)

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
    df = pd.DataFrame(rows)
    df.to_csv(csv_out, index=False)
    with open(gt_out, "wb") as f:
        pickle.dump(gt, f)
    return df, gt

def run_ptr_batch(label, tag, b_idx, so_path, create_fn, free_fn, match_fn, atom_encoder, mol_ids, rdkit_mols, queries, gt):
    csv_out = CHUNK_DIR / f"b{b_idx}_{tag}.csv"
    if csv_out.exists():
        print(f"  {label} bloque {b_idx} ya guardado, saltando...", flush=True)
        return pd.read_csv(csv_out)

    print(f"  {label} ejecutando en bloque {b_idx}...", flush=True)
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
    ptrs_s = [build_ptr(m, "strict") for m in rdkit_mols]
    arr_s = (ctypes.c_void_p * num_mols)(*ptrs_s)
    ptrs_r = [build_ptr(m, "relaxed") for m in rdkit_mols]
    arr_r = (ctypes.c_void_p * num_mols)(*ptrs_r)

    rows = []
    res_buf = np.zeros(num_mols, dtype=np.int32)
    for q_name, (q_graph, q_rdkit) in queries.items():
        gt_ids = gt[q_name]["3D_ids"]
        qp_s = build_ptr(q_graph, "strict")
        c_match(qp_s, arr_s, num_mols, res_buf)
        t_p = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            c_match(qp_s, arr_s, num_mols, res_buf)
            t_p.append((time.perf_counter() - t0) * 1000.0)
        strict_hits = {mol_ids[i] for i in range(num_mols) if res_buf[i] == 1}
        c_free(qp_s)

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

    for p in ptrs_s: c_free(p)
    for p in ptrs_r: c_free(p)
    del ptrs_s, ptrs_r, arr_s, arr_r
    gc.collect()

    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(csv_out, index=False)
    return df

def run_sigmo_batch(b_idx, mol_ids, rdkit_mols, queries, gt):
    csv_out = CHUNK_DIR / f"b{b_idx}_sigmo.csv"
    if csv_out.exists():
        print(f"  [4/5] SIGMo bloque {b_idx} ya guardado, saltando...", flush=True)
        return pd.read_csv(csv_out)

    print(f"  [4/5] SIGMo ejecutando en bloque {b_idx}...", flush=True)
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

    ctx_s = build_ctx("strict")
    ctx_r = build_ctx("relaxed")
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

    lib.free_sigmo_context(ctx_s)
    lib.free_sigmo_context(ctx_r)
    gc.collect()
    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(csv_out, index=False)
    return df

if __name__ == "__main__":
    queries = get_standard_queries()
    wh_map = {6: 1, 7: 2, 8: 3, 16: 4, 15: 5, 9: 6, 17: 7, 35: 8, 53: 9}
    num_batches = TARGET_TOTAL // BATCH_SIZE

    def _batch_done(idx):
        return all((CHUNK_DIR / f"b{idx}_{t}.csv").exists() for t in ("rdkit", "whitehouse", "vf3", "sigmo", "glasgow"))

    for b_idx, mol_ids, rdkit_mols in stream_pubchem_batches():
        if _batch_done(b_idx):
            print(f"=== Bloque {b_idx + 1}/{num_batches} ya completo en disco, saltando ===", flush=True)
            del mol_ids, rdkit_mols
            gc.collect()
            continue
        print(f"\n=== PROCESANDO BLOQUE {b_idx + 1}/{num_batches} ({len(rdkit_mols)} mols) ===", flush=True)
        _, gt = run_rdkit_batch(b_idx, mol_ids, rdkit_mols, queries)

        run_ptr_batch("[2/5] Whitehouse", "whitehouse", b_idx, "./engines/libwhitehouse_bench.so",
                      "create_wh_graph", "free_wh_graph", "batch_match_whitehouse",
                      lambda a: 0 if a.GetAtomicNum() == 0 else wh_map.get(a.GetAtomicNum(), 10),
                      mol_ids, rdkit_mols, queries, gt)

        run_ptr_batch("[3/5] VF3", "vf3", b_idx, "./engines/libvf3_bench.so",
                      "create_graph", "free_graph", "batch_match_vf3",
                      lambda a: a.GetAtomicNum(), mol_ids, rdkit_mols, queries, gt)

        run_sigmo_batch(b_idx, mol_ids, rdkit_mols, queries, gt)

        run_ptr_batch("[5/5] Glasgow", "glasgow", b_idx, "./engines/libglasgow_bench.so",
                      "create_graph", "free_graph", "batch_match_glasgow",
                      lambda a: a.GetAtomicNum(), mol_ids, rdkit_mols, queries, gt)

        del mol_ids, rdkit_mols, gt
        gc.collect()
        print(f"=== Bloque {b_idx + 1}/{num_batches} completado y memoria liberada ===", flush=True)

    rd_dfs = [pd.read_csv(CHUNK_DIR / f"b{i}_rdkit.csv") for i in range(num_batches)]
    rd_tot = rd_dfs.__getitem__(0).copy()
    for col in ["2D_median_ms", "2D_p95_ms", "2D_hits", "3D_chiral_median_ms", "3D_chiral_p95_ms", "3D_chiral_hits", "Chiral_diff_hits"]:
        rd_tot[col] = sum(d[col] for d in rd_dfs).round(3)
    rd_tot.to_csv("results/rdkit_native_pubchem1m.csv", index=False)

    tag_map = {
        "VF3": ("vf3", "results/vf3_benchmark_pubchem1m.csv"),
        "Glasgow": ("glasgow", "results/glasgow_benchmark_pubchem1m.csv"),
        "SIGMo": ("sigmo", "results/sigmo_benchmark_pubchem1m.csv"),
        "Whitehouse": ("whitehouse", "results/whitehouse_benchmark_pubchem1m.csv"),
    }
    eng_totals = {}
    for name, (tag, out_csv) in tag_map.items():
        dfs = [pd.read_csv(CHUNK_DIR / f"b{i}_{tag}.csv") for i in range(num_batches)]
        tot = dfs.__getitem__(0).copy()
        for col in COLUMNS[1:]:
            tot[col] = sum(d[col] for d in dfs).round(3)
        tot.to_csv(out_csv, index=False)
        eng_totals[name] = tot

    valid = rd_tot["Query"] != "B3_smarts_hetero_ring"
    summary = [{
        "Engine": "RDKit (VF2 nativo)", "Pure_FP_tot": 0, "Pure_FN_tot": 0,
        "Hybrid_FP_tot": 0, "Hybrid_FN_tot": 0,
        "Median_Pure_ms": round(float(rd_tot.loc[valid, "2D_median_ms"].median()), 2),
        "Median_Hybrid_ms": round(float(rd_tot.loc[valid, "3D_chiral_median_ms"].median()), 2),
        "Median_Speedup": 1.00, "Avg_ChemTax_%": 0.0
    }]
    for name, df in eng_totals.items():
        sub = df[valid]
        rd_sub = rd_tot[valid]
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
    sum_df.to_csv("results/summary_by_engine_pubchem1m.csv", index=False)
    print("\n=== RESUMEN EJECUTIVO PUBCHEM 1M ===")
    print(sum_df.to_string(index=False))
