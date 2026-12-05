import pickle
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

COLUMNS = [
    "Query", "GT_hits",
    "Pure_Hits", "Pure_FP", "Pure_FN",
    "Filter_Cand", "Hybrid_Hits", "Hybrid_FP", "Hybrid_FN",
    "T_Pure_ms", "T_Filter_ms", "T_Refine_ms", "T_Hybrid_ms"
]

def load_dataset():
    with open("data/processed/nci5k_mols.pkl", "rb") as f:
        mols = pickle.load(f)
    mol_ids = [mid for mid, _ in mols]
    rdkit_mols = [m for _, m in mols]
    return mol_ids, rdkit_mols

def get_standard_queries():
    q_kekule_raw = Chem.MolFromSmiles("C1=CC=C2NC=CC2=C1", sanitize=False)
    q_kekule_raw.UpdatePropertyCache(strict=False)
    q_kekule_rdkit = Chem.MolFromSmiles("C1=CC=C2NC=CC2=C1")

    return {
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

def save_and_print_results(rows, csv_path):
    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))
