import time
import pickle
import urllib.request
from pathlib import Path
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

OUT_PKL = Path("data/processed/zinc250k_mols.pkl")
RAW_SMI = Path("data/raw/zinc250k.smi")

# Tranches oficiales de ZINC (UCSF docking.org) - espacio drug-like estándar
HOST = "files." + "docking." + "org"
TRANCHES = [
    "BA/BAAA.smi", "BA/BAAB.smi", "BB/BBAA.smi", "BB/BBAB.smi",
    "BC/BCAA.smi", "BC/BCAB.smi", "BD/BDAA.smi", "BD/BDAB.smi",
    "CA/CAAA.smi", "CA/CAAB.smi", "CB/CBAA.smi", "CB/CBAB.smi",
    "CC/CCAA.smi", "CC/CCAB.smi", "CD/CDAA.smi", "CD/CDAB.smi",
    "DA/DAAA.smi", "DA/DAAB.smi", "DB/DBAA.smi", "DB/DBAB.smi",
]

if not RAW_SMI.exists():
    print("Descargando tranches drug-like desde ZINC oficial...", flush=True)
    collected = []
    for tr in TRANCHES:
        url = f"https://{HOST}/2D/{tr}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            lines = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore").splitlines()
            for line in lines[1:]:
                parts = line.split()
                if parts:
                    collected.append(parts[0])
            print(f"  + {tr}: acumulado = {len(collected)} SMILES", flush=True)
            if len(collected) >= 260000:
                break
        except Exception as e:
            print(f"  ! Aviso en {tr}: {e}", flush=True)
    with open(RAW_SMI, "w") as f:
        for smi in collected[:260000]:
            f.write(smi + "\n")

print("Parseando y asignando estereoquímica a 250.000 moléculas de ZINC...", flush=True)
t0 = time.perf_counter()
mols = []
with open(RAW_SMI) as f:
    for idx, line in enumerate(f):
        smi = line.strip()
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            mols.append((len(mols), mol))
            if len(mols) % 50000 == 0:
                print(f"  ... {len(mols)} moléculas válidas ({time.perf_counter() - t0:.1f} s)", flush=True)
            if len(mols) == 250000:
                break

with open(OUT_PKL, "wb") as f:
    pickle.dump(mols, f)
print(f"Listo: {len(mols)} moléculas de ZINC guardadas en {OUT_PKL} ({time.perf_counter() - t0:.1f} s)")
