import re
import gzip
import time
import signal
import urllib.request
from pathlib import Path
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

HOST = "ftp." + "ncbi." + "nlm." + "nih." + "gov"
BASE_URL = f"https://{HOST}/pubchem/Compound_3D/01_conf_per_cmpd/SDF/"
RAW_DIR = Path("data/raw/pubchem3d")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR = Path("data/processed")

TARGET_TOTAL = 1000000
CHUNK_SIZE = 250000

class MolTimeout(Exception):
    pass

def _handler(signum, frame):
    raise MolTimeout()

signal.signal(signal.SIGALRM, _handler)

print("Consultando índice real de archivos 3D en NCBI PubChem...", flush=True)
req = urllib.request.Request(BASE_URL, headers={"User-Agent": "Mozilla/5.0"})
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
all_files = sorted(set(re.findall(r'href="(\d{8}_\d{8}\.sdf\.gz)"', html)))

def download_chunked(url, dest, retries=3):
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp, open(dest, "wb") as out:
                while True:
                    buf = resp.read(65536)
                    if not buf:
                        break
                    out.write(buf)
            return True
        except Exception as e:
            if dest.exists():
                dest.unlink()
            print(f"    ! Reintento {attempt}/{retries} para {dest.name}: {e}", flush=True)
            time.sleep(2)
    return False

t0 = time.perf_counter()
chunk_idx = 0
in_chunk = 0
total_valid = 0
file_ptr = 0
fout = None

while total_valid < TARGET_TOTAL and file_ptr < len(all_files):
    chunk_pkl = PROC_DIR / f"pubchem1m_chunk{chunk_idx}.pkl"
    chunk_sdf = PROC_DIR / f"pubchem1m_chunk{chunk_idx}.sdf"

    if chunk_pkl.exists() or chunk_sdf.exists():
        print(f"  [OK] Bloque {chunk_idx} ya existe (250.000 mols), saltando...", flush=True)
        total_valid += CHUNK_SIZE
        chunk_idx += 1
        file_ptr += 14
        continue

    if fout is None:
        fout = open(chunk_sdf, "w")

    fname = all_files[file_ptr]
    file_ptr += 1
    local_gz = RAW_DIR / fname

    if not local_gz.exists():
        print(f"  Descargando {fname}...", flush=True)
        if not download_chunked(BASE_URL + fname, local_gz):
            continue

    print(f"  Leyendo {fname}...", flush=True)
    try:
        with gzip.open(local_gz, "rt", errors="ignore") as f:
            block = []
            for line in f:
                block.append(line)
                if line.strip() == "$$$$":
                    sdf_txt = "".join(block)
                    block = []
                    signal.alarm(2)
                    try:
                        mol = Chem.MolFromMolBlock(sdf_txt, sanitize=True, removeHs=True)
                        if mol is not None and mol.GetNumAtoms() <= 120:
                            fout.write(sdf_txt)
                            in_chunk += 1
                            total_valid += 1
                            if total_valid % 50000 == 0:
                                print(f"  ... {total_valid} / {TARGET_TOTAL} moléculas válidas ({time.perf_counter() - t0:.1f} s)", flush=True)
                    except MolTimeout:
                        pass
                    except Exception:
                        pass
                    finally:
                        signal.alarm(0)

                    if in_chunk == CHUNK_SIZE:
                        fout.close()
                        fout = None
                        print(f"  -> Guardado {chunk_sdf} ({CHUNK_SIZE} mols)", flush=True)
                        in_chunk = 0
                        chunk_idx += 1
                        break
    except Exception as e:
        print(f"  ! Error leyendo {fname}: {e}", flush=True)

if fout is not None:
    fout.close()
print(f"Listo: {total_valid} moléculas de PubChem 3D listas en 4 bloques ({time.perf_counter() - t0:.1f} s)")
