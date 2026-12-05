import re, gzip, time, signal, urllib.request
from pathlib import Path
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HOST = "ftp." + "ncbi." + "nlm." + "nih." + "gov"
BASE_URL = f"https://{HOST}/pubchem/Compound_3D/01_conf_per_cmpd/SDF/"
RAW_DIR = Path("data/raw/pubchem3d")
PROC_DIR = Path("data/processed")

class MolTimeout(Exception): pass
def _h(s, f): raise MolTimeout()
signal.signal(signal.SIGALRM, _h)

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
                    if not buf: break
                    out.write(buf)
            return True
        except Exception as e:
            if dest.exists(): dest.unlink()
            time.sleep(2)
    return False

file_ptr = 60  # Continuar tras los archivos usados en chunks 0-3
for c_idx in (4, 5):
    out_sdf = PROC_DIR / f"pubchem1m_chunk{c_idx}.sdf"
    if out_sdf.exists():
        print(f"[OK] {out_sdf} ya existe.")
        continue
    print(f"Generando {out_sdf} (300.000 mols)...", flush=True)
    count = 0
    with open(out_sdf, "w") as fout:
        while count < 300000 and file_ptr < len(all_files):
            fname = all_files[file_ptr]
            file_ptr += 1
            local_gz = RAW_DIR / fname
            if not local_gz.exists():
                print(f"  Descargando {fname}...", flush=True)
                if not download_chunked(BASE_URL + fname, local_gz): continue
            try:
                with gzip.open(local_gz, "rt", errors="ignore") as f:
                    block = []
                    for line in f:
                        block.append(line)
                        if line.strip() == "$$$$":
                            sdf_txt = "".join(block)
                            block = []
                            signal.alarm(1)
                            try:
                                mol = Chem.MolFromMolBlock(sdf_txt, sanitize=False, removeHs=False)
                                if mol is not None and mol.GetNumHeavyAtoms() <= 80:
                                    fout.write(sdf_txt)
                                    count += 1
                                    if count % 50000 == 0:
                                        print(f"  ... chunk{c_idx}: {count}/300000", flush=True)
                            except Exception:
                                pass
                            finally:
                                signal.alarm(0)
                            if count == 300000: break
            except Exception:
                pass
