import gzip
import re
import urllib.request
from pathlib import Path

host = "ftp." + "ebi." + "ac.uk"
base_url = f"https://{host}/pub/databases/chembl/ChEMBLdb/latest/"
raw_dir = Path("data/raw")
out_sdf = Path("data/processed/chembl100k.sdf")

print("Buscando última versión de ChEMBL SDF en:", base_url)
html = urllib.request.urlopen(base_url).read().decode("utf-8", errors="ignore")
matches = re.findall(r'href="(chembl_\d+\.sdf\.gz)"', html)
if not matches:
    raise RuntimeError("No se encontró chembl_XX.sdf.gz en el directorio del EBI")

filename = sorted(set(matches))[-1]
raw_file = raw_dir / filename

if not raw_file.exists():
    print(f"Descargando {filename} (puede tardar 1-2 minutos según conexión)...")
    urllib.request.urlretrieve(base_url + filename, raw_file)
else:
    print(f"Usando archivo ya descargado: {raw_file}")

print("Extrayendo las primeras 100.000 moléculas completas en", out_sdf)
count = 0
with gzip.open(raw_file, "rt", errors="ignore") as fin, open(out_sdf, "w") as fout:
    for line in fin:
        fout.write(line)
        if line.strip() == "$$$$":
            count += 1
            if count % 25000 == 0:
                print(f"  ... {count} moléculas extraídas", flush=True)
            if count == 100000:
                break

print(f"Listo: {count} moléculas guardadas en {out_sdf}")
