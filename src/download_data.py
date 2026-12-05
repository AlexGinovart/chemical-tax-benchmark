import gzip
import urllib.request

host = "ftp." + "ncbi." + "nlm." + "nih.gov"
url = f"https://{host}/pubchem/Compound_3D/01_conf_per_cmpd/SDF/00000001_00025000.sdf.gz"
raw_file = "data/raw/NIH_3D_sample.sdf.gz"
out_file = "data/processed/nci5k_3d.sdf"

print("Conectando a:", url)
urllib.request.urlretrieve(url, raw_file)

print("Extrayendo las primeras 5.000 moléculas...")
count = 0
with gzip.open(raw_file, "rt", errors="ignore") as fin, open(out_file, "w") as fout:
    for line in fin:
        fout.write(line)
        if line.strip() == "$$$$":
            count += 1
            if count == 5000:
                break

print(f"Listo: {count} moléculas guardadas en {out_file}")
