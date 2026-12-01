#!/usr/bin/env python3
from pathlib import Path
import urllib.request

OUT = Path("results/assets")
OUT.mkdir(parents=True, exist_ok=True)

files = {
    "signatures.gmt": "https://bimsbstatic.mdc-berlin.de/akalin/Ikarus/part_1/out/signatures.gmt",
    "core_model.joblib": "https://bimsbstatic.mdc-berlin.de/akalin/Ikarus/part_1/out/core_model.joblib",
}

for name, url in files.items():
    dst = OUT / name
    if dst.exists():
        print("exists:", dst)
        continue
    print("downloading:", url)
    urllib.request.urlretrieve(url=url, filename=str(dst))
    print("saved:", dst)