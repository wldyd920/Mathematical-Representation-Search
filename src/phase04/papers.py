"""Fetch public author manuscripts, preserving the exact PDF fingerprint."""
import csv
import hashlib
from pathlib import Path
import re
import urllib.request
import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "tmp/pdfs/mrs04"
OUT = ROOT / "results/phase04"
PAPERS = {
    "swish": ("1710.05941v2", "Searching for Activation Functions"),
    "mish": ("1908.08681v3", "Mish: A Self Regularized Non-Monotonic Activation Function"),
    "glu": ("2002.05202v1", "GLU Variants Improve Transformer"),
    "acon": ("2009.04759v2", "Activate or Not: Learning Customized Activation"),
    "acon_old": ("2009.04759v1", "Activate or Not: Learning Customized Activation"),
    "sat": ("2305.07537v2", "Saturated Non-Monotonic Activation Functions"),
    "gate": ("2405.20768v1", "Expanded Gating Ranges Improve Activation Functions"),
    "linear": ("2305.10721v2", "Revisiting Long-term Time Series Forecasting: An Investigation on Affine Mapping"),
    "norm": ("2603.11869v1", "On the Role of Reversible Instance Normalization")
}


def save(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT / (name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT / (name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def fetch():
    TMP.mkdir(parents=True,exist_ok=True)
    expected = {r["paper"]:r["sha256"] for r in read("papers")} if (OUT/"papers.csv").exists() else {}
    rows = []
    for k,(version,title) in PAPERS.items():
        path = TMP / (k+".pdf")
        link = "https://arxiv.org/pdf/"+version
        if not path.exists():
            for url in dict.fromkeys([link,link.rsplit("v",1)[0]]):
                try:
                    with urllib.request.urlopen(url,timeout=45) as response:
                        data = response.read()
                    if not data.startswith(b"%PDF") or (k in expected and hashlib.sha256(data).hexdigest()!=expected[k]):
                        continue
                    path.write_bytes(data)
                    break
                except OSError:
                    continue
            if not path.exists():
                raise RuntimeError("Missing PDF or changed bytes for "+link)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if k in expected and expected[k]!=digest:
            raise ValueError("Content changed: "+k)
        with pdfplumber.open(path) as doc:
            raw = re.sub(r"\s","",doc.pages[0].extract_text(x_tolerance=1))
            if version not in raw and version not in raw[::-1]:
                raise ValueError("Wrong version: "+k)
            rows.append(dict(paper=k,work=version.split("v")[0],version=version,title=title,
                             pages=len(doc.pages),url=link,sha256=digest))
    if not expected:
        save("papers",rows)
    elif read("papers")!=[{k:str(v) for k,v in row.items()} for row in rows]:
        raise ValueError("Manifest changed")
    print(len(rows),"PDF versions verified")


if __name__=="__main__":
    fetch()
