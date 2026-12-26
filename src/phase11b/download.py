import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/"src/phase11"))
from fetch import ROOT,CACHE,MANIFEST,fetch,requests,json,pd,hashlib
import io
from reference import BASE as PUBLISHED
SELECTED=dict(BeetleFly=11185218,BME=11185291,Car=11185322,DistalPhalanxOutlineCorrect=11186597,
              ECG5000=11186692,HouseTwenty=11197555,InsectEPGRegularTrain=11197587,
              LargeKitchenAppliances=11197689,ShapesAll=11198237,SmoothSubspace=11198271,
              UMD=11198362,Yoga=11198408)


def main():
    out=ROOT/"results/phase11b"
    out.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    m=requests.get(MANIFEST,timeout=30)
    m.raise_for_status()
    upstream={v["key"]:v for v in map(json.loads,m.text.splitlines())}
    files=[(f"{k}_{part}.ts",f"https://zenodo.org/records/{rid}/files/{k}_{part}.ts")
           for k,rid in SELECTED.items() for part in ("TRAIN","TEST")]
    def verify(pair):
        row=fetch(pair)
        assert row,pair
        fn=row["file"]
        assert "md5:"+hashlib.md5((CACHE/fn).read_bytes()).hexdigest()==upstream[fn]["checksum"]
        print(fn,flush=True)
        return row
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(verify,files))
    if (out/"sources.csv").exists():
        assert rows==pd.read_csv(out/"sources.csv").to_dict("records")
    pd.DataFrame(rows).to_csv(out/"sources.csv",index=False,lineterminator="\n")
    results=pd.DataFrame(index=list(SELECTED))
    ref=pd.read_csv(ROOT/"results/phase11/reference_sources.csv").set_index("method")
    for key in ("HC2","MR-Hydra"):
        r=requests.get(PUBLISHED+key+"_accuracy.csv",timeout=30)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==ref.loc[key,"sha256"]
        results[key]=pd.read_csv(io.BytesIO(r.content),index_col=0)["0"]*100
    results.to_csv(out/"published.csv",index_label="dataset",lineterminator="\n")


if __name__=="__main__":
    main()
