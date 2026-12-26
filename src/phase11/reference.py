"""Published test accuracies from the original split, not the 30-resample means."""
from fetch import SERIES,ROOT,pd,requests,hashlib
from io import BytesIO
BASE="https://raw.githubusercontent.com/time-series-machine-learning/tsc-bakeoff-2024/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/results/best/"
NAMES=["FreshPRINCE","H-InceptionTime","HC2","MR-Hydra","PF","QUANT","RDST","WEASEL-2"]


def main():
    out=ROOT/"results/phase11"
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    values=pd.DataFrame(index=list(SERIES))
    for key in NAMES:
        url=BASE+key+"_accuracy.csv"
        response=requests.get(url,timeout=30)
        response.raise_for_status()
        binary=response.content
        r=pd.read_csv(BytesIO(binary),index_col=0)["0"]
        assert r.index.is_unique and set(values.index)<=set(r.index),set(values.index)-set(r.index)
        values[key]=100*r.reindex(values.index)
        rows.append(dict(method=key,url=url,sha256=hashlib.sha256(binary).hexdigest(),resample=0))
    assert values.notna().all().all() and values.min().min()>0 and values.max().max()<=100
    values.to_csv(out/"published.csv",index_label="dataset",lineterminator="\n")
    pd.DataFrame(rows).to_csv(out/"reference_sources.csv",index=False,lineterminator="\n")
    print("Published reference files",len(rows))


if __name__=="__main__":
    main()
