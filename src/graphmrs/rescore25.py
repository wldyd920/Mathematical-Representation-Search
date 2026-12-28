"""Independent label decoding and duplicate sensitivity from both halves of the .ts files."""
from collections import Counter,defaultdict
import hashlib
import numpy as np
from shared import WORK,OUT,pd,save,table,shafile
from verify25 import all_locked
from archive20 import PANEL


def direct(d,split):
    p=WORK/'holdout'/(d+'_'+split+'.ts')
    assert shafile(p)==table('25/'+d+('/train' if split=='TRAIN' else '/query')).raw_sha.item()
    data=False
    keys,targets=[],[]
    with p.open(encoding='latin1',newline='') as raw:
        for line in raw:
            line=line.rstrip('\r\n')
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            if not data:
                if line.strip().lower()=='@data':
                    data=True
                continue
            row,separ,value=line.rpartition(':')
            if not separ or not value.strip():
                raise ValueError("missing class field")
            keys.append(hashlib.sha256(row.encode('latin1')).digest())
            targets.append(value.strip().lower())
    assert data and len(keys)>0
    with np.load(WORK/'panel25'/(d+'_'+split+'.npz'),allow_pickle=False) as st:
        x=st['x']
        assert len(x)==len(targets)
        if split=='TEST':
            assert not len(st['y'])
    # Both halves of a dataset have the same projected shape. Normalize signed zeros.
    def identifier(a):
        return hashlib.blake2b(np.where(a==0,np.float32(0),a).astype('<f4').tobytes(),
                               digest_size=24).digest()
    return keys,targets,[identifier(a) for a in x]


def run():
    all_locked()
    rows,checks=[],[]
    official=table('25/metrics')
    for d in PANEL:
        train_raw,train_labels,tr=direct(d,'TRAIN')
        test_raw,test_labels,te=direct(d,'TEST')
        pos={y:i for i,y in enumerate(sorted(set(train_labels)))}
        y=np.array([pos[s] for s in test_labels])
        train_classes=defaultdict(set)
        for key,s in zip(tr,train_labels):
            train_classes[key].add(pos[s])
        raw=set(train_raw)
        raw_hit=np.array([k in raw for k in test_raw])
        hit=np.array([k in train_classes for k in te])
        assert (raw_hit<=hit).all()
        per=Counter(te)
        conflict=[int(k in train_classes and c not in train_classes[k]) for k,c in zip(te,y)]
        multi=[int(k in train_classes and len(train_classes[k])>1) for k in te]
        w=np.array([1./per[h] for h in te])
        assert np.isclose(w.sum(),len(per))
        root=OUT/'25'/d
        pred=pd.read_csv(root/'predictions.csv.gz')
        if d==PANEL[0]:
            pred['D_full']=pd.read_csv(root/'full.csv.gz').D_full
        classes=np.unique(y)
        ref=table('25/overlap')
        row=ref[ref.dataset==d].iloc[0]
        assert row.cross_rows==hit.sum() and row.test_unique==len(per)
        checks.append(dict(dataset=d,byte_exact=raw_hit.sum(),projected=hit.sum(),
                   extra_from_projection=(hit&~raw_hit).sum(),train_label_conflict_groups=sum(
                       len(k)>1 for k in train_classes.values()),test_over_ambiguous_train=sum(multi),
                   unseen_label_on_matched_input=sum(conflict),test_rows=len(y),unique_inputs=len(per)))
        for m in official[official.dataset==d].itertuples():
            ok=y==pred[m.method].to_numpy()
            bal=100*np.mean([ok[y==c].mean() for c in classes])
            assert int(ok.sum())==m.hits and len(y)==m.n and abs(bal-m.balanced)<1.e-7
            assert int(ok[~hit].sum())==m.novel_hits and m.novel_n==sum(~hit)
            rows.append(dict(dataset=d,method=m.method,hits=int(ok.sum()),accuracy=100*ok.mean(),
                 balanced=bal,matched_accuracy=100*ok[hit].mean() if hit.any() else np.nan,
                 unshared_accuracy=100*ok[~hit].mean() if (~hit).any() else np.nan,
                 equal_input_accuracy=100*np.average(ok,weights=w),
                 unshared_equal_input_accuracy=100*np.average(ok[~hit],weights=w[~hit]) if (~hit).any() else np.nan))
        print("independently verified",d,len(y),int(hit.sum()),int(raw_hit.sum()),flush=True)
    assert len(rows)==82
    save('25/rescore',rows)
    save('25/duplication',checks)


if __name__=='__main__':
    run()
