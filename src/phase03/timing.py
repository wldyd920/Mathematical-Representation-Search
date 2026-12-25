"""Training-only wall time of three six-candidate rankings. No test projection."""
from followup import follow_folds,leave_one,folds,KINDS,internal,transform,signal,np,save
from time import perf_counter
from itertools import chain


def main():
    rows = []
    for f in chain(folds(),follow_folds()):
        kind = KINDS[f.name]
        def score(method):
            if method=="cv":
                return internal(f,kind)
            ix = np.arange(len(f.y))
            x,_ = f.inputs(ix,ix[:1])
            fn = (lambda a,y:signal(a,y)[0]) if method=="q" else leave_one
            return np.array([fn(a,f.y) for _,a,_ in transform(kind,x,x[:1])])
        methods = ["q","loo","cv"]
        timings = {k:[] for k in methods}
        reference = {k:score(k) for k in methods}
        for i in range(3):
            for k in methods[i:]+methods[:i]:
                start = perf_counter()
                result = score(k)
                timings[k].append(1000*(perf_counter()-start))
                assert np.allclose(reference[k],result)
        rows.append(dict(dataset=f.name,seed=f.seed,kind=kind,
                         **{k+"_ms":np.median(timings[k]) for k in methods}))
    save("timing",rows)
    print(len(rows),"training-only timing checks")


if __name__=="__main__":
    main()
