"""Restore NB201 cells for representation diagnostics, not image SOTA."""
from shared import WORK, OUT, np, pd, digest, shafile, save, table, get_file, json
from itertools import product
import duckdb

VERSION="eebe421f27dba59c7d90c4a8f4549a9c7911cf40"
URL="https://huggingface.co/datasets/synetune/blackbox-repository/resolve/"+VERSION+"/nasbench201/"
FILES = {
    "configspace.json":"e9bb3b81d3ce5f43cc3af94a87008e4a43165f30f35eeaf7e7a3c4e8a9746499",
    "metadata.json":"55c4d7a1373667fe9fdd5279aaaa02caf091cead02171ac764f9431d08aea1ec",
    "fidelities_values.npy":"760535e400328d8878da181116b7113636d38aba52d1afc31d9ada32a9744da2",
    "hyperparameters.parquet":"a8aae6358f5b453a394e68fe2e7109e1b2df8fd506855f61129d5eafd1a6f5fe",
    "objectives_evaluations.npy":"fec481424ae347b365c97813c957958fa0bb52a7df1d071dc6927867db5e3272"
}
OPS = {"none":"z","skip_connect":"s","nor_conv_1x1":"a","nor_conv_3x3":"b","avg_pool_3x3":"p"}
EDGES=((0,1),(0,2),(1,2),(0,3),(1,3),(2,3))
PATHS=((3,),(0,4),(1,5),(0,2,5))


def path_key(code):
    # A conservative grouping key for splits, not functional equivalence.
    words = [''.join(code[i] for i in path) for path in PATHS]
    return '|'.join(sorted('x'+w.replace('s','') for w in words if 'z' not in w)) or 'dead'


def cell(code):
    # The order is input edge index within the receiving node, then node number.
    rev = {v:k for k,v in OPS.items()}
    return '+'.join('|'+'|'.join(rev[c]+'~'+str(a) for c,(a,b) in zip(code,EDGES) if b==v)+'|'
                    for v in (1,2,3))


def parse(s):
    edges=[]
    for target,part in enumerate(s.split('+'),1):
        for e in part.strip('|').split('|'):
            op,source=e.split('~')
            edges.append((int(source),target,op))
    assert [t[:2] for t in edges]==list(EDGES)
    return ''.join(OPS[e[2]] for e in edges)


def restore():
    f=get_file("hyperparameters.parquet",URL+"hyperparameters.parquet",FILES["hyperparameters.parquet"])
    a=duckdb.sql("SELECT * FROM read_parquet(?)",params=[str(f)]).df()
    assert list(a)==['hp_x'+str(i) for i in range(6)]
    codes=[''.join(OPS[c] for c in row) for row in a.to_numpy()]
    assert len(codes)==15625 and set(codes)==set(map(''.join,product(OPS.values(),repeat=6)))
    assert all(parse(cell(c))==c for c in codes)
    graph=pd.DataFrame(dict(cell_id=range(len(codes)),code=codes,path_group=list(map(path_key,codes))))
    print('cells',len(graph),'path groups',graph.path_group.nunique(),'inactive',sum(graph.path_group=='dead'))
    save("20/cells",graph)
    return graph


def main():
    graph=restore()
    for name,sha in FILES.items():
        get_file(name,URL+name,sha)
    assert np.all(np.load(WORK/'fidelities_values.npy',allow_pickle=False)==np.arange(1,201))
    md=json.loads((WORK/'metadata.json').read_text())
    assert md["objectives_names"]==["metric_"+s for s in (
        "valid_error","train_error","runtime","elapsed_time","latency","flops","params")]
    scores=np.load(WORK/'objectives_evaluations.npy',mmap_mode='r',allow_pickle=False)
    assert scores.shape==(3,15625,3,200,7)
    assert md["task_names"]==['cifar10','cifar100','ImageNet16-120']
    diag=[]
    for t,name in enumerate(md["task_names"]):
        a=np.asarray(scores[t,:,:,199,:],dtype=np.float64)
        assert np.isfinite(a).all() and np.all((a[:,:,0]>=0)&(a[:,:,0]<=1))
        assert (a[:,:,3:]>=0).all()
        assert np.all(np.ptp(a[:,:,5:],axis=1)==0)
        avg=a.mean(1)
        # Never feed costs or observed performance into the pure graph predictor.
        graph[name]=100*(1-avg[:,0])
        graph[name+'_elapsed']=avg[:,3]
        graph[name+'_params']=avg[:,6]
        graph[name+'_flops']=avg[:,5]
        diag.append(dict(task=name,cells=len(a),distinct=graph.path_group.nunique(),
                         nonfinite=int((~np.isfinite(a)).sum()),roundtrip=len(graph),
                         duplicate_seed_scores=int((np.ptp(a[:,:,0],axis=1)==0).sum()),
                         target='public_ori-test',epoch=200))
        # Independent evidence against row permutation from known convolution costs.
        ops=graph.code.str.count('a')+9*graph.code.str.count('b')
        assert np.corrcoef(ops,avg[:,6])[0,1]>.995
    save("20/cell_checks",diag)
    # Performance table stays in cache under the upstream terms.
    graph.to_csv(WORK/'cells_measured.csv',index=False,float_format='%.12g',lineterminator='\n')
    print(diag)


if __name__=='__main__':
    import sys
    if "--graphs" in sys.argv:
        restore()
    else:
        main()
