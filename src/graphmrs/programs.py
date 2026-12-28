"""The same typed instructions build the embedding graph, executable plan and formula."""
from dataclasses import dataclass
from itertools import combinations
from collections import Counter
import numpy as np
from shared import seedof

VIEWS=('raw','norm','diff','spectrum')
MAPS=('flatten','interval','cov','random_conv')
HEADS=('linear','rbf','tree','boost')
JOINS=('single','stack','interaction')


@dataclass(frozen=True,order=True)
class Program:
    a:int
    b:int
    join:int
    head:int
    def __post_init__(self):
        if not(0<=self.a<16 and 0<=self.head<4 and
               ((self.b==-1 and self.join==0) or
                (self.a<self.b<16 and self.join in (1,2)))):
            raise ValueError("duplicate, invalid or unordered graph")
    @property
    def code(self):
        return f'{self.a:02}.{self.b:02}.{self.join}.{self.head}'
    @classmethod
    def read(cls,code):
        return cls(*map(int,code.split('.')))
    @property
    def paths(self):
        return [self.a] if self.b<0 else [self.a,self.b]
    def instructions(self):
        # Each value appears once. Shared preprocessors retain their SSA index.
        rows=[('x',(),None)]
        views={}
        outputs=[]
        for i in self.paths:
            v,m=divmod(i,4)
            if v not in views:
                views[v]=len(rows)
                rows.append((VIEWS[v],(0,),v))
            rows.append((MAPS[m],(views[v],),i))
            rows.append(('scale',(len(rows)-1,),i))
            outputs.append(len(rows)-1)
        if self.join:
            if self.join==2:
                rows.append(('product',tuple(outputs),None))
                outputs.append(len(rows)-1)
            rows.append(('stack',tuple(outputs),None))
        rows.append((HEADS[self.head],(len(rows)-1,),self.head))
        return rows
    def formula(self):
        operands=[]
        for op,args,_ in self.instructions():
            operands.append('X' if op=='x' else op+'('+','.join(operands[i] for i in args)+')')
        return operands[-1]
    def graph(self):
        from graph import Graph
        g=Graph()
        for op,args,key in self.instructions():
            # Measured costs, task identity and observed performance are never fed in.
            info=(int(op in ('scale','random_conv',*HEADS)),int(op in HEADS),
                  int(op in ('norm','spectrum','cov','product','tree','rbf','boost')),
                  int(op in MAPS),int(op in VIEWS),int(op=='random_conv'))
            g.add(op,args,info,ordered=op=='stack')
        return g
    def features(self):
        counts=Counter(op for op,_,_ in self.instructions())
        return np.array([counts[k] for k in (*VIEWS,*MAPS,'product','stack',*HEADS)]
                        +[int(k in self.paths) for k in range(16)],dtype=np.float32)
    def descriptor(self):
        return dict(program=self.code,first=self.a,second=self.b,merge=JOINS[self.join],
                    classifier=HEADS[self.head],formula=self.formula(),
                    nodes=len(self.instructions()))


def all_programs():
    singles=[Program(i,-1,0,h) for i in range(16) for h in range(4)]
    doubles=[Program(i,j,q,h) for i,j in combinations(range(16),2) for q in (1,2)
             for h in range(4)]
    return singles+doubles


def panels():
    # Balanced coverage for pairwise composition. Hold out both versions of
    # any test pair from all training examples.
    singles=all_programs()[:64]
    base=((0,3),(1,10),(2,11),(4,13),(5,6),(7,8),(9,14),(12,15))
    unknown=((0,10),(2,7),(4,15),(9,13))
    def double(pairs):
        return [Program(a,b,1+i%2,h) for i,(a,b) in enumerate(pairs) for h in range(4)]
    return singles+double(base),double(unknown)


if __name__=="__main__":
    from shared import save
    a,b=panels()
    allp=all_programs()
    assert len(set(allp))==1024 and len(a)==96 and len(b)==16 and set(a).isdisjoint(b)
    assert len(set(p.formula() for p in allp))==len(allp)
    for p in allp:
        assert Program.read(p.code)==p
        p.graph().encode()
    save('22/grammar',[dict(**p.descriptor(),role='train' if p in a else
        'unseen' if p in b else 'generative') for p in allp])
