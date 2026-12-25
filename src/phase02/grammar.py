"""Closed real grammar for re-expression, graph sharing and semantic retrieval."""
from common import np, write, timing
from functools import lru_cache
from collections import Counter
from itertools import product
import time
import zlib

# (family, frequency, variable) represented explicitly, no eval or string execution.
ATOMS = [("id", 1)]+[(f, k) for f in ("sin","cos","exp4","logquad","tanh") for k in range(1, 6)]
PARTS = {"train": slice(0, 7500), "valid": slice(7500, 8500),
         "id": slice(8500, 9250), "ood": slice(9250, 10000)}


def groups():
    pool = np.array(list(product(range(26), range(26), range(1, 5), range(1, 5), range(1, 5))))
    rng = np.random.default_rng(207)
    known = np.max(pool[:, :2], 1) < 21
    return np.vstack((rng.permutation(pool[known])[:9250], rng.permutation(pool[~known])[:750]))


def trees(row):
    ui, vi, a, b, c = map(int, row)
    u, v = (*ATOMS[ui], 'x'), (*ATOMS[vi], 'y')
    # aU + bV + cUV, U(a+cV)+bV, (b+Uc)V + Ua
    return (('+', ('+', ('*', a, u), ('*', b, v)), ('*', c, ('*', u, v))),
            ('+', ('*', u, ('+', a, ('*', c, v))), ('*', b, v)),
            ('+', ('*', ('+', b, ('*', u, c)), v), ('*', u, a)))


def binary(t):
    return isinstance(t, tuple) and t[0] in ('+', '*')


def walk(t):
    yield t
    if binary(t):
        yield from walk(t[1])
        yield from walk(t[2])


def atom(t, x, y):
    op, k, name = t
    u = k * (x if name == 'x' else y)
    if op == "id": return u
    if op == "exp4": return np.expm1(u/4)
    if op == "logquad": return np.log1p(u*u)
    return getattr(np, op)(u)


def compute(tree, x, y, cache=False):
    def visit(t):
        if not binary(t):
            return t if isinstance(t, int) else atom(t, x, y)
        u, v = visit(t[1]), visit(t[2])
        return u+v if t[0] == '+' else u*v
    if cache:
        visit = lru_cache(None)(visit)
    result = visit(tree)
    if cache:
        visit.cache_clear()
    return result


def normal(t):
    """Polynomial normal form over opaque named atoms. Independent of generator keys."""
    if isinstance(t, int): return {(): t}
    if not binary(t): return {(t,): 1}
    a, b = normal(t[1]), normal(t[2])
    if t[0] == '+': return Counter(a)+Counter(b)
    c = Counter()
    for k, u in a.items():
        for m, v in b.items():
            c[tuple(sorted(k+m))] += u*v
    return c


class EGraph:
    """Restricted equality saturation. Hash-cons children by e-class;
    use commutativity, associativity and distribution via a sum-of-products key."""
    def __init__(self):
        self.classes = {}
        self.nodes = {}

    def register(self, t):
        edge = (t[0], self.register(t[1]), self.register(t[2])) if binary(t) else t
        if edge not in self.nodes:
            nf = tuple(sorted(normal(t).items()))
            self.nodes[edge] = self.classes.setdefault(nf, len(self.classes))
        return self.nodes[edge]


def features(t, d=384):
    """Operation bags, ordered paths, leaf identities and parent-child edges."""
    counts = np.zeros(d, np.float32)
    def token(s, w):
        counts[zlib.crc32(s.encode()) % d] += w

    def tag(k):
        return str(k) if isinstance(k, int) else k[0]

    def visit(k, path):
        name = tag(k)
        token(name, 1)
        token(str(k) if not binary(k) else name, 2)
        token(path+name, .5)
        if binary(k):
            for j in (1, 2):
                token(name+str(j)+tag(k[j]), .7)
                visit(k[j], path+name+str(j))
            if k[0] == '*':
                token('pair'+str(sorted([str(k[1]), str(k[2])])), .45)
    visit(t, "")
    return counts


def numeric(rows, x, y):
    """Analytic output and first/second partials, including the mixed derivative."""
    def parts(idx, v):
        bank = []
        for k in range(26):
            name, w = ATOMS[k]
            b = atom((name, w, 'x'), v, v)
            s = w*v
            if name == "id": d, dd = np.ones_like(v), np.zeros_like(v)
            if name == "sin": d, dd = w*np.cos(s), -w*w*b
            if name == "cos": d, dd = -w*np.sin(s), -w*w*b
            if name == "exp4": d, dd = w*(1+b)/4, w*w*(1+b)/16
            if name == "logquad":
                d, dd = 2*w*s/(1+s*s), 2*w*w*(1-s*s)/(1+s*s)**2
            if name == "tanh": d, dd = w*(1-b*b), -2*w*w*b*(1-b*b)
            bank.append(np.stack([b,d,dd]))
        return np.array(bank)[idx].transpose(1,0,2)
    u, ux, uxx = parts(rows[:, 0], x)
    v, vy, vyy = parts(rows[:, 1], y)
    a, b, c = [rows[:, i:i+1] for i in (2,3,4)]
    return np.stack((a*u+b*v+c*u*v, (a+c*v)*ux, (b+c*u)*vy,
                     (a+c*v)*uxx, (b+c*u)*vyy, c*ux*vy), axis=1)


def check_structure(rows, ts):
    e = EGraph()
    keys = np.array([[e.register(t) for t in trio] for trio in ts])
    assert (keys == keys[:, :1]).all()
    assert len(set(keys.ravel())) == len(rows)
    rng = np.random.default_rng(210)
    x, y = rng.uniform(-1, 1, size=(2, 43))
    truth = numeric(rows, x, y)[:, 0]
    out = []
    for form in range(3):
        subset = [trio[form] for trio in ts]
        visits = [list(walk(t)) for t in subset]
        size = sum(map(len, visits))
        distinct = sum(len(set(u)) for u in visits)
        base = np.array([compute(t,x,y) for t in subset])
        dag = np.array([compute(t,x,y,True) for t in subset])
        assert np.array_equal(dag, base)
        assert np.allclose(truth, base)
        samples = subset[::100]
        for count in (16, 4096):
            xx, yy = rng.uniform(-1, 1, (2, count))
            tm = [timing(lambda: [compute(t,xx,yy,cache) for t in samples], loops=2)
                  for cache in (False, True)]
            out.append(dict(form=form, samples=count, groups=len(rows), node_visits=size,
                            distinct_nodes=distinct, unique_subexpressions=len(e.nodes),
                            equivalence_classes=len(e.classes), bit_mismatches=np.sum(base != dag),
                            max_rewrite_error=np.max(np.abs(base-truth)),
                            tree_ms=1000*tm[0], dag_ms=1000*tm[1], speedup=tm[0]/tm[1]))
    write("structure", out)


if __name__ == "__main__":
    data = groups()
    variants = [trees(row) for row in data]
    check_structure(data, variants)
