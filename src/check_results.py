"""Read-only consistency checks for the stored MRS development and independent tests."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]/"results"


def get(k,name):
    return pd.read_csv(ROOT/("phase"+k)/(name+".csv"))


def verify():
    tasks=set(get("05","data").dataset)
    assert len(tasks)==35
    assert len(get("05","trials"))==2520
    assert len(get("06","replay"))==245
    assert len(get("07","trials"))==1260
    assert len(get("08","trials"))==1575
    assert len(get("09","matching"))==210
    dev=get("10","performance")
    assert dev.reload_max_abs.max()<=1e-6 and len(dev)==105
    group1=get("11","performance")
    group2=get("11b","results")
    assert len(group1)==96 and len(group2)==12
    one,two=set(group1.dataset),set(group2.dataset)
    assert not (tasks&one or tasks&two or one&two)
    for frame in (dev,group1):
        assert not frame.duplicated(["dataset","method"]).any()
        for c in ("accuracy","nll","brier"):
            assert np.isfinite(frame[c]).all()
        assert frame.accuracy.between(0,100).all()
        assert not frame.groupby("dataset").group.nunique().gt(1).any()
    for stage,frame in (("10",dev),("11",group1)):
        rec=frame.groupby(["method","group"]).accuracy.mean().groupby("method").mean()
        archived=get(stage,"macro").set_index("method").accuracy
        np.testing.assert_allclose(rec,archived.reindex(rec.index),atol=1.e-6)
    for k in ("gp","multi","single","permuted","raw"):
        correct=group2[k]*group2.test/100
        np.testing.assert_allclose(correct,np.round(correct),atol=1.e-5)
        assert abs(get("11b","summary").set_index("reference").loc[k,"accuracy"]-group2[k].mean())<1.e-6
    assert (group2.single_width==group2.multi_width).all()
    s=get("11","stock").set_index("method")
    weekly=get("11","weekly").drop(columns=["date"])
    assert len(weekly)==13
    np.testing.assert_allclose(s.loc[weekly.columns,"accuracy"],weekly.mean(),atol=1.e-6)
    print("35 development and 12 + 12 fresh named datasets. Counts and aggregates verified.")


if __name__=="__main__":
    verify()
