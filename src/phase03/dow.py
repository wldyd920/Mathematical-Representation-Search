"""Check observable fields, label arithmetic and calendar boundaries. No trading."""
from data import np, pd, CACHE, ZipFile, save

ROLES = {
    "key":["stock","date","quarter"],
    "this_week_close":["open","high","low","close","volume","percent_change_price",
                       "previous_weeks_volume","percent_change_volume_over_last_wk"],
    "future":["next_weeks_open","next_weeks_close"],
    "target":["percent_change_next_weeks_price"],
    "unknown_release":["days_to_next_dividend","percent_return_next_dividend"]
}


def audit():
    with ZipFile(CACHE/"dow.zip") as z:
        d = pd.read_csv(z.open("dow_jones_index.data"))
    columns = [name for group in ROLES.values() for name in group]
    assert sorted(columns)==sorted(d.columns)
    d["date"] = pd.to_datetime(d.date,format="%m/%d/%Y")
    d = d.sort_values(["stock","date"])
    assert not d.duplicated(["stock","date"]).any()
    for field in ("open","close","next_weeks_open","next_weeks_close"):
        d[field] = d[field].str.removeprefix("$").astype(float)
    fields = [dict(field=f,role=r,allow=int(r=="this_week_close"),missing=d[f].isna().sum())
              for r,group in ROLES.items() for f in group]
    nxt = d.groupby("stock").shift(-1)
    q1,q2 = d.quarter==1,d.quarter==2
    start = d.date[q2].min()
    known = nxt.date.notna()
    assert d.groupby("stock").size().eq(d.date.nunique()).all()
    train = q1 & known & (nxt.date<start)
    purge = q1 & ~train
    assert nxt.date[train].max()<start and not (train&q2).any()
    supplied = d.percent_change_next_weeks_price
    rebuild = 100*(d.next_weeks_close/d.next_weeks_open-1)
    rows = dict(rows=len(d),stocks=d.stock.nunique(),weeks=d.date.nunique(),
                start=str(d.date.min().date()),end=str(d.date.max().date()),q1=q1.sum(),q2=q2.sum(),
                last_input=str(d.date[train].max().date()),last_target=str(nxt.date[train].max().date()),
                test_start=str(start.date()),purged=purge.sum(),train=train.sum(),
                can_verify_next=known.sum(),unverified_q2=(q2&~known).sum(),
                open_mismatch=(known&(nxt.open!=d.next_weeks_open)).sum(),
                close_mismatch=(known&(nxt.close!=d.next_weeks_close)).sum(),
                target_sign_matches=(np.sign(supplied)==np.sign(rebuild)).sum(),
                target_max_abs_pp=abs(supplied-rebuild).max(),
                target_mae_pp=abs(supplied-rebuild).mean())
    save("stock_audit",[rows])
    save("stock_fields",fields)
    print(rows)


if __name__=="__main__":
    audit()
