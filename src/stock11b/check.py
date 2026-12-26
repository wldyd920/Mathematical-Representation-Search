"""Read-only consistency checks, independent of network access and cached quotes."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parents[2]/'results/stock11b'
def table(name):return pd.read_csv(OUT/(name+'.csv'))
def check():
    s=table('summary')
    splits=table('stocks_splits')
    assert len(splits)==176 and splits.symbol.nunique()==88
    a=splits.query('used==1')
    assert all(a.last_train_target<=a.first_origin) and all(a.first_origin<a.first_target)
    assert a.groupby('year').size().to_dict()=={2015:85,2016:87}
    cnt=table('daily_hits')
    assets=table('tickers')
    assert cnt.date.is_unique and cnt.date.is_monotonic_increasing
    assert len(cnt)==504 and len(assets)==87 and cnt.n.sum()==assets.n.sum()==a.test.sum()==43158
    assert cnt.B11.sum()==21954 and cnt.up.sum()==21763
    assert len(table('sources'))==90
    for r in s.itertuples():
        np.testing.assert_allclose(r.accuracy,100*(r.correct_up+r.correct_non_up)/r.observations)
        if r.dataset!='stocks':continue
        rows=cnt if r.scope=='all' else cnt[cnt.date.str.startswith(r.scope)]
        assert rows.n.sum()==r.observations
        np.testing.assert_allclose(r.accuracy,100*rows[r.method].sum()/rows.n.sum())
        if r.scope=='all':
            np.testing.assert_allclose(r.accuracy,np.average(assets[r.method],weights=assets.n))
    for row in table('paired').itertuples():
        t=s[(s.dataset==row.dataset)&(s.scope=='all')].set_index('method')
        np.testing.assert_allclose(row.delta,t.loc['B11','accuracy']-t.loc[row.baseline,'accuracy'],atol=1e-7)
    print('Passed: 90 source records, 504 dates, 87 eligible stocks, 43158 forecasts, summaries and deltas.')
if __name__=='__main__':check()
