"""Acquire the preregistered final panel. This program does not parse data or labels."""
from shared import WORK, ROOT, save, sys, Path
import time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(ROOT/"src/mrs"))
import sources

PANEL = ['AustraliaRainfall_disc','BIDMC32HR_disc','CrowdSourced','FordChallenge',
         'NewsHeadlineSentiment_disc','Tiselac','USCActivity','STEW','PhonemeSpectra']


def obtain():
    catalog = sources.catalogue()
    sources.CACHE = WORK/"holdout"
    sources.CACHE.mkdir(exist_ok=True)
    def grab(d):
        r = sources.fetch(catalog[d])
        if r is None:
            print("unavailable",d,flush=True)
        time.sleep(1)
        return r
    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(grab,[d+'_'+s+'.ts' for d in PANEL for s in ('TRAIN','TEST')]))
    save('20/holdout_files',[r for r in records if r])
    if None in records:
        raise RuntimeError("check availability")


if __name__=='__main__':
    obtain()
