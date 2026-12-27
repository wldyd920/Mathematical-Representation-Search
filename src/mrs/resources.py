"""Measure the current process resident set over one call, not a global machine peak."""
import os
import threading
import time
import psutil


class Memory:
    def __init__(self,period=.01):
        self.period=period

    def tick(self):
        self.peak=max(self.peak,self.process.memory_info().rss)

    def loop(self):
        while not self.stop.wait(self.period):
            self.tick()

    def __enter__(self):
        self.process=psutil.Process(os.getpid())
        self.start=self.peak=self.process.memory_info().rss
        self.stop=threading.Event()
        self.t=threading.Thread(target=self.loop,daemon=True)
        self.t.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.t.join()
        self.tick()
        self.sampled_mib=self.peak/2**20
        self.increment_mib=(self.peak-self.start)/2**20
        self.start_mib=self.start/2**20
        lifetime=getattr(self.process.memory_info(),'peak_wset',None)
        self.process_mib=lifetime/2**20 if lifetime else None
