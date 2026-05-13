from os import path
from enum import Enum
import pickle
import pytz
import numpy as np

class Adaptor(object):

    cachePath = path.dirname(path.realpath(__file__))  # Default cache path is the file's directory 

    kCacheSuffix = '.chains'
    kDeltaCutoff = 0.0001
    kInvalidIndex = 1024

    class Instrument(object):
        kMidnight = 0
        kUTC = pytz.utc  

        def __init__(self, symbol, quantum, venue=None, referenceTime=kMidnight, timezone=kUTC):
            self.symbol = symbol,
            self.quantum = quantum  # Ticksize; smallest difference between underlying prices 
            self.venue = venue
            # Time taken for close prices as referenced by the options each day:
            self.referenceTime = referenceTime  
            self.timezone = timezone  # Timezone for the referenceTime


    class Chain(object):
        def __init__(self, maturity):
            self.maturity = maturity
            self.spot = np.nan
            self.calls = None
            self.puts = None

    class IndexType(Enum):
        STRIKE = 0
        BID = 1
        ASK = 2

    @staticmethod
    def index(type: IndexType):
        return Adaptor.kInvalidIndex

    def __init__(self, instr, zdte, maturities, cachePath=None, cacheName=None):
        self.instrument = instr
        self.cachePath = cachePath if cachePath is not None else Adaptor.cachePath
        self.cacheName = (cacheName if cacheName is not None else 
                          instr.symbol + '.' + str(len(maturities)) + '.' + zdte.strftime("%Y%m%d")) + Adaptor.kCacheSuffix
        # Check if we've memoized this configuration before
        cache = path.join(self.cachePath, self.cacheName)
        if path.exists(cache):
            with open(cache, "rb") as f:
                self.chains = pickle.load(f) 
        else:
            self.chains = [Adaptor.Chain((tenorx - zdte).days) for tenorx in maturities]

    def get(self):
        return self.chains
    
    def cache(self):
        with open(path.join(self.cachePath, self.cacheName), "wb") as f:
            pickle.dump(self.chains, f)
    
    
class Cached(Adaptor):
    """ Thin Adaptor facade for already-cached data """

    def __init__(self, cachePath, cacheName):
        self.cachePath = cachePath
        self.cacheName = cacheName
