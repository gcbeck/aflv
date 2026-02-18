from datetime import date, timedelta
from datetime import datetime as dt
from os import path, strerror
import numpy as np
import csv
import errno
import pickle
import warnings

class Adaptor(object):

    cachePath = path.dirname(path.realpath(__file__))  # Default cache path is the file's directory 

    kCacheSuffix = '.chains'
    kDeltaCutoff = 0.0001

    class Chain(object):
        def __init__(self, maturity):
            self.maturity = maturity
            self.spot = np.nan
            self.calls = None
            self.puts = None

    def __init__(self, symbol, zdte, maturities, cachePath=None, cacheName=None):
        self.cachePath = cachePath if cachePath is not None else Adaptor.cachePath
        self.cacheName = (cacheName if cacheName is not None else 
                          symbol + '.' + str(len(maturities)) + '.' + zdte.strftime("%Y%m%d")) + Adaptor.kCacheSuffix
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
    

class Dx(Adaptor):

    kDxSymStub = 'SYM'
    kDxDateStub = 'YYYYMMDD'
    kDxFilePattern = kDxSymStub + '_eod_' + kDxDateStub + '.txt'
    kDxExpireDateCol = '[EXPIRE_DATE]'
    kDxStrikeCol = '[STRIKE]'
    kDxSpotCol = '[UNDERLYING_LAST]'
    kDxCallBidCol, kDxCallAskCol , kDxPutBidCol , kDxPutAskCol  = '[C_BID]', '[C_ASK]',  '[P_BID]', '[P_ASK]' 
    kDxCallDeltaCol, kDxPutDeltaCol = '[C_DELTA]', '[P_DELTA]'

    kMaxStrikes = 2048  # Allocated Put/Call Array Length for each Chain
    kCacheStrikeIx, kCacheCallBidIx, kCacheCallAskIx, kCachePutBidIx, kCachePutAskIx, kCacheN = 0, 1, 2, 3, 4, 5

    def __init__(self, symbol, zdte, maturities, cachePath=None, cacheName=None):
        super().__init__(symbol, zdte, maturities, cachePath, cacheName)

        # Check if we have previously-memoized data already loaded
        if not np.isnan(self.chains[0].spot):
            return

        dataPath = path.join(self.cachePath, 
                             Dx.kDxFilePattern.replace(Dx.kDxSymStub, symbol).replace(Dx.kDxDateStub, zdte.strftime("%Y%m%d")))
        if not path.exists(dataPath):
            raise FileNotFoundError(errno.ENOENT, strerror(errno.ENOENT), dataPath)
        
        with open(dataPath, mode='r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=',')
            header = [s.strip() for s in next(reader)]

            try:
                expireDateIx = header.index(Dx.kDxExpireDateCol)
                strikeIx = header.index(Dx.kDxStrikeCol)
                spotIx = header.index(Dx.kDxSpotCol)
                callBidIx, callAskIx = header.index(Dx.kDxCallBidCol), header.index(Dx.kDxCallAskCol) 
                putBidIx, putAskIx = header.index(Dx.kDxPutBidCol), header.index(Dx.kDxPutAskCol) 
                callDeltaIx, putDeltaIx = header.index(Dx.kDxCallDeltaCol), header.index(Dx.kDxPutDeltaCol) 
            except ValueError:
                raise ValueError(f"'{Dx.kDxExpireDateCol}'/'{Dx.kDxStrikeCol}'/'{Dx.kDxSpotCol}' Not Found in the Header of File {dataPath}.")
            
            tIx, cIx = 0, 0
            tx = maturities[tIx].strftime("%Y-%m-%d")  # The maturities list must be in ascending order
            chain = np.empty([Dx.kMaxStrikes, Dx.kCacheN])
            for row in reader:
                expireDate = row[expireDateIx].strip()
                if expireDate > tx:
                    if cIx > 0:
                        # Copy 'chain' over into maturity-indexed class
                        self.chains[tIx].calls = chain[:cIx, [Dx.kCacheStrikeIx, Dx.kCacheCallBidIx, Dx.kCacheCallAskIx]]
                        self.chains[tIx].puts = chain[:cIx, [Dx.kCacheStrikeIx, Dx.kCachePutBidIx, Dx.kCachePutAskIx]]
                    else:
                        warnings.warn(f"No Chain Found for Date {tx} in File {dataPath}")
                    tIx += 1
                    cIx = 0
                    if tIx == len(maturities):
                        break
                    tx = maturities[tIx].strftime("%Y-%m-%d") 
                if expireDate == tx:
                    if cIx == 0:
                        self.chains[tIx].spot = float(row[spotIx])
                    callDelta, putDelta = float(row[callDeltaIx]), float(row[putDeltaIx])
                    if ((Adaptor.kDeltaCutoff < callDelta < 1 - Adaptor.kDeltaCutoff) or 
                        (-1 + Adaptor.kDeltaCutoff < putDelta < -Adaptor.kDeltaCutoff)) :
                        chain[cIx, :] = float(row[strikeIx, callBidIx, callAskIx, putBidIx, putAskIx])
                        cIx += 1
            # Just in case we were caching the last chain in the file:
            if cIx > 0:
                self.chains[tIx].calls = chain[:cIx, [Dx.kCacheStrikeIx, Dx.kCacheCallBidIx, Dx.kCacheCallAskIx]]
                self.chains[tIx].puts = chain[:cIx, [Dx.kCacheStrikeIx, Dx.kCachePutBidIx, Dx.kCachePutAskIx]]

        super().cache()


def main():
    dtFmt =  '%Y%m%d'
    sym = 'spx'
    zdte = '20231215'
    maturities = ['20231218', '20231220', '20231222', '20231226']

    dx = Dx(sym, dt.strptime(zdte, dtFmt).date(), [dt.strptime(dtx, dtFmt).date() for dtx in maturities], 
                   cachePath=path.join(path.dirname(path.realpath(__file__)), path.pardir, 'dat'),
                   cacheName=sym + '.MWF.DAILY.5.' + zdte)
    

if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
