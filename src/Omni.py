from Adaptor import Adaptor

from datetime import datetime as dt
from datetime import date, timedelta
from os import path
import requests
from lxml import html
import bisect
import re
import pytz
import numpy as np


class Omni(Adaptor):
    """ NOTE: Deprecated. Omni was the public options data source of choice until around 2021. 
          Unfortunately its support flatlined and the URL is no longer live, but this adaptor may provide
           some utility in future if another vendor arrives who supports lxml indexing in a similar way. """

    kOmniURLPrefix = 'https://omnieq.com/underlyings/'
    kOmniOptionsURL = '/chain/'
    kOmniUnderlyingURL = '/historical/'

    kUHeaderExpected = ['Time', 'Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']
    kOHeaderExpected = ['Symbol', 'Type', 'Strike', 'Last', 'Bid / Size', 'Ask / Size', 'Volume', 'OI', 'IV', 'Delta',
                   'Theta', 'Gamma', 'Vega', 'Rho']
    kPriceSizeRegex = '^([+-]?\d+(?:\.\d*)?|\.\d+) / ([0-9]+)$'
    kSecondsPerDay  = 24 * 60 * 60
    kUFilter = 10 # Max number of quanta to allow between period High & Low before 'Suspect Data' alert

    kOmniStrikeIx, kOmniBidIx,kOmniAskIx = 0, 2, 4

    class Instrument(object):
        def __init__(self, symbol, venue, quantum, referenceTime, timezone):
            self.symbol = symbol,
            self.venue = venue
            self.quantum = quantum  # Smallest difference between underlying prices 
            # Time taken for close prices as referenced by the options each day:
            self.referenceTime = referenceTime  
            self.timezone = timezone  # Timezone for the referenceTime

    class Underlying(object):
        def __init__(self, m, n):
            self.time = np.empty(m, dtype=int)
            self.trade = np.empty([m, n])

    @staticmethod
    def index(type: Adaptor.IndexType):
        return Omni.kOmniStrikeIx if type == Adaptor.IndexType.STRIKE else (
            Omni.kOmniBidIx if type == Adaptor.IndexType.BID else Omni.kOmniAskIx)

    def __init__(self, instr, zdte, maturities, cachePath=None, cacheName=None):
        super().__init__(instr.symbol, zdte, maturities, cachePath, cacheName)

        # Check if we have previously-memoized data already loaded
        if not np.isnan(self.chains[0].spot):
            return
        
        underlyingURL = Omni.kOmniURLPrefix + instr.venue + '/' + instr.symbol + Omni.kOmniUnderlyingURL + \
            zdte.strftime("%Y/%m/%d") + '/start/asc'
        response = requests.get(underlyingURL)
        tree = html.fromstring(response.content)

        header = tree.xpath('//div[@id="data"]/table/thead/tr/th/a/text()')
        if header != Omni.kUHeaderExpected:
            print('WARNING : Expected underlying header ' + str(Omni.kUHeaderExpected) + ' but received ' + str(header))

        # Header: ['Time', 'Open', 'High', 'Low', 'Close', 'Volume', 'VWAP']
        timeIndex = header.index('Time') + 1
        closeIndex = header.index('Close') + 1
        series = tree.xpath('//div[@id="data"]/table/tbody/tr')

        nSeries = len(series)
        underlying = Omni.Underlying(nSeries, len(header)-1)
        for ix, rowx in enumerate(series):
            underlying.time[ix] = int(rowx[timeIndex - 1].text_content())
            for jx, cell in enumerate(rowx[timeIndex:]):
                underlying.trade[ix, jx] = np.nan if not cell.text_content() else float(re.sub('[$%,]', '', cell.text_content()))

        # Find the price at the reference time (usually 4pm EST)
        utcMidnight = (underlying.time[0] // Omni.kSecondsPerDay) * Omni.kSecondsPerDay
        utcOffset = pytz.timezone(instr.timezone).localize(dt.utcfromtimestamp(utcMidnight)).utcoffset().total_seconds()
        referenceEpoch = utcMidnight + instr.referenceTime - utcOffset
        referenceIx = bisect.bisect_left(underlying.time, referenceEpoch) - 1  # Take the close of the last interval before referenceTime
        spot = underlying.trade[referenceIx, closeIndex - 2]  # As closeIndex is set for lxml indexing and we have separated the time col
        # NOTE: Be careful of this spot price after 4pm ET - it may be susceptible to artificial spread widening and not be accurate
        if abs(underlying.trade[referenceIx, header.index('High') - 1] - underlying.trade[referenceIx, header.index('Low') - 1]) > Omni.kUFilter * instr.quantum:
            raise ValueError('Possible Suspect Data: Check Reference Spot Price')
        
        for tIx, tenorx in maturities:
            optionsURL = Omni.kOmniURLPrefix + instr.venue + '/' + instr.symbol + Omni.kOmniOptionsURL + \
                tenorx.strftime("%Y/%m/%d") + Omni.kOmniUnderlyingURL + zdte.strftime("%Y/%m/%d") + '/delta/desc'
            response = requests.get(optionsURL)
            tree = html.fromstring(response.content)

            header = tree.xpath('//table[@id="chains"]/thead/tr/th//text()')
            # Collapse '/' separators
            header = [(x + ' / ' + header[i + 2] if (i < len(header) - 2 and header[i + 1].strip() == '/') else x)
                      for i, x in enumerate(header) if (x.strip() != '/') and (i == 0 or header[i - 1].strip() != '/')]
            if header != Omni.kOHeaderExpected:
                print('WARNING : Expected options data header ' + str(Omni.kOHeaderExpected) + ' but received ' + str(header))
            # Header: ['Symbol', 'Type', 'Strike', 'Last', 'Bid / Size', 'Ask / Size', 'Volume', 'OI', 'IV', 'Delta', 'Theta', 'Gamma', 'Vega', 'Rho']

            typeIndex = header.index('Type') + 1
            deltaIndex = header.index('Delta') + 1
            callQuery = '//table[@id="chains"]/tbody/tr/td[' + str(typeIndex) + \
                        '][. = "CALL"]/parent::node()/td[' + str(deltaIndex) + \
                        '][. > ' + str(Adaptor.kDeltaCutoff) + ' and . < ' + str(1.0 - Adaptor.kDeltaCutoff) + ']/parent::node()'
            calls = tree.xpath(callQuery)

            bidIndex = header.index('Bid / Size') - 2  # We do not need the Symbol or Type Information but must add in
            askIndex = header.index('Ask / Size') - 2  # the bid/ask sizes
            self.chains[tIx].calls = np.empty([len(calls), len(header)])
            for ix, callx in enumerate(calls):
                cx = 0
                for jx, cell in enumerate(callx[2:]):
                    try:
                        if jx == bidIndex or jx == askIndex:
                            self.chains[tIx].calls[ix, cx:cx+2] = np.nan if not cell.text_content() else \
                                re.match(Omni.kPriceSizeRegex, re.sub('[$%,]', '', cell.text_content())).groups()
                            cx += 1
                        else:
                            self.chains[tIx].calls[ix, cx] = np.nan if not cell.text_content() else float(re.sub('[$%,]', '', cell.text_content()))
                        cx += 1
                    except:
                        print('ERROR : [' + str(ix) + ',' + str(jx) + '] : ' + cell.text_content() + ' ... ')

            putQuery = '//table[@id="chains"]/tbody/tr/td[' + str(typeIndex) + \
                    '][. = "PUT"]/parent::node()/td[' + str(deltaIndex) + \
                    '][. > ' + str(-1.0 + Adaptor.kDeltaCutoff) + ' and . < ' + str(-Adaptor.kDeltaCutoff) + ']/parent::node()'
            puts = tree.xpath(putQuery)

            self.chains[tIx].puts = np.empty([len(puts), len(header)])  # We do not need the Symbol or Type Information
            for ix, putx in enumerate(puts):
                cx = 0
                for jx, cell in enumerate(putx[2:]):
                    if jx == bidIndex or jx == askIndex:
                        self.chains[tIx].puts[ix, cx:cx + 2] = np.nan if not cell.text_content() else \
                            re.match(Omni.kPriceSizeRegex, re.sub('[$%,]', '', cell.text_content())).groups()
                        cx += 1
                    else:
                        self.chains[tIx].puts[ix, cx] = np.nan if not cell.text_content() else float(re.sub('[$%,]', '', cell.text_content()))
                    cx += 1

            self.chains[tIx].spot = spot
            
        super().cache()


def main():
    dtFmt =  '%Y%m%d'
    instr = Omni.Instrument('SPY', 'ARCA', 0.1, timedelta(hours=16, minutes=0).total_seconds(), 'America/New_York')
    zdte = '20210301'
    maturities = ['20210303', '20210305', '20210308', '20210310']

    omni = Omni(instr, dt.strptime(zdte, dtFmt).date(), [dt.strptime(dtx, dtFmt).date() for dtx in maturities], 
                   cachePath=path.join(path.dirname(path.realpath(__file__)), path.pardir, 'dat'),
                   cacheName=instr.symbol + '.MWF.DAILY.5.' + zdte)
    

if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()