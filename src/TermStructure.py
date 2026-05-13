from enum import Enum
from datetime import datetime as dt
from datetime import date, timedelta


class UpdateFrequency(Enum):
    """ 
    How often the options data updates. DAILY represents a new set of prices for existing options each day. 
    """
    DAILY = 0
    WEEKLY = 1


class TermStructure(Enum):
    """ 
    The period of the maturities to use for surface generation. MWF represents three maturities each week (Mon, Wed, Fri)
    """
    DAILY = 0
    MWF = 1
    WEEKLY = 2
    MONTHLY = 3
    QUARTERLY = 4

    kInvalidSpan = -1
    kInvalidDate = dt.strptime('0001-01-01', "%Y-%m-%d").date()

    def span(self, frequency, nPeriods):
        """ 
        The number of maturities we will form a surface with, potentially updateable every UpdateFrequency. 
        :frequency: The UpdateFrequency of the dataset being drawn on
        :nPeriods: The number of samples, at 'frequency', to downsample from to get the number of maturities
                           required for the surface
        """
        if self == TermStructure.DAILY:
            if frequency == UpdateFrequency.DAILY:
                return nPeriods + 1
        if self == TermStructure.MWF:
            if frequency == UpdateFrequency.DAILY:
                return (nPeriods + 3) // 2
        elif self == TermStructure.WEEKLY:
            if frequency == UpdateFrequency.DAILY:
                return (nPeriods + 5) // 5
            elif frequency == UpdateFrequency.WEEKLY:
                return nPeriods + 1

        return self.kInvalidSpan

    def nextMaturity(self, fromDate, holidays=None):
        """ 
        Given a previous valid starting date, find the next one that conforms with the TermStructure 
        and a possible list of holidays. 
        Each of these may need adjustment according to where weekends and holidays fall:
        - For Weekly: find the next Friday, and then adjust from there by looking at the number of days
        - For MWF, increment by 1 day until we hit one of those
        - For Monthly, use the weekly trick with the date.day trick vs number of days in that month
        """
        datex = fromDate + timedelta(days=1)
        if self == TermStructure.DAILY:
            # Increment by at least 1 day until we hit a valid weekday
            while (datex.weekday() > 4) or ((holidays is not None) and datex in holidays):
                datex += timedelta(days=1 if (datex.weekday() +1) % 6 < 5 else 6-datex.weekday())
            return datex
        
        if self == TermStructure.MWF:
            # Increment by 1 day until we hit a Monday, Wednesday or Friday
            weekdayx = datex.weekday()
            while weekdayx % 2 != 0 or weekdayx == 6:
                datex += timedelta(days=1)
                weekdayx = datex.weekday()
            # Check if the date is a holiday. If a Monday, +=1, if a Friday, -=1.
            if holidays is not None and datex in holidays:
                if weekdayx != 0 and weekdayx != 4:
                    raise ValueError('Unhandled Weekday Holiday Case for MWF TermStructure: ' + str(weekdayx))
                datex += timedelta(days=1 if weekdayx == 0 else -1)
            return datex

        elif self == TermStructure.WEEKLY:
            # Find the next Friday, possibly including datex.
            return datex + timedelta((4 - datex.weekday()) % 7)

        elif self == TermStructure.MONTHLY:
            # MONTHLY here means EOM, not 3rd Friday of the month. 
            # TODO: Adjust for falling on a weekend/holiday
            next_month = datex.replace(day=28) + timedelta(days=4)
            return next_month - timedelta(days=next_month.day)

        return self.kInvalidDate
    
    def maturities(self, fromDate, span, holidays=None):
        """ 
        Given a previous valid starting date, find all maturity dates in the span
        """
        datex = fromDate
        maturities = [datex]*span
        for tx in range(0, span):
            maturities[tx] = datex = self.nextMaturity(datex, holidays)
        return maturities
