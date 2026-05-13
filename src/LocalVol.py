from Adaptor import Adaptor
from Dx import Dx
from TermStructure import TermStructure, UpdateFrequency
from OptionsSpline import OptionsSpline
from os import path
from datetime import datetime as dt
from enum import Enum
from bisect import bisect_left, bisect_right
from scipy.interpolate import LinearNDInterpolator
from scipy.linalg import solve_banded
from csaps import csaps
import pickle
import warnings
import numpy as np
from quadprog import solve_qp

import matplotlib.pyplot as plt
from matplotlib import cm

class LocalVol(object):
    kOptionsMoneynessIx, kOptionsNoArbPxIx, kOptionsLocalVolIx, kOptionsReconPxIx, kOptionsPIx, kOptionsN = 0, 1, 2, 3, 4, 5
    kDT = 1/1024                   # Timescale, on the same order as the smallest differences in strikes. TODO: This is kinda instrument-specific
    kDiffusionTol = 1e-1       # Exclude local-vol-estimation dC/dt>=0 constraints with diffusion-magnitude entries less than this.
    kdCdT = True                   # If true, include the dC/dt>0 inequalities in the quadratic program for volatility
    kVolLambda = 1e-12      # The 2nd-deriv regularization coefficient for the local vol estimate
    kFormLambda = 1e-3    # The smile-form penalty coefficient for the local vol estimate
    kFormSmooth = 1-1e-4  # The CSAPS smoothness constant if a 'prev' form is used. 
    kBandwidth = 2 * 2.56   # The FWHM of a Gaussian kernel in logmoneyness to downweight the form penalty in the wings
    kFormPrevFlag = 'prev'  # The indicator that the previous local vol slice should be used to regularize the next one
    kCacheSuffix = '.vol'

    class OptionType(Enum):
        CALL = 0
        PUT = 1

        def isCall(self):
            return self == LocalVol.OptionType.CALL
        

    class FiniteDifference(object):
        kCrank = 0.5  # The Crank-Nicholson balance ('theta' -> 0.5) between implicit and explicit solutions

        def __init__(self):
            self.psi = None
            self.xi = None
            self.p = None
            self.q = None
        
        def fd(self, n, dT, moneyness, next, prev):
            deltax = np.diff(moneyness)
            idelta = np.reciprocal(deltax)
            self.xi = np.zeros((n, n))
            self.xi.ravel()[:n*n:n+1] = -idelta[1:n+1] - idelta[0:n]
            self.xi.ravel()[n:n*n:n+1] = self.xi.ravel()[1:n*(n-1):n+1] = idelta[1:n]
            self.q = np.reciprocal(deltax[1:n+1] + deltax[0:n])
            self.xi = np.dot(np.diag(self.q), self.xi)
            self.q = dT * np.square(moneyness[1:n+1])
            self.psi = np.dot(np.diag(self.q), self.xi)
            self.p = np.dot(self.psi, self.kCrank*next[1:n+1] + (1-self.kCrank)*prev[1:n+1])
            self.p[0] += np.square(moneyness[1])*dT*(self.kCrank*next[0] + (1-self.kCrank)*prev[0])/(deltax[0]*(deltax[0]+deltax[1]))
            self.p[n-1] += np.square(moneyness[n])*dT*(self.kCrank*next[n+1] + (1-self.kCrank)*prev[n+1])/(deltax[n]*(deltax[n]+deltax[n-1]))

            self.q = np.multiply(self.p, next[1:n+1] - prev[1:n+1])
            self.xi[0, 0:3] = self.xi[1, 0:3]  # Boundary adjustments for the second-deriv regularization on vol
            self.xi[n-1, n-3:n] = self.xi[n-2, n-3:n]


    def __init__(self, data:Adaptor, form=None):
        """ 
        :param data: An Adaptor (sub-)class representing the raw data strikes, calls/puts chains and underlying
        :param form: A local vol slice to target the shape of. If not None, either a string path to a pickled CSAPS
                                 spline, or the string LocalVol.kFormPrevFlag ('prev') to regularize by the previous slice in time. 
        """
        # Check the cache if we have computed this local vol before. 
        cache = path.join(data.cachePath, data.cacheName).replace(Adaptor.kCacheSuffix, LocalVol.kCacheSuffix)
        if path.exists(cache):
            with open(cache, "rb") as f:
                self.vol = pickle.load(f) 
                self.nx = pickle.load(f) 
                self.lcs = pickle.load(f)
                self.gcs = pickle.load(f)
            return

        chains = data.get()
        span = len(chains)
        fds = [LocalVol.FiniteDifference() for tx in range(span)]
        kOptionTypes = 2
        self.vol = [{} for _ in range(kOptionTypes)]  # The option prices and local vols to be cached
        self.lcs, self.gcs = [-np.inf]*kOptionTypes, [np.inf]*kOptionTypes  # Convenience moneyness limits for surface visualization
        self.nx = [0]*kOptionTypes
        for typex in [LocalVol.OptionType.PUT, LocalVol.OptionType.CALL]:
            # Start from the last maturity
            tx = span - 1
            options = chains[tx].calls if typex.isCall() else chains[tx].puts
            options = options[options[:, data.index(data.IndexType.STRIKE)].argsort()]  # Ensure strike ascending order
            nextStrikes = options[:, data.index(data.IndexType.STRIKE)]
            moneyness = nextStrikes / chains[tx].spot
            # Get the midprice by adding bids and asks, approximating their values if the prices don't exist
            self.zeroIntrinsicValue(options[:, data.index(data.IndexType.BID)], nextStrikes, chains[tx].spot, typex.isCall())
            self.zeroIntrinsicValue(options[:, data.index(data.IndexType.ASK)], nextStrikes, chains[tx].spot, typex.isCall())
            nextPrice = np.add(options[:, data.index(data.IndexType.BID)], options[:, data.index(data.IndexType.ASK)]) / (2.0 * chains[tx].spot)
            nextspl = OptionsSpline(moneyness, nextPrice, call=typex.isCall(), nac=True)  

            for tx in range(span-1, -1, -1):
                # Find the highest/lowest previous strike lower/higher or equal to the highest/lowest next strike
                # Ensure the calls are ordered so that the strikes are increasing
                if tx > 0:
                    options = chains[tx-1].calls if typex.isCall() else chains[tx-1].puts
                    options =  options[options[:, data.index(data.IndexType.STRIKE)].argsort()] 
                    upperix = bisect_right(options[:, data.index(data.IndexType.STRIKE)], nextStrikes[-1]) + 1
                    lowerix = bisect_left(options[:, data.index(data.IndexType.STRIKE)], nextStrikes[0])
                    ncols = min(upperix, options.shape[0]) - lowerix
                    prevStrikes = options[lowerix:upperix, data.index(data.IndexType.STRIKE)]
                    moneyness = prevStrikes / chains[tx].spot
                    self.zeroIntrinsicValue(options[lowerix:upperix, data.index(data.IndexType.BID)], prevStrikes, chains[tx].spot, typex.isCall())
                    self.zeroIntrinsicValue(options[lowerix:upperix, data.index(data.IndexType.ASK)], prevStrikes, chains[tx].spot, typex.isCall())
                    prevPrice = np.add(options[lowerix:upperix, data.index(data.IndexType.BID)], options[lowerix:upperix, data.index(data.IndexType.ASK)]) / (2.0*chains[tx].spot)
                    splxPrice = np.maximum(nextspl.interp(moneyness), 0)
                    try:
                        prevspl = OptionsSpline(moneyness, prevPrice, call=typex.isCall(), nac=True, ynext=splxPrice)
                    except ValueError:
                        print('WARNING : ' + ('CALL ' if typex.isCall() else 'PUT ') + 'Maturity ' +
                            str(chains[tx-1].maturity) + ' OptionsSpline NoCalArb Constraint Error')
                    splvPrice = prevspl.interp(moneyness)
                    dT = chains[tx].maturity - chains[tx - 1].maturity
                else:
                    # Seed the propagating probability density with the first RHS
                    # Insert an extra entry into moneyness, splxPrice etc, corresponding to moneyness=1.0
                    idx = np.searchsorted(prevStrikes, chains[tx].spot, side="left")
                    if prevStrikes[idx] - chains[tx].spot >= data.instrument.quantum:
                        ncols += 1
                        moneyness = np.insert(moneyness, idx, 1.0)
                    p0 = np.zeros(ncols - 2)
                    p0[idx-1] = 2.0 / (moneyness[idx + 1] - moneyness[idx - 1])
                    splxPrice = np.insert(splvPrice, idx, nextspl.interp(moneyness[idx:idx+2])[0])
                    splvPrice = np.maximum(1 - moneyness, 0) if typex.isCall() else np.maximum(moneyness - 1, 0)
                    dT = chains[tx].maturity

                # If a form to guide the smile has been submitted, load it 
                spl = None
                if form is not None and path.exists(form):
                    with open(form, "rb") as f:
                        spl = pickle.load(f) 

                # Set up the structures for solving the local volatility.
                n = ncols-2
                fds[tx].fd(n, dT*LocalVol.kDT, moneyness, splxPrice, splvPrice)
                
                # NOTE: DAILY frequency implied by the indexing here. TODO: Generalize
                self.vol[typex.value][chains[tx].maturity] = opx = np.zeros((n, LocalVol.kOptionsN)) 
                opx[:, LocalVol.kOptionsMoneynessIx] = moneyness[1:n+1]
                opx[:, LocalVol.kOptionsNoArbPxIx] = splxPrice[1:n+1]
                self.nx[typex.value] += n
                nextspl = prevspl

            # Solve for local vol
            xprv, pprv = moneyness[1:-1], p0
            dx = 0
            for tx in range(span):
                moneyness = self.vol[typex.value][chains[tx].maturity][:, LocalVol.kOptionsMoneynessIx]
                ni = len(moneyness)
                omega = np.maximum((-1 if typex.isCall() else 1) * np.subtract.outer(moneyness, moneyness), 0) 
                dT = chains[tx].maturity - chains[tx-1].maturity if tx > 0 else chains[tx].maturity

                if spl is not None:
                    ideal = np.square(spl(moneyness))
                    fw = np.exp(-np.square(np.log(moneyness) * (2 * 1.6652 / LocalVol.kBandwidth))) 

                # Rebase the previous transition density and normalize
                prvi = np.interp(moneyness, xprv, pprv, left=0, right=0)
                quad = np.zeros(ni)
                quad[0], quad[ni - 1] = 0.5*(moneyness[1] - moneyness[0]), 0.5*(moneyness[ni-1] - moneyness[ni-2])
                quad[1:ni - 1] = 0.5*(np.diff(moneyness[1:]) + np.diff(moneyness[:-1]))
                prvi /= np.dot(prvi, quad)

                # Constrain the QP with a zero-probability-flux and dC/dt>=0 conditions. 
                # Determine the number of constraints from the number of significant cols in 'diffuse'
                ppsi = np.dot(fds[tx].psi, np.multiply(prvi, quad))
                diffuse = np.dot(np.diag(ppsi), omega.T)
                ccix = np.nonzero(np.sum(np.abs(diffuse), axis=0) > LocalVol.kDiffusionTol)[0] 
                cciy = np.nonzero(ppsi)[0]
                midx = len(cciy) // 2
                cciy[:midx+1] = np.roll(cciy[:midx+1], 1)
                orderx = [ccix[0 if typex.isCall() else -1], ccix[-1 if typex.isCall() else 0]]
                if LocalVol.kdCdT and tx > 0:  # Inequality constraints tend to vitiate the QP when prvi is close to singular
                    orderx = np.append(orderx, cciy[(cciy > ccix[0]) & (cciy < ccix[-1])])
                A = np.zeros((ni, len(orderx)+1)) 
                A[:, 0] = ppsi
                A[:, 1:] = diffuse[:, orderx]
                c = np.zeros(A.shape[1])

                # NOTE: With raw prices filtered for no-arb, solving DIRECTLY (Ax=b) for volsq is a possibility but likely not as robust
                P = LocalVol.kVolLambda*np.dot(np.transpose(fds[tx].xi), fds[tx].xi) # np.diag(np.square(fds[tx].p)) + 
                np.fill_diagonal(P, P.diagonal() + np.square(fds[tx].p))
                if spl is not None:
                    np.fill_diagonal(P, P.diagonal() + LocalVol.kFormLambda*fw)
                    fds[tx].q += LocalVol.kFormLambda*np.multiply(fw, ideal)
                try:
                    volsq = solve_qp(P, fds[tx].q, A, c, 2)[0]
                except ValueError as err:
                    print('WARNING : QuadProg vol with nEq 2 Failed: ' + str(err) + '. Retrying with nEq 3 ...')
                    try:
                        volsq = solve_qp(P, fds[tx].q, A, c, 3)[0]
                    except ValueError as err:
                        print('WARNING : QuadProg vol with nEq 3 Failed: ' + str(err) + '. Falling back to nEq 1 ...')
                        volsq = solve_qp(P, fds[tx].q, A, c, 1)[0]

                self.vol[typex.value][chains[tx].maturity][:, LocalVol.kOptionsLocalVolIx] = np.sqrt(np.maximum(volsq, 0))
                if form == LocalVol.kFormPrevFlag: 
                    spl = csaps(moneyness, self.vol[typex.value][chains[tx].maturity][:, LocalVol.kOptionsLocalVolIx], smooth=LocalVol.kFormSmooth)

                self.lcs[typex.value] = max(self.lcs[typex.value], np.min(moneyness))  
                self.gcs[typex.value] = min(self.gcs[typex.value], np.max(moneyness))

                fds[tx].psi = np.dot(np.diag(np.maximum(volsq, 0) / dT), fds[tx].psi)  
                diffuse = np.zeros((3, ni))  # Banded form for tri-diagonal entries
                diffuse[1, :] = np.ones(ni) - np.diag(fds[tx].psi, k=0)
                diffuse[0, 1:] = -np.diag(fds[tx].psi, k=1)
                diffuse[2, :-1] = -np.diag(fds[tx].psi, k=-1)

                fds[tx].p = prvi
                for xt in range(dT):  # TODO: Generalization to frequencies other than the DAILY implied here...
                    fds[tx].p = solve_banded((1, 1), diffuse, fds[tx].p,
                                                    overwrite_ab=False, overwrite_b=True, check_finite=False)
                    # Normalization of the probability vector / quadrature:
                    fds[tx].p /= np.dot(fds[tx].p, quad)

                    mtx = chains[tx].maturity - dT + xt + 1  # TODO: ...and here
                    if xt < dT-1:
                        # Insert the reconstructed price information at intermediate 'maturities'
                        self.vol[typex.value][mtx] = opx = np.zeros((ni, LocalVol.kOptionsN))
                        opx[:, LocalVol.kOptionsMoneynessIx] = moneyness
                        opx[:, LocalVol.kOptionsLocalVolIx] = np.sqrt(np.maximum(volsq, 0))
                        self.nx[typex.value] += ni

                    self.vol[typex.value][mtx][:, LocalVol.kOptionsPIx] = np.multiply(fds[tx].p, quad)
                    self.vol[typex.value][mtx][:, LocalVol.kOptionsReconPxIx] = np.dot(omega, self.vol[typex.value][mtx][:, LocalVol.kOptionsPIx])

                xprv, pprv = moneyness, fds[tx].p

        # Cache the implied vol information & convenience limits
        with open(cache, "wb") as f:
            pickle.dump(self.vol, f) 
            pickle.dump(self.nx, f) 
            pickle.dump(self.lcs, f) 
            pickle.dump(self.gcs, f) 

    @staticmethod
    def zeroIntrinsicValue(prices, strikes, spot, call):
        """ Replace nan entries in bids/asks at the array edges by their intrinsic values given the spot and strike prices
              For any internal nans, replace with a linear interpolation """
        ix = 0
        while np.isnan(prices[ix]):
            prices[ix] = spot - strikes[ix] if call else 0.0
            ix += 1
        ix = len(prices) - 1
        while np.isnan(prices[ix]):
            prices[ix] = 0.0 if call else strikes[ix] - spot
            ix -= 1
        # If we have nans in the middle of the array, interp
        if np.isnan(np.sum(prices)):
            valid = ~np.isnan(prices)
            prices[~valid] = np.interp(strikes[~valid], strikes[valid], prices[valid])
        return


def main():
    ''' 
    Run the local vol surface generation for SPX data from 2023-12-15, in DX format. 
    Take only Monday-Wednesday-Friday options data (such as would only be available for SPY for instance).
    Take the period as DAILY (assumed by the diffusion currently anyway, requiring a TODO to generalize)
        and ensure that we have at least 5 days covered by the surface. 
    '''
    dtFmt =  '%Y%m%d'
    sym, quantum = 'spx', 0.01
    zdte = '20231215'
    termStructure = TermStructure.MWF
    frequency = UpdateFrequency.DAILY
    nPeriods = 5
    holidaysFile = 'holidays.txt'
    cachePath = path.join(path.dirname(path.realpath(__file__)), path.pardir, 'dat')

    holidayPath = path.join(cachePath, holidaysFile)
    if path.exists(holidayPath):
        with open(holidayPath) as f:
            holidays = f.readlines()
            holidays = [dt.strptime(x.strip(), dtFmt).date() for x in holidays]
    else: 
        warnings.warn(f"No Holidays list found at {holidayPath}")
        holidays = None

    datex = dt.strptime(zdte, dtFmt).date()
    maturities = termStructure.maturities(datex, termStructure.span(frequency, nPeriods), holidays)
    data = Dx(Adaptor.Instrument(sym, quantum), datex, maturities, cachePath, sym + '.' + termStructure.name + '.' + frequency.name + '.' + str(nPeriods) + '.' + zdte)
    localVol = LocalVol(data, path.join(cachePath, sym + '.' + frequency.name + '.' + zdte + '.form'))

    # Compare the reconstructed PUT surface against the raw data
    putIx = LocalVol.OptionType.PUT.value
    nx = localVol.nx[putIx]
    mx, ix, xi, yi, zi = 0, 0, np.zeros(nx), np.zeros(nx), np.zeros(nx)
    nr = 4096 # Just a big enough buffer to hold the raw data points
    rx, xr, yr, zr = 0, np.zeros(nr), np.zeros(nr), np.zeros(nr)
    vol = localVol.vol[putIx]
    for spx in sorted(vol):
        moneyness = vol[spx][:, LocalVol.kOptionsMoneynessIx]
        ni = len(moneyness)
        xi[ix:ix+ni] = spx 
        yi[ix:ix+ni] = moneyness
        zi[ix:ix+ni] = vol[spx][:, LocalVol.kOptionsReconPxIx]  # LocalVol.kOptionsLocalVolIx, LocalVol.kOptionsPIx  
        ix += ni
        if (mx < len(maturities)) and (maturities[mx] - datex).days <= spx:
            pts = data.get()[mx].puts
            nr = len(pts)
            underlying = data.get()[mx].spot
            xr[rx:rx+nr] = spx 
            yr[rx:rx+nr] = pts[:, data.index(data.IndexType.STRIKE)] / underlying
            zr[rx:rx+nr] = np.add(pts[:, data.index(data.IndexType.BID)], pts[:, data.index(data.IndexType.ASK)]) / (2.0 * underlying)
            rx += nr
            mx += 1

    vldx = ~np.isnan(zi) & (yi >= localVol.lcs[putIx]) & (yi <= localVol.gcs[putIx])
    vi = LinearNDInterpolator(list(zip(xi[vldx], yi[vldx])), zi[vldx])
    xx, yy = np.meshgrid(np.unique(xi[vldx]), np.unique(yi[vldx])) 
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.plot_surface(xx, yy, vi(xx, yy), cmap=cm.coolwarm, linewidth=0, antialiased=True, axlim_clip=False, vmin=0, vmax=0.025, alpha=0.75) 
    vldx = ~np.isnan(zr) & (yr >= localVol.lcs[putIx]) & (yr <= localVol.gcs[putIx])
    ax.scatter(xr[vldx], yr[vldx], zr[vldx], color='darkblue', axlim_clip=True, linewidths=2)
    plt.xlim(max(xx[0, :]), min(xx[0, :]))
    plt.xlabel('Days to Expiry', fontsize=14, fontweight='semibold')
    yrng, ynticks = 0.02, 5
    plt.ylim(1-yrng, 1+yrng)  # Restrict the plotted strikes to yrng% on either side of the current spot price
    plt.yticks(np.linspace(1-yrng, 1+yrng, ynticks))
    plt.ylabel('Moneyness', fontsize=14, fontweight='semibold')
    zrng, znticks = 0.03, 4
    ax.set_zlim(0, zrng) 
    ax.set_zticks(np.linspace(0, zrng, znticks))
    ax.set_zlabel('Normalized Price', fontsize=14, fontweight='semibold') 
    ax.view_init(elev=15, azim=-15)
    
    plt.show()


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    main()
        