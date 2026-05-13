import numpy as np
from quadprog import solve_qp

class OptionsSpline(object):
    """ Calculates and applies the natural cubic spline coefficients, optionally enforcing No Arbitrage Constraints.
          Based on Fengler's (2009) Quadratic Program formulation. """

    kRoughness = 1.0 - 1e-6  # See 'Arbitrage-Free Smoothing of the Implied Volatility Surface' for an AIC-based optimization
    kBandwidth = 2 * 0.08     # The FWHM of a Gaussian kernel in logmoneyness to downweight the wings
    kThreshold = 0.866           # The minimum weighting value that activates a No-Calendar-Arbitrage constraint
      
    def __init__(self, x, y, call, nac=False, ynext=None):
        """ 
        :param x: The monotonically-increasing set of (usually moneyness) domain points to use as knots 
        :param y: The values (usually {C,P}/S) at each knot to be smoothed by the spline
        :param call: Whether the input prices are that of a call or put
        :param nac: Whether to enforce no-arbitrage constraints
        :param ynext: An n-array of splined prices for the next maturity, used to enforce no calendar arbitrage
        """
        self.n = len(x) - 2
        self.x = x
        self.smoothed = np.zeros(self.n)   # The value coefs of the value-2nd deriv parameterization of the spline
        self.curvature = np.zeros(self.n)  # The 2nd deriv coefs of the value-2nd deriv parameterization of the spline
        deltax = np.diff(x)
        self.idelta = np.reciprocal(deltax)

        # Weight the near-moneyness prices higher than the tails in the quadratic program
        kFWHM = 1.6652 / self.kBandwidth  # Inverse of sqrt(2) * sigma as calculated from the FWHM
        w = np.exp(-np.square(np.log(x) * kFWHM))
        # Use the same weighting to cut off NoCalArb inequalities: raw data frequently violates monotonicity far from moneyness
        wmask = w >= self.kThreshold
        wmask[0] = wmask[self.n + 1] = False
        wn = np.sum(wmask)

        # Equality & Inequality Constraints
        qm = self.n - 2
        qc = (2*qm  + wn + 4 if ynext is not None else 2*qm + 5) if nac else qm
        rIx = qc * self.n
        rEx = (self.n + qm) * qc
        A = np.zeros((self.n + qm, qc))
        A.ravel()[:rIx - 2 * qc:qc + 1] = self.idelta[1:self.n - 1]
        A.ravel()[qc:rIx - qc:qc + 1] = -self.idelta[1:self.n - 1] - self.idelta[2:self.n]
        A.ravel()[2 * qc:rIx:qc + 1] = self.idelta[2:self.n]
        A.ravel()[rIx:rEx:qc + 1] = (deltax[1:self.n - 1] + deltax[2:self.n]) / -3
        A.ravel()[rIx + 1:rEx - qc:qc + 1] = deltax[2:self.n - 1] / -6
        A.ravel()[rIx + qc:rEx - 1:qc + 1] = deltax[2:self.n - 1] / -6
        c = np.zeros(qc)
        if nac:
            A.ravel()[rIx + qm:rEx:qc + 1] = 1
            A[0, 2 * qm] = -self.idelta[1] 
            A[1, 2 * qm] = self.idelta[1]
            A[self.n, 2 * qm] = -self.idelta[1] / 6 
            A[self.n - 2, 2 * qm + 1] = self.idelta[self.n-1] 
            A[self.n - 1, 2 * qm + 1] = -self.idelta[self.n-1] 
            A[self.n + qm - 1, 2 * qm + 1] = -self.idelta[self.n-1] / 6 
            A[0, 2 * qm + 2] = 1
            A[self.n - 1, 2 * qm + 3] = 1 
            if ynext is not None:
                wix = np.maximum(np.argmax(wmask) - 1, 0)  
                A.ravel()[2 * qm + 4 + qc*wix:qc*(wix+wn):qc + 1] = -1 
                c[2 * qm + 4:qc] = -ynext[wmask]
            else:
                A[0 if call else self.n - 1, 2 * qm + 4] = -1
                c[2 * qm + 4] = -1 if call else -x[self.n] 
            c[2 * qm] = -1 if call else 0 
            c[2 * qm + 1] = 0 if call else -1 
            c[2 * qm + 2] = 1 - x[1] if call else 0
            c[2 * qm + 3] = 0 if call else x[self.n] - 1

        # Minimize the QP
        try:
            s = self.solve(w[1:self.n + 1], y, A, c, qm) 
        except ValueError as err:
            # Attempt to run without the calendar arbitrage constraint if applicable, else retry with fwhm 1.0
            if ynext is not None:
                print('WARNING : QuadProg fwhm ' + str(kFWHM) + ' Failed: ' + str(err) + '. Retrying with NoCalArb constraints removed...')
                s = self.solve(w[1:self.n + 1], y, A[:, :qc-wn], c[:qc-wn], qm)
            else:
                print('WARNING : QuadProg fwhm ' + str(kFWHM) + ' Failed: ' + str(err) + '. Retrying with fwhm 1.0 ...')
                s = self.solve(np.exp(-np.square(np.log(x[1:self.n + 1]))), y, A, c, qm)
        self.smoothed[:] = s[0:self.n]
        self.curvature[1:self.n - 1] = s[self.n:]

    def solve(self, w, y, A, c, qm):
        splineLambda = (1 - self.kRoughness) / self.kRoughness
        B = np.eye(self.n + qm)
        B[self.n:self.n + qm, self.n:self.n + qm] = -splineLambda * A[self.n:self.n + qm, 0:qm]
        B.ravel()[:self.n * (self.n + qm):self.n + qm + 1] = w
        p = np.zeros(self.n + qm)
        p[0:self.n] = np.multiply(y[1:self.n + 1], w)
        return solve_qp(B, p, A, c, qm)[0]

    def interp(self, xi):
        """
        :param xi: The domain points to have spline values returned at
        """
        yi = np.zeros(len(xi))
        qix = np.searchsorted(self.x, xi, side='right') - 1
        # Calculate spline yi on indices between 1 and n
        qmask = (qix >= 1) & (qix <= self.n - 1)
        qmx = qix[qmask]
        yi[qmask] = xi[qmask] - self.x[qmx]
        yu = self.x[qmx + 1] - xi[qmask]
        wl = np.multiply(yi[qmask], self.idelta[qmx])
        wu = np.multiply(yu, self.idelta[qmx])
        yi[qmask] = np.multiply(np.multiply(yi[qmask], yu),
                                np.multiply(1 + wl, self.curvature[qmx]) + np.multiply(1 + wu, self.curvature[qmx - 1]))
        yi[qmask] = np.multiply(wl, self.smoothed[qmx]) + np.multiply(wu, self.smoothed[qmx - 1]) - yi[qmask] / 6
        # Calculate spline yi on indices 0
        qmask = qix <= 0
        yi[qmask] = self.smoothed[0] - (self.x[1] - xi[qmask]) * (
                    (self.smoothed[1] - self.smoothed[0]) * self.idelta[1] - self.curvature[1] / (6 * self.idelta[1]))
        # Calculate spline yi on indices >= n
        qmask = qix >= self.n
        yi[qmask] = self.smoothed[self.n - 1] + (xi[qmask] - self.x[self.n]) * (
                    (self.smoothed[self.n - 1] - self.smoothed[self.n - 2]) * self.idelta[self.n - 1]
                    - self.curvature[self.n - 2] / (6 * self.idelta[self.n - 1]))
        return yi
