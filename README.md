# Arbitrage-Free Local Volatility

An [Arbitrage-Free Local Vol Surface Generator in Python](https://github.com/gcbeck/aflv) that extracts the local volatility from raw option prices distributed non-uniformly over strikes and expiries. We mix-and-match Dupire and Kolmogorov-forward mechanics where they contrast in accuracy, utility or robustness; a gratifying upshot is the simultaneous generation of the diffusive probability density and the reconstructed price surface. 

## Fridge Art

Glance at a snapshot of prices across strikes and it looks like perfect teutonic market orderliness and efficiency. Like the beautifully regimented SPX put prices, five days out, in the top panel: 

![Put Slice](./doc/ZoomOutInSlice.png "Put Slice at Expiry 5 Days, Zoomed In")

But zoom in around the current spot price (bottom panel) and you start to see the wiggles and scribbles and crayon outside the lines, like the picture your toddler drew at kindergarten of Mommy and Mommy's friend. And just as disconcerting: those small imperfections can blow up any hope of the decent second derivatives needed to evince a plausible local volatility, not to mention the monotonicity inherent in no-arbitrage. 

So we do something about no-arb violations first, then we chase some local vol. No problem: just project onto the Lie group of no-arb surfaces, gradient-descend on the Lie algebra to minimize square error and you're done. You'll need to ask an Eridian friend about that Lie group though; for those without one the procedure is much less graceful. We use [Fengler's quadratic program approach](https://www.tandfonline.com/doi/full/10.1080/14697680802595585), imposing a myriad of constraints (non-negative gamma, boundaries, monotonicity) and regularizing convexity as we work back to $t=0$. 

## Down the Local

Handily, Lim confirmed in [An Innovation for the Local Volatility Surface](https://ssrn.com/abstract=3652944) the intuition that PDE-discretization over prices à la Dupire is more accurate than over Kolmogorov's density. Breeden-Litzenberger bridges between those two camps. Having already pulled out `quadprog` to do the heavy lifting in getting things no-arb-worthy, we figure we might as well use it again to get the vol. We generalize Lim's QP method here to a non-uniform grid of prices, rather than use Dupire's local vol equation as espoused by [Austing](https://ssrn.com/abstract=3530561). This gives us more control over how we regularize, but requires more care than Lim's playbook laid out - discussed below. The result is a local vol surface that gives a decent reconstruction of prices and looks aiiiight. 

![Local Vol](./doc/LocalVolSurface.png "Local Vol Surface") 
Local Vol units are in terms of the homogenizing term $\sqrt{\text{LocalVol.}kDT}$ which is an instrument-specific parameter used to make the time interval between expiries (where the numeraire is assumed to be one day) similar to the strike interval in log-moneyness. For this demonstration `kDT=1/1024` so in *daily* terms for example, the actual local vol values would be what you see here but multiplied by 0.03125.

## Ode to the Unknown Boffin

We first got our hands on local vols and transition probability densities many years ago under the expert guidance of a paper that has since evaporated. Keyword searches, digital archive digging, code signature sleuthing... nothing. Our code documentation discipline was a little lax back then. But the work of those unknown authors - specifying in particular from the Kolmogorov forward discretization the form of the zero-probability-flux and boundary constraints, as linear functions of the local vol - is a crucial ingredient in making the QP method work. Hats off, whoever you were. 

## Transitioning with Reconstructive Surgery

We diffuse the options' payoff with the transition density 

![Diffusion Density](./doc/ProbabilityDiffusion.png "Transition Probability Density") to get a reconstructed price: 

![Reconstruction](./doc/ReconstructedPutSurface.png "Reconstructed Put Option Surface") 
The dark markers are the raw put option prices, plotted for comparison against the reconstructed price surface which is now arbitrage-free and based on the local vol we have established. 

## Beach Bod Vol, by Regularize™

Notice the lack of continuity between expiries in the local vol surface? Each slice appears largely independent of its neighbours, the no-arb monotonicity in prices notwithstanding. More liquid expiries such as those on Fridays or at month/quarter end tend to produce more smirklicious curves while others gravitate instead toward zero vol values far from the money. Especially when we downweight those further-away regions in the QP, there are still quite a few degrees of freedom in the form of our vol curves we can exploit to improve things without affecting the reconstruction accuracy. We encourage this by allowing for a 'form' - a template vol curve - the deviation from which is penalized by an additional QP term. Here is an example form, taken as the natural smoothed spline of a local vol slice from a more-liquid expiry: 

![Example Form](./doc/LocalVolSliceForm.png "Example Form to Guide Local Vol Slices")

Rather than introducing an external form, we can also simply penalize on deviations from the previous vol slice as we move from $t=0$ to $t=T$, though by doing so we are placing greater confidence on slices made up of fewer active strikes than perhaps we should. 

Regularization of your shape is a good idea, and for more than just aesthetics. It may reduce reconstruction error, it may parlay more seamlessly into a longer-term surface with further-out expiries but more importantly, it focuses attention on what matters. The resulting local vol will only pull away from the form where it needs to, so algorithms like PCA that we might apply to surface fluctuations are not distracted by furious yet spurious flailing of the vol's wings. Here's the same local vol surface, comfortably zooming further out-of-the-money, when form-regularizing: 

![Formed Local Vol](./doc/LocalVolFormed.png "Form-Regularized Local Vol Surface")

## Code Runnings

The file `LocalVol.py` runs the data assimilation (which it caches), generation of vol surface & friends (which it caches) and a surface plot of the raw data vs the reconstructed price surface for a demonstration snapshot of SPX call and put prices from late 2023 in OptionsDX format. Unfortunately that's when OptionsDX ceased to collect new prices, going the same way as Omni before it. Algoseek would now be the canonical choice, unless you have a dedicated adaptor from your broker. In any case, the input data format is easily enough wrangled from whatever your source is, just add your own `Adaptor` subclass. 

**Nota Bene:**
* The code currently interpolates between expiries at a DAILY time interval and has not yet been generalized to step a week, month or quarter at a time. That might just mean more finer-grained diffusion (and computation) than you actually need. 
* Both the third-party utilities `quadprog` and `csaps` are used, though the latter could be side-stepped. We know, we know, but `scipy.interpolate` doesn't have a full-enough offering of spline smoothers. Want a cubic spline that is **natural**, **smoothed** and at **user-defined knots**? Nope, but you can have any two of the three. 
* [Lim](https://ssrn.com/abstract=3652944) also proposed a modification of [Fengler's](https://www.tandfonline.com/doi/full/10.1080/14697680802595585) QP with additional constraints that help with the subsequent finite-differencing. While there are elements of the proposal that make us blanch (like identifying zeros in the third derivative), some of the moment-based constraints may well be worth introducing to tighten up the no-arb QP further. 
* We are interested in shorter horizons, ipso facto any discounting, dividend streams, interest rates or drifts are taken to be negligible. That would be a problem for pricing or hedging longer horizons, in which case some no-arb boundary constraints change slightly and Austing's `J-operator` would need to be introduced into the forward-diffusion. 