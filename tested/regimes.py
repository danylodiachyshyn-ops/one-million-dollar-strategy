"""B4: market-regime probabilities from the HMM, and Ridge with those probabilities as extra inputs (test A4)."""
import numpy as np
import pandas as pd
import hhr
import hmm


def inputs(x, flow):
    """Four market-state inputs known by 15:55."""
    return pd.DataFrame(dict(vix=np.log(x.VIX_pm), front=np.log(x.VIX9D_pm / x.VIX_pm), vvix=np.log(x.VVIX_pm),
                             rv=np.log(flow.rv30.reindex(x.index).clip(lower=1e-8))))


def month_probabilities(Z, month, states, seed=0):
    """Fit on days before the month, then filter day by day to the end of the month. One column per state, lowest VIX first."""
    past = Z[Z.index < month + "-01"]
    seen = Z[Z.index <= month + "-31"]
    std = lambda f: ((f - past.mean()) / past.std()).values
    return pd.DataFrame(hmm.forward(hmm.fit(std(past), states, seed=seed), std(seen))[0], seen.index)


def ridge_with_regimes(probs):
    """Model for hhr.walk_forward. probs: {month: month_probabilities}. The lowest-VIX state is left out (columns sum to 1)."""
    def model(train, y, test):
        P = probs[test.index[0][:7]].iloc[:, 1:]
        spread = P.loc[train.index].std()
        P = ((P - P.loc[train.index].mean()) / spread.where(spread > 1e-6)).fillna(0.0).clip(-3, 3).add_prefix("regime")
        return hhr.fit_predict(train.join(P), y, test.join(P))
    return model
