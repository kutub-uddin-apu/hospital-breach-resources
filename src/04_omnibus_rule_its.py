"""Table 4: interrupted time series of the business-associate share around the 2013 Omnibus Rule."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import WORK, save

df = pd.read_pickle(WORK / "breaches.pkl")
df["q"] = df.dt.dt.year * 10 + df.dt.dt.quarter          # e.g. 20134 = 2013 Q4
q = df.groupby("q").agg(n=("ba", "size"), ba=("ba", "mean"), hack=("hack", "mean")).reset_index()
q = q[q.q >= 20101].copy()
q["t"] = np.arange(len(q))
q["post"] = (q.q >= 20134).astype(int)                   # compliance date: Sept 23, 2013
q["tpost"] = np.where(q.post == 1, q.t - q.loc[q.post == 1, "t"].min(), 0)
q.to_csv(WORK / "quarterly.csv", index=False)

d = q[q.q <= 20194]
f = smf.ols("ba ~ t + post + tpost", d).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
r = pd.DataFrame({"est_pp": f.params * 100, "lo": f.conf_int()[0] * 100, "hi": f.conf_int()[1] * 100, "p": f.pvalues})
save(r.round(3), f"table4_its_business_associate_share_{int(f.nobs)}q.csv")
qq = df.dt.dt.year * 10 + df.dt.dt.quarter
print("pooled BA share pre:", round(df[(qq >= 20101) & (qq < 20134)].ba.mean(), 3),
      "post (to 2019):", round(df[(qq >= 20134) & (qq <= 20194)].ba.mean(), 3))
