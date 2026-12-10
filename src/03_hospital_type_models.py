"""Tables 1-3: which hospitals report breaches, and how rural (critical access) breaches differ."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import WORK, save

cms = pd.read_pickle(WORK / "cms.pkl"); m = pd.read_pickle(WORK / "matched.pkl")

t1 = pd.concat({g: cms.groupby(g).agg(hospitals=("breach", "size"), with_breach=("breach", "sum"),
                                      pct=("breach", lambda x: round(x.mean() * 100, 1)))
                for g in ["htype", "own"]})
save(t1, "table1_breach_rate_by_type_ownership.csv")
save(cms.groupby("rating").agg(hospitals=("breach", "size"), pct=("breach", lambda x: round(x.mean() * 100, 1))),
     "table1b_breach_rate_by_star_rating.csv")

d = cms[cms.htype.isin(["Acute care", "Critical access (rural)", "Psychiatric", "Children's"])
        & cms.own.isin(["Non-profit", "For-profit", "State/local government"])].copy()
d["htype"] = pd.Categorical(d.htype, ["Acute care", "Critical access (rural)", "Psychiatric", "Children's"])
d["own"] = pd.Categorical(d.own, ["Non-profit", "For-profit", "State/local government"])
g = pd.factorize(d.State)[0]

def tidy(f, scale=1, exp=False):
    r = pd.DataFrame({"est": f.params, "lo": f.conf_int()[0], "hi": f.conf_int()[1]})
    r = np.exp(r) if exp else r * scale
    r["p"] = f.pvalues
    return r[r.index.str.startswith(("htype", "own", "er"))].round(3)

logit = smf.logit("breach ~ htype + own + er", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g})
lpm = smf.ols("breach ~ htype + own + er + C(State)", d).fit(cov_type="cluster", cov_kwds={"groups": g})
t2 = pd.concat({"logit_odds_ratio": tidy(logit, exp=True), "lpm_state_fe_pp": tidy(lpm, scale=100)}, axis=1)
save(t2, f"table2_models_any_breach_n{int(lpm.nobs)}.csv")

t3 = m.groupby("htype").agg(breaches=("sev", "size"), severe_pct=("sev", lambda x: round(x.mean() * 100, 1)),
                            hacking_pct=("hack", lambda x: round(x.mean() * 100, 1)))
save(t3, "table3_breaches_by_type.csv")

b = m[m.htype.isin(["Acute care", "Critical access (rural)"])].copy()
b["cah"] = (b.htype == "Critical access (rural)").astype(int)
rows = {}
for y in ["sev", "hack"]:
    f = smf.ols(f"{y} ~ cah + C(year)", b.assign(**{y: b[y].astype(int)})).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(b.ci)[0]})
    rows[y] = {"diff_pp": f.params.cah * 100, "lo": f.conf_int().loc["cah", 0] * 100,
               "hi": f.conf_int().loc["cah", 1] * 100, "p": f.pvalues.cah, "n": int(f.nobs)}
save(pd.DataFrame(rows).T.round(3), "table3b_critical_access_vs_acute_year_fe.csv")
