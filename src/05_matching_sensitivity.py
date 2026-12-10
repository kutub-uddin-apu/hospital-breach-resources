"""Table 5: repeat the main results with a looser, unreviewed matching rule."""
import re, pandas as pd, statsmodels.formula.api as smf
from rapidfuzz import process, fuzz
from common import WORK, save

cms = pd.read_pickle(WORK / "cms.pkl"); main = pd.read_pickle(WORK / "matched.pkl")
prov = pd.read_pickle(WORK / "provider_candidates.pkl")
KW = r"hospital|medical center|med center|health system|healthcare system|regional|memorial|clinics|children|health center|medical sciences"
dup = cms.groupby(["State", "nm"]).size(); amb = set(dup[dup > 1].index)
rows = []
for i, r in prov.iterrows():
    if not re.search(KW, r["Name of Covered Entity"].lower()):
        continue
    c = cms[cms.State == r["State"]]
    m = process.extractOne(r.nm, c.nm.tolist(), scorer=fuzz.token_set_ratio)
    if m and m[1] >= 90 and (r["State"], m[0]) not in amb:
        rows.append((i, c.index[m[2]]))
alt = pd.DataFrame(rows, columns=["bi", "ci"]).set_index("bi").join(prov[["sev", "hack", "year"]])

def run(mm, label):
    c = cms.copy(); c["breach"] = c.index.isin(mm.ci).astype(int)
    d = c[c.htype.isin(["Acute care", "Critical access (rural)", "Psychiatric", "Children's"])
          & c.own.isin(["Non-profit", "For-profit", "State/local government"])].copy()
    d["htype"] = pd.Categorical(d.htype, ["Acute care", "Critical access (rural)", "Psychiatric", "Children's"])
    d["own"] = pd.Categorical(d.own, ["Non-profit", "For-profit", "State/local government"])
    f = smf.ols("breach ~ htype + own + er + C(State)", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.State)[0]})
    k = "htype[T.Critical access (rural)]"
    out = {"rule": label, "breaches": len(mm), "hospitals": mm.ci.nunique(),
           "cah_pp": f.params[k] * 100, "cah_lo": f.conf_int().loc[k, 0] * 100, "cah_hi": f.conf_int().loc[k, 1] * 100}
    b = mm[["ci", "sev", "hack", "year"]].join(c[["htype"]], on="ci")
    b = b[b.htype.isin(["Acute care", "Critical access (rural)"])].copy(); b["cah"] = (b.htype == "Critical access (rural)").astype(int)
    for y in ["sev", "hack"]:
        g = smf.ols(f"{y} ~ cah + C(year)", b.assign(**{y: b[y].astype(int)})).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(b.ci)[0]})
        out[y + "_pp"] = g.params.cah * 100; out[y + "_lo"] = g.conf_int().loc["cah", 0] * 100; out[y + "_hi"] = g.conf_int().loc["cah", 1] * 100
    return out

save(pd.DataFrame([run(main, "main"), run(alt, "looser")]).set_index("rule").round(1), "table5_matching_sensitivity.csv")
