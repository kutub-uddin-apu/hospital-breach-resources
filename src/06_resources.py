"""Tables 6-7: add size and finances (CMS cost report), system membership (AHRQ) and rural location (RUCA)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from rapidfuzz import process, fuzz
from common import RAW, WORK, norm, save

cms = pd.read_pickle(WORK / "cms.pkl"); m = pd.read_pickle(WORK / "matched.pkl")
prov = pd.read_pickle(WORK / "provider_candidates.pkl")
cms["ccn"] = cms["Facility ID"].str.strip().str.zfill(6)
cms["zip5"] = cms["ZIP Code"].str[:5].str.zfill(5)

cr = pd.read_csv(RAW / "CostReport_2024_Final.csv", dtype=str, encoding="latin1")
cr["ccn"] = cr["Provider CCN"].str.zfill(6)
cr["fye"] = pd.to_datetime(cr["Fiscal Year End Date"], errors="coerce")
cr = cr.sort_values("fye").drop_duplicates("ccn", keep="last")
num = lambda c: pd.to_numeric(cr[c], errors="coerce")
cr["beds"] = num("Number of Beds")
npr = num("Net Patient Revenue")
cr["op_margin"] = (num("Net Income from Service to Patients") / npr).where(npr > 0).clip(-1, 1)
cms = cms.merge(cr[["ccn", "beds", "op_margin"]], on="ccn", how="left")

h = pd.read_excel(RAW / "chsp-hospital-linkage-2023.xlsx", dtype=str)
h["ccn"] = h.ccn.str.zfill(6); h = h.drop_duplicates("ccn")
cms = cms.merge(h[["ccn", "health_sys_id"]], on="ccn", how="left")
cms["system"] = cms.health_sys_id.notna().astype(float)
cms.loc[~cms.ccn.isin(h.ccn), "system"] = np.nan

ruca = pd.read_excel(RAW / "RUCA-codes-2020-zipcode.xlsx", sheet_name="RUCA 2020 ZIP Code Data", header=1, dtype=str)
ruca["PrimaryRUCA"] = pd.to_numeric(ruca.PrimaryRUCA, errors="coerce")
cms = cms.merge(ruca[["ZIPCode", "PrimaryRUCA"]].rename(columns={"ZIPCode": "zip5"}), on="zip5", how="left")
cms["rural"] = np.where(cms.PrimaryRUCA.isna() | (cms.PrimaryRUCA == 99), np.nan, (cms.PrimaryRUCA >= 4).astype(float))

# breach reports filed under a health-system name -> flag every member hospital
un = prov[~prov.index.isin(m.index)]
sysn = h.dropna(subset=["health_sys_id"]).drop_duplicates("health_sys_id")[["health_sys_id", "health_sys_name", "health_sys_state"]].copy()
sysn["nm"] = sysn.health_sys_name.map(norm)
hits = []
for i, b in un.iterrows():
    c = sysn[sysn.health_sys_state == b.State]
    if c.empty:
        continue
    r = process.extractOne(b.nm, c.nm.tolist(), scorer=fuzz.token_sort_ratio)
    if r and r[1] >= 92:
        hits.append(c.iloc[r[2]].health_sys_id)
print(len(hits), "system-level reports matched to", len(set(hits)), "systems")
cms["breach_any"] = ((cms.breach == 1) | cms.health_sys_id.isin(set(hits))).astype(int)

d = cms[cms.htype.isin(["Acute care", "Critical access (rural)", "Psychiatric", "Children's"])
        & cms.own.isin(["Non-profit", "For-profit", "State/local government"])].copy()
d["bedcat"] = pd.cut(d.beds, [0, 49, 199, 399, 1e6], labels=["<50", "50-199", "200-399", "400+"]).astype(str)
d["loss"] = (d.op_margin < 0).astype(float).where(d.op_margin.notna())
rows = []
for c in ["bedcat", "loss", "system", "rural"]:
    t = d[d[c].notna() & (d[c] != "nan")].groupby(c).agg(hospitals=("breach", "size"), own_name_pct=("breach", "mean"), own_or_system_pct=("breach_any", "mean"))
    t[["own_name_pct", "own_or_system_pct"]] *= 100
    rows.append(t.round(1).assign(measure=c))
save(pd.concat(rows), "table6_breach_rate_by_resources.csv")

dd = d.dropna(subset=["loss", "system", "rural"]); dd = dd[dd.bedcat != "nan"].copy()
dd["htype"] = pd.Categorical(dd.htype, ["Acute care", "Critical access (rural)", "Psychiatric", "Children's"])
dd["own"] = pd.Categorical(dd.own, ["Non-profit", "For-profit", "State/local government"])
rhs = "C(bedcat, Treatment('50-199')) + loss + system + rural + htype + own + er + C(State)"
out = {}

def fit_cluster(formula, data, cluster):
    """OLS with cluster-robust errors, using only the rows the formula keeps."""
    base = smf.ols(formula, data).fit()
    rows = base.model.data.row_labels
    return smf.ols(formula, data.loc[rows]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data.loc[rows, cluster])[0]})

for y in ["breach", "breach_any"]:
    f = fit_cluster(f"{y} ~ {rhs}", dd, "State")
    out[f"{y} (n={int(f.nobs)})"] = (f.params * 100).round(1).astype(str) + " (p=" + f.pvalues.round(3).astype(str) + ")"
b = m[["ci", "sev", "hack", "year"]].join(dd[["bedcat", "loss", "system", "rural"]], on="ci", how="inner")
for y in ["hack", "sev"]:
    f = fit_cluster(f"{y} ~ C(bedcat, Treatment('50-199')) + loss + system + rural + C(year)", b.assign(**{y: b[y].astype(int)}), "ci")
    out[f"{y} among breaches (n={int(f.nobs)})"] = (f.params * 100).round(1).astype(str) + " (p=" + f.pvalues.round(3).astype(str) + ")"
t7 = pd.DataFrame(out); t7 = t7[~t7.index.str.startswith(("C(State", "C(year", "Intercept"))]
save(t7, "table7_resource_models_pp.csv")
