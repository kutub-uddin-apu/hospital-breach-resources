"""Match healthcare-provider breach reports to CMS hospitals by state and name."""
import pandas as pd
from rapidfuzz import process, fuzz
from common import RAW, WORK, norm, hospital_type, ownership

df = pd.read_pickle(WORK / "breaches.pkl")
cms = pd.read_csv(RAW / "Hospital_General_Information.csv", dtype=str)
cms["nm"] = cms["Facility Name"].map(norm)
cms["htype"] = cms["Hospital Type"].map(hospital_type)
cms["own"] = cms["Hospital Ownership"].map(ownership)
cms["er"] = (cms["Emergency Services"] == "Yes").astype(int)
cms["rating"] = pd.to_numeric(cms["Hospital overall rating"], errors="coerce")

prov = df[df["Covered Entity Type"].eq("Healthcare Provider")].copy()
prov["nm"] = prov["Name of Covered Entity"].map(norm)
rows = []
for i, r in prov.iterrows():
    c = cms[cms.State == r["State"]]
    if c.empty:
        continue
    m = process.extractOne(r.nm, c.nm.tolist(), scorer=fuzz.token_sort_ratio)
    if m:
        rows.append((i, c.index[m[2]], m[1]))
prov = prov.join(pd.DataFrame(rows, columns=["bi", "ci", "score"]).set_index("bi"))
prov.to_pickle(WORK / "provider_candidates.pkl")

# Rules chosen after manual review of the 90-95 band:
#   keep score >= 90; drop the false or uncertain matches listed below;
#   drop reports whose matched CMS name is shared by more than one hospital in the state.
REJECT = {  # breach-report names whose best match was a different hospital (or uncertain)
    "Perry County Memorial Hospital",                 # matched Ray County Memorial Hospital
    "University of California Irvine Medical Center", # matched UC Davis Medical Center
    "Our Lady of the Lake Regional Medical Center",   # matched Our Lady of Lourdes RMC
    "Memorial Health System",                         # uncertain match
}
dup = cms.groupby(["State", "nm"]).size()
amb = set(dup[dup > 1].index)
m = prov[(prov.score >= 90) & ~((prov.score < 95) & prov['Name of Covered Entity'].str.strip().isin(REJECT))].copy()
m = m[[(s, cms.loc[c, "nm"]) not in amb for s, c in zip(m.State, m.ci)]]
m["ci"] = m.ci.astype(int)
m["cms_name"] = m.ci.map(cms["Facility Name"])
m = m.join(cms[["htype", "own"]], on="ci")
cnt = m.groupby("ci").size()
cms["breach"] = cms.index.isin(cnt.index).astype(int)
m.to_pickle(WORK / "matched.pkl")
cms.to_pickle(WORK / "cms.pkl")
m[["Name of Covered Entity", "State", "cms_name", "score", "htype", "own", "year", "n", "sev", "hack"]] \
    .to_csv(WORK / "matched_breaches.csv", index=False)
print(len(m), "breach reports matched to", m.ci.nunique(), "hospitals")
