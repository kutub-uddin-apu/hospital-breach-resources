"""Combine the HHS OCR breach report exports (archive + under investigation) and clean them."""
import pandas as pd
from common import RAW, WORK

frames = []
# Order: current "under investigation" export first, then the archive.
for f in [RAW / "breach_report.csv", RAW / "breach_report_archive.csv"]:
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    cols = list(d.columns)
    # The HHS export sometimes labels columns with internal 'javax' ids.
    if cols[0].startswith("javax"):
        cols[0] = "Name of Covered Entity"
    if len(cols) > 7 and cols[7].startswith("javax"):
        cols[7] = "Business Associate Present"
    d.columns = cols
    frames.append(d)

df = pd.concat(frames, ignore_index=True).drop_duplicates(
    subset=["Name of Covered Entity", "Breach Submission Date", "Individuals Affected"])
df["n"] = pd.to_numeric(df["Individuals Affected"].astype(str).str.replace(",", ""), errors="coerce")
df["dt"] = pd.to_datetime(df["Breach Submission Date"], errors="coerce")
df = df.dropna(subset=["n", "dt"]).copy()
df["sev"] = df.n > 10000                     # severe = more than 10,000 people affected
df["year"] = df.dt.dt.year
df["hack"] = df["Type of Breach"].astype(str).str.contains("Hacking")
df["ba"] = df["Business Associate Present"].astype(str).str.strip().str.lower().eq("yes")
df.to_pickle(WORK / "breaches.pkl")
print(len(df), "breach reports,", df.year.min(), "to", df.year.max())
