"""Shared paths and helpers."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
for p in (WORK, TABLES, FIGS):
    p.mkdir(parents=True, exist_ok=True)

STOP = r"\b(inc|llc|lp|llp|pc|pa|corp|corporation|co|the|of|and|dba|d b a|a|an)\b"


def norm(s):
    """Normalize an organization name for fuzzy matching."""
    s = str(s).lower().replace("&", " and ")
    s = re.sub(r"\bst\.?\b", "saint", s)
    s = re.sub(r"\bctr\b", "center", s)
    s = re.sub(r"\bhosp\b", "hospital", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(STOP, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hospital_type(t):
    return {
        "Acute Care Hospitals": "Acute care",
        "Critical Access Hospitals": "Critical access (rural)",
        "Psychiatric": "Psychiatric",
        "Childrens": "Children's",
        "Acute Care - Veterans Administration": "Federal (VA/DoD)",
        "Acute Care - Department of Defense": "Federal (VA/DoD)",
    }.get(t, "Other")


def ownership(o):
    if o.startswith("Voluntary"):
        return "Non-profit"
    if o in ("Proprietary", "Physician"):
        return "For-profit"
    if o in ("Government - Hospital District or Authority", "Government - Local", "Government - State"):
        return "State/local government"
    if o in ("Veterans Health Administration", "Department of Defense", "Government - Federal"):
        return "Federal"
    return "Other"


def save(df, name):
    df.to_csv(TABLES / name, index=True)
    print(f"saved {name}")
