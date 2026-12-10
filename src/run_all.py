"""Run the full pipeline in order."""
import runpy
from pathlib import Path
here = Path(__file__).parent
for s in ["01_clean_breaches.py", "02_match_hospitals.py", "03_hospital_type_models.py", "04_omnibus_rule_its.py",
          "05_matching_sensitivity.py", "06_resources.py", "07_figures.py"]:
    print(f"\n=== {s} ===")
    runpy.run_path(str(here / s), run_name="__main__")
