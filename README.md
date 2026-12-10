# Hospital Resources and HIPAA Data Breaches, 2009–2026

This project links U.S. hospital data breach reports to hospital characteristics. It asks whether
hospitals with fewer resources (small, rural or financially weaker hospitals) report breaches at
different rates, and whether their breaches differ in type and severity. It also tests whether the
2013 HIPAA Omnibus Rule changed the share of breaches involving business associates.

## Data

- 8,070 breach reports from the HHS Office for Civil Rights (breaches affecting 500 or more people)
- CMS Hospital General Information (5,435 hospitals)
- CMS Hospital Provider Cost Report, 2024 (beds and operating margin)
- AHRQ Compendium of U.S. Health Systems, 2023 (health system membership)
- USDA 2020 Rural-Urban Commuting Area codes (rural location)

See `data/README.md` for sources and file names.

## Methods

1. Combine and clean the HHS breach reports.
2. Match healthcare-provider reports to CMS hospitals within the same state by fuzzy name matching
   (token-sort similarity of 90 or more, with manual review of borderline matches).
3. Estimate which hospitals report breaches (logit and linear probability models with state fixed
   effects, standard errors clustered by state).
4. Compare breach type and severity across hospitals with year fixed effects (clustered by hospital).
5. Interrupted time series of the quarterly business-associate share around the 2013 Omnibus Rule
   (Newey-West standard errors).
6. Repeat the main results with a looser matching rule.
7. Add size, finances, health-system membership and rural location, and re-estimate.

## Main results

- 549 breach reports were matched to 424 hospitals.
- Large hospitals (400 or more beds) were about 12 percentage points more likely to report a breach.
- Critical access (rural) hospitals appeared less often, which likely reflects the 500-person
  reporting threshold rather than better security.
- When rural hospitals reported a breach, it was more often hacking (about +16 points for critical
  access hospitals and +11 points using RUCA rural codes), robust to year controls and a looser
  matching rule.
- No detectable change in the business-associate share at the 2013 Omnibus Rule.

![Share of hospitals with a breach report, by hospital type](results/figures/figure1_breach_rate_by_hospital_type.png)

![Share of breaches with a business associate present, by quarter](results/figures/figure2_business_associate_share_by_quarter.png)

All results are associations, not causal effects. See the limitations in the results report.

## How to run

1. Download the six public data files listed in `data/README.md` and place them in `data/raw/`.
2. Install the packages and run the pipeline:

```bash
pip install -r requirements.txt
cd src
python run_all.py
```

Tables are written to `results/tables/` and figures to `results/figures/`.

## Repository structure

```
data/raw/            public input files
data/work/           intermediate files (created by the pipeline, not tracked)
src/                 analysis scripts, run in order by run_all.py
results/tables/      output tables (CSV)
results/figures/     output figures (PNG)
```

## Related project

[hhs-breach-severity](https://github.com/kutub-uddin-apu/hhs-breach-severity) uses the same 8,070 HHS breach reports to predict breach severity with imbalance-aware, explainable machine learning (SHAP).

## Author

Kutub Uddin Apu

## Acknowledgment

Analysis code was developed with the assistance of an AI tool (Claude, Anthropic). The author
reviewed the code and is responsible for the research question, interpretation and conclusions.
