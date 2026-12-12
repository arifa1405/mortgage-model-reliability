# Mortgage Credit-Risk Model Reliability Under Changing Borrower Populations

**MS Data Science Capstone Project**  
**Status:** Research completed through Notebook 21 | Updated 12 December 2026

## Project overview

Mortgage credit-risk models are trained on historical loan data, but borrower characteristics, loan products and lending conditions change over time. A model may continue to rank borrowers reasonably well while its predicted default probabilities become less reliable.

This project examines whether changes in borrower populations are associated with later deterioration in model reliability, whether drift measures can provide early warnings, and whether updating a model with more recent eligible training data improves its reliability.

Freddie Mac is the primary study. Fannie Mae is used to assess how the monitoring and retraining framework transfers to a separate mortgage dataset.

## Research questions

1. How does borrower-population drift evolve after model development?
2. Does population drift consistently indicate deterioration in discrimination or probability reliability?
3. Can observable population changes provide useful candidate warnings before credit outcomes mature?
4. Does retraining with additional historically eligible loans improve reliability on later loans?
5. Can the framework be applied to compatible Fannie Mae data, and are the broad findings consistent?

The contribution is an empirical monitoring and retraining evaluation framework, not a new drift statistic or a production-ready automatic retraining trigger. Direct identification of concept drift is outside the scope.

## Data and experimental design

| Design element | Freddie Mac primary study | Fannie Mae multi-year study |
|---|---|---|
| Origination years | 2015–2023 | 2015–2023 |
| Sampled originations | 450,000 (50,000 per year) | 450,000 (50,000 per year) |
| Eligible modeling loans | 437,668 | 430,569 under primary eligibility |
| Development period | 2015–2017 | 2015–2017 reference; also used for within-agency retraining baseline |
| Out-of-time period | 2018–2023 | 2018–2023 |
| Eligible out-of-time loans | 294,070 | 288,063 under primary eligibility |
| Primary temporal unit | Half-year | Half-year |
| Model families | Logistic Regression and XGBoost | Frozen Freddie-trained companion models; separate Fannie-trained XGBoost retraining experiment |
| Predictors | 29 origination-time features | 22 harmonized primary predictors |

The target is a binary composite credit event within the first 24 months (first-payment-relative months 0–23): serious delinquency of 90 or more days or a qualifying adverse terminal credit event. The agency-specific outcome mappings are documented in the notebooks and are not assumed to be perfectly equivalent. Ineligible loans are excluded from model evaluation rather than assigned negative labels.

Freddie Mac uses annual sample files. For Fannie Mae, Notebook 18D constructs deterministic annual samples from 40 quarterly acquisition archives covering 2015–2024, retaining loans acquired in their origination year or the following calendar year. The 2024 archives provide acquisition coverage; 2024 is not an additional origination-year evaluation cohort. Neither sample represents a complete mortgage-market census.

The initial Fannie Mae 2018-Q1 external evaluation in Notebook 17 uses actual 2018-Q1 originations present in the available acquisition file (260,244 primary eligible loans). It is distinct from the later 50,000-per-year sampled analysis.

Two population views are retained for drift: all sampled originations and target-eligible loans, each with its own pooled 2015–2017 reference. Reliability is measured on eligible loans only. This distinction is important when interpreting full-sample drift alongside eligible-loan model performance.

## Research workflow

```mermaid
flowchart TD
    A["Freddie Mac: data validation and target construction"] --> B["Feature engineering and temporal design"]
    B --> C["Develop and freeze Logistic Regression and XGBoost"]
    C --> D["Out-of-time reliability: 2018–2023"]
    B --> E["Population drift against 2015–2017"]
    D --> F["Drift–reliability linkage and candidate warnings"]
    E --> F
    F --> G["January 2023 retraining comparison"]
    G --> H["Freddie Mac research synthesis"]
    H --> I["Fannie Mae compatibility and harmonization"]
    I --> J["Freddie-trained companion models and external reliability"]
    J --> K["Multi-year Fannie drift and candidate warnings"]
    K --> L["Within-Fannie retraining comparison"]
```

### Notebook guide

The numbered milestones include supporting notebooks that preserve diagnostic and validation work.

| Notebook | Purpose |
|---|---|
| 01–02 | Understand Freddie Mac source data, inspect the 2015 sample, establish cleaning rules and explore borrower and loan characteristics. |
| 03–05 | Validate 2015–2023 originations and monthly performance; develop and apply the fixed 24-month target. |
| 06–07 | Construct the eligible modeling dataset and define the leakage-safe 29-predictor contract. |
| 08–09 | Compare annual, half-year and quarterly event support; investigate the 2018 outcome pattern. |
| 10 | Develop and freeze Logistic Regression and XGBoost baselines. |
| 11 | Evaluate frozen models on 2018–2023 cohorts. |
| 12 | Measure population drift, link drift to reliability, assess uncertainty and evaluate candidate early-warning rules. |
| 13 | Audit historically eligible update populations and fit the first updated XGBoost model. |
| 13B–13C | Compare frozen and updated models and diagnose prediction shifts and probability errors. |
| 13D–13E | Evaluate the alternative retraining policy and synthesize the Freddie Mac retraining findings. |
| 14, 14B–14G | Inspect Fannie Mae structure, timing, target and predictor compatibility; develop the harmonized feature specification. |
| 15–15B | Construct the initial external dataset and compare population characteristics. |
| 16 | Develop separate Freddie-trained companion models with shared predictors. |
| 17 | Evaluate the initial external cohort and corresponding Freddie companion-model reliability. |
| 18 and 18C–18D | Audit acquisition coverage, validate the revised schema and construct the consolidated multi-year Fannie Mae sample. |
| 19 | Evaluate multi-year external reliability using the frozen 22-feature companion models. |
| 20 | Measure external population drift and evaluate candidate early-warning rules. |
| 21 | Audit update eligibility and compare Fannie-trained frozen and updated XGBoost models on 2023 loans. |
| Freddie Audit Follow-up | Supplementary population inclusion, timing and target diagnostics. |

All notebooks are available in [notebooks/](notebooks/).

## Methods

### Model development and reliability

For the original Freddie models and the companion models, candidates are fitted using 2015–2016 data, selected on 2017 and refitted on 2015–2017 before freezing. Preprocessing is learned only from the relevant training population. Identifiers, cohort metadata and post-origination information are excluded from predictors. The baseline experiment does not use SMOTE, class weighting or probability recalibration.

Reliability measures include:

- **ROC-AUC:** ability to rank positive outcomes above negative outcomes.
- **Average precision (AP):** precision–recall performance, using scikit-learn's average precision rather than trapezoidal PR-AUC.
- **Brier score:** overall probability prediction error; it is not a calibration-only measure.
- **Risk gap:** difference between mean predicted probability and observed event rate; its absolute value measures aggregate miscalibration.
- **Calibration curves:** development-defined risk bins applied to later cohorts, with event counts and observed-rate uncertainty. Later companion analyses also report bin-dependent expected calibration error (ECE).

**Risk-gap convention:** The original Freddie evaluation (Notebook 11 and the corresponding Notebook 12 analysis) uses observed minus predicted risk. The companion and external analyses use predicted minus observed, where a positive value indicates overprediction. Convert signed values before comparing conventions; absolute gaps are unaffected. The repository includes a reporting-standardization script.

Half-year reliability and model comparisons use 1,000 loan-level bootstrap resamples where specified. Paired comparisons use the same evaluation loans and resampling indices. Report prevalence alongside AP and Brier score.

### Population drift and candidate warnings

- Population Stability Index (PSI): fixed development decile bins, duplicate cuts removed, with count smoothing of 0.5 per bin and sensitivity settings of 0.1 and 1.0.
- Wasserstein distance: numeric distribution change, with development-IQR scaling where available.
- Total variation distance: categorical distribution change.
- Separate missingness, novel-category and constant-reference checks.

Drift is measured before model imputation or category grouping. The Freddie warning analysis focuses on FICO, DTI and LTV distributions, channel distribution and DTI missingness.

Spearman correlation, cohort plots, leave-one-cohort-out checks and annual/quarterly sensitivity describe associations with reliability. They do not establish causation or independent temporal replication.

Candidate alert cutoffs are based on the maximum signal value in the six development half-years. The evaluation compares alerts against illustrative deterioration sizes and always-alert/never-alert benchmarks. The 2018-H1 reference is descriptive, not a business tolerance. The same general approach is applied to Fannie Mae using its own development distributions. The Fannie legacy minimum-disclosed FICO proxy is reported separately as a monitoring sensitivity, not a primary model input.

### Retraining evaluation

The retraining experiments use January 2023 as the decision month and evaluate frozen and updated XGBoost models on the same separate 2023 loans. The target, relevant predictor definitions, model settings and fitted development preprocessing are held fixed within each comparison.

- **Policy A:** expand training using complete earlier cohorts that satisfy the specified label-readiness proxy. Freddie uses a termination-aware proxy; Fannie uses the conservative full-window version because terminal completion timing is not retained in its consolidated dataset.
- **Policy B:** expand training using earlier individual loans whose full 24-month windows have elapsed and whose reporting proxies satisfy the decision-date requirement.

These are retrospective timing reconstructions, not verified historical deployment schedules. The Fannie 3- and 6-month lag scenarios are feasibility audits, not additional fitted model comparisons. The 2023 results do not select the training policy.

### Cross-agency evaluation

The original 29-feature Freddie models remain intact. Notebook 16 develops separate Freddie-trained Logistic Regression and XGBoost companion models using 22 shared primary predictors, plus a 24-feature FICO sensitivity specification. The initial external evaluation reports the latter as a sensitivity only; the main multi-year external evaluation uses the 22-feature models.

The Fannie retraining experiment separately fits a Fannie-only 2015–2017 XGBoost baseline and two Fannie-only expanding updates. This avoids confusing a change in training agency with the effect of retraining.

## Main findings

### Population drift and model reliability

Borrower and loan characteristics changed across the study period. However, the Freddie analysis found that drift did not consistently correspond to worsening model reliability. Relationships varied by signal, time period and metric; discrimination and probability accuracy could move in different directions.

The Freddie-trained companion models could be applied to compatible Fannie Mae data without fitting on external evaluation outcomes. The multi-year evaluation showed time-varying reliability across both agencies. This supports transfer of the analytical workflow, not a claim of equivalent performance, fully interchangeable data or universal model portability.

### Early-warning signals

The candidate rules did not establish a dependable general-purpose early-warning system. Frequent alerts captured some deterioration but also generated false alarms, while less frequent alerts could miss deterioration.

For the 11 evaluated half-years, the saved Notebook 12 and Notebook 20 alert counts are:

| Signal | Freddie Mac alerts | Fannie Mae alerts |
|---|---:|---:|
| Channel | 10 | 11 |
| LTV distribution | 10 | 10 |
| DTI distribution | 8 | 6 |
| DTI missingness | 11 | 8 |
| FICO distribution | 4 | 6 (proxy sensitivity) |

The Freddie counts come from the original primary study, not a controlled identical-predictor comparison with Fannie. Alert frequency alone does not establish warning quality. In Fannie's XGBoost Brier-worsening example (illustrative threshold 0.0025), channel alerted on every cohort, identifying all three deterioration cases but producing eight false alarms.

### Retraining findings

The following pooled 2023 point estimates come from the saved results in Notebooks 13E and 21. Comparisons are within each agency, using the same evaluation loans within that agency.

| Study | XGBoost model | ROC-AUC ↑ | AP ↑ | Brier ↓ | Absolute risk gap ↓ |
|---|---|---:|---:|---:|---:|
| Freddie | Frozen | 0.7866 | 0.0593 | 0.01710 | 0.56 pp |
| Freddie | Policy A | 0.7610 | 0.0535 | 0.02267 | 6.20 pp |
| Freddie | Policy B | 0.7765 | 0.0561 | 0.02207 | 5.49 pp |
| Fannie | Frozen | 0.6448 | 0.01986 | 0.01285 | 1.72 pp |
| Fannie | Policy A | 0.6505 | 0.02117 | 0.02081 | 8.09 pp |
| Fannie | Policy B | 0.6479 | 0.02073 | 0.02103 | 8.22 pp |

pp = percentage points. Higher ROC-AUC and AP are preferred; lower Brier score and absolute risk gap are preferred. Point estimates should be interpreted with the paired uncertainty results in the notebooks.

Neither tested Freddie retraining policy improved the overall 2023 reliability profile. The Fannie updates produced small increases in ranking point estimates but substantially worsened probability accuracy and overprediction. These results demonstrate why additional training data or improved ranking alone should not be treated as proof of improved reliability. They do not establish that all retraining methods are ineffective.

## Conclusion and limitations

The research supports a monitoring approach that combines population drift, observed model reliability, outcome availability and controlled intervention comparisons. Drift is a reason to investigate, not sufficient evidence to retrain. The tested updating policies did not deliver an overall reliability improvement, and the broad trade-off was observed again in the Fannie experiment.

The framework can be applied to compatible external data after schema, outcome and population checks. This is evidence of workflow transferability, not prospective validation of warning thresholds or a guarantee of generalization to every lender.

Important limitations:

- All analyses are retrospective. The complete development labels were not available in January 2018, and historical reporting proxies do not establish exact publication dates.
- Target eligibility is reconstructed using observed histories; verified operational lead time and prospective alert performance are not established.
- Evaluation cohorts were previously explored. Reusing them does not create independent confirmation.
- There are relatively few temporal observations, overlapping 24-month outcome windows and shared economic conditions.
- Loan-level bootstrap intervals are conditional on the fitted models and do not capture all temporal dependence, common shocks or training uncertainty.
- AP and Brier scores depend on prevalence. Metric changes do not necessarily indicate the same type of degradation.
- Agency-specific target definitions, acquisition coverage, product mix and predictor semantics differ. The FICO proxy is not certified equivalent; strict eligibility is a sensitivity analysis.
- The tested January 2023 expanding updates are limited interventions. Rolling windows, recalibration, alternative settings and prospective decision rules require separate evaluation.
- No validated business tolerance, automatic retraining trigger, economic benefit or causal agency effect is claimed.

## Repository structure

```text
notebooks/       Research notebooks through milestone 21 and supporting audits
src/             Reusable data preparation, feature and evaluation modules
scripts/         Reporting and supporting utilities
tests/           Automated validation tests
docs/            Research and compatibility decision records
data/raw/        Local provider data (not distributed)
data/interim/    Local intermediate artifacts
data/processed/  Local generated datasets, reports and model artifacts
requirements.txt Python dependencies
```

## Reproducing the research

### Environment setup

Clone the repository and create a Python virtual environment. For Windows PowerShell:

```powershell
git clone https://github.com/arifa1405/mortgage-model-reliability.git
cd mortgage-model-reliability
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open the repository in VS Code or Jupyter and select the project virtual environment as the notebook kernel.

### Data and execution

1. Obtain Freddie Mac and Fannie Mae source files from the official providers under their data access terms. Use the file layouts and acquisition coverage described in the notebooks.
2. Place the files in the local data directories expected by the notebook configuration cells. Adjust local paths as needed.
3. Execute the Freddie data preparation, baseline development, reliability, drift and retraining notebooks in dependency order (01–13E).
4. Execute the Fannie compatibility, dataset construction, companion-model and external analysis notebooks (14–21), following their saved-artifact dependencies. The multi-year construction uses the acquisition archives described in Notebook 18D and can require substantial disk space and processing time.
5. Use the generated manifests and configuration cells to select the appropriate completed runs. Some notebooks intentionally require existing local artifacts or explicit path overrides rather than automatically selecting the newest run.

Raw loan records, generated Parquet files, loan-level predictions and serialized models are not distributed through Git. Saved notebook outputs can be inspected on GitHub without rerunning the pipeline. Aggregate reports and standalone artifacts not tracked in Git must be regenerated locally. The requirements file specifies dependencies, but is not an exact environment lockfile.

Notebook 13D includes a clearly labeled archived-results section from the November 11, 2026 experiment, including reliability metrics, paired bootstrap comparisons and the calibration figure. These archived results are not newly executed cell outputs. Notebook 13E incorporates the same comparison in its final synthesis. A complete fresh reproduction requires the local data and artifacts and is separate from inspecting the committed results.

## Source documentation

- [Freddie Mac Single-Family Loan-Level Dataset General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)
- [Freddie Mac Release 47 disclosure changes](https://www.freddiemac.com/fmac-resources/research/pdf/disclosure-changes-summary.pdf)
- [Freddie Mac historical disclosure changes](https://capitalmarkets.freddiemac.com/crt/docs/pdfs/historical-disclosure-changes.pdf)
- [Fannie Mae Single-Family Loan Performance Data file layout and glossary (July 2024)](https://capitalmarkets.fanniemae.com/sites/capmrkt/files/2024-07/crt-file-layout-and-glossary.pdf)
- [Fannie Mae disclosure enhancements](https://capitalmarkets.fanniemae.com/credit-risk-transfer/single-family-credit-risk-transfer/enhance-credit-risk-transfer-disclosures)

The source documentation, compatibility audits and research literature informed the design. This repository records the completed empirical analysis through Notebook 21 and its supporting diagnostics.
