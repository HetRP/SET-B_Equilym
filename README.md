# Wine Cultivar Classification (Set B)

A three-class classifier that tells which of three cultivars a wine comes from, using 13 chemical measurements. The repository holds the whole workflow: data exploration, a leakage-safe training pipeline, cross-validation, one final evaluation on held-out data, a saved inference pipeline, a command-line prediction script and an optional REST API.

**Final model:** `StandardScaler → LogisticRegression`, saved as `model/model.joblib`.
On the held-out test set it reaches **accuracy 0.972 and macro F1 0.971**: 1 error out of 36 samples. Its 5-fold cross-validation macro F1 is **0.980 ± 0.031**.

---

## 1. Project structure

```
.
├── train.py                 # EDA, split, CV, test evaluation, scaling experiment, saves the model
├── predict.py               # command-line prediction for one sample of 13 measurements
├── app.py                   # optional FastAPI service: POST /predict, GET /health
├── wine_utils.py            # shared feature order, input validation, range checks
├── requirements.txt
├── example_input.json       # valid example input (a held-out class_0 sample)
├── examples/
│   ├── class_0_sample.json  # one correctly predicted held-out sample per cultivar
│   ├── class_1_sample.json
│   ├── class_2_sample.json
│   └── misclassified_134.json   # the single test-set error, used in section 8
├── model/
│   ├── model.joblib         # full inference pipeline (scaler + classifier)
│   └── model_metadata.json  # feature order, classes, training ranges, metrics, versions
└── outputs/
    ├── train_log.txt        # full console output of the last training run
    ├── eda/                 # first 10 rows, class balance, summaries, correlations, ANOVA ranking
    ├── figures/             # all plots (listed in section 12)
    └── metrics/             # CV results, test results, reports, errors, scaling experiment
```

## 2. System requirements

| Item | Requirement |
|---|---|
| Python | **3.11 or later** (tested with 3.13.4). This meets the "3.10 or later" condition; the pinned pandas 3.0 and scikit-learn 1.8 need 3.11+. |
| OS | Windows, macOS or Linux |
| Hardware | Any CPU. No GPU. Training takes a few seconds and needs less than 500 MB of RAM. |
| Network | Only for `pip install`. The dataset ships inside scikit-learn, so no download is needed. |

## 3. Installation

```bash
# 1. create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. install the pinned dependencies
pip install -r requirements.txt
```

## 4. Exact commands

### Train (reproduces every figure, metric and the model)

```bash
python train.py
```

This recreates everything under `outputs/`, plus `model/model.joblib`, `model/model_metadata.json`, `example_input.json` and `examples/`. All randomness is fixed with `random_state=42`, so reruns give the same numbers. To keep a log, run `python train.py > outputs/train_log.txt`.

### Predict a new sample

The 13 values must follow this order. `python predict.py --show-features` prints it.

| # | feature | # | feature |
|---|---|---|---|
| 1 | alcohol | 8 | nonflavanoid_phenols |
| 2 | malic_acid | 9 | proanthocyanins |
| 3 | ash | 10 | color_intensity |
| 4 | alcalinity_of_ash | 11 | hue |
| 5 | magnesium | 12 | od280/od315_of_diluted_wines |
| 6 | total_phenols | 13 | proline |
| 7 | flavanoids | | |

```bash
# a) 13 numbers on the command line
python predict.py 13.2 1.78 2.14 11.2 100 2.65 2.76 0.26 1.28 4.38 1.05 3.40 1050

# b) a JSON file: either a list of 13 numbers or an object keyed by feature name
python predict.py --json example_input.json
python predict.py --json examples/class_2_sample.json
python predict.py --json examples/misclassified_134.json
```

Example output (command a):

```json
{
  "cultivar_id": 0,
  "cultivar_name": "class_0",
  "probabilities": { "class_0": 0.9927, "class_1": 0.0072, "class_2": 0.0001 },
  "warnings": []
}
```

**Input validation.** predict.py rejects, with exit code 2 and a JSON error message:
- a count other than 13 values;
- non-numeric text, booleans, `NaN` or `inf`;
- a JSON object whose keys are not exactly the 13 feature names.

A value outside the range seen in training is **not** rejected, because it may be genuine. It produces a `warnings` entry, since that is the usual sign of a unit or scale mismatch (see section 9).

### Optional: REST API (bonus)

```bash
uvicorn app:app --reload
# interactive docs: http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.40, 1050]}'
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" `
  -Body '{"features": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.40, 1050]}'
```

`features` can also be an object keyed by feature name. Invalid input returns HTTP 422 with the same messages as predict.py. `GET /health` returns the loaded model's name and the expected feature order.

## 5. Dataset

- **Source:** UCI Wine dataset, as shipped with scikit-learn: `sklearn.datasets.load_wine()`. Documentation: <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html>. Original data: Forina, M. et al., *PARVUS*, via the UCI Machine Learning Repository.
- **Size:** 178 samples, 13 continuous chemical features, 3 cultivar classes (`class_0`, `class_1`, `class_2`).
- Public data. It contains no personal, banking or medical records.

## 6. Task 1: Exploratory data analysis

Files: `outputs/eda/` and `outputs/figures/01` to `04`.

| Check | Result |
|---|---|
| Size | 178 rows × 13 features |
| Missing values | 0 |
| Duplicate rows | 0 |
| Class balance | class_0: 59 (33.1 %), class_1: 71 (39.9 %), class_2: 48 (27.0 %). Mildly imbalanced. |

**Figures:** class balance (`01`); distributions of **flavanoids, proline and color_intensity** by cultivar (`02`); 13 × 13 correlation heatmap (`03`); flavanoids vs proline scatter (`04`).

**Most discriminating features.** Ranked by one-way ANOVA F-statistic (between-class variance over within-class variance): flavanoids (F = 234), proline (208), od280/od315 (190), alcohol (135) and color_intensity (121). The weakest are magnesium (12) and ash (13). This ranking is descriptive only. It is **not** used for feature selection; all 13 features go into the model, so no information from the test set can leak through it.

**Observation 1: each top feature separates a different pair of cultivars.**
- **Flavanoids** cleanly isolate class_2 (median 0.69, against 2.03 for class_1 and 2.98 for class_0).
- **Proline** isolates class_0 (median 1095, against 495 and 628).
- **Color intensity** separates class_1 (median 2.90) from class_2 (7.55).

No single feature separates all three classes, but two features together almost do (`04_flavanoids_vs_proline.png`). That is why simple models already reach about 97 %.

**Observation 2: the features are strongly correlated and on very different scales.**
- **Correlations.** Total phenols, flavanoids and od280/od315 are highly correlated (r = 0.86, 0.79, 0.70), so they carry overlapping information.
- **Scales.** Standard deviations range from 0.12 (nonflavanoid_phenols) to 315 (proline). In raw units, proline alone accounts for **99.7 % of the total variance**, so an unscaled Euclidean distance is almost a proline-only distance. This motivates the scaling in Task 2.

## 7. Tasks 2 and 3: Preprocessing, split and cross-validation

**Split.** `train_test_split(test_size=0.2, stratify=y, random_state=42)` gives 142 training and 36 test rows.

| | class_0 | class_1 | class_2 |
|---|---|---|---|
| train | 47 | 57 | 38 |
| test | 12 | 14 | 10 |

**Leakage-safe preprocessing.** `StandardScaler` sits inside an sklearn `Pipeline` together with the classifier.
- **In cross-validation**, `cross_validate` clones and refits the whole pipeline on each set of 4 training folds. The scaler's mean and standard deviation therefore never include the validation fold.
- **For the final model**, the pipeline is fitted once on the 142 training rows.
- **Check.** train.py asserts that the fitted scaler's `mean_` equals the training-set mean and differs from the full-data mean.
- **Test set use.** The test set is used exactly once, after model selection by CV.

**Why KNN is scale-sensitive.** KNN classifies by Euclidean distance, $d(a,b)=\sqrt{\sum_j (a_j-b_j)^2}$. Each feature adds its squared difference in raw units. A 100-unit gap in proline (typical) therefore outweighs a 3-unit gap in flavanoids, the best predictor, by a factor of more than 1000. The neighbours end up chosen almost entirely by proline. Standardising each feature to mean 0 and SD 1 gives every feature an equal starting weight. Logistic regression is less sensitive in principle, since its coefficients can absorb scale, but scaling still helps its L2 penalty and solver convergence.

**Models**, all evaluated with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set only:
- **Baseline:** `DummyClassifier(strategy="most_frequent")`.
- **Classifier 1:** `StandardScaler → LogisticRegression` (L2, C = 1, lbfgs, max_iter = 5000).
- **Classifier 2:** `StandardScaler → KNeighborsClassifier`, k ∈ {1, 3, 5, 7, 9, 11, 15, 21}.
- **Scaling ablation:** the same KNN grid **without** a scaler.

**Cross-validation results** (`outputs/metrics/cv_results.csv`, figure `05`):

| Model | CV accuracy (mean ± sd) | CV macro F1 (mean ± sd) |
|---|---|---|
| Dummy (most_frequent) | 0.401 ± 0.012 | 0.191 ± 0.004 |
| **Logistic Regression (scaled)** | **0.979 ± 0.031** | **0.980 ± 0.031** |
| KNN k=1 (scaled) | 0.923 ± 0.038 | 0.924 ± 0.040 |
| KNN k=3 (scaled) | 0.937 ± 0.028 | 0.939 ± 0.030 |
| KNN k=5 (scaled) | 0.951 ± 0.039 | 0.951 ± 0.041 |
| KNN k=7 (scaled) | 0.958 ± 0.045 | 0.958 ± 0.046 |
| KNN k=15 (scaled), best k | 0.958 ± 0.038 | 0.959 ± 0.039 |
| KNN k=21 (scaled) | 0.958 ± 0.045 | 0.958 ± 0.046 |
| KNN k=1 (UNSCALED), best unscaled k | 0.754 ± 0.076 | 0.747 ± 0.072 |
| KNN k=5 (UNSCALED) | 0.705 ± 0.043 | 0.685 ± 0.038 |

**What the cross-validation shows:**
- **Scaling** raises KNN's macro F1 from about 0.69–0.75 to about 0.92–0.96, at every k.
- **The choice of k** matters much less: scaled KNN is flat between 0.95 and 0.96 for k ≥ 5. k = 15 was chosen by the rule "highest mean CV macro F1, then lower SD", but k = 7, 11, 15 and 21 differ by under 0.001, which is noise.
- **Logistic regression** is best on CV. All models beat the dummy baseline by a wide margin.

## 8. Task 4: Held-out evaluation and error analysis

**Test results** (36 samples, `outputs/metrics/test_results.csv`, `classification_reports.txt`, figures `06` and `07`):

| Model | Test accuracy | 95 % CI (Wilson) | Test macro F1 | 95 % CI (bootstrap) | Errors |
|---|---|---|---|---|---|
| Dummy | 0.389 | [0.248, 0.551] | 0.187 | [0.121, 0.238] | 22 |
| **Logistic Regression (selected)** | **0.972** | [0.858, 0.995] | **0.971** | [0.892, 1.000] | 1 |
| KNN k=15 (scaled) | 1.000 | [0.904, 1.000] | 1.000 | n/a | 0 |
| KNN k=1 (unscaled) | 0.778 | [0.619, 0.883] | 0.773 | [0.620, 0.898] | 8 |

**Selected model per class** (test set):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| class_0 | 1.000 | 1.000 | 1.000 | 12 |
| class_1 | 0.933 | 1.000 | 0.966 | 14 |
| class_2 | 1.000 | 0.900 | 0.947 | 10 |
| **macro avg** | 0.978 | 0.967 | **0.971** | 36 |

**Confusion matrix of the selected model** (rows = true, columns = predicted; `06_confusion_matrix_selected.png`):

| | pred class_0 | pred class_1 | pred class_2 |
|---|---|---|---|
| **true class_0** | 12 | 0 | 0 |
| **true class_1** | 0 | 14 | 0 |
| **true class_2** | 0 | 1 | 9 |

**Macro F1 vs accuracy.**
- **Accuracy** is the share of all predictions that are correct, so every *sample* counts equally and large classes dominate.
- **Macro F1** computes F1 (the harmonic mean of precision and recall) for each class separately and averages them unweighted, so every *class* counts equally.

The dummy model shows the difference. Predicting "class_1" for everything gives 39 % accuracy, which sounds passable. Its macro F1 is 0.19, because two of the three classes get F1 = 0. Macro F1 exposes a model that ignores a minority class. Accuracy hides it.

**Uncertainty on a small dataset.**
- **Coarse test scores.** With 36 test samples, one sample is 2.8 percentage points, so test accuracy can only move in steps of 2.8 %.
- **Wide intervals.** The 95 % interval on logistic regression's 97.2 % runs from roughly 86 % to 99.5 %, and KNN's "perfect" 100 % is compatible with a true accuracy as low as about 90 %. The 0/1-error gap between the two models is well inside these intervals, so the test set alone **cannot** tell them apart.
- **Fold-to-fold variation.** Each validation fold has only about 28 samples, and the CV fold SD is about ±3–4 points.
- **Few errors to analyse.** The class_2 recall of 0.90 rests on a single sample.

For these reasons every figure is reported as CV mean ± SD plus a confidence interval, not as a single number. Repeated CV or nested CV would tighten the estimates further.

**Model selection.**
- **The rule**, fixed before the test set was used: pick the required classifier with the highest mean CV macro F1, breaking ties by lower SD.
- **The result:** logistic regression (0.980 ± 0.031), ahead of KNN k=15 (0.959 ± 0.039).
- **The check:** on the test set, logistic regression scores 0.971. That agrees with its CV estimate, so the choice generalises.
- **Why not KNN?** KNN scored 1.000 on the test set, but switching to it *because* of that would be choosing a model on the test set, and the difference is one sample.
- **Other reasons for logistic regression:**
  - its class probabilities are smoother, whereas KNN with k=15 can only output multiples of 1/15;
  - it does not need to store the training data;
  - its coefficients can be inspected to explain a prediction.

**Explaining the misclassification** (`examples/misclassified_134.json`, `outputs/metrics/misclassified_test_samples.csv`).
- **The error.** Test sample **#134** is truly class_2 but was predicted class_1, with probabilities class_1 = 0.54, class_2 = 0.45 and class_0 = 0.01. The model was nearly undecided.
- **Evidence for class_2.** After scaling, its flavanoids (z = −1.48), hue (−0.88) and od280/od315 (−1.60) sit close to the class_2 centroid. These push the decision towards class_2.
- **Evidence for class_1.** Its malic acid is low (z = −1.00, against a class_2 mean of +0.89) and its alcohol is low (−0.58, against +0.17), both class_1-like.
- **The tie-breaker.** Its color intensity (z = +0.20) sits between the class_1 mean (−0.86) and the class_2 mean (+1.03), so this usually decisive feature does not help. The model's intercept favours class_1, the most common class, which tips the result.

It is a genuinely borderline wine, not a pipeline bug. Scaled KNN with k = 15 classifies it correctly, but only just: 9 of its 15 nearest training neighbours are class_2 and 6 are class_1 (p = 0.60 vs 0.40), which confirms the sample sits on the class_1/class_2 boundary.

To reproduce: `python predict.py --json examples/misclassified_134.json`.

## 9. Special reasoning question

> *How might the predicted class change if color intensity is recorded on a very different scale from the other attributes?*

It depends on the model and on **where** the scale difference appears. train.py tests both cases (`outputs/metrics/scaling_experiment.csv`, figure `08`).

**A. Colour intensity is on a different scale in both training and prediction data** (for example, recorded in different units, ×1000).
- **Unscaled KNN changes completely.** In raw units, proline dominates the distance (99.7 % of the variance). After ×1000, color_intensity takes 98.4 % of the variance, so KNN becomes almost a *colour-only* classifier. Neighbours, and therefore predictions, are now chosen by colour intensity alone, whatever the other 12 measurements say.
  - Here CV macro F1 happened to *rise* (0.747 → 0.912), because colour intensity is a better single predictor than proline.
  - The point is that the model's behaviour is driven by an arbitrary unit choice, not by the chemistry. A different unit change could just as easily make it worse.
  - Colour intensity alone cannot separate class_0 from class_2 (their ranges overlap at 4–9; figure `02`), so those two cultivars get confused.
- **Scaled pipelines don't change at all.** With StandardScaler, rescaling a feature by a constant gives exactly the same standardised values. KNN + scaler (0.959) and logistic regression + scaler (0.980) gave identical CV and test results before and after ×1000.

**B. The model was trained on normal units, but a new sample arrives in different units.** This is the dangerous real-world case: no scaler can fix it, because the scaler's mean and SD were learned from the old units.
- **×10:** the saved model sends **all 36 test samples to class_2**, since a huge colour intensity is the strongest class_2 signal. Accuracy falls from 0.972 to 0.278, and 27 of 36 predictions change.
- **×1000:** the same result as ×10.
- **×0.1:** 5 predictions change, mostly towards class_1, which has the lowest colour intensity. Accuracy falls to 0.833.

**Mitigation in this project.**
1. Scaling lives inside the pipeline, so case A cannot happen silently.
2. predict.py and the API compare every input to the training range and warn about out-of-range values. For example, `color_intensity=4380 is outside the training range [1.28, 13]; check units/scale`. Units should also be documented and checked at data entry.

## 10. Decisions

| Decision | Reason |
|---|---|
| Baseline = most-frequent Dummy | The simplest reference. Any useful model must beat 39 % accuracy and 0.19 macro F1. |
| Classifiers = logistic regression and KNN | A linear, probabilistic model against a distance-based one, which shows the scaling effect clearly. |
| StandardScaler inside the Pipeline | Prevents leakage in CV and at test time, and the saved model carries its own preprocessing. |
| Selection by CV macro F1 | Macro F1 suits imbalanced multiclass data, and CV uses 142 samples instead of 36. |
| k grid 1–21 | Covers very local (k = 1) to smooth (k = 21) behaviour. Larger k would approach the size of a class in a fold. |
| All 13 features kept | The dataset is small and there are no missing values. Feature selection would add variance and leakage risk for little gain. |
| Range warnings instead of rejection | Out-of-range values may be real, but users should be told about likely unit errors. |

## 11. Known limitations

- **Small data.** With 178 samples and 36 test samples, metric estimates have wide intervals (section 8). The model would need validation on new wines before any real use.
- **Narrow population.** All samples are wines from one region of Italy, from three specific cultivars. The model cannot recognise a fourth cultivar. It will always pick one of the three, even for an unrelated wine.
- **No calibration study.** Probabilities come from logistic regression's softmax. They are reasonable but were not checked with a calibration curve, which the data is too small to support reliably.
- **Hyperparameters.** Logistic regression uses default regularisation (C = 1) and was not tuned. KNN's k was tuned on a coarse grid.
- **Unit sensitivity at inference** (section 9). The model trusts that inputs use the same units as the training data. Out-of-range inputs only produce a warning.
- **Saved model compatibility.** `model.joblib` is tied to the pinned scikit-learn version. With another version, rerun `python train.py`; it takes a few seconds.

## 12. Output files

| File | Content |
|---|---|
| `outputs/figures/01_class_balance.png` | Cultivar counts |
| `outputs/figures/02_feature_distributions.png` | Flavanoids, proline and color_intensity by cultivar |
| `outputs/figures/03_correlation_heatmap.png` | 13 × 13 Pearson correlations |
| `outputs/figures/04_flavanoids_vs_proline.png` | Two-feature scatter by cultivar |
| `outputs/figures/05_knn_k_curve_scaled_vs_unscaled.png` | CV macro F1 against k, scaled vs unscaled |
| `outputs/figures/06_confusion_matrix_*.png` | Labelled 3 × 3 test confusion matrices |
| `outputs/figures/07_model_comparison.png` | CV vs test macro F1 for all finalists |
| `outputs/figures/08_scaling_experiment.png` | Effect of rescaling color_intensity |
| `outputs/metrics/cv_results.csv` | Every CV run, with per-fold scores |
| `outputs/metrics/test_results.csv` | Test metrics, confidence intervals and per-class precision/recall/F1 |
| `outputs/metrics/classification_reports.txt` | Full sklearn reports and confusion matrices |
| `outputs/metrics/misclassified_test_samples.csv` | Every test error of every model, with probabilities |
| `outputs/metrics/scaling_experiment.csv` | Special-question experiment |
| `outputs/metrics/distance_dominance_by_feature.csv` | Variance share per feature, raw and rescaled |

## 13. References and AI-assistance disclosure

- **Dataset:** scikit-learn `load_wine` (UCI Wine dataset; Forina et al.).
- **Libraries:** scikit-learn, pandas, NumPy, Matplotlib, seaborn, joblib, FastAPI, Uvicorn and Pydantic, used through their public APIs and documentation.
- **AI assistance:** This solution was developed with substantial help from an AI assistant, which drafted the code and this README. I directed the work and made the design decisions: the choice of models, the selection rule, the final model and the packaging. I have reviewed and run all of the code and can explain every part of it.
