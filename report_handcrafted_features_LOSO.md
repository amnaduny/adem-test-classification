# Handcrafted Eye-Tracking Features + Logistic Regression / Random Forest with LOSO

## 1. Goal

Classify **Alzheimer's disease (AD)** versus **normal controls (NC)** from binocular eye-tracking recordings using a small set of handcrafted features. The models are:

- Logistic Regression
- Random Forest

Evaluation uses Leave-One-Subject-Out (LOSO) cross-validation.

## 2. Libraries

| Library | Version | Use |
|---|---:|---|
| Python | 3.14.10 (Windows 11) | runtime |
| NumPy | 2.5.5 | numerical computation |
| pandas | 3.1.2 | tables and file handling |
| scikit-learn | 1.10.0 | pipelines, LOSO, models, metrics |
| openpyxl | >= 3.1 | reading `MMSE_MOCA.xlsx` |

## 3. Configuration and Data

| Setting | Value |
|---|---|
| `SEED` | 42 |
| `DATA_DIR` | `ADEM_TEST/` |
| `META_FILE` | `ADEM_TEST/MMSE_MOCA.xlsx` |
| `OUTPUT_DIR` | `outputs/handcrafted_features_LOSO/` |
| `CLASS_DIRS` | NC -> 0, AD -> 1 |
| `SCREEN_W x SCREEN_H` | 1920 x 1080 px |
| `TIME_SCALE` | 10 ms per timestamp unit |
| `SPIKE_PERCENTILE` | 99.5 |

Recording conditions:

- 2 presaccade tasks
- 2 antisaccade tasks
- 3 visual-search tasks
- 5 visual-attention tasks

The dataset contains **20 participants**: 10 AD and 10 NC. Every participant has 12 recordings, so the raw dataset contains **240 recordings** and **27,360 sample rows**. Clinical metadata is used only for exploration and is not used as model input.

### Dataset Summary

| Group | Mean MMSE | Mean MoCA | Mean age | Mean education |
|---|---:|---:|---:|---:|
| AD | 16.5 | 12.6 | 70.0 | 8.2 |
| NC | 27.7 | 26.8 | 71.3 | 11.0 |

No subject lacks metadata or recording files, and no folder label conflicts with the metadata label.

## 4. Data Exploration

The raw `timestamp, left_x, left_y, right_x, right_y` table has:

- 27,360 rows
- no missing or non-numeric values detected in the initial load
- unsorted timestamps in 4 recordings
- recording lengths varying by task and group

The metadata remains separate from the gaze data. In particular, MMSE and MoCA values are not added to `X`.

## 5. Preprocessing

The preprocessing pipeline is applied within each recording.

### 5.1 Timestamp and duplicate handling

1. Convert timestamp units by multiplying by `TIME_SCALE = 10`.
2. Sort rows by subject, condition, and timestamp.
3. Drop duplicate timestamps while keeping the first row.

This changes the table from 27,360 to **27,090 rows**.

### 5.2 Coordinate rounding

Before off-screen filtering, coordinates are rounded to the nearest integer pixel:

```python
df[EYE_COLS] = df[EYE_COLS].round()
```

### 5.3 Binocular off-screen rule

For each sample, both eyes are considered invalid if either eye is outside the screen rectangle:

```text
0 <= x <= 1920
0 <= y <= 1080
```

If a sample is invalid, all left-eye and right-eye coordinates are set to `NaN`. This one rule removes negative tracker codes and clamp values.

### 5.4 Spike removal

For each eye:

$$
v_i = \frac{\sqrt{\Delta x_i^2+\Delta y_i^2}}{\Delta t_i}
$$

A sample is marked as a spike if either eye speed is above the 99.5th percentile of all speeds for that eye. If one eye is a spike, both eyes become `NaN`.

NaN rows are retained. Feature calculations keep gaps explicit and do not interpolate across missing samples.

### Cleaning Results

| Step | Rows | Valid binocular rows |
|---|---:|---:|
| 1. sort and dedupe | 27,090 | 100.0% |
| 1b. round coordinates | 27,090 | 100.0% |
| 2. off-screen | 27,090 | 70.6% |
| 3. spikes | 27,090 | 69.9% |

| Group | Rows | Valid rows | Valid ratio |
|---|---:|---:|---:|
| AD | 12,892 | 8,013 | 62.2% |
| NC | 14,198 | 10,920 | 76.9% |

All 240 recordings remain available.

## 6. Feature Extraction

The feature set is small and predefined. It is not chosen using group differences.

For an eye:

$$
v_i=\frac{\sqrt{\Delta x_i^2+\Delta y_i^2}}{\Delta t_i}
$$

For every recording, the following four features are computed:

| Feature | Meaning |
|---|---|
| `vel_median` | Median gaze speed |
| `turn_angle_mean` | Mean change of gaze direction between moving steps |
| `log_bcea` | Log-transformed spatial spread (BCEA) |
| `bino_corr` | Coordination between left and right eye movements |

The three eye-based features are averaged across left and right eyes. `bino_corr` is the mean correlation of horizontal and vertical displacement for the two eyes.

`turn_angle_mean` wraps direction changes to the range `[0, pi]` and excludes steps with no movement after coordinate rounding.

The BCEA formula is:

$$
\log(1 + 2k\pi\sigma_x\sigma_y\sqrt{1-\rho^2})
$$

with `k = 1.14`.

The optional fixation-time-ratio and valid-ratio features are disabled in this notebook, so the final feature matrix contains only four features per task.

Repeated conditions are averaged into four task groups:

- `antisaccade`
- `presaccade`
- `visual_search`
- `visual_attention`

The final matrix is:

- **240 recording-level feature rows**
- **20 subjects**
- **16 subject-level features**

| Check | Result |
|---|---|
| Constant features | none |
| Highly correlated pairs (`abs(r) > 0.95`) | 1 |
| Maximum missing values in one feature column | 3 |

The feature matrix uses median imputation inside each LOSO training fold.

## 7. Exploratory Effect Sizes

Cohen's d is calculated only for exploration:

$$
d=\frac{\bar{x}_{AD}-\bar{x}_{NC}}
{\sqrt{(s_{AD}^{2}+s_{NC}^{2})/2}}
$$

The largest observed absolute effect sizes are:

| Feature | Cohen's d |
|---|---:|
| `visual_attention__turn_angle_mean` | +1.37 |
| `visual_attention__vel_median` | +1.29 |
| `visual_attention__bino_corr` | -1.00 |
| `antisaccade__bino_corr` | -0.96 |
| `visual_search__bino_corr` | -0.79 |
| `visual_attention__log_bcea` | +0.64 |
| `visual_search__turn_angle_mean` | +0.54 |
| `presaccade__turn_angle_mean` | -0.37 |
| `antisaccade__log_bcea` | -0.26 |
| `presaccade__log_bcea` | -0.22 |

These values are not used to select features. They are computed across all subjects and therefore must not be interpreted as LOSO test performance.

## 8. LOSO Modeling

### 8.1 Cross-validation

- Outer fold: each of the 20 subjects is held out once.
- Inner folds: 5-fold repeated stratified cross-validation, 3 repeats, for tuned models.
- Median imputation and standardization for Logistic Regression are fitted inside each training fold.
- Random Forest does not use scaling.
- The 20 held-out predictions are pooled before computing one set of metrics.
- Decision threshold: 0.5 for AD probability.

### 8.2 Fixed models

| Model | Configuration |
|---|---|
| Logistic Regression | `alpha = 1.0`, L2 by default, `class_weight = balanced`, `max_iter = 5000` |
| Random Forest | 300 trees, `max_features = sqrt`, `min_samples_leaf = 2`, `class_weight = balanced` |

### 8.3 Nested tuning

**Logistic Regression**

Grid:

- `alpha`: 0.01 to 100 on a log scale, 9 values
- `l1_ratio`: 0.0, 0.5, 1.0
- Inner scoring: ROC AUC

**Random Forest**

Grid:

- `max_depth`: 2, 3, None
- `min_samples_leaf`: 1, 2, 4
- `max_features`: sqrt, 0.5
- Inner scoring: ROC AUC

## 9. Main Results

| Metric | LogReg fixed | LogReg tuned | RF fixed | RF tuned |
|---|---:|---:|---:|---:|
| Accuracy | 0.65 | 0.60 | **0.70** | 0.70 |
| Balanced accuracy | 0.65 | 0.60 | **0.70** | 0.70 |
| ROC AUC | 0.78 | 0.61 | **0.78** | 0.71 |
| Sensitivity | 0.60 | 0.60 | **0.70** | 0.70 |
| Specificity | 0.70 | 0.60 | **0.70** | 0.70 |
| Precision | 0.67 | 0.60 | **0.70** | 0.70 |
| NPV | 0.64 | 0.60 | **0.70** | 0.70 |
| F1 | 0.63 | 0.60 | **0.70** | 0.70 |
| MCC | 0.302 | 0.200 | **0.400** | 0.400 |
| TP / FN / TN / FP | 6 / 4 / 7 / 3 | 6 / 4 / 6 / 4 | **7 / 3 / 7 / 3** | 7 / 3 / 7 / 3 |

Permutation-test results:

| Model | Permuted accuracy | Permuted mean chance | p-value |
|---|---:|---:|---:|
| LogReg fixed | 0.65 | 0.480 | 0.1479 |
| LogReg tuned | 0.60 | 0.550 | 0.4059 |
| **RF fixed** | **0.70** | **0.4798** | **0.0896** |
| RF tuned | 0.70 | 0.518 | 0.1961 |

The Random Forest fixed model is the strongest in classification accuracy and balanced accuracy, also in permutation-test result.

With 20 subjects, none of these permutation p-values is below 0.05. The difference between fixed and tuned models is small and should not be treated as statistically reliable.

### Hyperparameters selected per outer fold

**Logistic Regression tuned**

The most frequent selected combinations are:

| Alpha | `l1_ratio` | Folds |
|---:|---:|---:|
| 3.162 | 1.0 | 5 |
| 3.162 | 0.5 | 4 |
| 1.0 | 0.0 | 3 |

The remaining folds select several lower-alpha or higher-alpha combinations. Parameter choice is therefore not fully stable.

The final search fitted on all subjects selects approximately:

- `alpha = 3.162`
- `l1_ratio = 0.0`

**Random Forest tuned**

| `max_depth` | `max_features` | `min_samples_leaf` | Folds |
|---:|---|---:|---:|
| 2 | sqrt | 4 | 13 |
| 2 | 0.5 | 4 | 4 |
| 2 | sqrt | 1 | 2 |
| 2 | 0.5 | 2 | 1 |
| 2 | 0.5 | 1 | 1 |

The final all-subject search selects `max_depth = 2`, `max_features = sqrt`, and `min_samples_leaf = 4`.

## 10. Feature Importance

### Logistic Regression fixed coefficients

Features are standardized, so coefficient magnitudes are comparable.

| Feature | Mean coefficient | Sign consistency |
|---|---:|---:|
| `visual_attention__vel_median` | +0.819 | 1.00 |
| `visual_attention__log_bcea` | +0.704 | 1.00 |
| `visual_attention__turn_angle_mean` | +0.690 | 1.00 |
| `visual_search__bino_corr` | -0.572 | 1.00 |
| `presaccade__bino_corr` | +0.520 | 1.00 |
| `presaccade__turn_angle_mean` | -0.385 | 1.00 |
| `visual_search__log_bcea` | -0.376 | 1.00 |
| `antisaccade__bino_corr` | -0.365 | 1.00 |

The tuned Logistic Regression coefficients are more variable because of inner-fold selection. The full coefficients and selection rates are saved in:

- `lr_tuned_loso_coefficients.csv`

### Random Forest fixed importance

| Feature | Importance |
|---|---:|
| `visual_attention__turn_angle_mean` | 0.1512 |
| `antisaccade__bino_corr` | 0.1230 |
| `visual_attention__vel_median` | 0.1165 |
| `antisaccade__turn_angle_mean` | 0.0892 |
| `visual_attention__bino_corr` | 0.0801 |
| `visual_search__bino_corr` | 0.0737 |
| `presaccade__bino_corr` | 0.0651 |

The models generally emphasize visual-attention speed, direction changes, and binocular coordination. Importance does not prove causality.

## 11. Per-Subject Errors

Fixed Logistic Regression and Random Forest predictions are saved in:

- `lr_loso_predictions.csv`
- `rf_loso_predictions.csv`

The principal fixed-model cross-model errors include:

| Subject | True group |
|---|---|
| `NC/240116_zm_f` | NC |
| `AD/210823_cfr_f` | AD |
| `AD/230717_yhm_m` | AD |
| `AD/231127_lfr_f` | AD |

The final list of shared errors may differ slightly for tuned models.

## 12. Ablation by Task

Fixed Logistic Regression and Random Forest were retrained for all 16 features, each task alone, and each task removed:

| Feature set | Features | LogReg AUC | LogReg BAcc | LogReg MCC | LogReg p | RF AUC | RF BAcc | RF MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 16 | 0.78 | 0.65 | 0.302 | 0.1479 | 0.78 | 0.70 | 0.400 |
| only antisaccade | 4 | 0.59 | 0.65 | 0.302 | 0.1648 | 0.66 | 0.55 | 0.105 |
| only presaccade | 4 | 0.12 | 0.25 | -0.524 | 0.9600 | 0.38 | 0.35 | -0.302 |
| **only visual_attention** | **4** | **0.78** | **0.70** | **0.400** | **0.0779** | **0.73** | **0.75** | **0.503** |
| only visual_search | 4 | 0.46 | 0.55 | 0.101 | 0.4026 | 0.57 | 0.50 | 0.000 |
| **without antisaccade** | **12** | **0.82** | **0.80** | **0.600** | **0.0130** | **0.75** | **0.55** | **0.101** |
| without presaccade | 12 | 0.67 | 0.55 | 0.101 | 0.3996 | 0.73 | 0.65 | 0.302 |
| without visual_attention | 12 | 0.43 | 0.50 | 0.000 | 0.5275 | 0.63 | 0.55 | 0.105 |
| without visual_search | 12 | 0.69 | 0.65 | 0.302 | 0.1608 | 0.77 | 0.70 | 0.400 |

The contribution of each task, measured as `AUC(all) - AUC(without task)`, is:

| Task | LogReg | RF |
|---|---:|---:|
| antisaccade | -0.04 | +0.03 |
| presaccade | +0.11 | +0.05 |
| **visual_attention** | **+0.35** | **+0.15** |
| visual_search | +0.09 | +0.01 |

The table suggests that visual-attention features carry substantial signal, especially for Logistic Regression.

## 13. Discussion and Limitations

1. **The main result is not statistically significant.** The smallest permutation p-value among the four main models is 0.0896.
2. **The sample is very small.** One participant changes pooled accuracy by 5 percentage points.
3. **The feature set is sensitive to tracking quality.** AD valid-binocular ratio is 62.2% versus 76.9% for NC.
4. **Coordinate rounding may affect velocity and angle features.** This step is appropriate for quantized data but is not biologically neutral.
5. **Preprocessing is not interpolated.** NaN gaps prevent velocity and direction steps from bridging missing samples.
6. **One highly correlated feature pair remains.** The notebook performs a sanity check but does not remove features automatically.
7. **The tuned hyperparameters are unstable.** Several combinations are selected across outer folds.
8. **The visual-attention ablation is post-hoc.** It should not be reported as a confirmed model performance unless the task choice is fixed before seeing new data.
9. **Task-specific clinical measures are unavailable.** Antisaccade latency/error and visual-search AOI measures cannot be computed without stimulus timing and target coordinates.
10. **Two AD subjects share the same family identifier suffix.** `AD/231120_lfr_f` and `AD/231127_lfr_f` may represent the same person or duplicate-session data. If they are the same person, LOSO may not be strictly leave-one-person-out.

## 14. Conclusion

The fixed Random Forest provides the strongest result in this run: **70% accuracy**, **70% balanced accuracy**, and **0.78 ROC AUC**. The fixed Logistic Regression achieves **65% accuracy**, **65% balanced accuracy**, and **0.78 ROC AUC**. Nested tuning does not improve the Logistic Regression and adds little to Random Forest.

Permutation tests do not establish a statistically significant advantage over chance. The visual-attention ablation is informative but exploratory. A larger, independent dataset is needed to determine whether the pursuit-related features generalize and whether tuning and feature selection remain stable.
