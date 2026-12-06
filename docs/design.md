# Design System — CLI, Notebook Presentation & Visualization Standards

## 1. Design Philosophy
Because this project has **no web frontend or interactive dashboard** (it delivers a CLI Python pipeline, a Kaggle-ready Jupyter Notebook, static high-DPI visual artifacts, and Markdown reports), this design system standardizes **visual data storytelling, notebook readability, and terminal UX** without inventing unnecessary web UI requirements.

* **Dual-Audience Clarity:** Every stage pairs plain-English intuition ("why this matters") with rigorous ML engineering specifications ("how leakage is prevented").
* **Zero Visual Clutter:** Legends never obscure bar values or curves; axes carry explicit units, titles state the insight, and figures export cleanly at `150 DPI`.

## 2. Semantic Color Palette
Standardized hex palette verified in [`titanic_pipeline.py`](../titanic_pipeline.py) and [`titanic_master_notebook.ipynb`](../titanic_master_notebook.ipynb):

| Semantic Role | Hex Code | Usage |
| --- | --- | --- |
| Survived / Positive | `#4c956c` | Survivor bars, survival density curves, `Has Cabin` positive signal |
| Perished / Negative | `#d95f5f` | Non-survivor bars, non-survivor distributions |
| Ensemble / Highlight | `#2a9d8f` | Soft-voting ensemble bars, ROC curve, Embarked bar highlight |
| Individual Models / Primary Neutral | `#457b9d` | Individual ML model bars, family-size bars, primary class hue |
| Secondary Category Contrast | `#e76f51` | Female contrast hue in grouped `Sex × Pclass` charts |
| Prior Benchmark Reference | `#e63946` | Dashed horizontal/vertical benchmark line (`0.76315`) |
| Baseline Reference / Test Missing | `#f4a261` | Dotted starter baseline threshold, test-set missingness bars |
| Train Missingness Accent | `#3b7dd8` | Train-set missingness bars (`01_overview_and_missingness.png`) |
| Deep Emphasis / Feature Importance | `#264653` | Top-15 feature importance horizontal bars, Title bars |
| Cohort Warm Accent | `#e9c46a` | Shared ticket cohort barplot |
| Neutral Reference / Missing Proxy | `#9e9e9e` / `#8d99ae` | `No Cabin Record` bar and ROC random diagonal |

## 3. Typography, Theme & Resolution
* **Seaborn Global Theme:** `sns.set_theme(style="whitegrid", context="notebook", palette="muted")`.
* **Export Resolution:** `dpi=150` with `plt.tight_layout()` across all 6 diagnostic PNG figures.
* **Notebook Formatting:** Section headers use Markdown `## Stage N (Step X): ...`, horizontal rules (`---`) separate stages, and blockquotes (`>`) highlight competition integrity and engineering guarantees.

## 4. Layout & Chart Guidelines
* **Multi-Panel Grids:** `1×2`, `1×3`, `2×2`, or `2×3` subplots sized proportionally (`11×5.8` to `16×9` inches) to prevent label collisions.
* **Bar Labels & Legends:**
  * Numeric value labels sit cleanly above vertical bars or `0.002` right of horizontal bars.
  * Multi-reference benchmark plots (`05_model_benchmark_comparison.png`) place the legend **above** the plot area (`loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2`) with `title(..., pad=32)` so bar value annotations are never occluded.
* **Consistent Axis Scales:** Survival probability charts fix `ylim(0, 1.0)`–`1.08` so rates remain visually comparable across subplots.

## 5. CLI Output & Notebook Presentation Structure
* **CLI Stage Banners:** 78-character `=` dividers (`print_banner`) naming the active stage, objective, and plain-English summary.
* **Metric Alignment:** Fixed-width tabular console lines showing `Model | Acc | AUC | LogLoss | F1` rounded to `4` decimal places (`5` for Kaggle `0.76315`).
* **Notebook DataFrames:** Use `display(...)` for clean HTML table rendering in Jupyter/Kaggle environments alongside formatted summary prints.

## 6. Warning, Optional Dependency & Error States
* **Log Hygiene:** Suppress benign `matplotlib.category` informational logs (`WARNING` threshold) and `wmic` loky warnings (`LOKY_MAX_CPU_COUNT=4`).
* **Graceful Fallback:** If `lightgbm`, `xgboost`, or `catboost` is unavailable in an environment, skip cleanly without crashing and adjust ensemble membership dynamically.
* **Hard Assertion States:** Stage 4 treats schema mismatches, missing `submission.csv`, NaNs, or non-binary outputs as fatal errors with explicit diagnostic messages.
