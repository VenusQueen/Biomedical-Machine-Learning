# Biomedical Machine Learning

**Tasnim Ansari | M.S. Bioinformatics & Computational Biology, University of Maryland**

## Project 1: Supervised classification of biomedical measurements

An educational comparison of classification methods using the public Wisconsin Diagnostic Breast Cancer dataset distributed with scikit-learn. This new portfolio implementation extends my graduate training in biomedical data analysis; it is not an original graded assignment or a clinical diagnostic system.

### Research question

How do a linear classifier and a nonlinear ensemble compare against a simple baseline when predicting the recorded benign/malignant labels from quantitative cell-nucleus measurements?

### Dataset

The dataset contains 569 observations, 30 numerical features and 212 malignant cases. The positive label is explicitly recoded as malignancy. See the [dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) for provenance.

### Methods

- Stratified 75/25 train/test partition, random seed 42.
- Five-fold stratified cross-validation on training data only.
- Prior-based dummy baseline, standardized logistic regression and random forest.
- Held-out ROC AUC, average precision, balanced accuracy and confusion matrices.
- PCA fitted on training data and applied to held-out observations.
- Standardized logistic coefficients for descriptive feature interpretation.

Scaling is fitted inside the logistic regression pipeline for each training fold. The held-out split is not used for hyperparameter selection. No external validation is claimed.

## Verified benchmark results

GitHub Actions run [47255055139](https://github.com/VenusQueen/Biomedical-Machine-Learning/actions/runs/47255055139) completed successfully, including all three tests and artifact generation.

| Model | Training CV ROC AUC (mean ± SD) | Held-out ROC AUC | Held-out average precision | Held-out balanced accuracy |
|---|---:|---:|---:|---:|
| Dummy baseline | 0.5000 ± 0.0000 | 0.5000 | 0.3706 | 0.5000 |
| Logistic regression | 0.9914 ± 0.0101 | 0.9962 | 0.9943 | 0.9567 |
| Random forest | 0.9871 ± 0.0117 | 0.9955 | 0.9930 | 0.9434 |

Logistic regression performed slightly better on this split; the small difference does not establish superiority across datasets. Results are transcribed from the successful benchmark job logs. The run artifacts include plots and full metrics. The logs reported a SciPy optimizer-options warning for logistic regression (unknown option iprint); execution nevertheless completed. This warning should be addressed when freezing the environment.

## Reproduce

Use Python 3.12.

```bash
python -m pip install -r requirements.txt
python src/benchmark.py --out results
python -m unittest discover -s tests -v
```

The benchmark generates a metrics CSV, run metadata, ROC plot, confusion matrices, PCA visualization and logistic coefficients. Generated files are local by default; the verified benchmark is reported above, with downloadable run artifacts.

## Repository structure

- [Benchmark implementation](src/benchmark.py)
- [Automated tests](tests/test_benchmark.py)
- [Dependencies](requirements.txt)

## Scientific limitations

This is a small, single-dataset educational benchmark. A random stratified split does not establish external clinical generalizability. Correlated features complicate coefficient interpretation; associations are not causal. The model must not be used for diagnosis or treatment decisions.

The course-related dimensionality reduction methods PHATE, UMAP, t-SNE and MAGIC are separate planned analyses, not implemented in this initial benchmark.

[Academic website](https://venusqueen.github.io/) · [Single-cell RNA-seq project](https://github.com/VenusQueen/scRNAseq-PBMC3k-Analysis)
