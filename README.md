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

## Reproduce

Use Python 3.12.

```bash
python -m pip install -r requirements.txt
python src/benchmark.py --out results
python -m unittest discover -s tests -v
```

The benchmark generates a metrics CSV, run metadata, ROC plot, confusion matrices, PCA visualization and logistic coefficients. Generated files are local by default; no performance numbers are claimed until a run is verified.

## Repository structure

- [Benchmark implementation](src/benchmark.py)
- [Automated tests](tests/test_benchmark.py)
- [Dependencies](requirements.txt)

## Scientific limitations

This is a small, single-dataset educational benchmark. A random stratified split does not establish external clinical generalizability. Correlated features complicate coefficient interpretation; associations are not causal. The model must not be used for diagnosis or treatment decisions.

The course-related dimensionality reduction methods PHATE, UMAP, t-SNE and MAGIC are separate planned analyses, not implemented in this initial benchmark.

[Academic website](https://venusqueen.github.io/) · [Single-cell RNA-seq project](https://github.com/VenusQueen/scRNAseq-PBMC3k-Analysis)
