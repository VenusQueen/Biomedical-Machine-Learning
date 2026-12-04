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
python -m unittest discover -s tests -p test_benchmark.py -v
```

The benchmark generates a metrics CSV, run metadata, ROC plot, confusion matrices, PCA visualization and logistic coefficients. Generated files are local by default; the verified benchmark is reported above, with downloadable run artifacts.

## Repository structure

- [Benchmark implementation](src/benchmark.py)
- [Automated tests](tests/test_benchmark.py)
- [Dependencies](requirements.txt)

## Scientific limitations

This is a small, single-dataset educational benchmark. A random stratified split does not establish external clinical generalizability. Correlated features complicate coefficient interpretation; associations are not causal. The model must not be used for diagnosis or treatment decisions.

## Project 2: Comparative gene-expression embeddings

This exploratory benchmark uses the [Golub leukemia expression dataset (OpenML 1104)](https://www.openml.org/search?id=1104&type=data), with 72 samples and 7,129 expression features. Constant features are removed, remaining features standardized, and up to 30 principal components retained as a common input to PCA, t-SNE, UMAP and PHATE. Labels do not enter embedding optimization. K-means uses two clusters based on the known dataset design; reference labels are used for visualization and external evaluation.

Metrics include trustworthiness and five-neighbor overlap relative to the common PCA input, embedding-space silhouette, adjusted Rand index, normalized mutual information and elapsed embedding time (including first-use initialization). All analyses use seed 42. These are exploratory in-sample comparisons, not held-out predictive performance or evidence of biological trajectories. A separate multi-seed experiment evaluates embedding stability; sensitivity to preprocessing remains to be evaluated.

```bash
python -m pip install -r requirements-embedding.txt
python src/embeddings.py --out results/embeddings
python src/embeddings.py --synthetic --out results/synthetic
python -m unittest discover -s tests -v
```

The real-data command requires network access to OpenML; the synthetic smoke test is explicitly separate and cannot establish biological findings. Outputs include a four-panel embedding figure, coordinates and cluster assignments, metrics and metadata. MAGIC imputation is implemented in a separate controlled simulation study. The newly written analysis extends the coursework concepts and is not an original submitted assignment.

Reference: Golub et al. (1999), Molecular classification of cancer: class discovery and class prediction by gene expression monitoring, Science 286, 531–537.

## Verified embedding results

[GitHub Actions run 47256840500](https://github.com/VenusQueen/Biomedical-Machine-Learning/actions/runs/47256840500) successfully completed the synthetic tests and the separate real-data experiment. The following values are from the real-data execution logs, not the synthetic fixture.

| Method | Trustworthiness | Neighbor overlap | Silhouette | ARI | NMI |
|---|---:|---:|---:|---:|---:|
| PCA | 0.773394 | 0.330556 | 0.407054 | 0.211155 | 0.154670 |
| t-SNE | 0.842187 | 0.533333 | 0.444187 | 0.099557 | 0.089210 |
| UMAP | 0.778168 | 0.413889 | 0.446596 | 0.137594 | 0.094393 |
| PHATE | 0.723177 | 0.302778 | 0.570308 | 0.065165 | 0.060774 |

t-SNE preserved local neighborhoods best under this preprocessing and parameterization. PHATE had the highest internal silhouette, while PCA had the highest external ARI; all ARI scores were low. Geometric separation is not equivalent to biological class recovery. These are single-seed exploratory results.

## Project 3: Regression and regularization

An educational regression benchmark using scikit-learn's public diabetes dataset (442 observations, 10 baseline variables, quantitative disease progression outcome). The code compares a dummy mean predictor, ordinary least squares, ridge and lasso. Scaling and regularization selection occur within training-only five-fold cross-validation; final evaluation uses a held-out 25% split with seed 42.

```bash
python -m pip install -r requirements.txt
python src/regression.py
python -m unittest discover -s tests -p test_regression.py -v
```

### Verified regression results

[GitHub Actions run 47257076300](https://github.com/VenusQueen/Biomedical-Machine-Learning/actions/runs/47257076300) completed successfully.

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| Baseline | 78.1424 | 74.8812 | 65.5274 | -0.0140 |
| Linear | 56.1186 | 53.3696 | 41.5485 | 0.4849 |
| Ridge | 56.0711 | 53.3182 | 41.5073 | 0.4859 |
| Lasso | 56.0556 | 53.2820 | 41.4847 | 0.4866 |

Selected alpha: ridge 1, lasso 0.1. The marginal differences do not establish general superiority. This benchmark is educational, not an independently validated clinical prediction tool. All values are transcribed from the successful execution logs.

## Project 4: Controlled MAGIC imputation experiment

The supplementary implementation in [src/imputation.py](src/imputation.py) simulates 180 cells, 60 genes and three latent populations using Poisson counts with population-specific rates. It independently masks approximately 20% of nonzero entries, transforms counts with log1p and compares MAGIC (knn=5, diffusion time=3, 20 PCs) with zero and gene-mean baselines across seeds 42, 43 and 44. Masked-entry RMSE measures reconstruction; unmasked-entry RMSE measures distortion. The simulated complete matrix is used only for evaluation. This is a synthetic masking experiment, not a realistic model of all single-cell dropout mechanisms or evidence of performance on real tissue.

## Project 5: Multi-seed embedding stability

[src/stability.py](src/stability.py) repeats PCA, t-SNE, UMAP and PHATE at seeds 42, 43 and 44 on the same preprocessed leukemia expression matrix. Pairwise five-neighbor overlap and adjusted Rand index between cluster assignments assess reproducibility without requiring aligned embedding coordinates. K-means seed is fixed to isolate embedding variation as far as possible. The experiment does not assess sampling variability or parameter sensitivity.

```bash
python -m pip install -r requirements-magic.txt
python src/imputation.py
python src/stability.py
```

The dedicated [workflow](.github/workflows/stability-imputation.yml) executes both experiments and archives their metrics. Both experiments completed successfully in [GitHub Actions run 47257857170](https://github.com/VenusQueen/Biomedical-Machine-Learning/actions/runs/47257857170).

### Verified imputation results (mean across three simulation seeds)

| Method | Masked RMSE | Unmasked RMSE |
|---|---:|---:|
| Zero | 1.6887 | 0.0000 |
| Gene mean | 0.6579 | 0.6891 |
| MAGIC | 0.6205 | 0.5103 |

MAGIC reduced masked-entry error relative to both baselines in this synthetic design, but also altered unmasked measurements. This does not establish recovery of real missing biological values.

### Verified embedding stability (mean across three seed pairs)

| Method | Five-neighbor overlap | Cluster ARI |
|---|---:|---:|
| PCA | 1.000000 | 1.000000 |
| PHATE | 0.911111 | 0.962958 |
| UMAP | 0.507407 | 0.440746 |
| t-SNE | 0.702778 | 0.762764 |

PCA uses a deterministic full SVD in this experiment. Stability does not imply biological validity. Results are transcribed from successful job logs; the imputation values are arithmetic means across the three reported seeds.

### Continuous integration note

Two intermediate commits failed because the embedding tests were added before the CI dependency installation was switched to requirements-embedding.txt (missing UMAP). The subsequent corrected workflow and later full benchmark runs succeeded. No manual rerun of the obsolete commits is required. These supplementary experiments are newly developed portfolio work.

[Academic website](https://venusqueen.github.io/) · [Single-cell RNA-seq project](https://github.com/VenusQueen/scRNAseq-PBMC3k-Analysis)

## Recovered original coursework

See [historical notebook evidence and methodological audit](docs/recovered_coursework.md) and [saved metrics](reports/historical_coursework_metrics.csv). The [portable clustering adaptation](src/course_clustering.py) accepts the textbook Ch12Ex13.csv matrix (`python src/course_clustering.py Ch12Ex13.csv`). It fixes the incompatible Ward linkage and explicitly sets K-means initialization; its output has not yet been verified on the original file. These are separate from the validated supplementary benchmarks above.
