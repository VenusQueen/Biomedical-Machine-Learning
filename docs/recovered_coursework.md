# Recovered graduate coursework: machine learning

This record summarizes executed notebooks recovered from my school Colab archive. It is distinct from the five new educational benchmarks in the main README. Original assignment prompts, instructor starter code, private file references, notebook metadata and student identifiers are not redistributed. The values below are transcribed historical outputs, not fresh runs.

## Gene-expression clustering

The textbook exercise Ch12Ex13.csv contains 1,000 gene rows and 40 sample columns, described in the notebook as 20 healthy and 20 diseased samples. The historical code transposed the matrix, standardized features across samples, projected to two PCs, and used K-means (K=2, random_state=0). Two saved notebook variants give silhouettes 0.6415583181314694 and 0.6485227261534655. The code did not specify n_init; the reason for the discrepancy is unresolved. Neither silhouette measures agreement with biological labels. Hierarchical clustering used correlation distances and single, complete, average and Ward linkage; Ward requires Euclidean geometry and its correlation-distance result should not be interpreted. The portable companion uses the three compatible linkage methods and reports ARI against the stated sample ordering separately.

## Support vector machines

The Auto.csv exercise defined a high-mpg binary label relative to the median and removed mpg from predictors. Five-fold cross-validation reported linear-kernel F1 values of 0.8052, 0.8145, 0.8165 and 0.8361 for C=0.1, 1, 10 and 100. Grid-search maxima: RBF F1 0.8868381655717339 (C=0.1, gamma=0.1); polynomial F1 0.830566098300652 (C=0.1, gamma=1, degree=3). These are non-biomedical teaching data. The historical scaler was fitted before cross-validation, and tuning scores are not independent test performance. The notebook's "CV error" is 1-F1, not misclassification error. A new leakage-safe rerun would require a scaling pipeline and nested CV or a held-out test set.

## Neural networks and Gaussian classification

A saved MNIST neural-network run reported training accuracy 0.984375 and test accuracy 0.9128999710083008, training loss 0.05776024982333183 and test loss 0.38734710216522217. This is handwritten-digit coursework, not neural decoding. Other MNIST variants contain NameError outputs and unequal train/test subset sizes across model families; no fair comparative SVM/RF/NN ranking is claimed. A separate synthetic two-blob Gaussian classifier used equal priors and a shared diagonal covariance (1,000 samples; random_state=1001), reporting 0.970 training accuracy. No held-out accuracy was reported for that classifier.

## Additional recovered exercises

The original logistic-regression notebook contains sigmoid, cross-entropy, gradient descent, decision boundaries and a three-seed comparison; several cells have stored figures but no reliably recovered numerical comparison. Other notebooks cover PCA, K-means from scratch, and learning curves. The imbalanced-data demonstration used 10,000 synthetic samples in four classes (6,960, 2,008, 812, 220) and random oversampling to 6,960 each. This is a resampling demonstration, not a validated classifier. Oversampling must be restricted to training folds when used in predictive evaluation.

No originals have been edited. No numerical values from unfinished or incompatible runs are treated as confirmed findings.