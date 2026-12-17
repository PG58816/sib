# Intelligent Systems for Bioinformatics — Machine Learning Package (`si`)

Portfolio of machine learning algorithms implemented from scratch with NumPy and object-oriented programming,
for the curricular unit *Sistemas Inteligentes para a Bioinformática* (Master in Bioinformatics, University of Minho).

- **Author:** Joana Maia (PG58816) — pg58816@uminho.pt
- **Base repository (fork):** https://github.com/diogomcachetas/sib

## Repository structure

```
src/si/                  the package
├── base/                Estimator, Transformer, Model
├── data/                Dataset
├── io/                  read/write csv and data files
├── feature_selection/   VarianceThreshold, SelectKBest, SelectPercentile
├── statistics/          distances, f_classification, sigmoid_function
├── metrics/             accuracy, nn_accuracy, mse, rmse
├── model_selection/     splits, k-fold cross validation, grid and randomized search
├── models/              KNN, Ridge and Logistic regression (and variants)
├── neural_networks/     layers, activations, losses, optimizers, NeuralNetwork, convolutional layers
└── clustering/, decomposition/, encoding/, ensemble/   empty subpackages from the base repository
scripts/                 notebooks with the exercises (class_1 ... class_8)
tests/unit_tests/        unit tests
datasets/                datasets used in the notebooks and tests
```

## Setup

```bash
git clone https://github.com/PG58816/sib.git
cd sib
python3 -m venv uc-sib
source uc-sib/bin/activate                         # Windows: uc-sib\Scripts\activate
pip install -r requirements.txt
pip install -e .                                   # installs the si package
python -m ipykernel install --user --name uc-sib   # optional: registers the kernel for Jupyter
```

`torch` and `torchvision` are only needed to load MNIST in `class_8.ipynb` (Exercise 20); the package itself uses
only NumPy, pandas and SciPy. The first run of `class_8.ipynb` downloads MNIST (~60 MB) to `~/mnist_data`, outside
the repository.

### Tested with

Python 3.13.7 on macOS, with numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, torch 2.15.0, torchvision 0.29.2 and
pytest 9.2.0. The notebooks were run in VS Code with the `uc-sib` kernel. Other versions may give slightly
different values in the last decimal places.

## Running the tests and the notebooks

```bash
python -m pytest tests
```

Open the notebooks in `scripts/` with the `uc-sib` kernel and run them from top to bottom.

## Notebooks and classes

| Notebook | Class | Course document |
| --- | --- | --- |
| `class_1.ipynb` | Practical class 1 | Class1_P |
| `class_2.ipynb` | Practical class 2 | Class2_P |
| `class_3.ipynb` | Practical class 3 | Class3_P |
| `class_4.ipynb` | Practical class 4 | Class4_P |
| `class_5.ipynb` | Practical class 5 (backward propagation, slides "class 11") | aula11 |
| `class_6.ipynb` | Practical class 6 (training, slides "class 12") | aula12 |
| `class_7.ipynb` | Practical class 7 (hyperparameter optimization) | aula13 |
| `class_8.ipynb` | Practical class 8 (convolutional networks) | ConvNets |

## Portfolio map

| Exercise / topic | Module(s) | Notebook (section) | Tests |
| --- | --- | --- | --- |
| Dataset class | `data/dataset.py` | `class_1` | `test_dataset.py` |
| IO: `read_csv`, `write_csv`, `read_data_file`, `write_data_file` | `io/csv_file.py`, `io/data_file.py` | `class_1` | `test_csv_file.py`, `test_data_file.py` |
| Base classes: Estimator, Transformer, Model | `base/` | — | `test_base.py` |
| `train_test_split`, `accuracy`, `KNNClassifier` | `model_selection/split.py`, `metrics/accuracy.py`, `models/knn_classifier.py` | `class_2` (Extra — KNN) | `test_model_selection.py`, `test_metrics.py`, `test_models.py` |
| VarianceThreshold, `f_classification`, SelectKBest | `feature_selection/`, `statistics/f_classification.py` | — | `test_feature_selection.py`, `test_statistics.py` |
| **Exercise 1** — NumPy indexing/slicing | — | `class_1` (Exercise 1) | — |
| **Exercise 2** — `dropna`, `fillna`, `remove_by_index` | `data/dataset.py` | `class_1` (Exercise 2) | `test_dataset.py` |
| **Exercise 3** — SelectPercentile | `feature_selection/select_percentile.py` | `class_1` (Exercise 3) | `test_select_percentile.py` |
| **Exercise 6** — stratified split | `model_selection/split.py` | `class_1` (Exercise 6) | `test_model_selection.py` |
| **Exercise 7** — RMSE and KNNRegressor | `metrics/rmse.py`, `models/knn_regressor.py` | `class_1` (Exercise 7) | `test_metrics.py`, `test_models.py` |
| MSE and RidgeRegression | `metrics/mse.py`, `models/linear_regression.py` | `class_2` (Testing RidgeRegression) | `test_models.py` |
| **Exercise 8** — RidgeRegressionLeastSquares | `models/ridge_regression_least_squares.py` | — | `test_models.py` |
| Extra — Manhattan and Minkowski distances | `statistics/manhattan_distance.py`, `statistics/minkowski_distance.py` | `class_2` (Extra — KNN) | `test_statistics.py` |
| Extra — LogisticRegression with momentum and L1 | `models/logistic_regression_momentum.py`, `models/logistic_regression_l1.py` | `class_2` (Extra — LogisticRegression) | `test_models.py` |
| Sigmoid and LogisticRegression | `statistics/sigmoid_function.py`, `models/logistic_regression.py` | `class_3` | `test_statistics.py`, `test_models.py` |
| Layer and DenseLayer (forward) | `neural_networks/layers.py` | `class_4` | `test_neural_networks.py` |
| DenseLayer backward, ReLU, Sigmoid | `neural_networks/layers.py`, `neural_networks/activation.py` | `class_5` | `test_neural_networks.py` |
| **Exercise 12** — Dropout | `neural_networks/layers.py` | `class_5` (Exercise 12) | `test_neural_networks.py` |
| **Exercise 13** — Tanh and Softmax | `neural_networks/activation.py` | `class_5` (Exercise 13) | `test_neural_networks.py` |
| Losses (MSE, BCE), SGD, NeuralNetwork, XOR | `neural_networks/losses.py`, `neural_networks/optimizers.py`, `neural_networks/neural_network.py` | `class_6` (XOR) | `test_neural_networks.py` |
| **Exercise 14** — CategoricalCrossEntropy | `neural_networks/losses.py` | `class_6` (Exercise 14) | `test_neural_networks.py` |
| **Exercise 15** — Adam | `neural_networks/optimizers.py` | `class_6` (Exercise 15) | `test_neural_networks.py` |
| k-fold cross validation ("class 8" in the slides) | `model_selection/cross_validate.py` | `class_6` (Exercise 16) | `test_model_selection.py` |
| **Exercise 16** — build, train and evaluate a NN | — | `class_6` (Exercise 16) | — |
| `grid_search_cv` | `model_selection/grid_search.py` | `class_7` (grid_search_cv) | `test_model_selection.py` |
| **Exercise 17** — `randomized_search_cv`, `log_uniform` | `model_selection/randomized_search.py` | `class_7` (Exercise 17) | `test_model_selection.py` |
| **Exercise 18** — tune the NN of Exercise 16 | — | `class_7` (Exercise 18) | — |
| Conv2D, Flatten (professor's template) | `neural_networks/convolutional.py` | `class_8` (Conv2D) | `test_convolutional.py` (professor), `test_cnn.py` |
| **Exercise 19** — MaxPooling2D | `neural_networks/convolutional.py` | `class_8` (Exercise 19) | `test_convolutional.py`, `test_cnn.py` |
| **Exercise 20** — numpy CNN on MNIST | — | `class_8` (Exercise 20) | — |

## Design decisions

**`nn_accuracy` instead of `accuracy` for the neural networks.** The slides use `metric=accuracy`, but a network
outputs probabilities, not classes: comparing them directly with the labels gives an accuracy close to 0.
`metrics/nn_accuracy.py` first converts the outputs to classes (a `(n, 1)` column is rounded with `np.round`; a
`(n, k)` matrix of probabilities or one-hot labels goes through `argmax`) and then calls `accuracy`. It computes
the same accuracy the exercises ask for (XOR, Exercises 16, 18 and 20). 
`accuracy.py` was left unchanged: it compares `y_true == y_pred` directly, so both arrays must have the same
shape (with `(n,)` against `(n, 1)`, NumPy broadcasting returns a meaningless value without an error).
Two limitations: `np.round` rounds a probability of exactly 0.5 to class 0, while `LogisticRegression` predicts
class 1 for `>= 0.5`; and a 1D vector of probabilities with shape `(n,)` is not converted, so `y_pred` must have
shape `(n, 1)` or `(n, k)`, which is always the case for the output of `NeuralNetwork`.

**`datasets/iris/iris_no_features.csv` without a header.** Following the slides, `read_csv(..., features=False)`
means that the file has no header row (`header=None`). The original file had a `class` header line, so with
`features=False` that line was read as a sample (151 rows instead of 150) and the professor's test
`test_read_csv_file_no_features` failed. The header line was removed from the data file; the 150 labels are
unchanged. This interpretation is also required to read `breast-bin.csv`, which has no header (699 samples, not
698).

**Softmax backward with the full Jacobian.** In Exercise 13 the derivative of the softmax was implemented
element-wise, `f(x)(1 - f(x))`, as in the slides. Each softmax output depends on all its inputs, so this is only
the diagonal of the Jacobian. Following the ConvNets class, `SoftmaxActivation.backward_propagation` uses the full
Jacobian, `dX = p * (E - sum(E * p))`; combined with the CategoricalCrossEntropy derivative it gives `p - y`. With
the element-wise version the CNN of Exercise 20 stays at about 10% accuracy on MNIST.

**Random seeds.** `train_test_split`, `stratified_train_test_split` and `k_fold_cross_validation` follow the slides
and set the global seed with `np.random.seed(random_state)` before `np.random.permutation`. `grid_search_cv` and
`randomized_search_cv` use a local generator, `np.random.default_rng(seed)`: the folds are created once and shared
by every configuration, and the sampled hyperparameters are reproducible without changing the global random state.
Because the generators are different, the same seed gives different folds in `k_fold_cross_validation` and in the
searches; each result is reproducible with its own seed.

**Dropout backward as in the slides.** `Dropout.backward_propagation` multiplies the output error by the mask,
as the slides of Exercise 12 specify. In training mode the forward pass returns `input * mask / (1 - p)`, so the
exact derivative is `mask / (1 - p)`: the implemented backward omits the `1 / (1 - p)` factor and returns a
gradient `(1 - p)` times smaller for the kept neurons. The implementation was kept as specified; no network in the
portfolio uses Dropout during training, so no result is affected.

**Default metric of `NeuralNetwork`.** The default `metric` is `nn_accuracy`, because all the networks in the
portfolio are classifiers (XOR, Exercises 16, 18 and 20). For a regression network, pass `metric=mse` explicitly.

**Mini-batches.** In each epoch the samples are shuffled and split into consecutive mini-batches of `batch_size`,
so every sample is used once per epoch. When the number of samples is not a multiple of `batch_size`, the last
mini-batch is smaller; when `batch_size` is larger than the number of samples, the epoch has a single mini-batch.

**`RidgeRegression` in `models/linear_regression.py`.** Following the slides, the gradient-descent Ridge regression
is implemented in `models/linear_regression.py` and imported with
`from si.models.linear_regression import RidgeRegression`.

**Early stopping.** Following the slides, the training stops when the cost does not improve for `patience`
consecutive iterations; an iteration with an equal cost counts as no improvement
(`cost_history[i] >= cost_history[i - 1]`).

**Cross-entropy losses.** Following the slides, `BinaryCrossEntropy` and `CategoricalCrossEntropy` are sums over
the samples. The loss printed per epoch therefore grows with the number of samples (about 27,700 in the first epoch
of the CNN of Exercise 20, over 60,000 images), and the gradient of a mini-batch grows with its size, so
`learning_rate` and `batch_size` interact when they are tuned together (Exercise 18).

**`formulas.md`.** This file comes from the base repository and is kept as general reference material. The
implementation follows the class slides and the decisions described in this section; the docstrings of each
class give the formulas that are implemented.

**ReLU derivative at 0.** The derivative of the ReLU is not defined at `x = 0`; the code uses the convention
`f'(0) = 1` (`x >= 0`). With real-valued inputs an exact 0 practically never occurs, so this does not change any
result.

## Example notebooks from the base repository

The following notebooks came with the professor's base repository and are kept as reference material. They are
not part of the exercises and were not executed; some of them use modules that are not part of this portfolio:

`dataset.ipynb`, `feature_selection.ipynb`, `model_knn.ipynb`, `k_fold_cross_validation.ipynb`,
`cv_grid_search.ipynb`, `clustering.ipynb`, `model_dt.ipynb`, `voting_classifier.ipynb`, `cnn_exercise.ipynb`.

`datasets/car_data/car_data.csv` also comes from the base repository and is not used in this portfolio.

## Credits

Original implementation of the base package: João Capela, Fernando Cruz, Vítor Pereira and João Correia.
