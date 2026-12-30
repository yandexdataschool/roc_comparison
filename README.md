# roc-comparison

Compare the ROC AUCs of two models evaluated on the same examples, or estimate
the variance of a single ROC AUC, using DeLong's method.

## Installation

With Python 3.10 or later, install [roc-comparison from PyPI](https://pypi.org/project/roc-comparison/).

```sh
python -m pip install roc-comparison
```

To install from a local checkout, run `python -m pip install .` in the repository
root. Both installs include NumPy and SciPy.

In Python, import `roc_comparison` with an underscore. Existing code that
imports `compare_auc_delong_xu` continues to work.

## Usage

Pass one-dimensional NumPy arrays in the same example order. Use integer labels
0 and 1, with at least two examples of each class. Higher scores should indicate
stronger evidence for class 1. Scores can be probabilities, logits, or other
numerical values, and the two models can use different scales.

```python
import numpy as np
from roc_comparison import delong_roc_test, delong_roc_variance

y_true = np.array([0, 0, 0, 1, 1, 1])
scores_a = np.array([0.1, 0.2, 0.4, 0.3, 0.8, 0.9])
scores_b = np.array([0.3, 0.6, 0.7, 0.2, 0.4, 0.9])

auc, variance = delong_roc_variance(y_true, scores_a)
print(auc, variance)  # approximately 0.88889 and 0.02469

log10_p = delong_roc_test(y_true, scores_a, scores_b).item()
p_value = 10 ** log10_p
print(p_value)  # approximately 0.07364
```

## Interpreting the DeLong test result

`delong_roc_test` tests whether the two models have equal ROC AUCs. It returns
**log10(p)**, the base-10 logarithm of the two-sided p-value, in a 1 × 1 array.
A negative result is expected whenever `0 < p < 1`.

Use `.item()` to extract the number and raise 10 to that power to recover the
p-value. For example, `[[-15.40781058]]` corresponds to about `3.91e-16`.
Very small p-values can round to zero during conversion. To avoid this,
compare on the log scale with `log10_p < np.log10(0.05)`.

## Development

From the repository root, install the test dependencies in a virtual environment
and run the tests. The `test` extra includes scikit-learn for the tests and
`example.py`.

```sh
python -m pip install -e ".[test]"
python -m unittest -v
```

To build and validate the source distribution and wheel in `dist/`, run

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

## Reference

X. Sun and W. Xu, [Fast Implementation of DeLong’s Algorithm for Comparing the
Areas Under Correlated Receiver Operating Characteristic Curves](https://doi.org/10.1109/LSP.2014.2337313),
*IEEE Signal Processing Letters*, vol. 21, no. 11, pp. 1389–1393, 2014.
