A Python implementation of an algorithm for computing the statistical significance of comparing two sets of predictions by ROC AUC. Also can compute variance of a single ROC AUC estimate. [X. Sun and W. Xu, "Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves," in IEEE Signal Processing Letters, vol. 21, no. 11, pp. 1389-1393, Nov. 2014, doi: 10.1109/LSP.2014.2337313.](https://doi.org/10.1109/LSP.2014.2337313)

## Interpreting the DeLong test result

`delong_roc_test` tests whether two models have equal ROC AUCs on the same
examples. It returns **log10(p)**, the base-10 logarithm of the two-sided
p-value. A negative result is expected whenever `0 < p < 1`.

Use `.item()` to extract the number from the returned 1 × 1 array and
raise 10 to that power to recover the p-value.

```python
import numpy as np
from compare_auc_delong_xu import delong_roc_test

y_true = np.array([0, 0, 0, 1, 1, 1])
scores_a = np.array([0.1, 0.2, 0.4, 0.3, 0.8, 0.9])
scores_b = np.array([0.3, 0.6, 0.7, 0.2, 0.4, 0.9])

log10_p = delong_roc_test(y_true, scores_a, scores_b).item()
p_value = 10 ** log10_p
print(p_value)  # approximately 0.07364
```

For example, a result of `[[-15.40781058]]` corresponds to a p-value of
about `3.91e-16`. Very small p-values can round to zero during conversion.
To avoid this, compare on the log scale, e.g. `log10_p < np.log10(0.05)`.
