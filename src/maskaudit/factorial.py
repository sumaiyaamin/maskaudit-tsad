"""The 2x2x2 design: value input x mask flag x scoring support."""
from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass(frozen=True)
class Cell:
    values: str   # "filled" | "true"  (true = oracle: clean values shown to the model)
    flag: str     # "actual" | "allobs" (all-observed flag = mask information removed)
    support: str  # "observed" | "all"  (score only observed entries, or every entry)

    @property
    def name(self):
        return f"v-{self.values}|f-{self.flag}|s-{self.support}"


ALL_CELLS = [Cell(*c) for c in product(("filled", "true"), ("actual", "allobs"), ("observed", "all"))]


def prepare(X_true, M, X_filled, cell):
    """Return (value input, mask-flag input, scoring weights, training-loss weights)."""
    x_in = X_filled if cell.values == "filled" else X_true
    ones = np.ones_like(M)
    m_in = M if cell.flag == "actual" else ones
    w_score = M if cell.support == "observed" else ones
    return x_in, m_in, w_score
