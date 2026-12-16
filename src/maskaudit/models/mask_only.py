"""RQ0 reference: sees only the observation mask, never the values."""
import numpy as np


def missing_fraction_score(M):
    return 1.0 - M.mean(axis=1)
