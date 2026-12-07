"""Reference-consistency quality plus log-speed utility (not GT accuracy)."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def soft_mass(ious, reference_classes, predicted_classes, low=.5, full=.8):
    if not 0 <= low < full <= 1:
        raise ValueError('Require 0 <= low < full <= 1')
    ious=np.asarray(ious,float)
    if ious.shape != (len(reference_classes),len(predicted_classes)):
        raise ValueError('Matrix/class shape mismatch')
    if not ious.size:return 0.
    weights=np.clip((ious-low)/(full-low),0.,1.)
    weights*=np.asarray(reference_classes)[:,None]==np.asarray(predicted_classes)[None,:]
    # Maximize total soft credit; do not prioritize match cardinality over credit.
    ri,ci=linear_sum_assignment(-weights)
    return float(weights[ri,ci].sum())


def utility(quality_percent, seconds, reference_seconds, weight=.5):
    if seconds<=0 or reference_seconds<=0:raise ValueError('Timing must be positive')
    return quality_percent-weight*math.log2(seconds/reference_seconds)
