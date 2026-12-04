"""Non-learned midpoint estimators, with the same RGB uint8 interface as the app."""
import cv2
import numpy as np


def farneback_midpoint(f0, f1):
    """Bidirectional Farneback with approximate half-flow backward warping.

    This classical baseline has no learned occlusion handling. Both flow fields
    are evaluated on their endpoint grids, an approximation at the midpoint.
    """
    a, b = (cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in (f0, f1))
    options = dict(pyr_scale=.5, levels=4, winsize=21, iterations=4, poly_n=7, poly_sigma=1.5, flags=0)
    forward = cv2.calcOpticalFlowFarneback(a, b, None, **options)
    backward = cv2.calcOpticalFlowFarneback(b, a, None, **options)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
    left = cv2.remap(f0, x - forward[..., 0] * .5, y - forward[..., 1] * .5,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    right = cv2.remap(f1, x - backward[..., 0] * .5, y - backward[..., 1] * .5,
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return ((left.astype(np.float32) + right.astype(np.float32)) * .5).round().astype(np.uint8)
