"""Trace the dark ink of a rhythm strip using dynamic programming."""
import numpy as np
from scipy import ndimage


def extract(image, strict=False):
    """Return one row coordinate per column, keeping the original pixel scale."""
    ink = image < 125
    labels, _ = ndimage.label(ink, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    ink &= sizes[labels] >= (15 if strict else 8)
    ink[:40, :35] = False  # printed lead label in the top-left corner
    ink = ink.astype(float)
    # Repeated columns one grid period apart receive a smaller weight.
    repetitions = (np.roll(ink, 8, axis=1) + np.roll(ink, -8, axis=1)) / 2
    weight = ink * (1 - .48 * repetitions)
    baseline = np.argmax(ndimage.gaussian_filter1d(ink.mean(axis=1), 4))
    rows = np.arange(image.shape[0])
    previous = -.4 * np.abs(rows-baseline) + 2 * weight[:, 0]
    parents = np.empty(image.shape, dtype=np.int16)
    for col in range(1, image.shape[1]):
        cover = np.maximum(weight[:, col-1], weight[:, col])
        step_gain = .90 * cover - .86 if strict else 1.25 * cover - .50
        integral = np.cumsum(step_gain) - step_gain * .5
        # Prefix and suffix maxima evaluate all vertical transitions in O(height).
        lower = previous - integral
        upper = previous + integral
        from_lower = np.maximum.accumulate(np.where(lower >= np.maximum.accumulate(lower), rows, 0))
        from_upper = np.minimum.accumulate(np.where(
            upper[::-1] >= np.maximum.accumulate(upper[::-1]), rows[::-1], len(rows)-1))[::-1]
        rising = lower[from_lower] + integral
        falling = upper[from_upper] - integral
        parents[:, col] = np.where(rising >= falling, from_lower, from_upper)
        previous = (np.maximum(rising, falling) + (3 if strict else 2) * weight[:, col]
                    - .015 * np.abs(rows-baseline))
    path = np.empty(image.shape[1], dtype=int)
    path[-1] = np.argmax(previous - .3 * np.abs(rows-baseline))
    for col in range(image.shape[1]-1, 0, -1):
        path[col-1] = parents[path[col], col]
    # Suppress isolated, one-column jumps along a grid line.
    local_median = ndimage.median_filter(path, 3, mode='nearest')
    return np.where(np.abs(local_median-path) > 18, local_median, path)
