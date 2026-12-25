"""Exploratory localization on a shared canvas, separate from deployed scoring.

Ink determines how much changed and where. Overlapping family predictions
divide each unit of visible change. The sixth column records unassigned mass,
not a sixth family. Endpoints are not consumed by this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from onestroke_model.style_scoring import _iou, _scale_rotate, _translate


@dataclass(frozen=True)
class Warp:
    scale: float
    degrees: float
    dx: int
    dy: int

    @classmethod
    def from_search(cls, transform):
        return cls(
            float(transform["scale"]),
            float(transform["rotation_degrees"]),
            int(transform["translation_x"]),
            int(transform["translation_y"]),
        )

    def apply(self, field):
        """Warp boolean masks under the same convention as score_masks."""
        mask = np.asarray(field, bool)
        if mask.ndim == 3:
            return np.stack([self.apply(m) for m in np.moveaxis(mask, -1, 0)], axis=2)
        if mask.ndim != 2:
            raise ValueError("Expected a binary mask or channel stack")
        if self.scale != 1.0 or self.degrees != 0.0:
            mask = _scale_rotate(mask, self.scale, self.degrees)
        return _translate(mask, self.dx, self.dy)


def strongest_translation(candidate, reference, radius=32):
    """Integer translation maximizing linear cross-correlation in a square.

    Pad by at least radius to avoid wrap-around in the lags we inspect.
    The intersection is an integer. Round the inverse FFT to avoid spurious
    tie-breaking by floating-point noise. Prefer the smallest displacement,
    then row-major order. No changed region or true shift enters this search.
    """
    from scipy.fft import irfft2, next_fast_len, rfft2

    u, r = np.asarray(candidate, bool), np.asarray(reference, bool)
    if u.ndim != 2 or u.shape != r.shape or not 0 <= radius < min(u.shape):
        raise ValueError("Expected matching masks and a valid search radius")
    shape = tuple(next_fast_len(s + radius) for s in u.shape)
    xcorr = irfft2(rfft2(u, s=shape) * np.conjugate(rfft2(r, s=shape)), s=shape)
    shifts = np.arange(-radius, radius + 1)
    intersections = np.rint(xcorr[np.ix_(shifts, shifts)]).astype(np.int64)
    offsets = np.argwhere(intersections == intersections.max()) - radius
    dy, dx = offsets[np.argmin((offsets * offsets).sum(1))]
    return Warp(1.0, 0.0, int(dx), int(dy))


def refine_translation(candidate, reference, original, *, radius=32):
    """Add a translation hypothesis, keeping the original warp on IoU ties."""
    alternative = strongest_translation(candidate, reference, radius)
    if alternative == original:
        return original
    base_iou = _iou(candidate, original.apply(reference))
    other_iou = _iou(candidate, alternative.apply(reference))
    return alternative if other_iou > base_iou else original


def cell_indices(mask, grid):
    """Map foreground pixels to the floor-boundary bins of the diagnostic benchmark."""
    h, w = mask.shape
    if grid < 1 or grid > min(h, w):
        raise ValueError("Grid must fit the canvas")
    ys, xs = np.nonzero(mask)
    row = ((ys + 1) * grid - 1) // h
    col = ((xs + 1) * grid - 1) // w
    return ys, xs, row * grid + col


def cell_mass(mask, grid=3):
    return np.bincount(cell_indices(mask, grid)[2], minlength=grid * grid)


def cover(mass, fraction=0.9):
    """Smallest deterministic prefix carrying the requested fraction of residual mass."""
    x = np.asarray(mass, dtype=np.float64)
    if not 0 < fraction <= 1 or x.ndim != 1 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Invalid mass or coverage")
    order = np.argsort(-x, kind="stable")
    order = order[x[order] > 0]
    if not len(order):
        return frozenset()
    cumulative = x[order].cumsum()
    n = int(np.searchsorted(cumulative, fraction * cumulative[-1])) + 1
    return frozenset(int(i) for i in order[:n])


def attributed_mass(
    candidate, reference, candidate_labels, reference_labels, *, grid=3, split=True
):
    """Return [missing/extra, cell, 5 families + unassigned] masses.

    split=False is the double-counting ablation. The default sum per sign
    and cell equals the bin count from the direct residual exactly up to
    floating-point error, including at crossings or unlabelled pixels.
    """
    u, r = np.asarray(candidate, bool), np.asarray(reference, bool)
    if u.ndim != 2 or u.shape != r.shape:
        raise ValueError("Use registered two-dimensional masks")
    out = np.zeros((2, grid * grid, 6), float)
    for i, (signed, labels) in enumerate(((r & ~u, reference_labels), (u & ~r, candidate_labels))):
        labels = np.asarray(labels, bool)
        if labels.shape != (*u.shape, 5):
            raise ValueError("Need the five family channels, no endpoint")
        y, x, cell = cell_indices(signed, grid)
        active = labels[y, x]
        multiplicity = active.sum(1)
        weight = 1.0 / np.maximum(multiplicity, 1) if split else np.ones(len(cell))
        for ch in range(5):
            out[i, :, ch] = np.bincount(cell, weight * active[:, ch], minlength=grid * grid)
        out[i, :, 5] = np.bincount(cell[multiplicity == 0], minlength=grid * grid)
    return out


def dominant_family(mass):
    """Return 1–5, or 0 for no supporting family."""
    votes = mass[:, :, :5].sum((0, 1))
    return 1 + int(np.argmax(votes)) if votes.max() > 0 else 0


def region_scores(predicted, truth):
    if not truth:
        raise ValueError("The intervention must affect at least one cell")
    intersection = len(predicted & truth)
    return {
        "exact": int(predicted == truth),
        "hit": int(intersection > 0),
        "iou": intersection / len(predicted | truth),
        "f1": 2 * intersection / (len(predicted) + len(truth)),
    }
