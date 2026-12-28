"""Bounded-memory, motion-gated restoration for RGB float frames in [0, 1]."""
import cv2
import numpy as np


def gate(value, start, end):
    x = np.clip((end - value) / (end - start), 0, 1)
    return x * x * (3 - 2 * x)


def smooth(image, radius):
    # Three box passes approximate a Gaussian with sigma near radius.
    k = (2 * radius + 1,) * 2
    for _ in range(3):
        image = cv2.blur(image, k)
    return image


def estimate(rgb, radius, protection):
    h, w = rgb.shape[:2]
    size = (max(1, w // 4), max(1, h // 4))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    # Pool full-resolution edges so cables and thin silhouettes survive reduction.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    span = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    span = cv2.resize(span, size, interpolation=cv2.INTER_AREA)
    color_span = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, None)
    coarse = cv2.blur(small, (3, 3))
    broad_span = cv2.morphologyEx(coarse, cv2.MORPH_GRADIENT, None).max(axis=2)
    contrast = np.maximum(span * 0.53, np.maximum(color_span.max(axis=2) * 0.45, broad_span * 0.7))
    sensitivity = 0.55 + 0.9 * protection
    valid = gate(contrast * (255 * sensitivity), 6, 13)
    safe = cv2.blur(cv2.erode(valid, None), (3, 3)) * valid
    weighted = np.dstack((small * valid[..., None], valid))

    def surface(r):
        field = smooth(weighted, r)
        confidence = field[..., 3]
        mean = field[..., :3] / np.maximum(confidence[..., None], 1e-6)
        return mean, confidence

    near, coverage = surface(max(1, radius // 14))
    wide, support = surface(max(1, radius // 4))
    # Fall back to the narrow estimate around glows and near holes in the mask.
    error = np.max(np.abs(wide - near), axis=2)
    blend = gate(error * 255, 3.0, 7.0) * np.clip((support - 0.68) * 4, 0, 1)
    base = near + (wide - near) * blend[..., None]
    safe *= np.clip((coverage - 0.48) * 3, 0, 1)
    safe *= gate(np.max(np.abs(base - small), axis=2) * 255, 6, 13)
    return base, safe


def restore(frames, strength=0.98, radius=52, protection=0.5, temporal=0.65,
            dither=0.45, mask=None, progress=None):
    """Indexable RGB sequence. Only three downsampled estimates are retained."""
    count = len(frames)
    if not count:
        return
    h, w = frames[0].shape[:2]
    grain = None
    if dither:
        rng = np.random.default_rng(2701)
        noise = rng.random((h, w), dtype=np.float32)
        grain = (noise - cv2.blur(noise, (3, 3))) * (2 * dither / 255)
    previous = None
    current = estimate(frames[0], radius, protection)
    for i in range(count):
        rgb = frames[i]
        following = estimate(frames[i + 1], radius, protection) if i + 1 < count else None
        base, safe = current
        if temporal and previous is not None and following is not None:
            # Symmetric, non-recursive correction. Require agreement on both sides.
            left, left_mask = previous
            right, right_mask = following
            delta = np.maximum(np.abs(left - base), np.abs(right - base)).max(axis=2)
            agreement = gate(delta * 255, 1.3, 5.0) * left_mask * right_mask
            if np.mean(delta) < 0.045:
                base = base + ((left + right) * 0.5 - base) * (temporal * agreement)[..., None]
        target = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize(safe, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha *= strength
        if mask is not None:
            m = mask[0 if len(mask) == 1 else i]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha *= np.clip(m, 0, 1)
        if grain is not None:
            target += grain[..., None]
        # A final pixel-level guard protects subpixel highlights crossing a smooth area.
        diff = cv2.subtract(target, rgb)
        alpha *= gate(np.abs(cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)) * 255, 10, 20)
        result = rgb + diff * alpha[..., None]
        if progress:
            progress(i + 1)
        yield np.clip(result, 0, 1), alpha
        previous, current = current, following

