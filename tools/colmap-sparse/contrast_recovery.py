"""One bounded retry for weakly textured shots with little camera coverage."""

from math import isfinite
from statistics import median


def extends_support(initial, candidate):
    if candidate is None:
        return False
    _, model, _, images, seed = candidate
    error = model.compute_mean_reprojection_error()
    if not isfinite(error) or error > 1.5:
        return False
    if initial is None:
        return True
    _, _, _, original, original_seed = initial
    # Extraction uses a separate database. Only image names are stable across runs.
    return ({image.name for image in original} < {image.name for image in images}
            and len(seed[2]) >= len(original_seed[2]))


def select_registration(work, frame_count, attempt, feature_counts):
    first = attempt(work, low_contrast=False)
    initial, diagnostics, _ = first
    registered = len(initial[3]) if initial is not None else 0
    if registered * 2 < frame_count and median(feature_counts(work / "database.db")) < 512:
        directory = work / "contrast"
        diagnostics.update(contrast_retry="declined", initial_registered_frames=registered)
        try:
            directory.mkdir()
            retry = attempt(directory, low_contrast=True)
            if extends_support(initial, retry[0]):
                retry[1].update(contrast_retry="accepted", initial_registered_frames=registered)
                return directory, retry
        except (RuntimeError, ValueError, OSError) as error:
            diagnostics["contrast_retry"] = "failed"
            print(f"COLMAP low-contrast recovery failed: {error}", flush=True)
    if initial is None:
        raise ValueError("COLMAP did not register three supported overlapping views")
    return work, first
