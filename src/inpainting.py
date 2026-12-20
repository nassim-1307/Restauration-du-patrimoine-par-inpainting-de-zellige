from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def create_mask(
    shape: str,
    ratio: float,
    height: int,
    width: int,
    *,
    seed: int = 0,
    position_x: float = 0.5,
    position_y: float = 0.5,
) -> np.ndarray:
    """Create a boolean mask where True marks pixels to remove."""
    if height < 7 or width < 7:
        raise ValueError("L'image doit mesurer au moins 7 x 7 pixels.")
    if not 0 < ratio < 1:
        raise ValueError("Le ratio du masque doit être compris entre 0 et 1.")
    if shape not in {"central", "square", "irregular"}:
        raise ValueError(f"Forme de masque inconnue : {shape}")
    if not 0 <= position_x <= 1 or not 0 <= position_y <= 1:
        raise ValueError("La position du masque doit être comprise entre 0 et 1.")

    mask = np.zeros((height, width), dtype=np.uint8)
    if shape in {"central", "square"}:
        side = max(1, round(math.sqrt(ratio * height * width)))
        side = min(side, height, width)
        if shape == "central":
            left = (width - side) // 2
            top = (height - side) // 2
        else:
            left = round(position_x * (width - side))
            top = round(position_y * (height - side))
        mask[top : top + side, left : left + side] = 1
        return mask.astype(bool)

    rng = np.random.default_rng(seed)
    target_pixels = round(ratio * height * width)
    min_side = min(height, width)
    for _ in range(512):
        if int(mask.sum()) >= target_pixels:
            break
        start = (int(rng.integers(width)), int(rng.integers(height)))
        angle = rng.uniform(0, 2 * math.pi)
        length = int(rng.integers(max(2, min_side // 12), max(3, min_side // 3)))
        end = (
            int(np.clip(start[0] + math.cos(angle) * length, 0, width - 1)),
            int(np.clip(start[1] + math.sin(angle) * length, 0, height - 1)),
        )
        thickness = int(rng.integers(max(2, min_side // 32), max(3, min_side // 10)))
        cv2.line(mask, start, end, color=1, thickness=thickness)
        cv2.circle(mask, start, max(1, thickness // 2), color=1, thickness=-1)
    return mask.astype(bool)


def _validate_image_and_mask(
    image: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("L'image doit être un tableau RGB uint8 [hauteur, largeur, 3].")
    if mask.shape != image.shape[:2]:
        raise ValueError("Le masque doit avoir les mêmes dimensions que l'image.")
    if not mask.any() or mask.all():
        raise ValueError("Le masque doit couvrir une partie, mais pas toute l'image.")
    if min(image.shape[:2]) < 7:
        raise ValueError("L'image doit mesurer au moins 7 x 7 pixels.")
    return np.ascontiguousarray(image), mask


def inpaint_candidates(image: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return four classical inpainting candidates, preserving known pixels."""
    image, mask = _validate_image_and_mask(image, mask)
    cv_mask = np.ascontiguousarray(mask.astype(np.uint8) * 255)
    candidates: dict[str, np.ndarray] = {}

    mean_fill = image.copy()
    mean_color = image[~mask].mean(axis=0).astype(np.uint8)
    mean_fill[mask] = mean_color
    candidates["Couleur moyenne"] = mean_fill

    for label, radius, method in (
        ("Téléa (rayon 3)", 3, cv2.INPAINT_TELEA),
        ("Téléa (rayon 7)", 7, cv2.INPAINT_TELEA),
        ("Navier–Stokes (rayon 5)", 5, cv2.INPAINT_NS),
    ):
        filled = cv2.inpaint(image, cv_mask, radius, method)
        candidate = image.copy()
        candidate[mask] = filled[mask]
        candidates[label] = candidate
    return candidates


def evaluate_candidate(
    reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Measure whole-image and missing-region fidelity against the reference."""
    reference, mask = _validate_image_and_mask(reference, mask)
    candidate, candidate_mask = _validate_image_and_mask(candidate, mask)
    if not np.array_equal(candidate_mask, mask) or candidate.shape != reference.shape:
        raise ValueError("La proposition doit avoir les mêmes dimensions que l'image.")

    missing_error = (
        reference[mask].astype(np.float64) - candidate[mask].astype(np.float64)
    )
    missing_mse = float(np.mean(np.square(missing_error)))
    zone_psnr = (
        100.0
        if missing_mse == 0
        else 10 * math.log10((255.0**2) / missing_mse)
    )
    whole_mse = float(
        np.mean(
            np.square(
                reference.astype(np.float64) - candidate.astype(np.float64)
            )
        )
    )
    whole_psnr = (
        100.0 if whole_mse == 0 else 10 * math.log10((255.0**2) / whole_mse)
    )
    whole_ssim = structural_similarity(
        reference, candidate, channel_axis=2, data_range=255
    )
    return {
        "PSNR global (dB)": float(whole_psnr),
        "PSNR zone manquante (dB)": float(zone_psnr),
        "SSIM global": float(whole_ssim),
    }
