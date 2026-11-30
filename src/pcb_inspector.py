import os
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter

try:
    # Works when launched from the project root with `python -m src.pcb_inspector`.
    from src.backbones import get_model
except ModuleNotFoundError as exc:
    # When this file is launched directly, Python puts `src/` on sys.path
    # instead of the project root, so import the sibling module directly.
    if exc.name != "src":
        raise
    from backbones import get_model


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "dinov2_vitb14"

# 518 = 37 x 14px patches on the shorter edge (sharp for IC pins, scratches, & bent leads)
IMAGE_SIZE = 518

# Mid-to-late DINOv2 blocks: strong structural sensitivity without overreacting to micro-texture
LAYERS = [-6, -4, -2]

# 3x3 patch search window (radius 1) around each SIFT-aligned coordinate
SPATIAL_RADIUS = 1

# Per-location glare/3D-part tolerance (active when N >= 3 good references):
#   LOCATION_DAMPING      -> subtracts part of chronically noisy pad/LED baseline
#   LOCATION_SCALE_WEIGHT -> widens local Z-denominator ONLY at chronically noisy spots
LOCATION_DAMPING = 0.45
LOCATION_SCALE_WEIGHT = 1.00

# Stable reference noise floors
DINO_SCALE_FLOOR = 0.015
COLOR_SCALE_FLOOR = 0.012

# Continuous Cluster-Z settings (replaces zero-inflated Region Energy):
#   SMOOTH_SIGMA        -> suppresses 1-2 patch micro-glare / solder specks
#   TOP_CLUSTER_PATCHES -> mean of top K smoothed patches (always continuous, never collapses)
SMOOTH_SIGMA = 0.85
TOP_CLUSTER_PATCHES = 8

# Minimum sensible thresholds for good-only calibration
MIN_CLUSTER_Z_THRESHOLD = 4.2
MIN_PEAK_Z_THRESHOLD = 5.2

CROP_PADDING_RATIO = 0.08
SAVE_LOO_DIAGNOSTIC = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# PCB AUTO-CROP & ALIGNMENT (SIFT + RANSAC HOMOGRAPHY)
# ============================================================

def _downscale_for_sift(gray, max_dim=1200):
    h, w = gray.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        resized = cv2.resize(
            gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
        return resized, scale
    return gray, 1.0


class PCBAligner:
    """Crops Reference #1 tightly around the PCB and aligns all other images to it."""

    def __init__(self, ref0_img, model):
        self.sift = cv2.SIFT_create(nfeatures=4000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        tensor, grid_size = model.prepare_image(ref0_img)
        feats = model.extract_features(tensor)
        mask_1d = model.compute_background_mask(
            feats, grid_size, threshold=10, masking_type=True
        )
        mask_2d = mask_1d.reshape(grid_size).astype(np.uint8)

        h, w = ref0_img.shape[:2]
        pixel_mask = cv2.resize(mask_2d, (w, h), interpolation=cv2.INTER_NEAREST)

        fg_ratio = pixel_mask.mean()
        if 0.02 < fg_ratio < 0.95:
            ys, xs = np.where(pixel_mask > 0)
            y1, y2 = int(ys.min()), int(ys.max())
            x1, x2 = int(xs.min()), int(xs.max())

            pad = int(max(y2 - y1, x2 - x1) * CROP_PADDING_RATIO)
            y1 = max(0, y1 - pad)
            y2 = min(h, y2 + pad)
            x1 = max(0, x1 - pad)
            x2 = min(w, x2 + pad)

            self.template_img = ref0_img[y1:y2, x1:x2].copy()
            cropped_mask = pixel_mask[y1:y2, x1:x2].copy()

            # Close interior holes AND gently dilate outward so protruding header pins stay inside
            k_close = max(5, int(min(self.template_img.shape[:2]) * 0.04) | 1)
            closed = cv2.morphologyEx(
                cropped_mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8)
            )
            k_dil = max(3, int(min(self.template_img.shape[:2]) * 0.025) | 1)
            self.template_pixel_mask = cv2.dilate(
                closed, np.ones((k_dil, k_dil), np.uint8), iterations=1
            )
        else:
            self.template_img = ref0_img.copy()
            self.template_pixel_mask = np.ones((h, w), dtype=np.uint8)

        self.template_h, self.template_w = self.template_img.shape[:2]

        tpl_gray = cv2.cvtColor(self.template_img, cv2.COLOR_RGB2GRAY)
        tpl_small, self.tpl_scale = _downscale_for_sift(tpl_gray)
        self.tpl_kp, self.tpl_des = self.sift.detectAndCompute(tpl_small, None)

        print(
            f"Canonical PCB template created: {self.template_w}x{self.template_h}px "
            f"({len(self.tpl_kp)} SIFT keypoints)"
        )

    def get_canonical_patch_mask(self, grid_size):
        gh, gw = grid_size
        resized = cv2.resize(
            self.template_pixel_mask.astype(np.float32),
            (gw, gh),
            interpolation=cv2.INTER_AREA
        )
        mask = resized > 0.30
        if not np.any(mask):
            return np.ones(grid_size, dtype=bool)
        return mask

    def align(self, img_rgb):
        if self.tpl_des is None or len(self.tpl_kp) < 12:
            resized = cv2.resize(img_rgb, (self.template_w, self.template_h))
            return resized, False, 0

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        small, img_scale = _downscale_for_sift(gray)
        kp, des = self.sift.detectAndCompute(small, None)

        if des is None or len(kp) < 12:
            resized = cv2.resize(img_rgb, (self.template_w, self.template_h))
            return resized, False, 0

        raw_matches = self.matcher.knnMatch(des, self.tpl_des, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 12:
            resized = cv2.resize(img_rgb, (self.template_w, self.template_h))
            return resized, False, len(good_matches)

        src_pts = np.float32(
            [kp[m.queryIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2) / img_scale
        dst_pts = np.float32(
            [self.tpl_kp[m.trainIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2) / self.tpl_scale

        H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        n_inliers = int(inliers.sum()) if inliers is not None else 0

        if H is None or n_inliers < 12:
            resized = cv2.resize(img_rgb, (self.template_w, self.template_h))
            return resized, False, n_inliers

        det = np.linalg.det(H[:2, :2])
        if not (0.2 < abs(det) < 5.0):
            resized = cv2.resize(img_rgb, (self.template_w, self.template_h))
            return resized, False, n_inliers

        aligned = cv2.warpPerspective(
            img_rgb,
            H,
            (self.template_w, self.template_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        return aligned, True, n_inliers


# ============================================================
# FEATURE EXTRACTION (DINOV2 + WHITE-BALANCED CIE-LAB)
# ============================================================

def load_rgb(image_path):
    return np.asarray(Image.open(image_path).convert("RGB"))


def extract_dual_features(model, img_rgb, mask_2d=None):
    """Extract aligned DINOv2 patch embeddings + white-balanced CIE-LAB color/texture grid."""
    image_tensor, grid_size = model.prepare_image(img_rgb)
    gh, gw = grid_size
    dino_feats = model.extract_features(image_tensor)
    dino_t = torch.from_numpy(dino_feats).to(DEVICE, dtype=torch.float32)
    dino_t = F.normalize(dino_t, dim=-1).reshape(gh, gw, -1)

    patch_size = getattr(model, "patch_size", 14)
    crop_h, crop_w = gh * patch_size, gw * patch_size
    h, w = img_rgb.shape[:2]
    scale = model.smaller_edge_size / min(h, w)
    res_h, res_w = int(round(h * scale)), int(round(w * scale))
    resized_rgb = cv2.resize(img_rgb, (res_w, res_h), interpolation=cv2.INTER_AREA)
    cropped_rgb = resized_rgb[:crop_h, :crop_w]

    lab = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    L_mean = cv2.resize(L, (gw, gh), interpolation=cv2.INTER_AREA)
    a_mean = cv2.resize(a, (gw, gh), interpolation=cv2.INTER_AREA)
    b_mean = cv2.resize(b, (gw, gh), interpolation=cv2.INTER_AREA)

    L_sq_mean = cv2.resize(L * L, (gw, gh), interpolation=cv2.INTER_AREA)
    L_std = np.sqrt(np.maximum(0.0, L_sq_mean - L_mean * L_mean))

    # Cancel global exposure & auto-white-balance shifts using foreground PCB pixels
    fg = mask_2d if (mask_2d is not None and np.any(mask_2d)) else np.ones((gh, gw), dtype=bool)
    L_centered = L_mean - float(np.median(L_mean[fg]))
    a_centered = a_mean - float(np.median(a_mean[fg]))
    b_centered = b_mean - float(np.median(b_mean[fg]))

    # High chroma weight catches rust/corrosion/discoloration; low L weight resists metallic glare
    color_grid = np.stack(
        [a_centered * 1.7, b_centered * 1.7, L_centered * 0.28, L_std * 0.65],
        axis=-1
    ).astype(np.float32)
    color_t = torch.from_numpy(color_grid).to(DEVICE, dtype=torch.float32)

    return dino_t, color_t, grid_size


def compute_local_dino_distances(test_feats, ref_bank_feats, mask_2d, radius=SPATIAL_RADIUS):
    H, W, _ = test_feats.shape
    best_sim = torch.full((H, W), -1.0, device=test_feats.device, dtype=test_feats.dtype)

    for dr in range(-radius, radius + 1):
        r_t = slice(max(0, -dr), H - max(0, dr))
        r_r = slice(max(0, dr), H - max(0, -dr))
        for dc in range(-radius, radius + 1):
            c_t = slice(max(0, -dc), W - max(0, dc))
            c_r = slice(max(0, dc), W - max(0, -dc))

            sim = (ref_bank_feats[:, r_r, c_r, :] * test_feats[None, r_t, c_t, :]).sum(dim=-1)
            sim_max = sim.max(dim=0).values
            best_sim[r_t, c_t] = torch.maximum(best_sim[r_t, c_t], sim_max)

    dists = (1.0 - best_sim).clamp(min=0.0).cpu().numpy().astype(np.float32)
    dists[~mask_2d] = 0.0
    return dists


def compute_local_color_distances(test_color, ref_bank_color, mask_2d, radius=SPATIAL_RADIUS):
    H, W, _ = test_color.shape
    best_dist = torch.full((H, W), 1e9, device=test_color.device, dtype=test_color.dtype)

    for dr in range(-radius, radius + 1):
        r_t = slice(max(0, -dr), H - max(0, dr))
        r_r = slice(max(0, dr), H - max(0, -dr))
        for dc in range(-radius, radius + 1):
            c_t = slice(max(0, -dc), W - max(0, dc))
            c_r = slice(max(0, dc), W - max(0, -dc))

            diff = ref_bank_color[:, r_r, c_r, :] - test_color[None, r_t, c_t, :]
            dist = torch.linalg.norm(diff, dim=-1).min(dim=0).values
            best_dist[r_t, c_t] = torch.minimum(best_dist[r_t, c_t], dist)

    dists = best_dist.clamp(min=0.0).cpu().numpy().astype(np.float32)
    dists[~mask_2d] = 0.0
    return dists


# ============================================================
# PER-LOCATION VARIANCE-SCALED Z-MAP & CONTINUOUS CLUSTER-Z
# ============================================================

def build_location_excess_baseline(loo_maps, mask_2d):
    if len(loo_maps) == 0:
        return np.zeros(mask_2d.shape, dtype=np.float32)
    mean_map = np.mean(np.stack(loo_maps, axis=0), axis=0).astype(np.float32)
    mean_map = gaussian_filter(mean_map, sigma=0.8)
    valid = mean_map[mask_2d]
    typical = float(np.median(valid)) if valid.size > 0 else 0.0
    loc_excess = np.maximum(0.0, mean_map - typical)
    loc_excess[~mask_2d] = 0.0
    return loc_excess


def compute_board_mad(dist_grid, mask_2d):
    valid = dist_grid[mask_2d]
    if valid.size == 0:
        return 0.0
    med = float(np.median(valid))
    return float(1.4826 * np.median(np.abs(valid - med)))


def compute_channel_z_map(raw_dists, loc_baseline, mask_2d, ref_scale):
    """
    Subtract this board's foreground median (cancels global lighting shifts) and
    normalize by a regularized per-location scale:
      - Quiet PCB regions & pins keep full sensitivity (ref_scale).
      - Chronically glare-prone silver pads / 3D LEDs get wider local tolerance
        so normal reflections do not trigger false alarms or inflate board thresholds.
    """
    adj = np.maximum(0.0, raw_dists - LOCATION_DAMPING * loc_baseline)
    adj[~mask_2d] = 0.0

    valid = adj[mask_2d]
    img_med = float(np.median(valid)) if valid.size > 0 else 0.0

    excess = np.maximum(0.0, adj - img_med)
    excess[~mask_2d] = 0.0

    loc_scale = np.sqrt(
        (ref_scale ** 2) + ((LOCATION_SCALE_WEIGHT * loc_baseline) ** 2)
    ).astype(np.float32)

    z_map = excess / loc_scale
    z_map[~mask_2d] = 0.0
    return z_map


def top_k_mean(grid, mask_2d, k):
    valid = grid[mask_2d]
    if valid.size == 0:
        return 0.0
    kk = min(k, valid.size)
    return float(np.mean(np.sort(valid)[-kk:]))


def score_board(
    raw_dino, raw_color, dino_loc_base, color_loc_base, mask_2d, dino_scale, color_scale
):
    raw_valid = raw_dino[mask_2d]
    global_med = float(np.median(raw_valid)) if raw_valid.size > 0 else 0.0

    dino_z = compute_channel_z_map(raw_dino, dino_loc_base, mask_2d, dino_scale)
    color_z = compute_channel_z_map(raw_color, color_loc_base, mask_2d, color_scale)

    fused_z = np.maximum(dino_z, color_z)
    fused_z[~mask_2d] = 0.0

    smooth_z = gaussian_filter(fused_z, sigma=SMOOTH_SIGMA)
    smooth_z[~mask_2d] = 0.0

    cluster_z = top_k_mean(smooth_z, mask_2d, TOP_CLUSTER_PATCHES)
    peak_z = float(smooth_z[mask_2d].max()) if np.any(mask_2d) else 0.0

    dino_peak = float(gaussian_filter(dino_z, sigma=SMOOTH_SIGMA)[mask_2d].max())
    color_peak = float(gaussian_filter(color_z, sigma=SMOOTH_SIGMA)[mask_2d].max())

    return {
        "cluster_z": cluster_z,
        "peak_z": peak_z,
        "dino_peak_z": dino_peak,
        "color_peak_z": color_peak,
        "global_med": global_med,
        "smooth_z_map": smooth_z,
    }


def compute_robust_threshold(loo_values, floor_val, mad_mult=3.0, mad_min=0.35):
    """
    Outlier-resistant threshold for continuous positive scores (Cluster-Z, Peak-Z).
    Bounded below by the 80th percentile of good references (prevents threshold collapse)
    and capped above at 1.12x max LOO.
    """
    vals = np.asarray(loo_values, dtype=np.float32)
    n = len(vals)
    if n <= 2:
        return max(floor_val, float(vals.max()) * 1.12)

    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    robust_bound = med + mad_mult * max(mad, mad_min)
    p80_bound = float(np.percentile(vals, 80)) * 1.15
    cap_bound = float(vals.max()) * 1.12

    return max(floor_val, min(max(robust_bound, p80_bound), cap_bound))


def evaluate_decision(metrics, thresholds):
    reasons = []
    if metrics["cluster_z"] > thresholds["cluster_z"]:
        reasons.append("Cluster-Z")
    if metrics["peak_z"] > thresholds["peak_z"]:
        reasons.append("Peak-Z")
    if metrics["global_med"] > thresholds["global"]:
        reasons.append("Board-Wide")
    return len(reasons) > 0, reasons


def build_visual_heatmap(grid_2d, image_shape):
    h, w = image_shape[:2]
    upscaled = cv2.resize(grid_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sigma = max(2.0, min(h, w) / 110.0)
    return gaussian_filter(upscaled, sigma=sigma)


def save_loo_diagnostic(
    aligned_refs, loo_metrics, ref_names, dino_loc_base, thresholds, out_path="loo_diagnostic.png"
):
    clusters = [m["cluster_z"] for m in loo_metrics]
    worst_idx = int(np.argmax(clusters))
    img = aligned_refs[worst_idx]
    m = loo_metrics[worst_idx]

    z_hmap = build_visual_heatmap(m["smooth_z_map"], img.shape)
    loc_hmap = build_visual_heatmap(dino_loc_base, img.shape)
    vmax_z = max(thresholds["peak_z"] * 1.5, 8.0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(img)
    axes[0].set_title(f"Highest-LOO Good Ref: {ref_names[worst_idx]}")
    axes[0].axis("off")

    axes[1].imshow(img)
    ov = axes[1].imshow(z_hmap, cmap="jet", alpha=0.5, vmin=0.0, vmax=vmax_z)
    axes[1].set_title(
        f"Worst Good Ref Z-Map\n(Cluster-Z={m['cluster_z']:.2f}, Peak-Z={m['peak_z']:.2f})"
    )
    axes[1].axis("off")
    fig.colorbar(ov, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(img)
    loc_vmax = max(float(loc_hmap.max()), 0.05)
    lv = axes[2].imshow(loc_hmap, cmap="inferno", alpha=0.55, vmin=0.0, vmax=loc_vmax)
    axes[2].set_title("Learned Per-Location Glare Tolerance Map")
    axes[2].axis("off")
    fig.colorbar(lv, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved LOO diagnostic image to: {os.path.abspath(out_path)}")


# ============================================================
# UI & INSPECTION
# ============================================================

def select_reference_images(root):
    n_refs = simpledialog.askinteger(
        title="Number of Reference Images",
        prompt=(
            "Enter the number of defect-free (GOOD) reference PCB images to use:\n\n"
            "Note: Detection accuracy increases as the number of correct\n"
            "reference images increases.\n"
            "• Minimum: 2 images\n"
            "• Recommended: 5 to 8+ clean, defect-free PCBs"
        ),
        parent=root,
        minvalue=2,
        maxvalue=100,
        initialvalue=5
    )

    if n_refs is None:
        raise SystemExit("Operation cancelled by user.")

    while True:
        reference_paths = filedialog.askopenfilenames(
            parent=root,
            title=f"Select exactly {n_refs} GOOD (defect-free) reference PCB images",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")]
        )

        if not reference_paths:
            raise SystemExit("No reference images selected. Exiting.")

        if len(reference_paths) == n_refs:
            return list(reference_paths)

        retry = messagebox.askretrycancel(
            title="Selection Count Mismatch",
            message=(
                f"You selected {len(reference_paths)} image(s), "
                f"but requested {n_refs}.\n\n"
                f"Click Retry to select exactly {n_refs} images."
            ),
            parent=root
        )
        if not retry:
            raise SystemExit("Operation cancelled by user.")


def inspect_pcb(
    model,
    aligner,
    ref_dino_bank,
    ref_color_bank,
    canonical_mask,
    dino_loc_base,
    color_loc_base,
    dino_scale,
    color_scale,
    thresholds,
    test_path
):
    print(f"\nInspecting: {os.path.basename(test_path)}")

    raw_test_img = load_rgb(test_path)
    aligned_img, ok, n_inliers = aligner.align(raw_test_img)

    if not ok:
        print(f"  [WARNING] Alignment failed ({n_inliers} inliers). Result may be unreliable.")
    else:
        print(f"  Aligned to template ({n_inliers} SIFT inliers)")

    d_feats, c_feats, _ = extract_dual_features(model, aligned_img, mask_2d=canonical_mask)
    raw_d = compute_local_dino_distances(d_feats, ref_dino_bank, canonical_mask)
    raw_c = compute_local_color_distances(c_feats, ref_color_bank, canonical_mask)

    m = score_board(
        raw_d, raw_c, dino_loc_base, color_loc_base, canonical_mask, dino_scale, color_scale
    )

    is_anomaly, reasons = evaluate_decision(m, thresholds)
    result = "ANOMALY DETECTED" if is_anomaly else "GOOD PCB"
    trigger_str = ", ".join(reasons) if reasons else "None"

    print("=" * 72)
    print(f"Image:           {os.path.basename(test_path)}")
    print(f"1. Cluster-Z:    {m['cluster_z']:.2f}  [Thr: {thresholds['cluster_z']:.2f}]")
    print(f"2. Peak-Z:       {m['peak_z']:.2f} (DINO={m['dino_peak_z']:.2f}, Color={m['color_peak_z']:.2f})  "
          f"[Thr: {thresholds['peak_z']:.2f}]")
    print(f"3. Board Median: {m['global_med']:.4f}  [Thr: {thresholds['global']:.4f}]")
    print(f"Triggered Rules: {trigger_str}")
    print(f"Result:          {result}")
    print("=" * 72)

    z_heatmap = build_visual_heatmap(m["smooth_z_map"], aligned_img.shape)
    vmax_z = max(thresholds["peak_z"] * 1.5, 8.0)

    # Outline detected defect regions on Panel 1
    annotated_img = aligned_img.copy()
    if is_anomaly:
        contour_thr = max(3.2, min(thresholds["cluster_z"] * 0.85, float(z_heatmap.max()) * 0.70))
        hot_mask = (z_heatmap >= contour_thr).astype(np.uint8) * 255
        contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated_img, contours, -1, (255, 40, 40), 2)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(annotated_img)
    axes[0].set_title("Aligned PCB (Defects Outlined)" if is_anomaly else "Aligned & Cropped PCB")
    axes[0].axis("off")

    heat = axes[1].imshow(z_heatmap, cmap="jet", vmin=0.0, vmax=vmax_z)
    axes[1].set_title("Per-Location Scaled Z-Score Map")
    axes[1].axis("off")
    cbar1 = fig.colorbar(heat, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.ax.axhline(thresholds["cluster_z"], color="cyan", linewidth=1.8, linestyle=":")
    cbar1.ax.axhline(thresholds["peak_z"], color="white", linewidth=2, linestyle="--")
    cbar1.set_label("Z-Score (cyan=Cluster-Z thr, white=Peak-Z thr)")

    axes[2].imshow(aligned_img)
    overlay = axes[2].imshow(z_heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=vmax_z)
    axes[2].set_title("Anomaly Localization")
    axes[2].axis("off")
    cbar2 = fig.colorbar(overlay, ax=axes[2], fraction=0.046, pad=0.04)
    cbar2.ax.axhline(thresholds["cluster_z"], color="cyan", linewidth=1.8, linestyle=":")
    cbar2.ax.axhline(thresholds["peak_z"], color="white", linewidth=2, linestyle="--")

    title_color = "red" if is_anomaly else "green"
    header = f"{result} [{trigger_str}]" if is_anomaly else result
    fig.suptitle(
        f"{header} | Cluster-Z: {m['cluster_z']:.2f} (thr {thresholds['cluster_z']:.2f}) | "
        f"Peak-Z: {m['peak_z']:.2f} [DINO {m['dino_peak_z']:.1f} / Color {m['color_peak_z']:.1f}] "
        f"(thr {thresholds['peak_z']:.2f})",
        fontsize=12,
        fontweight="bold",
        color=title_color
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    print("\nPCB ANOMALY DETECTION v6 (Variance-Scaled Local DINOv2 + CIE-LAB + Cluster-Z)")
    print("=" * 78)
    print("Note: Accuracy improves as you provide more defect-free reference PCBs.")

    reference_paths = select_reference_images(root)
    n_refs = len(reference_paths)

    print(f"\nSelected {n_refs} reference image(s):")
    for p in reference_paths:
        print("  -", os.path.basename(p))

    print("\nLoading DINOv2...")
    model = get_model(
        model_name=MODEL_NAME,
        device=DEVICE,
        smaller_edge_size=IMAGE_SIZE,
        layers=LAYERS
    )

    print("\nSetting up canonical PCB template from Reference 1...")
    ref0_img = load_rgb(reference_paths[0])
    aligner = PCBAligner(ref0_img, model)

    _, grid_size = model.prepare_image(aligner.template_img)
    canonical_mask = aligner.get_canonical_patch_mask(grid_size)

    print("\nAligning references and extracting dual features...")
    ref_dino_list = []
    ref_color_list = []
    ref_names = []
    aligned_refs = []

    d0, c0, _ = extract_dual_features(model, aligner.template_img, mask_2d=canonical_mask)
    ref_dino_list.append(d0)
    ref_color_list.append(c0)
    ref_names.append(os.path.basename(reference_paths[0]))
    aligned_refs.append(aligner.template_img)
    print(f"  [1/{n_refs}] {ref_names[0]} -> Template (grid: {grid_size[0]}x{grid_size[1]})")

    for i, path in enumerate(reference_paths[1:], start=2):
        name = os.path.basename(path)
        raw_img = load_rgb(path)
        aligned_img, ok, n_inliers = aligner.align(raw_img)
        status = f"aligned ({n_inliers} inliers)" if ok else f"ALIGNMENT FAILED ({n_inliers} inliers)"
        print(f"  [{i}/{n_refs}] {name} -> {status}")

        df, cf, _ = extract_dual_features(model, aligned_img, mask_2d=canonical_mask)
        ref_dino_list.append(df)
        ref_color_list.append(cf)
        ref_names.append(name)
        aligned_refs.append(aligned_img)

    ref_dino_bank = torch.stack(ref_dino_list, dim=0)
    ref_color_bank = torch.stack(ref_color_list, dim=0)
    print(
        f"Reference bank ready: {n_refs} aligned boards, "
        f"{int(canonical_mask.sum())}/{canonical_mask.size} active PCB patches per board."
    )

    # Pass 1: Raw leave-one-out distance maps
    print("\nRunning leave-one-out calibration on good references...")
    loo_raw_dino = []
    loo_raw_color = []
    for i in range(n_refs):
        others = [j for j in range(n_refs) if j != i]
        loo_raw_dino.append(compute_local_dino_distances(ref_dino_bank[i], ref_dino_bank[others], canonical_mask))
        loo_raw_color.append(compute_local_color_distances(ref_color_bank[i], ref_color_bank[others], canonical_mask))

    # Pass 2: Unbiased per-location variance baseline & consistent global reference noise scales
    loo_dino_bases = []
    loo_color_bases = []
    loo_dino_mads = []
    loo_color_mads = []

    for i in range(n_refs):
        if n_refs >= 3:
            d_base = build_location_excess_baseline([loo_raw_dino[j] for j in range(n_refs) if j != i], canonical_mask)
            c_base = build_location_excess_baseline([loo_raw_color[j] for j in range(n_refs) if j != i], canonical_mask)
        else:
            d_base = np.zeros(canonical_mask.shape, dtype=np.float32)
            c_base = np.zeros(canonical_mask.shape, dtype=np.float32)

        loo_dino_bases.append(d_base)
        loo_color_bases.append(c_base)

        d_adj = np.maximum(0.0, loo_raw_dino[i] - LOCATION_DAMPING * d_base)
        c_adj = np.maximum(0.0, loo_raw_color[i] - LOCATION_DAMPING * c_base)
        loo_dino_mads.append(compute_board_mad(d_adj, canonical_mask))
        loo_color_mads.append(compute_board_mad(c_adj, canonical_mask))

    dino_scale = max(DINO_SCALE_FLOOR, float(np.median(loo_dino_mads)))
    color_scale = max(COLOR_SCALE_FLOOR, float(np.median(loo_color_mads)))
    print(f"Reference noise scales -> DINO: {dino_scale:.4f} | Color: {color_scale:.4f}")

    loo_metrics = []
    for i in range(n_refs):
        m = score_board(
            loo_raw_dino[i], loo_raw_color[i],
            loo_dino_bases[i], loo_color_bases[i],
            canonical_mask, dino_scale, color_scale
        )
        loo_metrics.append(m)
        print(
            f"  LOO [{ref_names[i]}]: Cluster-Z={m['cluster_z']:.2f}, "
            f"Peak-Z={m['peak_z']:.2f} [DINO={m['dino_peak_z']:.2f}, Color={m['color_peak_z']:.2f}]"
        )

    if n_refs >= 3:
        test_dino_base = build_location_excess_baseline(loo_raw_dino, canonical_mask)
        test_color_base = build_location_excess_baseline(loo_raw_color, canonical_mask)
    else:
        test_dino_base = np.zeros(canonical_mask.shape, dtype=np.float32)
        test_color_base = np.zeros(canonical_mask.shape, dtype=np.float32)

    loo_clusters = [m["cluster_z"] for m in loo_metrics]
    loo_peaks = [m["peak_z"] for m in loo_metrics]
    loo_globs = [m["global_med"] for m in loo_metrics]

    thresholds = {
        "cluster_z": compute_robust_threshold(loo_clusters, floor_val=MIN_CLUSTER_Z_THRESHOLD, mad_mult=3.0, mad_min=0.35),
        "peak_z": compute_robust_threshold(loo_peaks, floor_val=MIN_PEAK_Z_THRESHOLD, mad_mult=3.0, mad_min=0.40),
        "global": float(np.max(loo_globs)) * 1.65 + 0.06,
    }

    print(
        f"\nAuto-calibrated thresholds (Good-Only, N={n_refs}):\n"
        f"  Cluster-Z Threshold:   {thresholds['cluster_z']:.2f}\n"
        f"  Peak-Z Threshold:      {thresholds['peak_z']:.2f}\n"
        f"  Board-Wide Median Thr: {thresholds['global']:.4f}"
    )

    if SAVE_LOO_DIAGNOSTIC:
        save_loo_diagnostic(aligned_refs, loo_metrics, ref_names, test_dino_base, thresholds)

    while True:
        test_path = filedialog.askopenfilename(
            parent=root,
            title="Select PCB image for inspection",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")]
        )

        if not test_path:
            print("\nNo test image selected. Exiting.")
            break

        inspect_pcb(
            model,
            aligner,
            ref_dino_bank,
            ref_color_bank,
            canonical_mask,
            test_dino_base,
            test_color_base,
            dino_scale,
            color_scale,
            thresholds,
            test_path
        )

        inspect_another = messagebox.askyesno(
            title="Continue Inspection",
            message="Do you want to inspect another PCB image?",
            parent=root
        )
        if not inspect_another:
            break

    print("\nInspection session completed.")


if __name__ == "__main__":
    main()
