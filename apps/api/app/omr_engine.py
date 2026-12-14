from __future__ import annotations

import base64
import math
import time
from typing import Any, Optional

import cv2
import fitz
import numpy as np

from .schemas import NormalizedPoint, SheetLayoutDefinition


SENSITIVITY_PROFILES = {
    "strict": {"tau_blank": 0.26, "tau_margin": 0.14, "tau_multi": 0.38, "delta_ambig": 0.05},
    "balanced": {"tau_blank": 0.22, "tau_margin": 0.12, "tau_multi": 0.34, "delta_ambig": 0.05},
    "lenient": {"tau_blank": 0.18, "tau_margin": 0.10, "tau_multi": 0.28, "delta_ambig": 0.05},
}


class OmrScanOutput:
    def __init__(
        self,
        detected_omr_id: str,
        student_match_confidence: str,
        detected_version: str,
        question_decisions: dict[int, dict[str, Any]],
        ocr_crops: list[dict[str, Any]],
        rectified_gray: np.ndarray,
        confidence_score: float,
        needs_review: bool,
        diagnostics: dict[str, Any],
    ) -> None:
        self.detected_omr_id = detected_omr_id
        self.student_match_confidence = student_match_confidence
        self.detected_version = detected_version
        self.question_decisions = question_decisions
        self.ocr_crops = ocr_crops
        self.rectified_gray = rectified_gray
        self.confidence_score = confidence_score
        self.needs_review = needs_review
        self.diagnostics = diagnostics


def _find_mini_fiducials_in_rectified(
    rect_gray: np.ndarray,
    expected_pts: list[NormalizedPoint],
    canon_w: int,
    canon_h: int,
    search_radius: int = 34,
) -> Optional[np.ndarray]:
    """Locate 4 local mini-fiducial square centroids near expected canonical coords."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm_gray = clahe.apply(rect_gray)
    blurred = cv2.GaussianBlur(norm_gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8
    )

    found: list[list[float]] = []
    for pt in expected_pts:
        ex = int(round(pt.u * canon_w))
        ey = int(round(pt.v * canon_h))
        x0 = max(0, ex - search_radius)
        y0 = max(0, ey - search_radius)
        x1 = min(canon_w, ex + search_radius)
        y1 = min(canon_h, ey + search_radius)
        roi_bin = binary[y0:y1, x0:x1]
        roi_gray = norm_gray[y0:y1, x0:x1]
        if roi_bin.size == 0:
            return None

        contours, _ = cv2.findContours(roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_pt: Optional[tuple[float, float]] = None
        best_dist = 1e9
        max_area = max(3600, int(0.0025 * canon_w * canon_h))

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 140 or area > max_area:
                continue
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0 or (area / hull_area) < 0.80:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bh == 0 or not (0.72 <= (bw / bh) <= 1.38):
                continue

            # Verify dark interior mean
            mask = np.zeros_like(roi_gray)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mean_val = float(cv2.mean(roi_gray, mask=mask)[0])
            if mean_val > 110.0:
                continue

            M = cv2.moments(cnt)
            if M["m00"] <= 0:
                continue
            cx = x0 + (M["m10"] / M["m00"])
            cy = y0 + (M["m01"] / M["m00"])
            dist = float(np.hypot(cx - ex, cy - ey))
            if dist < best_dist and dist <= search_radius * 0.85:
                best_dist = dist
                best_pt = (cx, cy)

        if best_pt is None:
            return None
        found.append([best_pt[0], best_pt[1]])

    return np.array(found, dtype=np.float32)


def _detect_outer_aruco_and_warp(
    gray: np.ndarray,
    layout: SheetLayoutDefinition,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stages 2-5 (Tier 1): Detect 4x4 ArUco corner markers (ids 0..3) and compute
    global homography. Includes 3-corner staple/occlusion fallback using internal
    sub-block mini-fiducials + RANSAC.
    """
    canon_w = layout.canonical_raster_px["width"]
    canon_h = layout.canonical_raster_px["height"]

    # Preprocessing for marker detection under shadows/low contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    corners_list, ids, _ = detector.detectMarkers(enhanced)
    if ids is None or len(ids) < 3:
        # Retry on raw grayscale in case CLAHE sharpened halftone artifacts
        corners_list, ids, _ = detector.detectMarkers(gray)

    corner_id_map = {0: "tl", 1: "tr", 2: "br", 3: "bl"}
    detected_markers: dict[str, np.ndarray] = {}
    if ids is not None:
        for i, mid in enumerate(ids.flatten()):
            key = corner_id_map.get(int(mid))
            if key is not None:
                detected_markers[key] = corners_list[i][0].astype(np.float32)  # shape (4, 2)

    if len(detected_markers) < 3:
        raise ValueError(
            f"Only {len(detected_markers)} outer ArUco fiducial(s) detected; need at least 3 corners."
        )

    outer_cfg = layout.fiducials.outer_corners
    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []

    for key, quad in detected_markers.items():
        cf = outer_cfg[key]
        cx = cf.u * canon_w
        cy = cf.v * canon_h
        half = (cf.size_u * canon_w) / 2.0
        canon_quad = [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ]
        # Add all 4 sub-corners of each ArUco marker for sub-pixel accuracy
        for p_src, p_dst in zip(quad.tolist(), canon_quad):
            src_pts.append(p_src)
            dst_pts.append(p_dst)

    fallback_used = False
    if len(detected_markers) == 4:
        H_global, _ = cv2.findHomography(
            np.array(src_pts, dtype=np.float32),
            np.array(dst_pts, dtype=np.float32),
            cv2.RANSAC,
            3.0,
        )
        if H_global is None:
            raise ValueError("Failed to solve 4-corner global homography.")
        rectified = cv2.warpPerspective(gray, H_global, (canon_w, canon_h), flags=cv2.INTER_LINEAR, borderValue=255)
    else:
        # 3-Corner Staple/Clip Fallback:
        # 1) Solve affine transform from the 3 visible marker centers
        fallback_used = True
        keys3 = list(detected_markers.keys())[:3]
        src3 = np.array([detected_markers[k].mean(axis=0) for k in keys3], dtype=np.float32)
        dst3 = np.array([[outer_cfg[k].u * canon_w, outer_cfg[k].v * canon_h] for k in keys3], dtype=np.float32)
        M_aff = cv2.getAffineTransform(src3, dst3)
        M_inv = cv2.invertAffineTransform(M_aff)
        init_warp = cv2.warpAffine(gray, M_aff, (canon_w, canon_h), flags=cv2.INTER_LINEAR, borderValue=255)

        # 2) Find internal sub-block mini-fiducials inside init_warp to anchor the 4th quadrant
        anchor_blocks: list[list[NormalizedPoint]] = []
        if layout.student_id_grid and layout.student_id_grid.enabled:
            anchor_blocks.append(layout.student_id_grid.block_fiducials)
        if layout.key_version_grid and layout.key_version_grid.enabled:
            anchor_blocks.append(layout.key_version_grid.block_fiducials)
        for qb in layout.question_blocks:
            anchor_blocks.append(qb.block_fiducials)
        for gb in layout.gridded_response_blocks:
            anchor_blocks.append(gb.block_fiducials)

        for blk_pts in anchor_blocks:
            obs = _find_mini_fiducials_in_rectified(init_warp, blk_pts, canon_w, canon_h, search_radius=46)
            if obs is not None:
                for idx_pt, pt_norm in enumerate(blk_pts):
                    ox, oy = obs[idx_pt]
                    # Project back to original camera image coords via M_inv
                    cam_x = M_inv[0, 0] * ox + M_inv[0, 1] * oy + M_inv[0, 2]
                    cam_y = M_inv[1, 0] * ox + M_inv[1, 1] * oy + M_inv[1, 2]
                    src_pts.append([float(cam_x), float(cam_y)])
                    dst_pts.append([pt_norm.u * canon_w, pt_norm.v * canon_h])

        H_global, _ = cv2.findHomography(
            np.array(src_pts, dtype=np.float32),
            np.array(dst_pts, dtype=np.float32),
            cv2.RANSAC,
            5.0,
        )
        if H_global is not None:
            rectified = cv2.warpPerspective(gray, H_global, (canon_w, canon_h), flags=cv2.INTER_LINEAR, borderValue=255)
        else:
            rectified = init_warp

    return rectified, {
        "outer_corners_detected": sorted(list(detected_markers.keys())),
        "three_corner_fallback_used": fallback_used,
    }


def _detect_solid_square_and_warp(
    gray: np.ndarray,
    layout: SheetLayoutDefinition,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Detect solid black fiducial squares (classic ZipGrade style) on either a cropped sheet
    or a full multi-up exam page, with 3-corner / mid-edge fallback.
    """
    h_img, w_img = gray.shape[:2]
    canon_w = layout.canonical_raster_px["width"]
    canon_h = layout.canonical_raster_px["height"]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    binary = cv2.adaptiveThreshold(
        cv2.GaussianBlur(clahe, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw_cands: list[tuple[float, float, float, float]] = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 45 or area > (w_img * h_img * 0.02):
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if rw <= 0 or rh <= 0 or not (0.76 <= (rw / rh) <= 1.32):
            continue
        if (area / (rw * rh)) < 0.83:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.045 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        roi = gray[y:y + bh, x:x + bw]
        roi_mean = float(np.mean(roi))
        if roi_mean > 115.0:
            continue
        pad = max(3, int(bw * 0.35))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + bw + pad), min(h_img, y + bh + pad)
        outer = gray[y0:y1, x0:x1]
        b_mean = (float(np.sum(outer)) - float(np.sum(roi))) / max(1, outer.size - roi.size)
        if (b_mean - roi_mean) < 55.0:
            continue
        raw_cands.append((float(rect[0][0]), float(rect[0][1]), float(max(rw, rh)), float(area)))

    # Deduplicate concentric contours at the same square center (keep largest area)
    cands: list[tuple[float, float, float, float]] = []
    for cand in sorted(raw_cands, key=lambda z: -z[3]):
        if not any(math.hypot(cand[0] - k[0], cand[1] - k[1]) < 14.0 for k in cands):
            cands.append(cand)

    if len(cands) < 4:
        raise ValueError(f"Only {len(cands)} solid fiducial square(s) detected; need at least 4.")

    max_size = max(c[2] for c in cands)
    big = [c for c in cands if c[2] >= max_size * 0.78]
    if len(big) < 4:
        big = sorted(cands, key=lambda z: -z[2])[:6]

    pts = np.array([[c[0], c[1]] for c in big], dtype=np.float32)
    outer_cfg = layout.fiducials.outer_corners
    mid_cfg = layout.fiducials.mid_fiducials

    def _find_collinear_triple(arr: np.ndarray) -> Optional[tuple[list[int], list[int]]]:
        n_pts = len(arr)
        for i in range(n_pts):
            for j in range(i + 1, n_pts):
                for k in range(n_pts):
                    if k == i or k == j:
                        continue
                    p_i, p_j, p_k = arr[i], arr[j], arr[k]
                    span = float(np.linalg.norm(p_j - p_i))
                    if span < 20.0:
                        continue
                    mid_dist = float(np.linalg.norm(p_k - 0.5 * (p_i + p_j)))
                    if mid_dist < 0.08 * span:
                        # Order triple vertically (top -> mid -> bot)
                        triple = [i, k, j] if p_i[1] <= p_j[1] else [j, k, i]
                        rest = [idx for idx in range(n_pts) if idx not in triple]
                        return triple, rest
        return None

    matched_src: list[list[float]] = []
    matched_dst: list[list[float]] = []
    detected_names: list[str] = []
    fallback_used = False

    if len(pts) >= 5 and mid_cfg:
        res_t = _find_collinear_triple(pts)
        if res_t is not None:
            triple1, rest = res_t
            p0, p1, p2 = pts[triple1[0]], pts[triple1[1]], pts[triple1[2]]
            v_edge = p2 - p0
            edge_len = float(np.linalg.norm(v_edge))
            e_unit = v_edge / max(edge_len, 1e-6)

            # Check if rest also forms a collinear triple (6 points) or 2 points (5 points)
            triple2_res = _find_collinear_triple(pts[rest]) if len(rest) >= 3 else None
            if triple2_res is not None:
                t2_local, _ = triple2_res
                q_pts = [pts[rest[idx]] for idx in t2_local]
                if float(np.dot(q_pts[2] - q_pts[0], e_unit)) < 0:
                    q_pts = [q_pts[2], q_pts[1], q_pts[0]]
                q_slots = ["top", "mid", "bot"]
            else:
                # 5-point mode: 3 on one side, 2 on opposite side (1 occluded!)
                fallback_used = True
                rest_sorted = sorted(rest, key=lambda idx: float(np.dot(pts[idx] - p0, e_unit)))
                q0, q1 = pts[rest_sorted[0]], pts[rest_sorted[1]]
                t0 = float(np.dot(q0 - p0, e_unit)) / max(edge_len, 1e-6)
                t1 = float(np.dot(q1 - p0, e_unit)) / max(edge_len, 1e-6)
                if (t1 - t0) > 0.72:
                    q_pts = [q0, q1]
                    q_slots = ["top", "bot"]
                elif t0 < 0.25 and 0.35 <= t1 <= 0.68:
                    q_pts = [q0, q1]
                    q_slots = ["top", "mid"]
                else:
                    q_pts = [q0, q1]
                    q_slots = ["mid", "bot"]

            # Determine left vs right side using 2D cross product (y-down coords: down x right < 0)
            cross_val = float(v_edge[0] * (q_pts[0][1] - p0[1]) - v_edge[1] * (q_pts[0][0] - p0[0]))
            p_is_left = cross_val < 0
            p_labels = ["tl", "ml", "bl"] if p_is_left else ["tr", "mr", "br"]
            q_label_map = {
                "top": "tr" if p_is_left else "tl",
                "mid": "mr" if p_is_left else "ml",
                "bot": "br" if p_is_left else "bl",
            }
            for pt_val, lbl in zip([p0, p1, p2], p_labels):
                matched_src.append([float(pt_val[0]), float(pt_val[1])])
                if lbl in outer_cfg:
                    matched_dst.append([outer_cfg[lbl].u * canon_w, outer_cfg[lbl].v * canon_h])
                else:
                    matched_dst.append([mid_cfg[lbl].u * canon_w, mid_cfg[lbl].v * canon_h])
                detected_names.append(lbl)
            for pt_val, slot in zip(q_pts, q_slots):
                lbl = q_label_map[slot]
                matched_src.append([float(pt_val[0]), float(pt_val[1])])
                if lbl in outer_cfg:
                    matched_dst.append([outer_cfg[lbl].u * canon_w, outer_cfg[lbl].v * canon_h])
                else:
                    matched_dst.append([mid_cfg[lbl].u * canon_w, mid_cfg[lbl].v * canon_h])
                detected_names.append(lbl)

    if len(matched_src) < 4:
        # Generic 4-corner square assignment
        s = pts[:, 0] + pts[:, 1]
        d = pts[:, 0] - pts[:, 1]
        corner_map = {
            "tl": pts[int(np.argmin(s))],
            "tr": pts[int(np.argmax(d))],
            "br": pts[int(np.argmax(s))],
            "bl": pts[int(np.argmin(d))],
        }
        matched_src = [[float(p[0]), float(p[1])] for p in corner_map.values()]
        matched_dst = [[outer_cfg[k].u * canon_w, outer_cfg[k].v * canon_h] for k in corner_map.keys()]
        detected_names = list(corner_map.keys())

    H_global, _ = cv2.findHomography(
        np.array(matched_src, dtype=np.float32),
        np.array(matched_dst, dtype=np.float32),
        cv2.RANSAC,
        4.0,
    )
    if H_global is None:
        raise ValueError("Failed to solve solid-square global homography.")

    rectified = cv2.warpPerspective(gray, H_global, (canon_w, canon_h), flags=cv2.INTER_LINEAR, borderValue=255)
    return rectified, {
        "outer_corners_detected": sorted(detected_names),
        "three_corner_fallback_used": fallback_used,
    }


def _score_bubble(rect_gray: np.ndarray, cx: float, cy: float, r_px: float) -> tuple[float, float]:
    """
    Stage 6: Contrast-Normalized Fill Scoring.
    Measures inner disc (d <= 0.72r) against local 70%-brightest paper annulus (1.18r <= d <= 1.48r).
    Returns (fill_score_S, dark_coverage_F).
    """
    h, w = rect_gray.shape[:2]
    pad = int(math.ceil(1.65 * r_px))
    x0 = max(0, int(round(cx)) - pad)
    x1 = min(w, int(round(cx)) + pad + 1)
    y0 = max(0, int(round(cy)) - pad)
    y1 = min(h, int(round(cy)) + pad + 1)
    patch = rect_gray[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0:
        return 0.0, 0.0

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2

    inner_mask = dist_sq <= (0.72 * r_px) ** 2
    bg_mask = (dist_sq >= (1.18 * r_px) ** 2) & (dist_sq <= (1.48 * r_px) ** 2)

    inner_vals = patch[inner_mask]
    bg_vals = patch[bg_mask]
    if inner_vals.size == 0 or bg_vals.size == 0:
        return 0.0, 0.0

    # Trimmed mean of brightest 70% of annulus pixels suppresses adjacent stray ink
    k_keep = max(1, int(math.ceil(bg_vals.size * 0.70)))
    brightest_bg = np.sort(bg_vals)[-k_keep:]
    mu_bg = float(np.mean(brightest_bg))
    mu_inner = float(np.mean(inner_vals))

    fill_score = (mu_bg - mu_inner) / max(mu_bg, 1.0)
    dark_frac = float(np.mean(inner_vals < (0.78 * mu_bg)))
    return round(float(max(0.0, min(1.0, fill_score))), 4), round(dark_frac, 4)


def _decide_row(
    labels: list[str],
    scores_map: dict[str, float],
    dark_map: dict[str, float],
    allow_multi: bool,
    profile: dict[str, float],
) -> tuple[list[str], bool]:
    """Stage 7: Relative + Absolute Row Decision Logic."""
    tau_blank = profile["tau_blank"]
    tau_margin = profile["tau_margin"]
    tau_multi = profile["tau_multi"]
    delta_ambig = profile["delta_ambig"]

    ranked = sorted(labels, key=lambda lbl: scores_map[lbl], reverse=True)
    if not ranked:
        return [], False

    s1 = scores_map[ranked[0]]
    s2 = scores_map[ranked[1]] if len(ranked) > 1 else 0.0

    # Erasure suppression: if score barely crosses tau_blank but dark stroke coverage is very sparse,
    # flag as ambiguous/erased rather than silently trusting smudge.
    if s1 < tau_blank:
        needs_rev = s1 >= (tau_blank - delta_ambig)
        return [], needs_rev

    if allow_multi:
        chosen = [
            lbl
            for lbl in labels
            if scores_map[lbl] >= tau_multi or (scores_map[lbl] >= tau_blank and scores_map[lbl] >= 0.65 * s1)
        ]
        needs_rev = any((tau_blank - delta_ambig) <= scores_map[lbl] < tau_multi for lbl in labels)
        return chosen, needs_rev

    # Single-choice row
    if (s1 - s2) >= tau_margin or s2 < tau_blank:
        # Check faint mark or strong second mark (erasure residue)
        needs_rev = (s1 < (tau_blank + delta_ambig)) or (s2 >= (tau_blank - 0.03))
        if dark_map.get(ranked[0], 1.0) < 0.18 and s1 < 0.30:
            needs_rev = True
        return [ranked[0]], needs_rev

    # Multi-mark collision in a single-choice question
    chosen = [lbl for lbl in labels if scores_map[lbl] >= max(tau_blank, s1 - 0.10)]
    return chosen, True


def _transform_points_homography(H: Optional[np.ndarray], pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if H is None:
        return pts
    arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(arr, H).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in warped]


def process_omr_scan(
    image_bytes: bytes,
    layout: SheetLayoutDefinition,
    sensitivity: str = "balanced",
    page_index: int = 0,
) -> OmrScanOutput:
    """Execute the full Stage 1-8 OpenCV OMR pipeline on a scanned image or PDF page."""
    t0 = time.perf_counter()
    profile = SENSITIVITY_PROFILES.get(sensitivity, SENSITIVITY_PROFILES["balanced"])

    if image_bytes.lstrip().startswith(b"%PDF-"):
        doc = fitz.open(stream=image_bytes, filetype="pdf")
        if page_index < 0 or page_index >= len(doc):
            doc.close()
            raise ValueError(f"PDF page_index {page_index} out of range (total pages: {len(doc)})")
        pix = doc[page_index].get_pixmap(matrix=fitz.Matrix(3.5, 3.5), alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        doc.close()
    else:
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid or corrupted image file.")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    focus_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Tier 1 Global Rectification (+ 3-corner fallback)
    if layout.fiducials.type == "SOLID_SQUARE":
        rect_gray, warp_diag = _detect_solid_square_and_warp(gray, layout)
    else:
        rect_gray, warp_diag = _detect_outer_aruco_and_warp(gray, layout)
    canon_w = layout.canonical_raster_px["width"]
    canon_h = layout.canonical_raster_px["height"]

    # Check localized glare inside bubble region
    center_crop = rect_gray[int(0.15 * canon_h):int(0.85 * canon_h), int(0.10 * canon_w):int(0.90 * canon_w)]
    # In real camera images glare creates zero-contrast patches; track extreme white ratio for diagnostics
    glare_ratio = float(np.mean(center_crop >= 253)) if center_crop.size > 0 else 0.0

    def _compute_block_H(block_fiducials: list[NormalizedPoint]) -> tuple[Optional[np.ndarray], bool]:
        if len(block_fiducials) != 4:
            return None, False
        obs = _find_mini_fiducials_in_rectified(rect_gray, block_fiducials, canon_w, canon_h, search_radius=32)
        if obs is None:
            return None, False
        canon_pts = np.array([[p.u * canon_w, p.v * canon_h] for p in block_fiducials], dtype=np.float32)
        residuals = np.linalg.norm(obs - canon_pts, axis=1)
        if float(np.max(residuals)) > 22.0:
            return None, False
        return cv2.getPerspectiveTransform(canon_pts, obs), True

    subblock_hits = 0
    subblock_total = 0
    any_needs_review = False
    conf_samples: list[float] = []

    # 1. Read Student OMR ID Grid
    detected_omr_id = ""
    student_match_confidence = "HIGH"
    sid = layout.student_id_grid
    if sid and sid.enabled:
        subblock_total += 1
        H_sid, ok = _compute_block_H(sid.block_fiducials)
        if ok:
            subblock_hits += 1
        r_px = sid.bubble_radius_u * canon_w
        digits_out: list[str] = []
        for col_i in range(sid.digits):
            u_col = sid.origin_u + col_i * sid.col_step_u
            canon_col_pts = [(u_col * canon_w, (sid.origin_v + row_i * sid.row_step_v) * canon_h) for row_i in range(len(sid.values))]
            obs_col_pts = _transform_points_homography(H_sid, canon_col_pts)
            scores_map: dict[str, float] = {}
            dark_map: dict[str, float] = {}
            for val, (ox, oy) in zip(sid.values, obs_col_pts):
                sc, df = _score_bubble(rect_gray, ox, oy, r_px)
                scores_map[val] = sc
                dark_map[val] = df
            chosen, rev = _decide_row(sid.values, scores_map, dark_map, allow_multi=False, profile=profile)
            if len(chosen) == 1 and not rev:
                digits_out.append(chosen[0])
            elif len(chosen) == 1:
                digits_out.append(chosen[0])
                student_match_confidence = "LOW"
            else:
                digits_out.append("?")
                student_match_confidence = "LOW"
        detected_omr_id = "".join(digits_out)
        if all(ch == "?" for ch in detected_omr_id):
            student_match_confidence = "NONE"

    # 2. Read Key Version Grid
    detected_version = "A"
    kv = layout.key_version_grid
    if kv and kv.enabled:
        subblock_total += 1
        H_kv, ok = _compute_block_H(kv.block_fiducials)
        if ok:
            subblock_hits += 1
        r_px = kv.bubble_radius_u * canon_w
        canon_kv_pts = [((kv.origin_u + col_i * kv.col_step_u) * canon_w, kv.origin_v * canon_h) for col_i in range(len(kv.labels))]
        obs_kv_pts = _transform_points_homography(H_kv, canon_kv_pts)
        scores_map = {}
        dark_map = {}
        for lbl, (ox, oy) in zip(kv.labels, obs_kv_pts):
            sc, df = _score_bubble(rect_gray, ox, oy, r_px)
            scores_map[lbl] = sc
            dark_map[lbl] = df
        chosen_kv, _ = _decide_row(kv.labels, scores_map, dark_map, allow_multi=False, profile=profile)
        if len(chosen_kv) == 1:
            detected_version = chosen_kv[0]

    # 3. Read Question Blocks
    question_decisions: dict[int, dict[str, Any]] = {}
    for qb in layout.question_blocks:
        subblock_total += 1
        H_qb, ok = _compute_block_H(qb.block_fiducials)
        if ok:
            subblock_hits += 1
        r_px = qb.bubble_radius_u * canon_w
        for r_idx, q_num in enumerate(range(qb.question_start, qb.question_end + 1)):
            v_row = qb.origin_v + r_idx * qb.row_step_v
            canon_row_pts = [((qb.origin_u + c_idx * qb.col_step_u) * canon_w, v_row * canon_h) for c_idx in range(len(qb.choices))]
            obs_row_pts = _transform_points_homography(H_qb, canon_row_pts)
            scores_map = {}
            dark_map = {}
            bubble_centers: dict[str, list[float]] = {}
            for lbl, (ox, oy) in zip(qb.choices, obs_row_pts):
                sc, df = _score_bubble(rect_gray, ox, oy, r_px)
                scores_map[lbl] = sc
                dark_map[lbl] = df
                bubble_centers[lbl] = [round(ox, 1), round(oy, 1), round(r_px, 1)]

            chosen, rev = _decide_row(qb.choices, scores_map, dark_map, allow_multi=qb.allow_multi_select, profile=profile)
            if rev:
                any_needs_review = True
            sorted_vals = sorted(scores_map.values(), reverse=True)
            gap = (sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) > 1 else sorted_vals[0]
            conf_samples.append(min(1.0, max(0.2, 0.5 + gap * 1.5)) if chosen else (0.95 if sorted_vals[0] < 0.14 else 0.65))

            question_decisions[q_num] = {
                "detected_choices": chosen,
                "fill_scores": scores_map,
                "needs_review": rev,
                "bubble_centers": bubble_centers,
            }

    # 4. Read Gridded Numeric Response Blocks
    for gb in layout.gridded_response_blocks:
        subblock_total += 1
        H_gb, ok = _compute_block_H(gb.block_fiducials)
        if ok:
            subblock_hits += 1
        r_px = gb.bubble_radius_u * canon_w
        col_chars: list[str] = []
        col_scores: dict[str, float] = {}
        gb_review = False
        col_centers: dict[str, list[float]] = {}
        for c_idx, col_spec in enumerate(gb.columns):
            u_col = gb.origin_u + c_idx * gb.col_step_u
            canon_col_pts = [(u_col * canon_w, (gb.origin_v + r_idx * gb.row_step_v) * canon_h) for r_idx in range(len(col_spec.values))]
            obs_col_pts = _transform_points_homography(H_gb, canon_col_pts)
            scores_map = {}
            dark_map = {}
            for val, (ox, oy) in zip(col_spec.values, obs_col_pts):
                sc, df = _score_bubble(rect_gray, ox, oy, r_px)
                scores_map[val] = sc
                dark_map[val] = df
                col_scores[f"C{c_idx}:{val}"] = sc
            chosen, rev = _decide_row(col_spec.values, scores_map, dark_map, allow_multi=False, profile=profile)
            if rev:
                gb_review = True
            if len(chosen) == 1:
                col_chars.append(chosen[0])
                r_match = col_spec.values.index(chosen[0])
                ox, oy = obs_col_pts[r_match]
                col_centers[f"C{c_idx}:{chosen[0]}"] = [round(ox, 1), round(oy, 1), round(r_px, 1)]
        if gb_review:
            any_needs_review = True
        numeric_str = "".join(col_chars)
        question_decisions[gb.question_number] = {
            "detected_choices": [numeric_str] if numeric_str else [],
            "fill_scores": col_scores,
            "needs_review": gb_review,
            "bubble_centers": col_centers,
        }

    # 5. Slice Cropped ROIs for Stage 9 Hybrid OCR (score boxes & fallback student name)
    ocr_crops: list[dict[str, Any]] = []
    for box in layout.ocr_score_boxes:
        x0 = max(0, int(box.u * canon_w) - 4)
        y0 = max(0, int(box.v * canon_h) - 4)
        x1 = min(canon_w, int((box.u + box.w) * canon_w) + 4)
        y1 = min(canon_h, int((box.v + box.h) * canon_h) + 4)
        crop = rect_gray[y0:y1, x0:x1]
        if crop.size > 0:
            ok_enc, png_buf = cv2.imencode(".png", crop)
            if ok_enc:
                ocr_crops.append({
                    "kind": "score_box",
                    "question_number": box.question_number,
                    "max_digits": box.max_digits,
                    "image_bytes": png_buf.tobytes(),
                })

    if student_match_confidence != "HIGH" and layout.header_fields:
        hf = layout.header_fields[0]
        x0 = max(0, int(hf.u * canon_w))
        y0 = max(0, int(hf.v * canon_h))
        x1 = min(canon_w, int((hf.u + hf.w) * canon_w))
        y1 = min(canon_h, int((hf.v + hf.h) * canon_h))
        crop = rect_gray[y0:y1, x0:x1]
        if crop.size > 0:
            ok_enc, png_buf = cv2.imencode(".png", crop)
            if ok_enc:
                ocr_crops.append({
                    "kind": "student_name",
                    "image_bytes": png_buf.tobytes(),
                })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    avg_conf = round(float(np.mean(conf_samples)) if conf_samples else 1.0, 3)

    diagnostics = {
        **warp_diag,
        "subblocks_refined": f"{subblock_hits}/{subblock_total}",
        "focus_score": round(focus_score, 1),
        "bright_pixel_ratio": round(glare_ratio, 3),
        "processing_ms": elapsed_ms,
    }

    return OmrScanOutput(
        detected_omr_id=detected_omr_id,
        student_match_confidence=student_match_confidence,
        detected_version=detected_version,
        question_decisions=question_decisions,
        ocr_crops=ocr_crops,
        rectified_gray=rect_gray,
        confidence_score=avg_conf,
        needs_review=any_needs_review or (student_match_confidence != "HIGH"),
        diagnostics=diagnostics,
    )


def render_annotated_webp(
    rect_gray: np.ndarray,
    question_decisions: dict[int, dict[str, Any]],
    graded_map: dict[int, dict[str, Any]],
    max_width: int = 1000,
) -> tuple[bytes, str]:
    """
    Stage 8: Draw green (correct), red (incorrect), and amber (missed key) rings
    onto the rectified scan and encode as compressed WebP + base64 string.
    """
    bgr = cv2.cvtColor(rect_gray, cv2.COLOR_GRAY2BGR)

    for q_num, q_dec in question_decisions.items():
        centers = q_dec.get("bubble_centers", {})
        g_info = graded_map.get(q_num, {})
        eff_choices = set(g_info.get("effective_choices", q_dec.get("detected_choices", [])))
        expected = set(g_info.get("expected_choices", []))
        is_correct = bool(g_info.get("is_correct", False))

        for lbl, (cx, cy, r_px) in centers.items():
            pt = (int(round(cx)), int(round(cy)))
            rad = max(6, int(round(r_px * 1.12)))
            clean_lbl = lbl.split(":")[-1] if ":" in lbl else lbl
            if lbl in eff_choices or clean_lbl in eff_choices:
                color = (34, 197, 94) if is_correct or (clean_lbl in expected) else (38, 38, 220)  # BGR Green vs Red
                cv2.circle(bgr, pt, rad, color, 3, lineType=cv2.LINE_AA)
            elif clean_lbl in expected and not is_correct:
                cv2.circle(bgr, pt, rad + 2, (6, 119, 217), 2, lineType=cv2.LINE_AA)  # BGR Amber

    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    ok, webp_buf = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 74])
    if not ok:
        _, webp_buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
    raw_bytes = webp_buf.tobytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return raw_bytes, f"data:image/webp;base64,{b64}"
