"""Interface Perception Agent: OpenCV UI region detection + pytesseract OCR."""

#load csv read text with tessract detects header input label buttons and so on
#then passes it to evaluator agents

#graph.py check url if yet it runs interaction.py to get and verify rom

#after that recommendation and validation suggest changes

from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import cv2
import numpy as np
import pytesseract

from state import EvaluatorState, UIElement

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_TESSDATA_DIR = PROJECT_ROOT / "data" / "tessdata"


def _resolve_tessdata_config() -> str:
    """Return --tessdata-dir flag pointing to local tessdata when system eng.traineddata is absent."""
    env_dir = os.getenv("TESSDATA_PREFIX")
    if env_dir and (Path(env_dir) / "eng.traineddata").exists():
        return ""
    for sys_dir in (
        Path("/usr/share/tessdata"),
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path("/opt/homebrew/share/tessdata"),
        Path("/usr/local/share/tessdata"),
    ):
        if (sys_dir / "eng.traineddata").exists():
            return ""
    if (LOCAL_TESSDATA_DIR / "eng.traineddata").exists():
        return f'--tessdata-dir "{LOCAL_TESSDATA_DIR}"'
    return ""

PLACEHOLDER_KEYWORDS: tuple[str, ...] = (
    "enter",
    "choose",
    "select",
    "dd/mm",
    "mm/yy",
    "type here",
    "your ",
    "search",
    "placeholder",
    "e.g.",
)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _center_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    cx = ix + iw / 2.0
    cy = iy + ih / 2.0
    return ox <= cx <= ox + ow and oy <= cy <= oy + oh


def _rgb_dist(c1: tuple[int, int, int] | np.ndarray, c2: tuple[int, int, int] | np.ndarray) -> float:
    a = np.asarray(c1, dtype=np.float32)
    b = np.asarray(c2, dtype=np.float32)
    return float(np.linalg.norm(a - b))


def extract_dominant_colors(patch_rgb: np.ndarray, k: int = 2) -> list[tuple[int, int, int]]:
    """Deterministically extract up to k distinct dominant RGB colors from an image patch."""
    if patch_rgb.size == 0:
        return []
    pixels = patch_rgb.reshape(-1, 3)
    if len(pixels) == 0:
        return []

    # Quantize to 16-level bins for deterministic mode clustering
    quant = (pixels // 16).astype(np.int32)
    keys = quant[:, 0] * 256 + quant[:, 1] * 16 + quant[:, 2]
    unique_keys, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)

    chosen: list[tuple[int, int, int]] = []
    for idx in order:
        mask = keys == unique_keys[idx]
        mean_rgb = np.round(pixels[mask].mean(axis=0)).astype(int)
        rgb_tuple = (int(mean_rgb[0]), int(mean_rgb[1]), int(mean_rgb[2]))
        if all(_rgb_dist(rgb_tuple, prev) >= 32.0 for prev in chosen):
            chosen.append(rgb_tuple)
            if len(chosen) >= k:
                break
    return chosen


def estimate_border_radius(
    image_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> float:
    """Estimate corner border-radius in pixels by inspecting outer-background occupancy in corners."""
    img_h, img_w = image_rgb.shape[:2]
    x, y, w, h = bbox
    if w < 10 or h < 10:
        return 0.0

    # Sample surrounding background just outside the 4 corners
    outer_samples: list[np.ndarray] = []
    offsets = [
        (max(0, x - 3), max(0, y - 3)),
        (min(img_w - 1, x + w + 2), max(0, y - 3)),
        (max(0, x - 3), min(img_h - 1, y + h + 2)),
        (min(img_w - 1, x + w + 2), min(img_h - 1, y + h + 2)),
    ]
    for sx, sy in offsets:
        outer_samples.append(image_rgb[sy, sx].astype(np.float32))
    outer_bg = np.median(np.stack(outer_samples, axis=0), axis=0)

    patch = image_rgb[y : y + h, x : x + w]
    dom = extract_dominant_colors(patch, k=1)
    if not dom:
        return 0.0
    fill_color = np.asarray(dom[0], dtype=np.float32)

    if _rgb_dist(outer_bg, fill_color) < 25.0:
        return 0.0

    max_r = min(w, h) // 2
    corner_insets: list[float] = []

    # Measure top-left, top-right, bottom-left, bottom-right inward edge distances matching outer_bg
    scans = [
        [(x + dx, y + 1) for dx in range(max_r)],
        [(x + w - 1 - dx, y + 1) for dx in range(max_r)],
        [(x + dx, y + h - 2) for dx in range(max_r)],
        [(x + w - 1 - dx, y + h - 2) for dx in range(max_r)],
    ]
    for coords in scans:
        inset = 0
        for px, py in coords:
            if not (0 <= px < img_w and 0 <= py < img_h):
                break
            pix = image_rgb[py, px].astype(np.float32)
            if _rgb_dist(pix, outer_bg) < _rgb_dist(pix, fill_color):
                inset += 1
            else:
                break
        corner_insets.append(float(inset))

    return float(round(float(np.median(corner_insets)), 2))


def _ocr_words_from_rgb(image_rgb: np.ndarray, psm: int = 11) -> list[dict[str, Any]]:
    tessdata_flag = _resolve_tessdata_config()
    config = f"--oem 3 --psm {psm} {tessdata_flag}".strip()
    try:
        data = pytesseract.image_to_data(
            image_rgb,
            lang="eng",
            config=config,
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR binary was not found on PATH. Install tesseract-ocr and retry."
        ) from exc

    words: list[dict[str, Any]] = []
    n = len(data.get("text", []))
    for i in range(n):
        raw_text = (data["text"][i] or "").strip()
        if not raw_text:
            continue
        try:
            raw_conf = float(data["conf"][i])
        except (TypeError, ValueError):
            raw_conf = -1.0
        if raw_conf < 0.0:
            continue
        w = int(data["width"][i])
        h = int(data["height"][i])
        if w <= 1 or h <= 1:
            continue
        words.append(
            {
                "text": raw_text,
                "bbox": (int(data["left"][i]), int(data["top"][i]), w, h),
                "ocr_confidence": round(max(0.0, min(1.0, raw_conf / 100.0)), 4),
            }
        )
    return words


def _group_words_into_phrases(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []
    sorted_words = sorted(words, key=lambda item: (item["bbox"][1], item["bbox"][0]))
    phrases: list[dict[str, Any]] = []

    for word in sorted_words:
        wx, wy, ww, wh = word["bbox"]
        w_cy = wy + wh / 2.0
        merged = False
        for phrase in phrases:
            px, py, pw, ph = phrase["bbox"]
            p_cy = py + ph / 2.0
            vert_close = abs(w_cy - p_cy) <= max(8.0, 0.65 * max(wh, ph))
            gap = wx - (px + pw)
            max_gap = max(12.0, 1.15 * max(wh, ph))
            if vert_close and -4 <= gap <= max_gap:
                nx = min(px, wx)
                ny = min(py, wy)
                nx2 = max(px + pw, wx + ww)
                ny2 = max(py + ph, wy + wh)
                phrase["bbox"] = (nx, ny, nx2 - nx, ny2 - ny)
                phrase["text"] = f"{phrase['text']} {word['text']}"
                phrase["_confs"].append(word["ocr_confidence"])
                phrase["ocr_confidence"] = round(
                    sum(phrase["_confs"]) / len(phrase["_confs"]), 4
                )
                merged = True
                break
        if not merged:
            phrases.append(
                {
                    "text": word["text"],
                    "bbox": word["bbox"],
                    "ocr_confidence": word["ocr_confidence"],
                    "_confs": [word["ocr_confidence"]],
                }
            )

    for phrase in phrases:
        phrase.pop("_confs", None)
    return phrases


def extract_ocr_regions(image_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Run pytesseract OCR (standard + contrast-enhanced pass) and group into text phrases."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    words = _ocr_words_from_rgb(image_rgb, psm=11)

    # Secondary pass on contrast-boosted grayscale to recover pale placeholder text
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    boosted = clahe.apply(gray)
    boosted_rgb = cv2.cvtColor(boosted, cv2.COLOR_GRAY2RGB)
    extra_words = _ocr_words_from_rgb(boosted_rgb, psm=11)

    for ew in extra_words:
        if all(_bbox_iou(ew["bbox"], w["bbox"]) < 0.25 for w in words):
            words.append(ew)

    return _group_words_into_phrases(words)


def _ocr_single_patch(patch_bgr: np.ndarray) -> tuple[str, float]:
    """Contrast-normalized targeted OCR for faint placeholders or colored buttons."""
    if patch_bgr.size == 0 or patch_bgr.shape[0] < 8 or patch_bgr.shape[1] < 8:
        return "", 0.0
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    min_v, max_v = int(gray.min()), int(gray.max())
    if max_v - min_v < 8:
        return "", 0.0
    norm = np.clip((gray.astype(np.float32) - min_v) * (255.0 / (max_v - min_v)), 0, 255).astype(
        np.uint8
    )
    # Invert if dark background with light text so Tesseract sees dark text on white
    if float(np.median(norm)) < 127.0:
        norm = 255 - norm
    up = cv2.resize(norm, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    up_rgb = cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)
    words = _ocr_words_from_rgb(up_rgb, psm=7)
    if not words:
        words = _ocr_words_from_rgb(up_rgb, psm=6)
    if not words:
        return "", 0.0
    words.sort(key=lambda w: w["bbox"][0])
    text = " ".join(w["text"] for w in words).strip()
    conf = round(sum(w["ocr_confidence"] for w in words) / len(words), 4)
    return text, conf


def _dedupe_bboxes(
    candidates: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.55,
    prefer_larger: bool = True,
) -> list[tuple[int, int, int, int]]:
    ordered = sorted(
        candidates,
        key=lambda b: b[2] * b[3],
        reverse=prefer_larger,
    )
    kept: list[tuple[int, int, int, int]] = []
    for box in ordered:
        if all(_bbox_iou(box, prev) < iou_threshold for prev in kept):
            kept.append(box)
    return kept


def detect_ui_regions(
    image_bgr: np.ndarray,
    ocr_regions: list[dict[str, Any]],
) -> list[UIElement]:
    """Detect structured UIElement regions (headers, buttons, inputs, labels, links, text)."""
    img_h, img_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    raw_elements: list[dict[str, Any]] = []
    used_ocr_indices: set[int] = set()

    # 1. Detect top header band
    header_bbox: tuple[int, int, int, int] | None = None
    top_slice = image_rgb[: min(120, img_h), :]
    row_medians = np.median(top_slice, axis=1)
    page_bg = np.median(image_rgb[min(140, img_h - 1) :, : min(80, img_w)], axis=(0, 1))
    top_row_color = row_medians[0]
    if _rgb_dist(top_row_color, page_bg) >= 28.0:
        header_h = 0
        for r in range(len(row_medians)):
            if _rgb_dist(row_medians[r], top_row_color) <= 24.0:
                header_h = r + 1
            else:
                break
        if 32 <= header_h <= 120:
            header_bbox = (0, 0, img_w, header_h)
            header_texts: list[str] = []
            header_confs: list[float] = []
            for idx, ocr in enumerate(ocr_regions):
                if _center_inside(ocr["bbox"], header_bbox):
                    ox, oy, ow, oh = ocr["bbox"]
                    # Right-side header items are navigation links
                    if ox > img_w * 0.45:
                        used_ocr_indices.add(idx)
                        raw_elements.append(
                            {
                                "type": "link",
                                "bbox": ocr["bbox"],
                                "text": ocr["text"],
                                "ocr_confidence": ocr["ocr_confidence"],
                                "dominant_colors": extract_dominant_colors(
                                    image_rgb[oy : oy + oh, ox : ox + ow], k=2
                                ),
                                "border_radius_estimate": 0.0,
                                "metadata": {"in_header": True},
                            }
                        )
                    else:
                        used_ocr_indices.add(idx)
                        header_texts.append(ocr["text"])
                        header_confs.append(ocr["ocr_confidence"])
            raw_elements.append(
                {
                    "type": "header",
                    "bbox": header_bbox,
                    "text": " ".join(header_texts).strip(),
                    "ocr_confidence": round(
                        sum(header_confs) / len(header_confs), 4
                    )
                    if header_confs
                    else 0.0,
                    "dominant_colors": extract_dominant_colors(
                        image_rgb[0:header_h, 0:img_w], k=2
                    ),
                    "border_radius_estimate": 0.0,
                    "metadata": {},
                }
            )

    # 2. Detect solid-fill buttons (saturated, dark neutral, and light neutral fills distinct from card bg)
    sat_mask = ((hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 40)).astype(np.uint8) * 255
    dark_mask = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] <= 115)).astype(np.uint8) * 255
    neutral_fill_mask = (
        (hsv[:, :, 1] < 45) & (hsv[:, :, 2] >= 180) & (hsv[:, :, 2] <= 245)
    ).astype(np.uint8) * 255
    if header_bbox is not None:
        sat_mask[: header_bbox[3] + 2, :] = 0
        dark_mask[: header_bbox[3] + 2, :] = 0
        neutral_fill_mask[: header_bbox[3] + 2, :] = 0

    button_candidates: list[tuple[int, int, int, int]] = []
    for mask in (sat_mask, dark_mask, neutral_fill_mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if not (18 <= bh <= 90 and 20 <= bw <= 420):
                continue
            aspect = bw / float(bh)
            if not (0.6 <= aspect <= 10.0):
                continue
            fill_ratio = cv2.contourArea(cnt) / float(bw * bh)
            if fill_ratio < 0.60:
                continue
            # Ensure distinct fill compared to immediate outer background
            outer_y = max(0, by - 4)
            outer_x = max(0, bx - 4)
            outer_pix = image_rgb[outer_y, outer_x]
            patch = image_rgb[by : by + bh, bx : bx + bw]
            dom = extract_dominant_colors(patch, k=2)
            if not dom or _rgb_dist(dom[0], outer_pix) < 22.0:
                continue
            button_candidates.append((bx, by, bw, bh))

    button_bboxes = _dedupe_bboxes(button_candidates, iou_threshold=0.45, prefer_larger=True)
    for b_bbox in button_bboxes:
        bx, by, bw, bh = b_bbox
        enclosed_texts: list[str] = []
        enclosed_confs: list[float] = []
        for idx, ocr in enumerate(ocr_regions):
            if _center_inside(ocr["bbox"], b_bbox):
                used_ocr_indices.add(idx)
                enclosed_texts.append(ocr["text"])
                enclosed_confs.append(ocr["ocr_confidence"])

        text = " ".join(enclosed_texts).strip()
        conf = (
            round(sum(enclosed_confs) / len(enclosed_confs), 4)
            if enclosed_confs
            else 0.0
        )
        patch_rgb = image_rgb[by : by + bh, bx : bx + bw]
        dom_colors = extract_dominant_colors(patch_rgb, k=2)
        radius = estimate_border_radius(image_rgb, b_bbox)

        if not text:
            inset_x = min(max(4, int(radius * 0.85)), max(4, bw // 5))
            inset_y = min(4, max(1, bh // 6))
            text, conf = _ocr_single_patch(
                image_bgr[by + inset_y : by + bh - inset_y, bx + inset_x : bx + bw - inset_x]
            )

        raw_elements.append(
            {
                "type": "button",
                "bbox": b_bbox,
                "text": text,
                "ocr_confidence": conf,
                "dominant_colors": dom_colors,
                "border_radius_estimate": radius,
                "metadata": {
                    "is_uppercase": bool(text) and text.isupper(),
                    "area": bw * bh,
                },
            }
        )

    # 3. Detect bordered form inputs / selects via Canny contours
    edges = cv2.Canny(gray, 35, 110)
    if header_bbox is not None:
        edges[: header_bbox[3] + 2, :] = 0
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    input_candidates: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        ix, iy, iw, ih = cv2.boundingRect(cnt)
        if not (26 <= ih <= 72 and 120 <= iw <= int(0.85 * img_w)):
            continue
        if iw / float(ih) < 2.2:
            continue
        area_ratio = cv2.contourArea(cnt) / float(iw * ih)
        if area_ratio < 0.78:
            continue
        # Must not overlap an existing solid button
        if any(_bbox_iou((ix, iy, iw, ih), b) >= 0.30 for b in button_bboxes):
            continue
        # Interior should be light and low-saturation (typical form input box)
        inset_y1 = iy + min(6, ih // 4)
        inset_y2 = iy + ih - min(6, ih // 4)
        inset_x1 = ix + min(6, iw // 10)
        inset_x2 = ix + iw - min(6, iw // 10)
        interior_hsv = hsv[inset_y1:inset_y2, inset_x1:inset_x2]
        if interior_hsv.size == 0:
            continue
        med_s = float(np.median(interior_hsv[:, :, 1]))
        med_v = float(np.median(interior_hsv[:, :, 2]))
        if med_s > 30.0 or med_v < 245.0:
            continue
        input_candidates.append((ix, iy, iw, ih))

    input_bboxes = _dedupe_bboxes(input_candidates, iou_threshold=0.60, prefer_larger=True)
    input_records: list[dict[str, Any]] = []
    for i_bbox in input_bboxes:
        ix, iy, iw, ih = i_bbox
        enclosed_texts = []
        enclosed_confs = []
        for idx, ocr in enumerate(ocr_regions):
            if _center_inside(ocr["bbox"], i_bbox):
                used_ocr_indices.add(idx)
                enclosed_texts.append(ocr["text"])
                enclosed_confs.append(ocr["ocr_confidence"])

        text = " ".join(enclosed_texts).strip()
        conf = (
            round(sum(enclosed_confs) / len(enclosed_confs), 4)
            if enclosed_confs
            else 0.0
        )
        if not text:
            # Targeted contrast-normalized OCR inside interior to recover pale placeholders
            pad = 4
            inner_patch = image_bgr[iy + pad : iy + ih - pad, ix + pad : ix + iw - pad]
            text, conf = _ocr_single_patch(inner_patch)

        patch_rgb = image_rgb[iy : iy + ih, ix : ix + iw]
        dom_colors = extract_dominant_colors(patch_rgb, k=2)
        lower_text = text.lower()
        is_placeholder = bool(text) and (
            any(kw in lower_text for kw in PLACEHOLDER_KEYWORDS)
            or _looks_pale_text(image_rgb[iy + 4 : iy + ih - 4, ix + 4 : ix + iw - 4])
        )
        rec = {
            "type": "input",
            "bbox": i_bbox,
            "text": text,
            "ocr_confidence": conf,
            "dominant_colors": dom_colors,
            "border_radius_estimate": 0.0,
            "metadata": {
                "has_text": bool(text),
                "is_placeholder_like": is_placeholder,
            },
        }
        input_records.append(rec)
        raw_elements.append(rec)

    # 4. Classify remaining OCR phrases as labels or standalone text
    for idx, ocr in enumerate(ocr_regions):
        if idx in used_ocr_indices:
            continue
        ox, oy, ow, oh = ocr["bbox"]
        matched_input_idx: int | None = None
        best_dist = 1e9
        for inp_idx, inp in enumerate(input_records):
            ix, iy, iw, ih = inp["bbox"]
            # Label directly above input
            vert_gap = iy - (oy + oh)
            horiz_aligned = abs(ox - ix) <= 65 and ox <= ix + iw
            if -4 <= vert_gap <= 44 and horiz_aligned:
                if vert_gap < best_dist:
                    best_dist = vert_gap
                    matched_input_idx = inp_idx
            # Or label directly to the left of input
            horiz_gap = ix - (ox + ow)
            vert_overlap = not (oy + oh < iy - 4 or oy > iy + ih + 4)
            if 0 <= horiz_gap <= 140 and vert_overlap:
                if horiz_gap < best_dist:
                    best_dist = horiz_gap
                    matched_input_idx = inp_idx

        el_type = "label" if matched_input_idx is not None else "text"
        patch_rgb = image_rgb[oy : oy + oh, ox : ox + ow]
        meta: dict[str, Any] = {}
        if matched_input_idx is not None:
            meta["_paired_input_bbox"] = input_records[matched_input_idx]["bbox"]
            input_records[matched_input_idx]["metadata"]["label_text"] = ocr["text"]

        raw_elements.append(
            {
                "type": el_type,
                "bbox": ocr["bbox"],
                "text": ocr["text"],
                "ocr_confidence": ocr["ocr_confidence"],
                "dominant_colors": extract_dominant_colors(patch_rgb, k=2),
                "border_radius_estimate": 0.0,
                "metadata": meta,
            }
        )

    # 5. Deterministic ordering and ID assignment + label/input ID linking
    raw_elements.sort(
        key=lambda item: (item["bbox"][1], item["bbox"][0], item["type"], item["text"])
    )
    elements: list[UIElement] = []
    bbox_to_input_id: dict[tuple[int, int, int, int], str] = {}

    for i, rec in enumerate(raw_elements, start=1):
        el_id = f"el-{i:02d}"
        el = UIElement(
            id=el_id,
            type=rec["type"],
            bbox=rec["bbox"],
            text=rec["text"],
            ocr_confidence=rec["ocr_confidence"],
            dominant_colors=rec["dominant_colors"],
            border_radius_estimate=rec["border_radius_estimate"],
            metadata=dict(rec["metadata"]),
        )
        elements.append(el)
        if el.type in ("input", "select"):
            bbox_to_input_id[el.bbox] = el.id

    el_by_id = {e.id: e for e in elements}
    for el in elements:
        paired_bbox = el.metadata.pop("_paired_input_bbox", None)
        if paired_bbox is not None and paired_bbox in bbox_to_input_id:
            inp_id = bbox_to_input_id[paired_bbox]
            el.metadata["associated_input_id"] = inp_id
            el_by_id[inp_id].metadata["associated_label_id"] = el.id

    return elements


def _looks_pale_text(interior_rgb: np.ndarray) -> bool:
    """Heuristic check for faint foreground text strokes inside an input box."""
    if interior_rgb.size == 0:
        return False
    pixels = interior_rgb.reshape(-1, 3).astype(np.float32)
    bg = np.median(pixels, axis=0)
    dists = np.linalg.norm(pixels - bg, axis=1)
    fg = pixels[dists >= 16.0]
    if len(fg) < 8:
        return False
    fg_mean = fg.mean(axis=0)
    # Pale text has modest distance from white background (< 165 Euclidean RGB)
    return float(np.linalg.norm(fg_mean - bg)) < 165.0


def perceive_interface(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: detect UI elements and text from the input screenshot."""
    image_path = Path(state["input_image_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"Input screenshot not found: {image_path}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"OpenCV failed to decode image: {image_path}")

    ocr_regions = extract_ocr_regions(image_bgr)
    elements = detect_ui_regions(image_bgr, ocr_regions)
    return {"detected_elements": elements}
