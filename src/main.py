import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import fitz  # PyMuPDF
from paddleocr import PaddleOCR


# ----------------------------
# Input: PDF only
# ----------------------------
def render_pdf_page_to_bgr(pdf_path: Path, page_index: int, dpi: int) -> np.ndarray:
    doc = fitz.open(str(pdf_path))
    if page_index < 0 or page_index >= doc.page_count:
        doc.close()
        raise ValueError(f"page_index out of range: {page_index} / {doc.page_count}")
    page = doc.load_page(page_index)

    zoom = float(dpi) / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

    doc.close()
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# ----------------------------
# OCR parse
# ----------------------------
def poly_to_bbox(poly: Any) -> Tuple[float, float, float, float]:
    pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
    x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    return x0, y0, x1, y1


def dets_from_predict(res: Any) -> List[Dict[str, Any]]:
    if res is None:
        return []
    if not isinstance(res, list):
        res = [res]

    out: List[Dict[str, Any]] = []
    for page in res:
        if not isinstance(page, dict):
            if hasattr(page, "res") and isinstance(page.res, dict):
                page = page.res
            elif hasattr(page, "to_dict"):
                d = page.to_dict()
                if isinstance(d, dict):
                    page = d
                else:
                    continue
            else:
                continue

        texts = page.get("rec_texts") or page.get("texts")
        scores = page.get("rec_scores") or page.get("scores")
        polys = page.get("rec_polys") or page.get("dt_polys") or page.get("rec_boxes")

        if texts is None or scores is None or polys is None:
            continue

        n = min(len(texts), len(scores), len(polys))
        for i in range(n):
            text = str(texts[i]).strip()
            if not text:
                continue
            score = float(scores[i])
            x0, y0, x1, y1 = poly_to_bbox(polys[i])
            out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text, "score": score})
    return out


def dets_from_ocr(res: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not res:
        return out
    page_items = res[0] if isinstance(res, list) and len(res) > 0 and isinstance(res[0], list) else res
    if not isinstance(page_items, list):
        return out

    for item in page_items:
        if not isinstance(item, list) or len(item) < 2:
            continue
        poly = item[0]
        txt_score = item[1]
        if not isinstance(txt_score, (list, tuple)) or len(txt_score) < 2:
            continue
        text = str(txt_score[0]).strip()
        if not text:
            continue
        score = float(txt_score[1])
        x0, y0, x1, y1 = poly_to_bbox(poly)
        out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text, "score": score})
    return out


def run_ocr(ocr: PaddleOCR, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    # ưu tiên predict (v2/v3) nếu có
    if hasattr(ocr, "predict"):
        res = ocr.predict(
            img_bgr,
            use_textline_orientation=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )
        dets = dets_from_predict(res)
        if dets:
            return dets
    # fallback
    res2 = ocr.ocr(img_bgr, cls=False)
    return dets_from_ocr(res2)


# ----------------------------
# Group to lines
# ----------------------------
def group_to_lines(dets: List[Dict[str, Any]], y_tol: float) -> List[Dict[str, Any]]:
    dets = sorted(dets, key=lambda d: (((d["y0"] + d["y1"]) * 0.5), d["x0"]))
    groups: List[Dict[str, Any]] = []

    for d in dets:
        yc = 0.5 * (d["y0"] + d["y1"])
        for g in groups:
            if abs(yc - g["y_ref"]) <= y_tol:
                g["items"].append(d)
                g["y_ref"] = (g["y_ref"] * (len(g["items"]) - 1) + yc) / len(g["items"])
                break
        else:
            groups.append({"y_ref": yc, "items": [d]})

    lines: List[Dict[str, Any]] = []
    for g in sorted(groups, key=lambda x: x["y_ref"]):
        items = sorted(g["items"], key=lambda d: d["x0"])
        x0 = min(it["x0"] for it in items)
        x1 = max(it["x1"] for it in items)
        y0 = min(it["y0"] for it in items)
        y1 = max(it["y1"] for it in items)
        text = " ".join(it["text"] for it in items)
        lines.append({"items": items, "text": text, "x0": x0, "x1": x1, "y0": y0, "y1": y1})
    return lines


# ----------------------------
# Match heading + title
# ----------------------------
def extract_heading_num(heading: str) -> Optional[int]:
    m = re.search(r"(\d+)", heading or "")
    return int(m.group(1)) if m else None


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[0-9]+|[A-Za-zÀ-Ỵà-ỵĐđ]+", text or "")


def remove_diacritics_upper_initial(ch: str) -> Optional[str]:
    if not ch:
        return None
    if ch == "Đ":
        return "D"
    if not (ch.isalpha() and ch.isupper()):
        return None
    base = unicodedata.normalize("NFD", ch)
    base = "".join(c for c in base if unicodedata.category(c) != "Mn")
    if len(base) != 1 or not (base.isalpha() and base.isupper()):
        return None
    return base


def build_expected_initials(title: str) -> List[str]:
    out: List[str] = []
    for w in re.split(r"\s+", (title or "").strip()):
        if not w:
            continue
        ch0 = None
        for ch in w:
            if ch.isalpha():
                ch0 = ch
                break
        if not ch0:
            continue
        base = remove_diacritics_upper_initial(ch0)
        if base:
            out.append(base)
    return out


def extract_initials(text: str) -> List[str]:
    initials: List[str] = []
    for tok in tokenize_words(text):
        if tok.isdigit():
            continue
        base = remove_diacritics_upper_initial(tok[0])
        if base:
            initials.append(base)
    return initials


def prefix_match_count(observed: List[str], expected: List[str]) -> int:
    n = min(len(observed), len(expected))
    m = 0
    for i in range(n):
        if observed[i] == expected[i]:
            m += 1
        else:
            break
    return m


def is_heading_token(text: str, heading_num: int) -> bool:
    t = (text or "").strip()
    if re.match(rf"^\s*{heading_num}\s*\)\s*$", t):
        return False
    return bool(re.match(rf"^\s*{heading_num}\s*\.?\s*$", t))


def v_overlap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    a0, a1 = float(a["y0"]), float(a["y1"])
    b0, b1 = float(b["y0"]), float(b["y1"])
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    denom = max(1.0, min(a1 - a0, b1 - b0))
    return inter / denom


def find_heading_left(
    dets: List[Dict[str, Any]],
    line: Dict[str, Any],
    heading_num: int,
    x_gap_max: float = 250.0,
    min_v_ov: float = 0.25,
) -> bool:
    for d in dets:
        if not is_heading_token(d["text"], heading_num):
            continue
        if float(d["x1"]) > float(line["x0"]) + 20:
            continue
        gap = float(line["x0"]) - float(d["x1"])
        if gap < 0 or gap > x_gap_max:
            continue
        if v_overlap(d, line) < min_v_ov:
            continue
        return True
    return False


def pick_title_line(
    dets: List[Dict[str, Any]],
    heading: str,
    title: str,
    min_score: float,
    min_match_required: int,
    offset_px: int,
) -> Dict[str, Any]:
    heading_num = extract_heading_num(heading)
    if heading_num is None:
        raise ValueError("Cannot extract heading_num from heading")

    expected = build_expected_initials(title)
    if not expected:
        raise ValueError("Cannot build expected initials from title (title should contain uppercase words)")

    dets_f = [d for d in dets if float(d["score"]) >= min_score]
    if not dets_f:
        raise ValueError("No OCR detections after filtering")

    hs = [(d["y1"] - d["y0"]) for d in dets_f]
    med_h = float(np.median(hs)) if hs else 20.0
    y_tol = max(10.0, med_h * 0.6)

    lines = group_to_lines(dets_f, y_tol=y_tol)

    best = None  # (score, matched, has_heading, mode, line, obs)
    for ln in lines:
        obs = extract_initials(ln["text"])
        matched = prefix_match_count(obs, expected)

        same_line_heading = bool(re.match(rf"^\s*{heading_num}\s*\.?\s+", ln["text"]))
        left_heading = find_heading_left(dets_f, ln, heading_num)
        has_heading = same_line_heading or left_heading
        mode = "same_line" if same_line_heading else ("heading_left_title" if left_heading else "title_only")

        score = matched * 10 + (2 if has_heading else 0)

        if best is None or score > best[0]:
            best = (score, matched, has_heading, mode, ln, obs)

        if matched >= len(expected):
            break

    assert best is not None
    _, matched, has_heading, mode, ln, obs = best

    if matched < min_match_required:
        raise ValueError(f"Low match: {matched}/{len(expected)} (< {min_match_required})")

    y_line = int(round(float(ln["y0"]) - offset_px))
    y_line = max(0, y_line)

    return {
        "heading": heading,
        "heading_num": heading_num,
        "title": title,
        "expected_initials": expected,
        "observed_initials": obs,
        "matched_prefix": matched,
        "has_heading_evidence": has_heading,
        "mode": mode,
        "line_text": ln["text"],
        "line_bbox": {"x0": ln["x0"], "y0": ln["y0"], "x1": ln["x1"], "y1": ln["y1"]},
        "y_line": y_line,
    }


# ----------------------------
# Output: debug image
# ----------------------------
def draw_debug(img: np.ndarray, result: Dict[str, Any], out_path: Path) -> None:
    out = img.copy()
    h, w = out.shape[:2]

    bbox = result["line_bbox"]
    x0 = int(max(0, min(bbox["x0"], w - 1)))
    x1 = int(max(0, min(bbox["x1"], w - 1)))
    y0 = int(max(0, min(bbox["y0"], h - 1)))
    y1 = int(max(0, min(bbox["y1"], h - 1)))

    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)

    y_line = int(max(0, min(result["y_line"], h - 1)))
    cv2.line(out, (0, y_line), (w - 1, y_line), (0, 0, 255), 3)

    label = f"{result['heading']} | {result['mode']} | match={result['matched_prefix']} | heading_ok={result['has_heading_evidence']}"
    cv2.putText(out, label[:140], (15, max(30, y_line - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, label[:140], (15, max(30, y_line - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), out):
        raise RuntimeError(f"Failed to write debug image: {out_path}")


# ----------------------------
# Main (PDF only)
# ----------------------------
def main():
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")

    # =========================
    # CONFIG CỐ ĐỊNH (chỉ sửa khu này)
    # =========================
    INPUT_PDF = Path("examples/sample_01.pdf")
    PAGE_INDEX = 0
    DPI = 260

    HEADING = "1."
    TITLE = "THÔNG TIN VÀ DỮ LIỆU"

    OUT_DIR = Path("outputs")

    MIN_SCORE = 0.0
    MIN_MATCH_REQUIRED = 3
    OFFSET_PX = 10
    # =========================

    if not INPUT_PDF.exists():
        raise FileNotFoundError(f"PDF not found: {INPUT_PDF.resolve()}")

    if INPUT_PDF.suffix.lower() != ".pdf":
        raise ValueError(f"INPUT_PDF must be a .pdf file, got: {INPUT_PDF.name}")

    img = render_pdf_page_to_bgr(INPUT_PDF, page_index=PAGE_INDEX, dpi=DPI)
    stem = f"{INPUT_PDF.stem}_p{PAGE_INDEX}"

    ocr = PaddleOCR(
        lang="vi",
        use_textline_orientation=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
    )

    dets = run_ocr(ocr, img)
    result = pick_title_line(
        dets,
        heading=HEADING,
        title=TITLE,
        min_score=MIN_SCORE,
        min_match_required=MIN_MATCH_REQUIRED,
        offset_px=OFFSET_PX,
    )
    result.update({"input": str(INPUT_PDF), "page": PAGE_INDEX, "dpi": DPI})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    debug_png = OUT_DIR / f"{stem}_debug.png"
    json_path = OUT_DIR / f"{stem}_result.json"

    draw_debug(img, result, debug_png)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Saved:")
    print(" -", debug_png)
    print(" -", json_path)


if __name__ == "__main__":
    main()
