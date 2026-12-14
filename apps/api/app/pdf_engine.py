from __future__ import annotations

import io
import math
import uuid
from pathlib import Path
from typing import Optional

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.pdfgen import canvas

from .schemas import (
    CornerFiducial,
    CustomSheetWizardRequest,
    FiducialConfig,
    GriddedColumnSpec,
    GriddedResponseBlock,
    HeaderField,
    KeyVersionGrid,
    NormalizedPoint,
    OcrScoreBox,
    PaperSize,
    QuestionBlock,
    ScanRecord,
    SheetLayoutDefinition,
    Student,
    StudentIdGrid,
)

# Color palette for clean, scanner-friendly forms
INK_BLACK = colors.HexColor("#0F172A")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#475569")
BUBBLE_STROKE = colors.HexColor("#64748B")
BUBBLE_LABEL = colors.HexColor("#94A3B8")  # Light enough (~60% luminance) to keep blank S < 0.07
ROW_ZEBRA = colors.HexColor("#F8FAFC")
BORDER_LIGHT = colors.HexColor("#CBD5E1")
GUIDE_BLUE = colors.HexColor("#2563EB")


def get_page_size_pt(paper_size: PaperSize) -> tuple[float, float]:
    return LETTER if paper_size == "LETTER" else A4


def _make_outer_fiducials(size_u: float = 0.044) -> FiducialConfig:
    return FiducialConfig(
        type="ARUCO_4X4_50",
        outer_corners={
            "tl": CornerFiducial(id=0, u=0.055, v=0.045, size_u=size_u),
            "tr": CornerFiducial(id=1, u=0.945, v=0.045, size_u=size_u),
            "br": CornerFiducial(id=2, u=0.945, v=0.955, size_u=size_u),
            "bl": CornerFiducial(id=3, u=0.055, v=0.955, size_u=size_u),
        },
    )


def _block_fiducials(u0: float, v0: float, u1: float, v1: float) -> list[NormalizedPoint]:
    return [
        NormalizedPoint(u=round(u0, 5), v=round(v0, 5)),
        NormalizedPoint(u=round(u1, 5), v=round(v0, 5)),
        NormalizedPoint(u=round(u1, 5), v=round(v1, 5)),
        NormalizedPoint(u=round(u0, 5), v=round(v1, 5)),
    ]


def build_standard_20_layout(paper_size: PaperSize = "LETTER", template_id: str = "std-20") -> SheetLayoutDefinition:
    w_pt, h_pt = get_page_size_pt(paper_size)
    canon_w = 1600
    canon_h = round(canon_w * (h_pt / w_pt))

    student_id = StudentIdGrid(
        enabled=True,
        digits=6,
        bubble_radius_u=0.0105,
        block_fiducials=_block_fiducials(0.100, 0.165, 0.365, 0.405),
        origin_u=0.142,
        origin_v=0.195,
        col_step_u=0.036,
        row_step_v=0.0205,
    )
    key_ver = KeyVersionGrid(
        enabled=True,
        labels=["A", "B", "C", "D", "E"],
        bubble_radius_u=0.0105,
        block_fiducials=_block_fiducials(0.430, 0.165, 0.680, 0.235),
        origin_u=0.470,
        origin_v=0.200,
        col_step_u=0.042,
    )

    q_blocks = [
        QuestionBlock(
            block_id="qb_1_10",
            block_type="MULTIPLE_CHOICE",
            question_start=1,
            question_end=10,
            choices=["A", "B", "C", "D", "E"],
            allow_multi_select=False,
            bubble_radius_u=0.0115,
            block_fiducials=_block_fiducials(0.100, 0.455, 0.465, 0.770),
            origin_u=0.195,
            origin_v=0.490,
            col_step_u=0.052,
            row_step_v=0.027,
        ),
        QuestionBlock(
            block_id="qb_11_20",
            block_type="MULTIPLE_CHOICE",
            question_start=11,
            question_end=20,
            choices=["A", "B", "C", "D", "E"],
            allow_multi_select=False,
            bubble_radius_u=0.0115,
            block_fiducials=_block_fiducials(0.535, 0.455, 0.900, 0.770),
            origin_u=0.630,
            origin_v=0.490,
            col_step_u=0.052,
            row_step_v=0.027,
        ),
    ]

    return SheetLayoutDefinition(
        template_id=template_id,
        name="Standard 20-Question Form",
        paper_size=paper_size,
        page_dimensions_pt={"width": w_pt, "height": h_pt},
        multi_up=1,
        canonical_raster_px={"width": canon_w, "height": canon_h},
        fiducials=_make_outer_fiducials(),
        header_fields=[
            HeaderField(key="student_name", label="Student Name", u=0.105, v=0.088, w=0.46, h=0.042),
            HeaderField(key="class_name", label="Class / Period", u=0.585, v=0.088, w=0.31, h=0.042),
        ],
        student_id_grid=student_id,
        key_version_grid=key_ver,
        question_blocks=q_blocks,
    )


def build_standard_50_layout(paper_size: PaperSize = "LETTER", template_id: str = "std-50") -> SheetLayoutDefinition:
    w_pt, h_pt = get_page_size_pt(paper_size)
    canon_w = 1600
    canon_h = round(canon_w * (h_pt / w_pt))

    student_id = StudentIdGrid(
        enabled=True,
        digits=6,
        bubble_radius_u=0.0098,
        block_fiducials=_block_fiducials(0.095, 0.155, 0.345, 0.375),
        origin_u=0.135,
        origin_v=0.184,
        col_step_u=0.034,
        row_step_v=0.0185,
    )
    key_ver = KeyVersionGrid(
        enabled=True,
        labels=["A", "B", "C", "D", "E"],
        bubble_radius_u=0.0098,
        block_fiducials=_block_fiducials(0.390, 0.155, 0.625, 0.220),
        origin_u=0.428,
        origin_v=0.188,
        col_step_u=0.039,
    )

    col_specs = [
        ("qb_1_10", 1, 10, 0.095, 0.415),
        ("qb_11_20", 11, 20, 0.095, 0.665),
        ("qb_21_30", 21, 30, 0.375, 0.415),
        ("qb_31_40", 31, 40, 0.375, 0.665),
        ("qb_41_50", 41, 50, 0.655, 0.415),
    ]
    q_blocks = []
    for bid, qs, qe, u0, v0 in col_specs:
        q_blocks.append(
            QuestionBlock(
                block_id=bid,
                block_type="MULTIPLE_CHOICE",
                question_start=qs,
                question_end=qe,
                choices=["A", "B", "C", "D", "E"],
                allow_multi_select=False,
                bubble_radius_u=0.0098,
                block_fiducials=_block_fiducials(u0, v0, u0 + 0.245, v0 + 0.220),
                origin_u=u0 + 0.068,
                origin_v=v0 + 0.028,
                col_step_u=0.035,
                row_step_v=0.019,
            )
        )

    return SheetLayoutDefinition(
        template_id=template_id,
        name="Standard 50-Question Form",
        paper_size=paper_size,
        page_dimensions_pt={"width": w_pt, "height": h_pt},
        multi_up=1,
        canonical_raster_px={"width": canon_w, "height": canon_h},
        fiducials=_make_outer_fiducials(),
        header_fields=[
            HeaderField(key="student_name", label="Student Name", u=0.100, v=0.082, w=0.46, h=0.040),
            HeaderField(key="class_name", label="Class / Period", u=0.580, v=0.082, w=0.31, h=0.040),
        ],
        student_id_grid=student_id,
        key_version_grid=key_ver,
        question_blocks=q_blocks,
    )


def build_standard_100_layout(paper_size: PaperSize = "LETTER", template_id: str = "std-100") -> SheetLayoutDefinition:
    w_pt, h_pt = get_page_size_pt(paper_size)
    canon_w = 1600
    canon_h = round(canon_w * (h_pt / w_pt))

    student_id = StudentIdGrid(
        enabled=True,
        digits=6,
        bubble_radius_u=0.0085,
        block_fiducials=_block_fiducials(0.088, 0.130, 0.310, 0.300),
        origin_u=0.123,
        origin_v=0.153,
        col_step_u=0.030,
        row_step_v=0.0145,
    )
    key_ver = KeyVersionGrid(
        enabled=True,
        labels=["A", "B", "C", "D", "E"],
        bubble_radius_u=0.0088,
        block_fiducials=_block_fiducials(0.340, 0.130, 0.560, 0.188),
        origin_u=0.375,
        origin_v=0.159,
        col_step_u=0.036,
    )

    q_blocks = []
    col_x = [0.088, 0.298, 0.508, 0.718]
    q_num = 1
    for c_idx, u0 in enumerate(col_x):
        for b_idx, count in enumerate([13, 12]):
            v0 = 0.320 if b_idx == 0 else 0.618
            v1 = v0 + (0.270 if count == 13 else 0.252)
            q_blocks.append(
                QuestionBlock(
                    block_id=f"qb_{q_num}_{q_num + count - 1}",
                    block_type="MULTIPLE_CHOICE",
                    question_start=q_num,
                    question_end=q_num + count - 1,
                    choices=["A", "B", "C", "D", "E"],
                    allow_multi_select=False,
                    bubble_radius_u=0.0086,
                    block_fiducials=_block_fiducials(u0, v0, u0 + 0.194, v1),
                    origin_u=u0 + 0.056,
                    origin_v=v0 + 0.024,
                    col_step_u=0.0285,
                    row_step_v=0.0185,
                )
            )
            q_num += count

    return SheetLayoutDefinition(
        template_id=template_id,
        name="Standard 100-Question Form",
        paper_size=paper_size,
        page_dimensions_pt={"width": w_pt, "height": h_pt},
        multi_up=1,
        canonical_raster_px={"width": canon_w, "height": canon_h},
        fiducials=_make_outer_fiducials(size_u=0.040),
        header_fields=[
            HeaderField(key="student_name", label="Student Name", u=0.095, v=0.075, w=0.45, h=0.035),
            HeaderField(key="class_name", label="Class / Period", u=0.565, v=0.075, w=0.33, h=0.035),
        ],
        student_id_grid=student_id,
        key_version_grid=key_ver,
        question_blocks=q_blocks,
    )


def build_zipgrade_s2_40q_layout(template_id: str = "zg-s2-cd-2425-40q") -> SheetLayoutDefinition:
    """
    Exact layout definition for the attached ZipGrade custom 40-question sheet
    (form code S2-CD-2425 (3504) with 8-digit Appogee ID and 5-version 'Vide' selector).
    Canonical pixel dimensions match the native 1608 x 2234 embedded answer sheet image.
    """
    w_pt, h_pt = get_page_size_pt("A4")
    q_blocks = [
        QuestionBlock(
            block_id="qb_1_7",
            block_type="MULTIPLE_CHOICE",
            question_start=1,
            question_end=7,
            choices=["A", "B", "C", "D"],
            allow_multi_select=False,
            bubble_radius_u=0.01617,
            block_fiducials=_block_fiducials(0.03794, 0.04700, 0.36660, 0.55662),
            origin_u=0.15236,
            origin_v=0.27126,
            col_step_u=0.03876,
            row_step_v=0.03730,
        ),
        QuestionBlock(
            block_id="qb_8_17",
            block_type="MULTIPLE_CHOICE",
            question_start=8,
            question_end=17,
            choices=["A", "B", "C", "D"],
            allow_multi_select=False,
            bubble_radius_u=0.01617,
            block_fiducials=_block_fiducials(0.03794, 0.51321, 0.36660, 0.98389),
            origin_u=0.15236,
            origin_v=0.59132,
            col_step_u=0.03876,
            row_step_v=0.03730,
        ),
        QuestionBlock(
            block_id="qb_18_24",
            block_type="MULTIPLE_CHOICE",
            question_start=18,
            question_end=24,
            choices=["A", "B", "C", "D"],
            allow_multi_select=False,
            bubble_radius_u=0.01617,
            block_fiducials=_block_fiducials(0.36660, 0.23635, 0.64677, 0.55662),
            origin_u=0.35448,
            origin_v=0.27126,
            col_step_u=0.03876,
            row_step_v=0.03730,
        ),
        QuestionBlock(
            block_id="qb_25_32",
            block_type="MULTIPLE_CHOICE",
            question_start=25,
            question_end=32,
            choices=["A", "B", "C", "D"],
            allow_multi_select=False,
            bubble_radius_u=0.01617,
            block_fiducials=_block_fiducials(0.36660, 0.55662, 0.64677, 0.98389),
            origin_u=0.35448,
            origin_v=0.59132,
            col_step_u=0.03876,
            row_step_v=0.03730,
        ),
        QuestionBlock(
            block_id="qb_33_39",
            block_type="MULTIPLE_CHOICE",
            question_start=33,
            question_end=39,
            choices=["A", "B", "C", "D"],
            allow_multi_select=False,
            bubble_radius_u=0.01617,
            block_fiducials=_block_fiducials(0.64677, 0.23635, 0.97544, 0.51321),
            origin_u=0.55659,
            origin_v=0.27126,
            col_step_u=0.03876,
            row_step_v=0.03730,
        ),
        QuestionBlock(
            block_id="qb_40_40",
            block_type="MULTIPLE_CHOICE",
            question_start=40,
            question_end=40,
            choices=["A", "B", "C", "D"],
            allow_multi_select=False,
            bubble_radius_u=0.01617,
            block_fiducials=_block_fiducials(0.64677, 0.23635, 0.97544, 0.51321),
            origin_u=0.75871,
            origin_v=0.27126,
            col_step_u=0.03876,
            row_step_v=0.03730,
        ),
    ]

    return SheetLayoutDefinition(
        template_id=template_id,
        name="ZipGrade 40Q Custom (S2-CD-2425 / Appogee 8-Digit)",
        paper_size="A4",
        page_dimensions_pt={"width": w_pt, "height": h_pt},
        multi_up=1,
        canonical_raster_px={"width": 1608, "height": 2234},
        fiducials=FiducialConfig(
            type="SOLID_SQUARE",
            outer_corners={
                "tl": CornerFiducial(id=0, u=0.03794, v=0.04700, size_u=0.03234),
                "tr": CornerFiducial(id=1, u=0.97544, v=0.04700, size_u=0.03234),
                "br": CornerFiducial(id=2, u=0.97544, v=0.97941, size_u=0.03234),
                "bl": CornerFiducial(id=3, u=0.03794, v=0.97941, size_u=0.03234),
            },
            mid_fiducials={
                "ml": NormalizedPoint(u=0.03794, v=0.51321),
                "mr": NormalizedPoint(u=0.97544, v=0.51321),
            },
        ),
        header_fields=[
            HeaderField(key="student_name", label="Nom / Prenom", u=0.145, v=0.025, w=0.68, h=0.040),
        ],
        student_id_grid=StudentIdGrid(
            enabled=True,
            digits=8,
            bubble_radius_u=0.01555,
            block_fiducials=_block_fiducials(0.64677, 0.55662, 0.97544, 0.97941),
            origin_u=0.62935,
            origin_v=0.64906,
            col_step_u=0.03887,
            row_step_v=0.03357,
        ),
        key_version_grid=KeyVersionGrid(
            enabled=True,
            labels=["A", "B", "C", "D", "E"],
            bubble_radius_u=0.01555,
            block_fiducials=_block_fiducials(0.36660, 0.55662, 0.64677, 0.98389),
            origin_u=0.40516,
            origin_v=0.94919,
            col_step_u=0.03887,
        ),
        question_blocks=q_blocks,
    )


def build_custom_layout(req: CustomSheetWizardRequest, template_id: Optional[str] = None) -> SheetLayoutDefinition:
    """Compile a Custom Answer Sheet Wizard request into a deterministic SheetLayoutDefinition."""
    w_pt, h_pt = get_page_size_pt(req.paper_size)
    canon_w = 1600
    canon_h = round(canon_w * (h_pt / w_pt))
    tid = template_id or str(uuid.uuid4())

    student_id: Optional[StudentIdGrid] = None
    if req.student_id_digits > 0:
        col_step = 0.030 if req.student_id_digits > 6 else 0.034
        grid_w = max(0.14, 0.065 + (req.student_id_digits - 1) * col_step)
        student_id = StudentIdGrid(
            enabled=True,
            digits=req.student_id_digits,
            bubble_radius_u=0.0092,
            block_fiducials=_block_fiducials(0.092, 0.145, 0.092 + grid_w, 0.365),
            origin_u=0.130,
            origin_v=0.175,
            col_step_u=col_step,
            row_step_v=0.0185,
        )

    key_ver: Optional[KeyVersionGrid] = None
    if req.key_version_count > 0:
        labels = ["A", "B", "C", "D", "E"][: req.key_version_count]
        kv_u0 = 0.455 if (student_id and req.student_id_digits > 6) else 0.395
        kv_w = max(0.12, 0.075 + (len(labels) - 1) * 0.038)
        key_ver = KeyVersionGrid(
            enabled=True,
            labels=labels,
            bubble_radius_u=0.0098,
            block_fiducials=_block_fiducials(kv_u0, 0.145, kv_u0 + kv_w, 0.210),
            origin_u=kv_u0 + 0.036,
            origin_v=0.178,
            col_step_u=0.038,
        )

    # Flow modular sections into a 3-column layout below the ID/Version band
    col_u = [0.092, 0.372, 0.652]
    col_v = [0.400, 0.400, 0.400]
    col_idx = 0
    max_v = 0.895

    q_blocks: list[QuestionBlock] = []
    grid_blocks: list[GriddedResponseBlock] = []
    ocr_boxes: list[OcrScoreBox] = []
    q_cursor = 1

    def _next_column(needed_h: float) -> tuple[float, float]:
        nonlocal col_idx
        while col_idx < 3 and col_v[col_idx] + needed_h > max_v:
            col_idx += 1
        if col_idx >= 3:
            # Overflow protection: reset to tightest column bottom
            col_idx = int(np.argmin(col_v))
        u0 = col_u[col_idx]
        v0 = col_v[col_idx]
        col_v[col_idx] += needed_h + 0.022
        return u0, v0

    for sec in req.sections:
        if sec.section_type in ("MULTIPLE_CHOICE", "COMBINATION", "RUBRIC"):
            choices = sec.choices[:10] if len(sec.choices) >= 2 else ["A", "B", "C", "D"]
            remaining = max(1, sec.question_count)
            while remaining > 0:
                chunk = min(10, remaining)
                row_step = 0.0195
                needed_h = 0.048 + (chunk - 1) * row_step
                u0, v0 = _next_column(needed_h)
                col_step = 0.022 if len(choices) > 6 else (0.032 if len(choices) == 5 else 0.036)
                blk_w = max(0.245, 0.095 + (len(choices) - 1) * col_step)
                q_blocks.append(
                    QuestionBlock(
                        block_id=f"qb_{q_cursor}_{q_cursor + chunk - 1}",
                        block_type=sec.section_type,
                        question_start=q_cursor,
                        question_end=q_cursor + chunk - 1,
                        choices=choices,
                        allow_multi_select=(sec.section_type == "COMBINATION"),
                        bubble_radius_u=0.0085 if len(choices) > 6 else 0.0098,
                        block_fiducials=_block_fiducials(u0, v0, min(0.905, u0 + blk_w), v0 + needed_h),
                        origin_u=u0 + 0.062,
                        origin_v=v0 + 0.026,
                        col_step_u=col_step,
                        row_step_v=row_step,
                    )
                )
                q_cursor += chunk
                remaining -= chunk

        elif sec.section_type == "NUMERIC_GRID":
            for _ in range(max(1, sec.question_count)):
                cols_spec: list[GriddedColumnSpec] = []
                if sec.allow_negative:
                    cols_spec.append(GriddedColumnSpec(type="SIGN", values=["-"]))
                digit_vals = ["."] + ([ "/"] if sec.allow_fraction else []) + [str(d) for d in range(10)]
                for _c in range(max(2, min(5, sec.numeric_columns))):
                    cols_spec.append(GriddedColumnSpec(type="DIGIT", values=digit_vals))
                row_step = 0.017
                max_rows = max(len(c.values) for c in cols_spec)
                needed_h = 0.046 + (max_rows - 1) * row_step
                u0, v0 = _next_column(needed_h)
                col_step = 0.034
                blk_w = max(0.22, 0.075 + (len(cols_spec) - 1) * col_step)
                grid_blocks.append(
                    GriddedResponseBlock(
                        block_id=f"grid_{q_cursor}",
                        question_number=q_cursor,
                        columns=cols_spec,
                        bubble_radius_u=0.0088,
                        block_fiducials=_block_fiducials(u0, v0, min(0.905, u0 + blk_w), v0 + needed_h),
                        origin_u=u0 + 0.040,
                        origin_v=v0 + 0.026,
                        col_step_u=col_step,
                        row_step_v=row_step,
                    )
                )
                q_cursor += 1

        elif sec.section_type == "OCR_SCORE_BOX":
            for _ in range(max(1, sec.question_count)):
                needed_h = 0.075
                u0, v0 = _next_column(needed_h)
                ocr_boxes.append(
                    OcrScoreBox(
                        box_id=f"ocr_{q_cursor}",
                        question_number=q_cursor,
                        label=f"Q{q_cursor} {sec.label}",
                        max_digits=2,
                        u=round(u0 + 0.015, 5),
                        v=round(v0 + 0.010, 5),
                        w=0.19,
                        h=0.055,
                    )
                )
                q_cursor += 1

    return SheetLayoutDefinition(
        template_id=tid,
        name=req.name,
        paper_size=req.paper_size,
        page_dimensions_pt={"width": w_pt, "height": h_pt},
        multi_up=req.multi_up,
        canonical_raster_px={"width": canon_w, "height": canon_h},
        fiducials=_make_outer_fiducials(),
        header_fields=[
            HeaderField(key="student_name", label="Student Name", u=0.095, v=0.080, w=0.46, h=0.040),
            HeaderField(key="class_name", label="Class / Period", u=0.575, v=0.080, w=0.32, h=0.040),
        ],
        student_id_grid=student_id,
        key_version_grid=key_ver,
        question_blocks=q_blocks,
        gridded_response_blocks=grid_blocks,
        ocr_score_boxes=ocr_boxes,
    )


def _draw_aruco_vector(
    c: canvas.Canvas,
    marker_id: int,
    cx_pt: float,
    cy_pt: float,
    side_pt: float,
) -> None:
    """Render an infinitely crisp 4x4 ArUco marker (6x6 cell grid) in ReportLab vector rects."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # 6 pixels = exact cell matrix for DICT_4X4 (1-cell black border + 4x4 payload)
    bits = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6)
    x0 = cx_pt - side_pt / 2.0
    y_top = cy_pt + side_pt / 2.0
    cell = side_pt / 6.0

    # Quiet white padding box
    pad = cell * 1.1
    c.setFillColor(colors.white)
    c.rect(x0 - pad, cy_pt - side_pt / 2.0 - pad, side_pt + 2 * pad, side_pt + 2 * pad, stroke=0, fill=1)

    c.setFillColor(colors.black)
    for row in range(6):
        for col in range(6):
            if int(bits[row, col]) < 128:
                rx = x0 + col * cell
                ry = y_top - (row + 1) * cell
                c.rect(rx, ry, cell + 0.05, cell + 0.05, stroke=0, fill=1)


def _draw_mini_fiducials(
    c: canvas.Canvas,
    pts: list[NormalizedPoint],
    w_pt: float,
    h_pt: float,
    box_pt: float = 8.5,
) -> None:
    c.setFillColor(colors.black)
    half = box_pt / 2.0
    for pt in pts:
        cx = pt.u * w_pt
        cy = h_pt * (1.0 - pt.v)
        c.rect(cx - half, cy - half, box_pt, box_pt, stroke=0, fill=1)


def _draw_bubble(
    c: canvas.Canvas,
    cx_pt: float,
    cy_pt: float,
    r_pt: float,
    label: str,
    filled: bool = False,
) -> None:
    if filled:
        c.setFillColor(INK_BLACK)
        c.setStrokeColor(INK_BLACK)
        c.setLineWidth(1.0)
        c.circle(cx_pt, cy_pt, r_pt, stroke=1, fill=1)
    else:
        c.setFillColor(colors.white)
        c.setStrokeColor(BUBBLE_STROKE)
        c.setLineWidth(0.9)
        c.circle(cx_pt, cy_pt, r_pt, stroke=1, fill=1)
        c.setFillColor(BUBBLE_LABEL)
        font_sz = max(5.2, min(7.2, r_pt * 1.15))
        c.setFont("Helvetica", font_sz)
        c.drawCentredString(cx_pt, cy_pt - font_sz * 0.34, label)


def _draw_single_sheet_on_canvas(
    c: canvas.Canvas,
    layout: SheetLayoutDefinition,
    student: Optional[Student] = None,
    quiz_title: Optional[str] = None,
    class_name: Optional[str] = None,
) -> None:
    w_pt = layout.page_dimensions_pt["width"]
    h_pt = layout.page_dimensions_pt["height"]

    # 1. Outer Corner Markers (4x4 ArUco or Solid Squares)
    for corner in layout.fiducials.outer_corners.values():
        cx = corner.u * w_pt
        cy = h_pt * (1.0 - corner.v)
        side = corner.size_u * w_pt
        if layout.fiducials.type == "SOLID_SQUARE":
            c.setFillColor(colors.black)
            c.rect(cx - side / 2.0, cy - side / 2.0, side, side, stroke=0, fill=1)
        else:
            _draw_aruco_vector(c, corner.id, cx, cy, side)
    if layout.fiducials.type == "SOLID_SQUARE" and layout.fiducials.mid_fiducials:
        side = next(iter(layout.fiducials.outer_corners.values())).size_u * w_pt
        c.setFillColor(colors.black)
        for mp in layout.fiducials.mid_fiducials.values():
            c.rect(mp.u * w_pt - side / 2.0, h_pt * (1.0 - mp.v) - side / 2.0, side, side, stroke=0, fill=1)

    # 2. Title Bar
    c.setFillColor(TEXT_DARK)
    c.setFont("Helvetica-Bold", 11)
    title_str = quiz_title or layout.name
    c.drawString(0.095 * w_pt, h_pt * (1.0 - 0.056), title_str)
    c.setFont("Helvetica", 7.5)
    c.setFillColor(TEXT_MUTED)
    c.drawRightString(0.905 * w_pt, h_pt * (1.0 - 0.056), f"Form ID: {layout.template_id[:8]} | Print at 100% (or Fit-to-Page OK)")

    # 3. Header Fields (Name, Class)
    for hf in layout.header_fields:
        x = hf.u * w_pt
        y_top = h_pt * (1.0 - hf.v)
        bw = hf.w * w_pt
        bh = hf.h * h_pt
        c.setStrokeColor(BORDER_LIGHT)
        c.setLineWidth(0.8)
        c.roundRect(x, y_top - bh, bw, bh, 3, stroke=1, fill=0)
        c.setFillColor(TEXT_MUTED)
        c.setFont("Helvetica-Bold", 6.8)
        c.drawString(x + 4, y_top - 9, hf.label.upper())

        if student and hf.key == "student_name":
            c.setFillColor(INK_BLACK)
            c.setFont("Helvetica-Bold", 10.5)
            c.drawString(x + 6, y_top - bh + 6, f"{student.last_name}, {student.first_name}")
        elif hf.key == "class_name" and class_name:
            c.setFillColor(INK_BLACK)
            c.setFont("Helvetica", 9.5)
            c.drawString(x + 6, y_top - bh + 6, class_name)

    # 4. Student ID Grid
    sid = layout.student_id_grid
    if sid and sid.enabled:
        _draw_mini_fiducials(c, sid.block_fiducials, w_pt, h_pt)
        tl = sid.block_fiducials[0]
        c.setFillColor(TEXT_DARK)
        c.setFont("Helvetica-Bold", 8)
        c.drawString((tl.u + 0.015) * w_pt, h_pt * (1.0 - (tl.v + 0.014)), "STUDENT ID")

        r_pt = sid.bubble_radius_u * w_pt
        padded_id = ""
        if student and student.omr_student_id:
            padded_id = student.omr_student_id.zfill(sid.digits)[-sid.digits:]

        for col_i in range(sid.digits):
            u_col = sid.origin_u + col_i * sid.col_step_u
            cx = u_col * w_pt
            # Digit header box above column
            box_y = h_pt * (1.0 - (sid.origin_v - sid.row_step_v * 0.92))
            c.setStrokeColor(BORDER_LIGHT)
            c.setLineWidth(0.6)
            c.rect(cx - r_pt, box_y - 4, 2 * r_pt, 10, stroke=1, fill=0)
            if padded_id:
                c.setFillColor(INK_BLACK)
                c.setFont("Helvetica-Bold", 7.5)
                c.drawCentredString(cx, box_y - 1.5, padded_id[col_i])

            for row_i, val in enumerate(sid.values):
                cy = h_pt * (1.0 - (sid.origin_v + row_i * sid.row_step_v))
                is_filled = bool(padded_id and padded_id[col_i] == val)
                _draw_bubble(c, cx, cy, r_pt, val, filled=is_filled)

    # 5. Key Version Grid
    kv = layout.key_version_grid
    if kv and kv.enabled:
        _draw_mini_fiducials(c, kv.block_fiducials, w_pt, h_pt)
        tl = kv.block_fiducials[0]
        c.setFillColor(TEXT_DARK)
        c.setFont("Helvetica-Bold", 8)
        c.drawString((tl.u + 0.015) * w_pt, h_pt * (1.0 - (tl.v + 0.016)), "KEY VERSION")
        r_pt = kv.bubble_radius_u * w_pt
        cy = h_pt * (1.0 - kv.origin_v)
        for col_i, lbl in enumerate(kv.labels):
            cx = (kv.origin_u + col_i * kv.col_step_u) * w_pt
            _draw_bubble(c, cx, cy, r_pt, lbl, filled=False)

    # 6. Question Blocks
    for qb in layout.question_blocks:
        _draw_mini_fiducials(c, qb.block_fiducials, w_pt, h_pt)
        tl = qb.block_fiducials[0]
        c.setFillColor(TEXT_DARK)
        c.setFont("Helvetica-Bold", 7.5)
        tag = " (MULTI)" if qb.allow_multi_select else (" (RUBRIC)" if qb.block_type == "RUBRIC" else "")
        c.drawString((tl.u + 0.015) * w_pt, h_pt * (1.0 - (tl.v + 0.014)), f"Q{qb.question_start}–{qb.question_end}{tag}")

        r_pt = qb.bubble_radius_u * w_pt
        for r_idx, q_num in enumerate(range(qb.question_start, qb.question_end + 1)):
            v_row = qb.origin_v + r_idx * qb.row_step_v
            cy = h_pt * (1.0 - v_row)
            # Zebra highlight strip behind alternating rows
            if r_idx % 2 == 1:
                x_left = (qb.block_fiducials[0].u + 0.012) * w_pt
                x_right = (qb.block_fiducials[1].u - 0.012) * w_pt
                c.setFillColor(ROW_ZEBRA)
                c.rect(x_left, cy - r_pt * 1.15, x_right - x_left, r_pt * 2.3, stroke=0, fill=1)

            c.setFillColor(TEXT_DARK)
            c.setFont("Helvetica-Bold", max(6.8, min(8.5, r_pt * 1.3)))
            c.drawRightString((qb.origin_u - qb.bubble_radius_u * 2.0) * w_pt, cy - 2.5, f"{q_num}")

            for c_idx, ch in enumerate(qb.choices):
                cx = (qb.origin_u + c_idx * qb.col_step_u) * w_pt
                _draw_bubble(c, cx, cy, r_pt, ch, filled=False)

    # 7. Gridded Numeric Response Blocks
    for gb in layout.gridded_response_blocks:
        _draw_mini_fiducials(c, gb.block_fiducials, w_pt, h_pt)
        tl = gb.block_fiducials[0]
        c.setFillColor(TEXT_DARK)
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString((tl.u + 0.015) * w_pt, h_pt * (1.0 - (tl.v + 0.014)), f"Q{gb.question_number} NUMERIC")
        r_pt = gb.bubble_radius_u * w_pt
        for c_idx, col_spec in enumerate(gb.columns):
            cx = (gb.origin_u + c_idx * gb.col_step_u) * w_pt
            box_y = h_pt * (1.0 - (gb.origin_v - gb.row_step_v * 0.95))
            c.setStrokeColor(BORDER_LIGHT)
            c.rect(cx - r_pt, box_y - 3, 2 * r_pt, 9, stroke=1, fill=0)
            for r_idx, val in enumerate(col_spec.values):
                cy = h_pt * (1.0 - (gb.origin_v + r_idx * gb.row_step_v))
                _draw_bubble(c, cx, cy, r_pt, val, filled=False)

    # 8. OCR Score Boxes
    for box in layout.ocr_score_boxes:
        x = box.u * w_pt
        y_top = h_pt * (1.0 - box.v)
        bw = box.w * w_pt
        bh = box.h * h_pt
        c.setStrokeColor(INK_BLACK)
        c.setLineWidth(1.2)
        c.rect(x, y_top - bh, bw, bh, stroke=1, fill=0)
        c.setFillColor(TEXT_DARK)
        c.setFont("Helvetica-Bold", 7)
        c.drawString(x + 3, y_top - 9, box.label)


def render_layout_pdf(
    layout: SheetLayoutDefinition,
    students: Optional[list[Student]] = None,
    quiz_title: Optional[str] = None,
    class_name: Optional[str] = None,
) -> bytes:
    """Generate a printable single-sheet or pre-populated class roster PDF."""
    buf = io.BytesIO()
    w_pt = layout.page_dimensions_pt["width"]
    h_pt = layout.page_dimensions_pt["height"]
    c = canvas.Canvas(buf, pagesize=(w_pt, h_pt))

    items: list[Optional[Student]] = list(students) if students else [None]

    if layout.multi_up == 1:
        for st in items:
            _draw_single_sheet_on_canvas(c, layout, student=st, quiz_title=quiz_title, class_name=class_name)
            c.showPage()
    elif layout.multi_up == 2:
        # 2-up stacked vertically (scaled 0.48 rotated or side-by-side)
        for i in range(0, len(items), 2):
            for slot in range(2):
                if i + slot >= len(items):
                    break
                c.saveState()
                # Rotate 90 deg to fit 2 portrait forms neatly side-by-side vertically
                c.translate(w_pt if slot == 0 else w_pt, h_pt / 2.0 if slot == 0 else 0)
                scale = min((h_pt / 2.0) / w_pt, w_pt / h_pt) * 0.96
                c.translate(-w_pt * 0.98, 6)
                c.rotate(90)
                c.scale(scale, scale)
                _draw_single_sheet_on_canvas(c, layout, student=items[i + slot], quiz_title=quiz_title, class_name=class_name)
                c.restoreState()
            c.setDash(4, 4)
            c.setStrokeColor(BORDER_LIGHT)
            c.line(0, h_pt / 2.0, w_pt, h_pt / 2.0)
            c.setDash()
            c.showPage()
    else:
        # 4-up grid (2x2)
        for i in range(0, len(items), 4):
            for slot in range(4):
                if i + slot >= len(items):
                    break
                col = slot % 2
                row = slot // 2
                c.saveState()
                c.translate(col * (w_pt / 2.0), (1 - row) * (h_pt / 2.0))
                c.scale(0.5, 0.5)
                _draw_single_sheet_on_canvas(c, layout, student=items[i + slot], quiz_title=quiz_title, class_name=class_name)
                c.restoreState()
            c.setDash(4, 4)
            c.setStrokeColor(BORDER_LIGHT)
            c.line(w_pt / 2.0, 0, w_pt / 2.0, h_pt)
            c.line(0, h_pt / 2.0, w_pt, h_pt / 2.0)
            c.setDash()
            c.showPage()

    c.save()
    return buf.getvalue()


def render_student_report_strips_pdf(
    quiz_title: str,
    scans: list[ScanRecord],
    paper_size: PaperSize = "LETTER",
) -> bytes:
    """Render paper-saving 4-up student feedback strips per page."""
    buf = io.BytesIO()
    w_pt, h_pt = get_page_size_pt(paper_size)
    c = canvas.Canvas(buf, pagesize=(w_pt, h_pt))
    strip_h = h_pt / 4.0

    if not scans:
        c.setFont("Helvetica", 12)
        c.drawString(40, h_pt - 60, f"{quiz_title} — No graded scans available yet.")
        c.showPage()
        c.save()
        return buf.getvalue()

    for idx, scan in enumerate(scans):
        slot = idx % 4
        y_top = h_pt - slot * strip_h
        y_bot = y_top - strip_h

        c.setStrokeColor(BORDER_LIGHT)
        c.setDash(3, 3)
        c.line(18, y_bot, w_pt - 18, y_bot)
        c.setDash()

        c.setFillColor(TEXT_DARK)
        c.setFont("Helvetica-Bold", 11)
        s_name = scan.student_name or f"OMR ID: {scan.detected_omr_id or 'Unmatched'}"
        c.drawString(28, y_top - 24, f"{s_name}   |   {quiz_title} (Ver {scan.detected_version})")

        c.setFont("Helvetica-Bold", 13)
        c.setFillColor(GUIDE_BLUE)
        c.drawRightString(w_pt - 28, y_top - 24, f"{scan.raw_score:.1f} / {scan.max_score:.1f}  ({scan.percentage:.1f}%)")

        # Item summary in 3 compact columns
        c.setFont("Helvetica", 7.5)
        col_x = 28
        row_y = y_top - 44
        for r_idx, resp in enumerate(scan.responses[:45]):
            eff = resp.manual_override_choices if resp.manual_override_choices is not None else resp.detected_choices
            ans_str = "".join(eff) if eff else "-"
            status = "OK" if resp.is_correct else "X"
            c.setFillColor(colors.HexColor("#15803D") if resp.is_correct else colors.HexColor("#B91C1C"))
            c.drawString(col_x, row_y, f"Q{resp.question_number}: {ans_str} [{status}]")
            row_y -= 10.5
            if (r_idx + 1) % 12 == 0:
                col_x += 125
                row_y = y_top - 44

        if slot == 3 or idx == len(scans) - 1:
            c.showPage()

    c.save()
    return buf.getvalue()


# --- Synthetic Student Sheet Simulator (for UI testing & E2E OMR benchmarks) ---

def render_simulated_student_sheet(
    layout: SheetLayoutDefinition,
    omr_student_id: str = "042189",
    key_version: str = "A",
    answers: Optional[dict[str, list[str]]] = None,
    student_name: str = "Alex Rivera",
    full_2up_page: bool = False,
    perspective_warp: bool = False,
    scale_factor: float = 1.0,
    shadow_gradient: bool = False,
    erasure_noise: bool = False,
    occlude_corner: Optional[str] = None,
) -> bytes:
    """
    Generate a realistic JPEG scan image of a filled answer sheet by rasterizing the exact PDF
    via PyMuPDF (or extracting the embedded ZipGrade S2-CD-2425 sheet from the 2-up asset)
    and programmatically darkening bubbles + applying optional real-world distortions.
    """
    answers = answers or {}
    assets_pdf = Path(__file__).resolve().parents[1] / "assets" / "2up_layout_20261214_135849.pdf"
    using_real_2up_asset = (layout.template_id == "zg-s2-cd-2425-40q" and assets_pdf.exists())
    ver_to_page = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    page_idx = ver_to_page.get(key_version.upper(), 0)

    if using_real_2up_asset:
        doc = fitz.open(str(assets_pdf))
        page = doc[page_idx]
        zg_imgs = [im for im in page.get_images() if im[2] == 1608 and im[3] == 2234]
        raw_zg = doc.extract_image(zg_imgs[0][0])["image"]
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw_zg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if full_2up_page:
            zoom = 3.5
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            full_page_img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            target_rect = page.get_image_rects(zg_imgs[0][0])[0]
        else:
            full_page_img = None
            target_rect = None
        doc.close()
    else:
        full_page_img = None
        target_rect = None
        pdf_bytes = render_layout_pdf(layout, quiz_title=layout.name)
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[0]
        zoom = 2.5  # ~180 DPI (~1530 x 1980 px)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        doc.close()

    h, w = img.shape[:2]

    def _fill_bubble(u: float, v: float, r_u: float, intensity: int = 28, jitter: bool = True) -> None:
        cx = int(round(u * w))
        cy = int(round(v * h))
        rx = max(4, int(round(r_u * w * 0.90)))
        ry = max(4, int(round(r_u * w * 0.88)))
        if jitter:
            cx += int((hash((u, v)) % 3) - 1)
            cy += int((hash((v, u)) % 3) - 1)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (intensity, intensity, intensity), -1, lineType=cv2.LINE_AA)

    # 1. Fill Student Name text in header
    if layout.header_fields and not using_real_2up_asset:
        hf = layout.header_fields[0]
        tx = int((hf.u + 0.02) * w)
        ty = int((hf.v + hf.h * 0.72) * h)
        cv2.putText(img, student_name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 40), 2, cv2.LINE_AA)

    # 2. Bubble Student ID Grid
    sid = layout.student_id_grid
    if sid and sid.enabled and omr_student_id:
        padded = omr_student_id.zfill(sid.digits)[-sid.digits:]
        for col_i, ch in enumerate(padded):
            if ch in sid.values:
                row_i = sid.values.index(ch)
                _fill_bubble(
                    sid.origin_u + col_i * sid.col_step_u,
                    sid.origin_v + row_i * sid.row_step_v,
                    sid.bubble_radius_u,
                    intensity=25,
                )

    # 3. Bubble Key Version Grid (real asset pages already have Vide pre-bubbled)
    kv = layout.key_version_grid
    if kv and kv.enabled and key_version in kv.labels and not using_real_2up_asset:
        col_i = kv.labels.index(key_version)
        _fill_bubble(kv.origin_u + col_i * kv.col_step_u, kv.origin_v, kv.bubble_radius_u, intensity=25)

    # 4. Bubble Question Blocks + Optional Erasure Smudges
    for qb in layout.question_blocks:
        for r_idx, q_num in enumerate(range(qb.question_start, qb.question_end + 1)):
            chosen = answers.get(str(q_num), [])
            v_row = qb.origin_v + r_idx * qb.row_step_v
            for c_idx, ch in enumerate(qb.choices):
                u_col = qb.origin_u + c_idx * qb.col_step_u
                if ch in chosen:
                    _fill_bubble(u_col, v_row, qb.bubble_radius_u, intensity=30)
                elif erasure_noise and (q_num % 3 == 0) and c_idx == ((r_idx + 1) % len(qb.choices)):
                    # Faint incomplete erasure smudge (~215 luminance -> S ~ 0.14)
                    _fill_bubble(u_col, v_row, qb.bubble_radius_u, intensity=216, jitter=False)

    # 5. Bubble Gridded Numeric Responses
    for gb in layout.gridded_response_blocks:
        chosen_vals = answers.get(str(gb.question_number), [])
        for c_idx, col_spec in enumerate(gb.columns):
            if c_idx < len(chosen_vals) and chosen_vals[c_idx] in col_spec.values:
                r_idx = col_spec.values.index(chosen_vals[c_idx])
                _fill_bubble(
                    gb.origin_u + c_idx * gb.col_step_u,
                    gb.origin_v + r_idx * gb.row_step_v,
                    gb.bubble_radius_u,
                    intensity=28,
                )

    # 6. Optional Occlude 1 Outer Corner (Simulating a Staple or Cut Corner)
    if occlude_corner and occlude_corner in layout.fiducials.outer_corners:
        cf = layout.fiducials.outer_corners[occlude_corner]
        cx = int(cf.u * w)
        cy = int(cf.v * h)
        half = int(cf.size_u * w * 0.85)
        cv2.rectangle(img, (max(0, cx - half), max(0, cy - half)), (min(w, cx + half), min(h, cy + half)), (255, 255, 255), -1)
        # Draw a small gray staple bar
        cv2.line(img, (max(0, cx - 18), max(0, cy - 10)), (min(w, cx + 18), min(h, cy + 10)), (130, 130, 130), 4)

    # If full_2up_page=True, composite the filled ZipGrade sheet back onto the full landscape 2-up exam page
    if full_page_img is not None and target_rect is not None:
        zx0 = int(round(target_rect.x0 * 3.5))
        zy0 = int(round(target_rect.y0 * 3.5))
        zx1 = int(round(target_rect.x1 * 3.5))
        zy1 = int(round(target_rect.y1 * 3.5))
        resized_zg = cv2.resize(img, (zx1 - zx0, zy1 - zy0), interpolation=cv2.INTER_AREA)
        full_page_img[zy0:zy1, zx0:zx1] = resized_zg
        img = full_page_img
        h, w = img.shape[:2]

    # 7. Optional Uniform Scaling ("Fit to Page" ~90%)
    if abs(scale_factor - 1.0) > 1e-3:
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas_img = np.full((h, w, 3), 252, dtype=np.uint8)
        ox = max(0, (w - new_w) // 2)
        oy = max(0, (h - new_h) // 2)
        ch = min(h - oy, new_h)
        cw = min(w - ox, new_w)
        canvas_img[oy:oy + ch, ox:ox + cw] = scaled[:ch, :cw]
        img = canvas_img

    # 8. Optional Perspective Warp (Camera Skew & Tilt onto Dark Desk)
    if perspective_warp:
        pad = 120
        big_w, big_h = w + 2 * pad, h + 2 * pad
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = np.array([
            [pad + 48, pad + 32],
            [w + pad - 20, pad + 74],
            [w + pad - 58, h + pad - 26],
            [pad + 22, h + pad - 60],
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (big_w, big_h), borderValue=(70, 62, 54))

    # 9. Optional Directional Classroom Shadow Gradient
    if shadow_gradient:
        sh, sw = img.shape[:2]
        xs = np.linspace(1.0, 0.50, sw, dtype=np.float32)[None, :]
        ys = np.linspace(1.0, 0.72, sh, dtype=np.float32)[:, None]
        grad = (0.5 * xs + 0.5 * ys)[..., None]
        img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(img)
    out = io.BytesIO()
    pil_img.save(out, format="JPEG", quality=92)
    return out.getvalue()
