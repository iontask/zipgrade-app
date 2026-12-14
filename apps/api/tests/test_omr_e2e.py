from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

# Point storage to an isolated temp directory before importing app.main
_TEST_DIR = tempfile.mkdtemp(prefix="zipgrade_test_")
os.environ["LOCAL_STORAGE_PATH"] = _TEST_DIR

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.grading import evaluate_question_response  # noqa: E402
from app.main import app, store  # noqa: E402
from app.omr_engine import process_omr_scan  # noqa: E402
from app.pdf_engine import (  # noqa: E402
    build_custom_layout,
    build_standard_100_layout,
    build_standard_20_layout,
    build_standard_50_layout,
    render_layout_pdf,
    render_simulated_student_sheet,
)
from app.schemas import AlternateAnswer, AnswerKeyItem, CustomSectionSpec, CustomSheetWizardRequest  # noqa: E402


client = TestClient(app)


def test_pdf_and_layout_generation():
    # 1. Standard 20, 50, 100 layouts and PDFs
    for fn, expected_q in [
        (build_standard_20_layout, 20),
        (build_standard_50_layout, 50),
        (build_standard_100_layout, 100),
    ]:
        layout = fn("LETTER")
        q_count = sum(qb.question_end - qb.question_start + 1 for qb in layout.question_blocks)
        assert q_count == expected_q
        for corner in layout.fiducials.outer_corners.values():
            assert 0.0 < corner.u < 1.0
            assert 0.0 < corner.v < 1.0

        pdf_bytes = render_layout_pdf(layout)
        assert pdf_bytes.startswith(b"%PDF-")
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        assert len(doc) == 1
        doc.close()

    # 2. Pre-populated Roster PDF (multi-page) via API
    resp = client.post(
        "/api/v1/sheets/render-pdf",
        json={"template_id": "std-20", "class_id": "cls-demo-physics", "paper_size": "A4"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    doc = fitz.open(stream=resp.content, filetype="pdf")
    assert len(doc) == 5  # 5 seeded students in cls-demo-physics
    doc.close()

    # 3. Custom Wizard PDF with MCQ + Numeric Grid + OCR Score Box
    wiz_req = CustomSheetWizardRequest(
        name="STEM Custom Form",
        paper_size="LETTER",
        multi_up=1,
        student_id_digits=6,
        key_version_count=4,
        sections=[
            CustomSectionSpec(section_type="MULTIPLE_CHOICE", question_count=10, choices=["A", "B", "C", "D"]),
            CustomSectionSpec(section_type="NUMERIC_GRID", question_count=1, numeric_columns=4, allow_negative=True, allow_fraction=True),
            CustomSectionSpec(section_type="OCR_SCORE_BOX", question_count=1, label="Essay"),
        ],
    )
    wiz_resp = client.post("/api/v1/templates/custom", json=wiz_req.model_dump())
    assert wiz_resp.status_code == 200
    tmpl = wiz_resp.json()
    assert tmpl["question_count"] == 12
    pdf_resp = client.post("/api/v1/sheets/render-pdf", json={"template_id": tmpl["id"], "paper_size": "LETTER"})
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")


@pytest.mark.parametrize(
    "case_name,kwargs",
    [
        ("clean", {}),
        ("scaled_90_and_perspective_warp", {"scale_factor": 0.90, "perspective_warp": True}),
        ("directional_shadow_gradient", {"shadow_gradient": True, "perspective_warp": True}),
        ("faint_erasure_smudges", {"erasure_noise": True}),
        ("staple_occluded_br_corner_fallback", {"occlude_corner": "br", "perspective_warp": True}),
        ("staple_occluded_tl_corner_fallback", {"occlude_corner": "tl"}),
    ],
)
def test_omr_accuracy_under_real_world_distortions(case_name: str, kwargs: dict):
    layout = build_standard_20_layout("LETTER", "std-20")
    choices = ["A", "B", "C", "D", "E"]
    expected_answers = {str(q): [choices[(q * 3 + 1) % 5]] for q in range(1, 21)}

    img_bytes = render_simulated_student_sheet(
        layout,
        omr_student_id="042189",
        key_version="B",
        answers=expected_answers,
        **kwargs,
    )

    result = process_omr_scan(img_bytes, layout, sensitivity="balanced")
    assert result.detected_omr_id == "042189", f"[{case_name}] OMR ID mismatch: {result.detected_omr_id}"
    assert result.detected_version == "B", f"[{case_name}] Key Version mismatch: {result.detected_version}"

    for q in range(1, 21):
        det = result.question_decisions[q]["detected_choices"]
        assert det == expected_answers[str(q)], (
            f"[{case_name}] Q{q} expected {expected_answers[str(q)]}, got {det}, "
            f"scores={result.question_decisions[q]['fill_scores']}"
        )


def test_standard_50_100_and_custom_numeric_grid_omr():
    # Standard 50-question under perspective warp
    layout50 = build_standard_50_layout("LETTER", "std-50")
    choices = ["A", "B", "C", "D", "E"]
    ans50 = {str(q): [choices[q % 5]] for q in range(1, 51)}
    img50 = render_simulated_student_sheet(layout50, omr_student_id="501234", key_version="C", answers=ans50, perspective_warp=True)
    res50 = process_omr_scan(img50, layout50)
    assert res50.detected_omr_id == "501234"
    assert res50.detected_version == "C"
    for q in range(1, 51):
        assert res50.question_decisions[q]["detected_choices"] == ans50[str(q)]

    # Standard 100-question under 92% scaling + shadow
    layout100 = build_standard_100_layout("LETTER", "std-100")
    ans100 = {str(q): [choices[(q * 2) % 5]] for q in range(1, 101)}
    img100 = render_simulated_student_sheet(layout100, omr_student_id="998877", key_version="D", answers=ans100, scale_factor=0.92, shadow_gradient=True)
    res100 = process_omr_scan(img100, layout100)
    assert res100.detected_omr_id == "998877"
    assert res100.detected_version == "D"
    for q in range(1, 101):
        assert res100.question_decisions[q]["detected_choices"] == ans100[str(q)]

    # Custom layout with Gridded Numeric Response ("-3/4")
    custom_layout = build_custom_layout(
        CustomSheetWizardRequest(
            name="Math Grid Quiz",
            sections=[
                CustomSectionSpec(section_type="MULTIPLE_CHOICE", question_count=5, choices=["A", "B", "C", "D"]),
                CustomSectionSpec(section_type="NUMERIC_GRID", question_count=1, numeric_columns=3, allow_negative=True, allow_fraction=True),
            ],
        )
    )
    ans_cust = {"1": ["A"], "2": ["C"], "3": ["B"], "4": ["D"], "5": ["A"], "6": ["-", "3", "/", "4"]}
    img_cust = render_simulated_student_sheet(custom_layout, omr_student_id="123456", key_version="A", answers=ans_cust, perspective_warp=True)
    res_cust = process_omr_scan(img_cust, custom_layout)
    assert res_cust.detected_omr_id == "123456"
    assert res_cust.question_decisions[6]["detected_choices"] == ["-3/4"]


def test_grading_modes_multi_version_mapping_and_manual_override():
    # Unit checks for grading modes
    assert evaluate_question_response(["A", "C"], AnswerKeyItem(question_number=1, grading_mode="PARTIAL_SET", primary_choices=["A", "C"], primary_points=2.0)) == (2.0, 2.0, True)
    assert evaluate_question_response(["A"], AnswerKeyItem(question_number=1, grading_mode="PARTIAL_SET", primary_choices=["A", "C"], primary_points=2.0)) == (1.0, 2.0, False)
    assert evaluate_question_response(["B"], AnswerKeyItem(question_number=2, grading_mode="EXACT", primary_choices=["A"], primary_points=1.0, penalty_points=0.25)) == (-0.25, 1.0, False)
    assert evaluate_question_response(["-0.75"], AnswerKeyItem(question_number=3, grading_mode="NUMERIC_GRID", primary_choices=["-3/4"], primary_points=2.0)) == (2.0, 2.0, True)
    assert evaluate_question_response(["C"], AnswerKeyItem(question_number=4, grading_mode="RUBRIC", primary_choices=["D"], primary_points=5.0, alternate_answers=[AlternateAnswer(choices=["C"], points=3.0)])) == (3.0, 5.0, False)

    # End-to-end Version B scrambled question mapping against demo quiz (quiz-demo-20)
    quiz_data = client.get("/api/v1/quizzes/quiz-demo-20").json()
    key_a_items = {it["question_number"]: it["primary_choices"] for it in quiz_data["keys"]["A"]["items"]}
    # Version B maps Q_b -> 21 - Q_b in Primary Key A; fill every Version B question correctly
    ver_b_answers = {str(q): key_a_items[21 - q] for q in range(1, 21)}
    layout = build_standard_20_layout("LETTER", "std-20")
    img_bytes = render_simulated_student_sheet(layout, omr_student_id="042189", key_version="B", answers=ver_b_answers)

    scan_resp = client.post(
        "/api/v1/scan",
        data={"quiz_id": "quiz-demo-20", "sensitivity": "balanced"},
        files={"image": ("sheet.jpg", img_bytes, "image/jpeg")},
    )
    assert scan_resp.status_code == 200
    scan_json = scan_resp.json()
    assert scan_json["student_name"] == "Alex Rivera"
    assert scan_json["detected_version"] == "B"
    assert scan_json["raw_score"] == 20.0
    assert scan_json["percentage"] == 100.0
    assert scan_json["annotated_image_base64"].startswith("data:image/webp;base64,")

    # Apply manual override on Q1 to an incorrect choice and verify score drops to 19.0
    wrong_choice = "E" if ver_b_answers["1"][0] != "E" else "A"
    ov_resp = client.post(
        f"/api/v1/scans/{scan_json['id']}/override",
        json={"overrides": [{"question_number": 1, "choices": [wrong_choice]}]},
    )
    assert ov_resp.status_code == 200
    assert ov_resp.json()["raw_score"] == 19.0
    assert ov_resp.json()["percentage"] == 95.0


def test_psychometric_analytics_check_key_flag_exports_and_sync():
    # Create a dedicated quiz to test psychometric formulas and CHECK_KEY flag cleanly
    q_resp = client.post(
        "/api/v1/quizzes",
        json={"title": "Psychometric Benchmark Quiz", "sheet_template_id": "std-20", "portal_enabled": True},
    )
    assert q_resp.status_code == 200
    quiz = q_resp.json()
    qid = quiz["id"]

    # Configure key: all 20 items are "A", EXCEPT Q5 which is intentionally miskeyed as "D"
    items = [
        {
            "question_number": q,
            "grading_mode": "EXACT",
            "primary_choices": ["D"] if q == 5 else ["A"],
            "primary_points": 1.0,
            "tags": ["ALGEBRA" if q <= 10 else "GEOMETRY"],
        }
        for q in range(1, 21)
    ]
    assert client.put(f"/api/v1/quizzes/{qid}/keys", json={"version_code": "A", "is_primary": True, "items": items}).status_code == 200

    # Submit 12 portal papers (4 high-scoring, 4 mid, 4 low-scoring)
    # High scorers choose "B" on miskeyed Q5; low scorers randomly pick "D" on Q5 -> negative discrimination on Q5!
    for i in range(12):
        ans = {}
        for q in range(1, 21):
            if q == 5:
                ans[str(q)] = ["B"] if i < 6 else ["D"]  # Top 6 miss miskeyed Q5, bottom 6 get it "right"
            elif i < 4:
                ans[str(q)] = ["A"]  # Top cohort ~95%
            elif i < 8:
                ans[str(q)] = ["A"] if q <= 12 else ["C"]  # Mid cohort ~60%
            else:
                ans[str(q)] = ["A"] if q <= 4 else ["C"]  # Low cohort ~25%
        sub = client.post(
            "/api/v1/portal/submissions",
            json={"access_code": quiz["portal_access_code"], "omr_student_id": f"900{i:03d}", "version_code": "A", "answers": ans},
        )
        assert sub.status_code == 200

    ana_resp = client.get(f"/api/v1/quizzes/{qid}/analytics")
    assert ana_resp.status_code == 200
    rep = ana_resp.json()
    assert rep["scan_count"] == 12
    assert rep["kr20"] is not None and rep["kr20"] > 0.70
    assert rep["cronbach_alpha"] is not None
    assert len(rep["tag_mastery"]) == 2

    q5_row = next(it for it in rep["items"] if it["question_number"] == 5)
    assert q5_row["discrimination_27"] < 0
    assert "CHECK_KEY" in q5_row["flags"]

    # Exports: CSV and 4-Up Student Report Strips PDF
    csv_resp = client.get(f"/api/v1/quizzes/{qid}/export?format=csv_canvas")
    assert csv_resp.status_code == 200
    assert "Student,ID,SIS User ID" in csv_resp.text

    strips_resp = client.get(f"/api/v1/quizzes/{qid}/export?format=pdf_student_strips_4up")
    assert strips_resp.status_code == 200
    assert strips_resp.content.startswith(b"%PDF-")
    doc = fitz.open(stream=strips_resp.content, filetype="pdf")
    assert len(doc) == 3  # 12 students at 4 strips per page = 3 pages
    doc.close()

    # Delta Sync Pull check
    sync_resp = client.post("/api/v1/sync/pull", json={"since": "2020-01-01T00:00:00Z", "tables": ["quizzes", "scans"]})
    assert sync_resp.status_code == 200
    assert len(sync_resp.json()["data"]["scans"]) >= 12


@pytest.mark.parametrize("page_idx,expected_ver", [(0, "A"), (1, "B"), (2, "C"), (3, "D"), (4, "E")])
def test_real_2up_pdf_blank_pages_detect_versions_a_to_e(page_idx: int, expected_ver: str):
    pdf_path = API_ROOT / "assets" / "2up_layout_20261214_135849.pdf"
    assert pdf_path.exists()
    pdf_bytes = pdf_path.read_bytes()

    resp = client.post(
        "/api/v1/scan",
        data={"quiz_id": "quiz-fsjes-powerbi-40", "sensitivity": "balanced", "page_index": str(page_idx)},
        files={"image": ("2up_layout.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["detected_version"] == expected_ver
    assert data["raw_score"] == 0.0  # Blank sheet has 0 false positive question marks
    assert len(data["responses"]) == 40
    assert all(len(r["detected_choices"]) == 0 for r in data["responses"])


@pytest.mark.parametrize(
    "ver,sim_kwargs",
    [
        ("A", {"full_2up_page": True}),
        ("B", {"full_2up_page": True, "perspective_warp": True, "shadow_gradient": True}),
        ("C", {"scale_factor": 0.90, "perspective_warp": True}),
        ("D", {"erasure_noise": True}),
        ("E", {"occlude_corner": "br", "perspective_warp": True}),
    ],
)
def test_real_zipgrade_keys_csv_full_grading_all_5_versions_and_distortions(ver: str, sim_kwargs: dict):
    quiz_info = client.get("/api/v1/quizzes/quiz-fsjes-powerbi-40").json()
    keys = quiz_info["keys"]
    assert set(["A", "B", "C", "D", "E"]).issubset(keys.keys())
    if ver != "A":
        assert len(keys[ver]["question_mapping"]) == 40

    key_items = keys[ver]["items"]
    assert len(key_items) == 40
    answers = {str(it["question_number"]): it["primary_choices"] for it in key_items}

    layout = store.get_template("zg-s2-cd-2425-40q").layout_json
    img_bytes = render_simulated_student_sheet(
        layout,
        omr_student_id="24003504",
        key_version=ver,
        answers=answers,
        **sim_kwargs,
    )

    scan_resp = client.post(
        "/api/v1/scan",
        data={"quiz_id": "quiz-fsjes-powerbi-40", "sensitivity": "balanced"},
        files={"image": (f"ver_{ver}.jpg", img_bytes, "image/jpeg")},
    )
    assert scan_resp.status_code == 200, scan_resp.text
    scan = scan_resp.json()
    assert scan["student_name"] == "Mehdi Chraibi"
    assert scan["detected_omr_id"] == "24003504"
    assert scan["detected_version"] == ver
    assert scan["raw_score"] == 20.0
    assert scan["max_score"] == 20.0
    assert scan["percentage"] == 100.0
    assert all(r["is_correct"] for r in scan["responses"])

    # Also verify CSV import endpoint directly on a fresh quiz
    if ver == "A":
        csv_text = (API_ROOT / "assets" / "zipgrade_keys_20261214_135831.csv").read_text(encoding="utf-8")
        q_new = client.post("/api/v1/quizzes", json={"title": "CSV Import Check", "sheet_template_id": "zg-s2-cd-2425-40q"}).json()
        imp_resp = client.post(f"/api/v1/quizzes/{q_new['id']}/keys/import-csv", json={"csv_text": csv_text})
        assert imp_resp.status_code == 200
        assert imp_resp.json()["versions_imported"] == ["A", "B", "C", "D", "E"]
        assert imp_resp.json()["total_items"] == 200

