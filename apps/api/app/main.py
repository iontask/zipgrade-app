from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .establishment import (
    build_pv_xls,
    build_rajout_xlsx,
    detect_file_kind,
    match_rows_to_scans,
    parse_apogee_pv,
    parse_rajout_template,
)
from .grading import compute_quiz_analytics, export_quiz_csv, grade_scan_responses
from .ocr_router import route_cropped_ocr
from .omr_engine import process_omr_scan, render_annotated_webp
from .pdf_engine import (
    build_custom_layout,
    render_layout_pdf,
    render_simulated_student_sheet,
    render_student_report_strips_pdf,
)
from .schemas import (
    AnswerKeyUpsertRequest,
    ClassCreateRequest,
    CustomSheetWizardRequest,
    EstablishmentNotesRequest,
    EstablishmentRajoutRequest,
    ManualOverrideRequest,
    PortalSubmissionRequest,
    QuizCreateRequest,
    RenderPdfRequest,
    RosterCsvImportRequest,
    ScanRecord,
    SimulateSheetRequest,
    StudentCreateRequest,
    SyncPullRequest,
    SyncPushRequest,
    ZipgradeKeysCsvImportRequest,
)
from .storage import AppStore, utc_now_iso


app = FastAPI(
    title="ZipGrade-Equivalent OMR Platform API",
    version="2.0.0",
    description="Coolify-ready FastAPI + OpenCV OMR Engine + ReportLab Sheet Generator + Psychometric Analytics",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = AppStore()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "opencv-python-headless"}


# --- Templates & Custom Answer Sheet Wizard ---

@app.get("/api/v1/templates")
def list_templates():
    return store.list_templates()


@app.get("/api/v1/templates/{template_id}")
def get_template(template_id: str):
    tmpl = store.get_template(template_id)
    if tmpl is None:
        raise HTTPException(status_code=404, detail="Template not found")
    return tmpl


@app.post("/api/v1/templates/custom")
def create_custom_template(req: CustomSheetWizardRequest):
    layout = build_custom_layout(req)
    return store.save_custom_template(layout)


@app.post("/api/v1/sheets/render-pdf")
def render_sheet_pdf(req: RenderPdfRequest):
    tmpl = store.get_template(req.template_id)
    if tmpl is None:
        raise HTTPException(status_code=404, detail="Template not found")

    layout = tmpl.layout_json.model_copy(update={"paper_size": req.paper_size})
    students = None
    class_name = None
    if req.class_id:
        students = store.list_students(class_id=req.class_id)
        classes = {c.id: c for c in store.list_classes()}
        if req.class_id in classes:
            class_name = classes[req.class_id].name

    pdf_bytes = render_layout_pdf(
        layout,
        students=students if students else None,
        quiz_title=req.quiz_title or layout.name,
        class_name=class_name,
    )
    filename = f"sheet_{tmpl.id}_{req.paper_size.lower()}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/v1/sheets/simulate-scan-image")
def simulate_sheet_image(req: SimulateSheetRequest):
    """Generate a realistic bubbled JPEG scan image (with optional skew/shadow/erasure/staple) for testing."""
    tmpl = store.get_template(req.template_id)
    if tmpl is None:
        raise HTTPException(status_code=404, detail="Template not found")
    jpg_bytes = render_simulated_student_sheet(
        tmpl.layout_json,
        omr_student_id=req.omr_student_id,
        key_version=req.key_version,
        answers=req.answers,
        student_name=req.student_name,
        full_2up_page=req.full_2up_page,
        perspective_warp=req.perspective_warp,
        scale_factor=req.scale_factor,
        shadow_gradient=req.shadow_gradient,
        erasure_noise=req.erasure_noise,
        occlude_corner=req.occlude_corner,
    )
    return Response(content=jpg_bytes, media_type="image/jpeg")


# --- Classes & Students ---

@app.get("/api/v1/classes")
def list_classes():
    return store.list_classes()


@app.post("/api/v1/classes")
def create_class(req: ClassCreateRequest):
    return store.create_class(req)


@app.get("/api/v1/students")
def list_students(class_id: Optional[str] = None):
    return store.list_students(class_id=class_id)


@app.post("/api/v1/students")
def create_student(req: StudentCreateRequest):
    return store.create_or_update_student(req)


@app.post("/api/v1/rosters/import-csv")
def import_roster_csv(req: RosterCsvImportRequest):
    return store.import_roster_csv(req.csv_text, class_id=req.class_id, has_header=req.has_header)


# --- Quizzes & Answer Keys ---

@app.get("/api/v1/quizzes")
def list_quizzes():
    return store.list_quizzes()


@app.post("/api/v1/quizzes")
def create_quiz(req: QuizCreateRequest):
    if store.get_template(req.sheet_template_id) is None:
        raise HTTPException(status_code=404, detail="Sheet template not found")
    return store.create_quiz(req)


@app.get("/api/v1/quizzes/{quiz_id}")
def get_quiz(quiz_id: str):
    quiz = store.get_quiz(quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    return {
        "quiz": quiz,
        "keys": store.get_quiz_keys(quiz_id),
        "scans": store.list_scans_for_quiz(quiz_id),
    }


@app.put("/api/v1/quizzes/{quiz_id}/keys")
def upsert_quiz_key(quiz_id: str, req: AnswerKeyUpsertRequest):
    if store.get_quiz(quiz_id) is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    return store.upsert_quiz_key(quiz_id, req)


@app.post("/api/v1/quizzes/{quiz_id}/keys/import-csv")
def import_quiz_keys_csv(quiz_id: str, req: ZipgradeKeysCsvImportRequest):
    if store.get_quiz(quiz_id) is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    return store.import_zipgrade_keys_csv(quiz_id, req.csv_text)


# --- Live OMR Scanning & Scan Management ---

@app.post("/api/v1/scan")
async def scan_sheet(
    quiz_id: str = Form(...),
    sensitivity: str = Form("balanced"),
    scan_id: Optional[str] = Form(None),
    source: str = Form("MOBILE_OMR"),
    as_key_version: Optional[str] = Form(None),
    page_index: int = Form(0),
    image: UploadFile = File(...),
):
    quiz = store.get_quiz(quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    tmpl = store.get_template(quiz.sheet_template_id)
    if tmpl is None:
        raise HTTPException(status_code=404, detail="Template not found")

    raw_bytes = await image.read()
    try:
        omr = process_omr_scan(raw_bytes, tmpl.layout_json, sensitivity=sensitivity, page_index=page_index)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    # Stage 9 Hybrid Free-Tier OCR on cropped score boxes / fallback student name
    ocr_out = await route_cropped_ocr(omr.ocr_crops)
    for q_num, box_res in ocr_out.get("score_boxes", {}).items():
        val = str(box_res.get("value", "")).strip()
        omr.question_decisions[q_num] = {
            "detected_choices": [val] if val else [],
            "fill_scores": {},
            "needs_review": float(box_res.get("confidence", 0.0)) < 0.85,
            "ocr_raw_text": val,
        }

    # Optional "Scan as Key" workflow: saves scanned bubbles directly into the AnswerKey
    if as_key_version:
        existing_keys = store.get_quiz_keys(quiz_id)
        old_key = existing_keys.get(as_key_version)
        old_items = {it.question_number: it for it in old_key.items} if old_key else {}
        from .schemas import AnswerKeyItem
        new_items = []
        for q_num in sorted(omr.question_decisions.keys()):
            det = omr.question_decisions[q_num]["detected_choices"]
            prev = old_items.get(q_num)
            new_items.append(
                AnswerKeyItem(
                    question_number=q_num,
                    grading_mode=prev.grading_mode if prev else "EXACT",
                    primary_choices=det,
                    primary_points=prev.primary_points if prev else 1.0,
                    penalty_points=prev.penalty_points if prev else 0.0,
                    alternate_answers=prev.alternate_answers if prev else [],
                    tags=prev.tags if prev else [],
                )
            )
        saved_key = store.upsert_quiz_key(
            quiz_id,
            AnswerKeyUpsertRequest(
                version_code=as_key_version,
                is_primary=(as_key_version == "A"),
                items=new_items,
            ),
        )
        return {"mode": "SCAN_AS_KEY", "answer_key": saved_key, "diagnostics": omr.diagnostics}

    # Standard Student Sheet Grading
    keys = store.get_quiz_keys(quiz_id)
    responses, raw_score, max_score, pct, graded_map = grade_scan_responses(
        omr.detected_version, omr.question_decisions, keys
    )

    matched_student = store.find_student_by_omr_id(omr.detected_omr_id)
    student_id = matched_student.id if matched_student else None
    student_name = (
        f"{matched_student.first_name} {matched_student.last_name}"
        if matched_student
        else (ocr_out.get("student_name") or {}).get("student_name")
    )

    sid = scan_id or str(uuid.uuid4())
    webp_bytes, b64_preview = render_annotated_webp(omr.rectified_gray, omr.question_decisions, graded_map)
    img_url = store.save_scan_image(sid, webp_bytes)
    now = utc_now_iso()

    scan_record = ScanRecord(
        id=sid,
        quiz_id=quiz_id,
        student_id=student_id,
        student_name=student_name,
        source=source if source in ("MOBILE_OMR", "WEB_PORTAL", "MANUAL", "SIMULATED") else "MOBILE_OMR",
        detected_omr_id=omr.detected_omr_id,
        detected_version=omr.detected_version,
        raw_score=raw_score,
        max_score=max_score,
        percentage=pct,
        image_url=img_url,
        annotated_image_base64=b64_preview,
        confidence_score=omr.confidence_score,
        needs_review=omr.needs_review or any(r.needs_review for r in responses),
        student_match_confidence=omr.student_match_confidence,
        diagnostics={**omr.diagnostics, "ocr_provider": ocr_out.get("provider", "none")},
        responses=responses,
        scanned_at=now,
        updated_at=now,
    )
    saved = store.upsert_scan(scan_record)
    # Include transient annotated preview on immediate scan response
    saved.annotated_image_base64 = b64_preview
    return saved


@app.get("/api/v1/scans/{scan_id}/image")
def get_scan_image(scan_id: str):
    path = store.get_scan_image_path(scan_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Scan image not found")
    return FileResponse(path, media_type="image/webp")


@app.post("/api/v1/scans/{scan_id}/override")
def override_scan(scan_id: str, req: ManualOverrideRequest):
    updated = store.apply_manual_override(scan_id, req)
    if updated is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    return updated


@app.delete("/api/v1/scans/{scan_id}")
def delete_scan(scan_id: str):
    ok = store.delete_scan(scan_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Scan not found")
    return {"deleted": True, "scan_id": scan_id}


# --- Psychometric Analytics & Exports ---

@app.get("/api/v1/quizzes/{quiz_id}/analytics")
def get_quiz_analytics(quiz_id: str):
    quiz = store.get_quiz(quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    keys = store.get_quiz_keys(quiz_id)
    primary_key = next((k for k in keys.values() if k.is_primary), keys.get("A"))
    scans = store.list_scans_for_quiz(quiz_id)
    return compute_quiz_analytics(quiz, scans, primary_key)


@app.get("/api/v1/quizzes/{quiz_id}/export")
def export_quiz_data(
    quiz_id: str,
    format: str = Query("csv_grades"),
):
    quiz = store.get_quiz(quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    scans = store.list_scans_for_quiz(quiz_id)

    if format == "pdf_student_strips_4up":
        pdf_bytes = render_student_report_strips_pdf(quiz.title, scans)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="strips_{quiz_id}.pdf"'},
        )

    csv_text = export_quiz_csv(quiz, scans, fmt=format)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="export_{quiz_id}_{format}.csv"'},
    )


# --- Establishment (Apogée) PV Import / Export ---


def _establishment_full(import_id: str) -> dict:
    rec = store.get_establishment_import(import_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Import not found")
    rec["rows"] = store.list_establishment_rows(import_id)
    return rec


@app.get("/api/v1/establishment/imports")
def list_establishment_imports():
    return store.list_establishment_imports()


@app.post("/api/v1/establishment/import")
async def import_establishment_file(
    file: UploadFile = File(...),
    rajout_file: Optional[UploadFile] = File(None),
    quiz_id: Optional[str] = Form(None),
    bareme: float = Form(20.0),
    fill_note_finale: bool = Form(True),
    module_name: str = Form(""),
    professeur: str = Form(""),
):
    """Import an Apogée PV export (.xls) + optional Rajouts template (.xlsx)."""
    data = await file.read()
    kind = detect_file_kind(data, file.filename or "")
    if kind != "apogee_pv":
        raise HTTPException(status_code=400, detail="File is not an Apogée export (.xls, sheet imp_exp)")
    parsed = parse_apogee_pv(data)

    rajout_blob = None
    rajout_meta: dict = {}
    if rajout_file is not None:
        rajout_data = await rajout_file.read()
        rajout_meta = parse_rajout_template(rajout_data)["metadata"]
        rajout_blob = rajout_data

    metadata = {
        "pv": parsed["metadata"],
        "rajout": rajout_meta,
        "pv_note_col": parsed["note_col"],
        "pv_bareme_col": parsed["bareme_col"],
        "pv_valfin_col": parsed["valfin_col"],
    }
    rec = store.create_establishment_import(
        kind="apogee_pv",
        quiz_id=quiz_id,
        file_name=file.filename or "pv.xls",
        pv_blob=data,
        metadata=metadata,
        bareme=bareme,
        fill_note_finale=fill_note_finale,
        module_name=module_name,
        professeur=professeur,
        rajout_blob=rajout_blob,
    )
    rows = [
        {
            "row_index": s["row_index"],
            "apogee": s["apogee"],
            "last_name": s["last_name"],
            "first_name": s["first_name"],
            "birth_date": s["birth_date"],
            "source": "pv",
        }
        for s in parsed["students"]
    ]
    if quiz_id:
        match_rows_to_scans(rows, store.list_students(), store.list_scans_for_quiz(quiz_id), bareme)
    store.replace_establishment_rows(rec["id"], rows)
    return _establishment_full(rec["id"])


@app.get("/api/v1/establishment/{import_id}")
def get_establishment_import(import_id: str):
    return _establishment_full(import_id)


@app.put("/api/v1/establishment/{import_id}/notes")
def save_establishment_notes(import_id: str, req: EstablishmentNotesRequest):
    if store.get_establishment_import(import_id) is None:
        raise HTTPException(status_code=404, detail="Import not found")
    store.update_establishment_notes([n.model_dump() for n in req.notes])
    return _establishment_full(import_id)


@app.post("/api/v1/establishment/{import_id}/rajout")
def add_establishment_rajout(import_id: str, req: EstablishmentRajoutRequest):
    if store.get_establishment_import(import_id) is None:
        raise HTTPException(status_code=404, detail="Import not found")
    store.add_establishment_row(
        import_id,
        apogee=req.apogee.strip(),
        last_name=req.last_name.strip(),
        first_name=req.first_name.strip(),
        note=req.note,
    )
    return _establishment_full(import_id)


@app.delete("/api/v1/establishment/rows/{row_id}")
def delete_establishment_row(row_id: str):
    if not store.delete_establishment_row(row_id):
        raise HTTPException(status_code=404, detail="Row not found")
    return {"deleted": True, "row_id": row_id}


@app.post("/api/v1/establishment/{import_id}/rematch")
def rematch_establishment(import_id: str):
    rec = store.get_establishment_import(import_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Import not found")
    if rec["quiz_id"]:
        rows = store.list_establishment_rows(import_id)
        match_rows_to_scans(
            rows,
            store.list_students(),
            store.list_scans_for_quiz(rec["quiz_id"]),
            rec["bareme"],
        )
        store.replace_establishment_rows(import_id, rows)
    return _establishment_full(import_id)


@app.get("/api/v1/establishment/{import_id}/export/pv")
def export_establishment_pv(import_id: str):
    rec = store.get_establishment_import(import_id)
    blobs = store.get_establishment_blobs(import_id)
    if rec is None or blobs is None or not blobs["pv_blob"]:
        raise HTTPException(status_code=404, detail="Import not found")
    meta = blobs["metadata"]
    out = build_pv_xls(
        blobs["pv_blob"],
        store.list_establishment_rows(import_id),
        note_col=meta["pv_note_col"],
        bareme_col=meta.get("pv_bareme_col"),
        valfin_col=meta.get("pv_valfin_col"),
        bareme=rec["bareme"],
        fill_valfin=rec["fill_note_finale"],
    )
    return Response(
        content=out,
        media_type="application/vnd.ms-excel",
        headers={"Content-Disposition": f'attachment; filename="{blobs["file_name"]}"'},
    )


@app.get("/api/v1/establishment/{import_id}/export/rajout")
def export_establishment_rajout(import_id: str):
    rec = store.get_establishment_import(import_id)
    blobs = store.get_establishment_blobs(import_id)
    if rec is None or blobs is None:
        raise HTTPException(status_code=404, detail="Import not found")
    pv_meta = (blobs["metadata"] or {}).get("pv", {})
    session = str(pv_meta.get("session", ""))
    fallback = {
        "session_label": "Session Rattrapage" if session == "2" else "Session Normale",
        "semestre": "",
        "au": "",
    }
    out = build_rajout_xlsx(
        blobs.get("rajout_blob"),
        module=blobs["module_name"] or "",
        professeur=blobs["professeur"] or "",
        rows=store.list_establishment_rows(import_id),
        fallback_meta=fallback,
    )
    return Response(
        content=out,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="Rajouts_notes.xlsx"'},
    )


# --- Offline PWA Sync & Student Online Portal ---

@app.post("/api/v1/sync/pull")
def sync_pull(req: SyncPullRequest):
    return store.delta_pull(req.since, req.tables)


@app.post("/api/v1/sync/push")
def sync_push(req: SyncPushRequest):
    accepted = 0
    for mut in req.mutations:
        if mut.entity_type == "scans" and mut.operation == "UPSERT":
            try:
                rec = ScanRecord.model_validate(mut.payload)
                store.upsert_scan(rec)
                accepted += 1
            except Exception:
                continue
        elif mut.entity_type == "scans" and mut.operation == "DELETE":
            if store.delete_scan(mut.entity_id):
                accepted += 1
    return {"accepted": accepted, "server_time": utc_now_iso()}


@app.post("/api/v1/portal/submissions")
def submit_portal_quiz(req: PortalSubmissionRequest):
    quizzes = [q for q in store.list_quizzes() if q.portal_enabled and q.portal_access_code == req.access_code.strip()]
    if not quizzes:
        raise HTTPException(status_code=404, detail="Invalid or disabled quiz access code")
    quiz = quizzes[0]
    keys = store.get_quiz_keys(quiz.id)
    decisions = {int(q): {"detected_choices": ch, "fill_scores": {}, "needs_review": False} for q, ch in req.answers.items()}
    responses, raw, max_s, pct, _ = grade_scan_responses(req.version_code, decisions, keys)
    st = store.find_student_by_omr_id(req.omr_student_id)
    now = utc_now_iso()
    rec = ScanRecord(
        id=str(uuid.uuid4()),
        quiz_id=quiz.id,
        student_id=st.id if st else None,
        student_name=f"{st.first_name} {st.last_name}" if st else f"Portal Student ({req.omr_student_id})",
        source="WEB_PORTAL",
        detected_omr_id=req.omr_student_id,
        detected_version=req.version_code,
        raw_score=raw,
        max_score=max_s,
        percentage=pct,
        confidence_score=1.0,
        needs_review=False,
        student_match_confidence="HIGH" if st else "LOW",
        responses=responses,
        scanned_at=now,
        updated_at=now,
    )
    return store.upsert_scan(rec)


# Mount the PWA web frontend if present (enables single-command local run on port 8000)
_default_web = Path(__file__).resolve().parents[2] / "web"
_static_dir = Path(os.getenv("WEB_STATIC_DIR", str(_default_web)))
if _static_dir.exists() and (_static_dir / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="pwa-web")
