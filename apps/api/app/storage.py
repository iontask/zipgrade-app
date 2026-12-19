from __future__ import annotations

import csv
import io
import json
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import fitz

from .grading import grade_scan_responses
from .pdf_engine import (
    build_standard_20_layout,
    build_standard_50_layout,
    build_standard_100_layout,
    build_zipgrade_s2_40q_layout,
)
from .schemas import (
    AnswerKey,
    AnswerKeyItem,
    AnswerKeyUpsertRequest,
    ClassCreateRequest,
    ClassRoom,
    ManualOverrideRequest,
    Quiz,
    QuizCreateRequest,
    ScanRecord,
    SheetLayoutDefinition,
    SheetTemplateRecord,
    Student,
    StudentCreateRequest,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_question_mappings_from_2up_pdf(pdf_path: Path) -> dict[str, dict[str, int]]:
    """Extract canonical question mappings (B..E -> Version A question number) by matching question stems."""
    doc = fitz.open(str(pdf_path))
    version_stems: dict[str, dict[int, str]] = {}
    versions = ["A", "B", "C", "D", "E"]
    for idx, ver in enumerate(versions):
        if idx >= len(doc):
            break
        txt = doc[idx].get_text()
        matches = re.findall(r"(?:^|\n)(\d{1,2})\.\s+(.*?)\(\d+(?:\.\d+)?\s*pts?\)", txt, re.DOTALL)
        stems: dict[int, str] = {}
        for q_str, stem in matches:
            norm = re.sub(r"\s+", " ", stem.replace("-\n", "").replace("\n", " ")).strip().lower()[:45]
            stems[int(q_str)] = norm
        version_stems[ver] = stems
    doc.close()

    inv_a = {stem: q for q, stem in version_stems.get("A", {}).items()}
    mappings: dict[str, dict[str, int]] = {}
    for ver in ["B", "C", "D", "E"]:
        ver_map: dict[str, int] = {}
        for q, stem in version_stems.get(ver, {}).items():
            if stem in inv_a:
                ver_map[str(q)] = inv_a[stem]
        if ver_map:
            mappings[ver] = ver_map
    return mappings


class AppStore:
    def __init__(self, db_path: Optional[str] = None, image_dir: Optional[str] = None) -> None:
        base_dir = Path(os.getenv("LOCAL_STORAGE_PATH", "./data"))
        base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path or str(base_dir / "zipgrade.db")
        self.image_dir = Path(image_dir or str(base_dir / "images"))
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS sheet_templates (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_system INTEGER NOT NULL DEFAULT 0,
                    is_published INTEGER NOT NULL DEFAULT 1,
                    question_count INTEGER NOT NULL,
                    layout_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS classes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    academic_term TEXT,
                    lms_provider TEXT,
                    lms_course_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS students (
                    id TEXT PRIMARY KEY,
                    first_name TEXT NOT NULL,
                    last_name TEXT NOT NULL,
                    external_sis_id TEXT,
                    omr_student_id TEXT NOT NULL UNIQUE,
                    email TEXT,
                    class_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS quizzes (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    sheet_template_id TEXT NOT NULL,
                    quiz_date TEXT NOT NULL,
                    use_multi_version INTEGER NOT NULL DEFAULT 0,
                    portal_enabled INTEGER NOT NULL DEFAULT 0,
                    portal_access_code TEXT,
                    assigned_class_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS answer_keys (
                    id TEXT PRIMARY KEY,
                    quiz_id TEXT NOT NULL,
                    version_code TEXT NOT NULL,
                    is_primary INTEGER NOT NULL DEFAULT 1,
                    question_mapping_json TEXT,
                    items_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT,
                    UNIQUE (quiz_id, version_code)
                );

                CREATE TABLE IF NOT EXISTS scans (
                    id TEXT PRIMARY KEY,
                    quiz_id TEXT NOT NULL,
                    student_id TEXT,
                    student_name TEXT,
                    source TEXT NOT NULL DEFAULT 'MOBILE_OMR',
                    detected_omr_id TEXT,
                    detected_version TEXT NOT NULL DEFAULT 'A',
                    raw_score REAL NOT NULL DEFAULT 0.0,
                    max_score REAL NOT NULL DEFAULT 0.0,
                    percentage REAL NOT NULL DEFAULT 0.0,
                    image_url TEXT,
                    confidence_score REAL NOT NULL DEFAULT 1.0,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    student_match_confidence TEXT NOT NULL DEFAULT 'HIGH',
                    diagnostics_json TEXT NOT NULL DEFAULT '{}',
                    responses_json TEXT NOT NULL DEFAULT '[]',
                    scanned_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS establishment_imports (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    quiz_id TEXT,
                    file_name TEXT,
                    pv_blob BLOB,
                    rajout_blob BLOB,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    bareme REAL NOT NULL DEFAULT 20.0,
                    fill_note_finale INTEGER NOT NULL DEFAULT 1,
                    module_name TEXT,
                    professeur TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS establishment_rows (
                    id TEXT PRIMARY KEY,
                    import_id TEXT NOT NULL,
                    row_index INTEGER NOT NULL DEFAULT 0,
                    apogee TEXT,
                    last_name TEXT NOT NULL DEFAULT '',
                    first_name TEXT NOT NULL DEFAULT '',
                    birth_date TEXT,
                    matched_student_id TEXT,
                    note TEXT,
                    source TEXT NOT NULL DEFAULT 'pv',
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def _seed_defaults(self) -> None:
        now = utc_now_iso()
        with self._lock:
            # 1. System standard templates (20, 50, 100, and ZipGrade S2-CD-2425 40Q)
            std_specs = [
                ("std-20", 20, build_standard_20_layout("LETTER", "std-20")),
                ("std-50", 50, build_standard_50_layout("LETTER", "std-50")),
                ("std-100", 100, build_standard_100_layout("LETTER", "std-100")),
                ("zg-s2-cd-2425-40q", 40, build_zipgrade_s2_40q_layout("zg-s2-cd-2425-40q")),
            ]
            for tid, qcount, layout in std_specs:
                row = self._conn.execute("SELECT id FROM sheet_templates WHERE id = ?", (tid,)).fetchone()
                if row is None:
                    self._conn.execute(
                        """
                        INSERT INTO sheet_templates (id, name, is_system, is_published, question_count, layout_json, created_at, updated_at)
                        VALUES (?, ?, 1, 1, ?, ?, ?, ?)
                        """,
                        (tid, layout.name, qcount, layout.model_dump_json(), now, now),
                    )

            # 2. Seed Demo Class, Students & Quiz only if zero quizzes exist
            q_exists = self._conn.execute("SELECT COUNT(*) AS cnt FROM quizzes").fetchone()["cnt"]
            if q_exists == 0:
                class_id = "cls-demo-physics"
                self._conn.execute(
                    "INSERT OR IGNORE INTO classes (id, name, academic_term, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (class_id, "AP Physics 1 - Period 2", "Fall 2026", now, now),
                )
                demo_students = [
                    ("stu-01", "Alex", "Rivera", "SIS-1001", "042189", "alex.rivera@school.edu"),
                    ("stu-02", "Maya", "Chen", "SIS-1002", "042190", "maya.chen@school.edu"),
                    ("stu-03", "Jordan", "Patel", "SIS-1003", "042191", "jordan.patel@school.edu"),
                    ("stu-04", "Sofia", "Martinez", "SIS-1004", "042192", "sofia.martinez@school.edu"),
                    ("stu-05", "Liam", "O'Connor", "SIS-1005", "042193", "liam.oconnor@school.edu"),
                ]
                for sid, fn, ln, sis, omr_id, email in demo_students:
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO students
                        (id, first_name, last_name, external_sis_id, omr_student_id, email, class_ids_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (sid, fn, ln, sis, omr_id, email, json.dumps([class_id]), now, now),
                    )

                quiz_id = "quiz-demo-20"
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO quizzes
                    (id, title, sheet_template_id, quiz_date, use_multi_version, portal_enabled, portal_access_code, assigned_class_ids_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?, ?)
                    """,
                    (
                        quiz_id,
                        "Unit 3 Kinematics Assessment (Demo)",
                        "std-20",
                        now[:10],
                        "PHYS301",
                        json.dumps([class_id]),
                        now,
                        now,
                    ),
                )

                # Primary Key Version A (20 items with standards tags)
                choices_cycle = ["A", "B", "C", "D", "E"]
                tags_cycle = ["KIN-1D", "KIN-2D", "VECTORS", "GRAPHS"]
                key_items = [
                    AnswerKeyItem(
                        question_number=q,
                        grading_mode="EXACT",
                        primary_choices=[choices_cycle[(q * 2 + 1) % 5]],
                        primary_points=1.0,
                        tags=[tags_cycle[(q - 1) % 4]],
                    ).model_dump()
                    for q in range(1, 21)
                ]
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO answer_keys (id, quiz_id, version_code, is_primary, question_mapping_json, items_json, updated_at)
                    VALUES (?, ?, 'A', 1, NULL, ?, ?)
                    """,
                    ("key-demo-a", quiz_id, json.dumps(key_items), now),
                )
                # Version B: reversed order mapping back to Version A
                mapping_b = {str(q): 21 - q for q in range(1, 21)}
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO answer_keys (id, quiz_id, version_code, is_primary, question_mapping_json, items_json, updated_at)
                    VALUES (?, ?, 'B', 0, ?, '[]', ?)
                    """,
                    ("key-demo-b", quiz_id, json.dumps(mapping_b), now),
                )

            # 3. Seed real Power BI 40Q exam (5 versions A-E) if assets exist and quiz isn't seeded yet
            pbi_qid = "quiz-fsjes-powerbi-40"
            if self._conn.execute("SELECT id FROM quizzes WHERE id = ?", (pbi_qid,)).fetchone() is None:
                assets_dir = Path(__file__).resolve().parents[1] / "assets"
                csv_path = assets_dir / "zipgrade_keys_20261214_135831.csv"
                pdf_path = assets_dir / "2up_layout_20261214_135849.pdf"
                if csv_path.exists():
                    cls_pbi = "cls-fsjes-s5-mkt"
                    self._conn.execute(
                        "INSERT OR IGNORE INTO classes (id, name, academic_term, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                        (cls_pbi, "FSJES S5 - Commerce et Marketing", "2026-2027", now, now),
                    )
                    appogee_students = [
                        ("stu-pbi-01", "Salma", "Bennani", "APO-24003501", "24003501", "salma.bennani@fsjes.edu"),
                        ("stu-pbi-02", "Youssef", "El Amrani", "APO-24003502", "24003502", "youssef.elamrani@fsjes.edu"),
                        ("stu-pbi-03", "Kenza", "Tazi", "APO-24003503", "24003503", "kenza.tazi@fsjes.edu"),
                        ("stu-pbi-04", "Mehdi", "Chraibi", "APO-24003504", "24003504", "mehdi.chraibi@fsjes.edu"),
                        ("stu-pbi-05", "Nour", "Idrissi", "APO-24003505", "24003505", "nour.idrissi@fsjes.edu"),
                    ]
                    for sid, fn, ln, sis, omr_id, email in appogee_students:
                        self._conn.execute(
                            """
                            INSERT OR IGNORE INTO students
                            (id, first_name, last_name, external_sis_id, omr_student_id, email, class_ids_json, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (sid, fn, ln, sis, omr_id, email, json.dumps([cls_pbi]), now, now),
                        )

                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO quizzes
                        (id, title, sheet_template_id, quiz_date, use_multi_version, portal_enabled, portal_access_code, assigned_class_ids_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?, ?)
                        """,
                        (
                            pbi_qid,
                            "Compétences Numériques – S5 Power BI (40Q, Ver A–E)",
                            "zg-s2-cd-2425-40q",
                            now[:10],
                            "PBI2026",
                            json.dumps([cls_pbi]),
                            now,
                            now,
                        ),
                    )
                    self._conn.commit()
                    mappings = extract_question_mappings_from_2up_pdf(pdf_path) if pdf_path.exists() else {}
                    self.import_zipgrade_keys_csv(pbi_qid, csv_path.read_text(encoding="utf-8"), question_mappings=mappings)

            self._conn.commit()

    # --- Templates ---
    def list_templates(self) -> list[SheetTemplateRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sheet_templates WHERE deleted_at IS NULL ORDER BY is_system DESC, created_at DESC"
            ).fetchall()
            return [
                SheetTemplateRecord(
                    id=r["id"],
                    name=r["name"],
                    is_system=bool(r["is_system"]),
                    is_published=bool(r["is_published"]),
                    question_count=r["question_count"],
                    layout_json=SheetLayoutDefinition.model_validate_json(r["layout_json"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    def get_template(self, template_id: str) -> Optional[SheetTemplateRecord]:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM sheet_templates WHERE id = ? AND deleted_at IS NULL", (template_id,)
            ).fetchone()
            if r is None:
                return None
            return SheetTemplateRecord(
                id=r["id"],
                name=r["name"],
                is_system=bool(r["is_system"]),
                is_published=bool(r["is_published"]),
                question_count=r["question_count"],
                layout_json=SheetLayoutDefinition.model_validate_json(r["layout_json"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )

    def save_custom_template(self, layout: SheetLayoutDefinition) -> SheetTemplateRecord:
        now = utc_now_iso()
        q_count = sum(qb.question_end - qb.question_start + 1 for qb in layout.question_blocks)
        q_count += len(layout.gridded_response_blocks) + len(layout.ocr_score_boxes)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sheet_templates (id, name, is_system, is_published, question_count, layout_json, created_at, updated_at)
                VALUES (?, ?, 0, 1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    question_count = excluded.question_count,
                    layout_json = excluded.layout_json,
                    updated_at = excluded.updated_at
                """,
                (layout.template_id, layout.name, q_count, layout.model_dump_json(), now, now),
            )
            self._conn.commit()
        return self.get_template(layout.template_id)  # type: ignore

    # --- Classes & Students ---
    def list_classes(self) -> list[ClassRoom]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM classes WHERE deleted_at IS NULL ORDER BY created_at DESC").fetchall()
            return [
                ClassRoom(
                    id=r["id"],
                    name=r["name"],
                    academic_term=r["academic_term"],
                    lms_provider=r["lms_provider"],
                    lms_course_id=r["lms_course_id"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    deleted_at=r["deleted_at"],
                )
                for r in rows
            ]

    def create_class(self, req: ClassCreateRequest) -> ClassRoom:
        now = utc_now_iso()
        cid = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                "INSERT INTO classes (id, name, academic_term, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (cid, req.name, req.academic_term, now, now),
            )
            self._conn.commit()
        return ClassRoom(id=cid, name=req.name, academic_term=req.academic_term, created_at=now, updated_at=now)

    def list_students(self, class_id: Optional[str] = None) -> list[Student]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM students WHERE deleted_at IS NULL ORDER BY last_name, first_name").fetchall()
            out: list[Student] = []
            for r in rows:
                cids = json.loads(r["class_ids_json"])
                if class_id and class_id not in cids:
                    continue
                out.append(
                    Student(
                        id=r["id"],
                        first_name=r["first_name"],
                        last_name=r["last_name"],
                        external_sis_id=r["external_sis_id"],
                        omr_student_id=r["omr_student_id"],
                        email=r["email"],
                        class_ids=cids,
                        created_at=r["created_at"],
                        updated_at=r["updated_at"],
                        deleted_at=r["deleted_at"],
                    )
                )
            return out

    def find_student_by_omr_id(self, omr_id: str) -> Optional[Student]:
        clean = omr_id.strip()
        if not clean or "?" in clean:
            return None
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM students WHERE omr_student_id = ? AND deleted_at IS NULL", (clean,)
            ).fetchone()
            if r is None:
                # Try matching unpadded integer equivalence (e.g. "042189" vs "42189")
                rows = self._conn.execute("SELECT * FROM students WHERE deleted_at IS NULL").fetchall()
                for cand in rows:
                    if cand["omr_student_id"].lstrip("0") == clean.lstrip("0") and clean.lstrip("0"):
                        r = cand
                        break
            if r is None:
                return None
            return Student(
                id=r["id"],
                first_name=r["first_name"],
                last_name=r["last_name"],
                external_sis_id=r["external_sis_id"],
                omr_student_id=r["omr_student_id"],
                email=r["email"],
                class_ids=json.loads(r["class_ids_json"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )

    def create_or_update_student(self, req: StudentCreateRequest) -> Student:
        now = utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM students WHERE omr_student_id = ?", (req.omr_student_id.strip(),)
            ).fetchone()
            if existing:
                merged_cids = sorted(set(json.loads(existing["class_ids_json"])) | set(req.class_ids))
                self._conn.execute(
                    """
                    UPDATE students SET first_name=?, last_name=?, external_sis_id=?, email=?, class_ids_json=?, updated_at=?, deleted_at=NULL
                    WHERE id=?
                    """,
                    (
                        req.first_name,
                        req.last_name,
                        req.external_sis_id,
                        req.email,
                        json.dumps(merged_cids),
                        now,
                        existing["id"],
                    ),
                )
                sid = existing["id"]
            else:
                sid = str(uuid.uuid4())
                self._conn.execute(
                    """
                    INSERT INTO students (id, first_name, last_name, external_sis_id, omr_student_id, email, class_ids_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        req.first_name,
                        req.last_name,
                        req.external_sis_id,
                        req.omr_student_id.strip(),
                        req.email,
                        json.dumps(req.class_ids),
                        now,
                        now,
                    ),
                )
            self._conn.commit()
        return self.find_student_by_omr_id(req.omr_student_id)  # type: ignore

    def import_roster_csv(self, csv_text: str, class_id: Optional[str], has_header: bool = True) -> dict[str, Any]:
        reader = csv.reader(io.StringIO(csv_text.strip()))
        rows = list(reader)
        if not rows:
            return {"imported": 0, "students": []}
        if has_header:
            rows = rows[1:]
        imported: list[Student] = []
        for idx, cols in enumerate(rows):
            if len(cols) < 2:
                continue
            first = cols[0].strip()
            last = cols[1].strip()
            omr_id = cols[2].strip() if len(cols) > 2 and cols[2].strip() else str(100000 + idx)
            sis_id = cols[3].strip() if len(cols) > 3 and cols[3].strip() else None
            email = cols[4].strip() if len(cols) > 4 and cols[4].strip() else None
            st = self.create_or_update_student(
                StudentCreateRequest(
                    first_name=first,
                    last_name=last,
                    omr_student_id=omr_id,
                    external_sis_id=sis_id,
                    email=email,
                    class_ids=[class_id] if class_id else [],
                )
            )
            imported.append(st)
        return {"imported": len(imported), "students": imported}

    # --- Quizzes & Answer Keys ---
    def list_quizzes(self) -> list[Quiz]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quizzes WHERE deleted_at IS NULL ORDER BY created_at DESC").fetchall()
            return [
                Quiz(
                    id=r["id"],
                    title=r["title"],
                    sheet_template_id=r["sheet_template_id"],
                    quiz_date=r["quiz_date"],
                    use_multi_version=bool(r["use_multi_version"]),
                    portal_enabled=bool(r["portal_enabled"]),
                    portal_access_code=r["portal_access_code"],
                    assigned_class_ids=json.loads(r["assigned_class_ids_json"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    deleted_at=r["deleted_at"],
                )
                for r in rows
            ]

    def get_quiz(self, quiz_id: str) -> Optional[Quiz]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM quizzes WHERE id = ? AND deleted_at IS NULL", (quiz_id,)).fetchone()
            if r is None:
                return None
            return Quiz(
                id=r["id"],
                title=r["title"],
                sheet_template_id=r["sheet_template_id"],
                quiz_date=r["quiz_date"],
                use_multi_version=bool(r["use_multi_version"]),
                portal_enabled=bool(r["portal_enabled"]),
                portal_access_code=r["portal_access_code"],
                assigned_class_ids=json.loads(r["assigned_class_ids_json"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                deleted_at=r["deleted_at"],
            )

    def create_quiz(self, req: QuizCreateRequest) -> Quiz:
        now = utc_now_iso()
        qid = str(uuid.uuid4())
        qdate = req.quiz_date or now[:10]
        access_code = uuid.uuid4().hex[:6].upper() if req.portal_enabled else None
        tmpl = self.get_template(req.sheet_template_id)
        qcount = tmpl.question_count if tmpl else 20

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO quizzes
                (id, title, sheet_template_id, quiz_date, use_multi_version, portal_enabled, portal_access_code, assigned_class_ids_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    req.title,
                    req.sheet_template_id,
                    qdate,
                    int(req.use_multi_version),
                    int(req.portal_enabled),
                    access_code,
                    json.dumps(req.assigned_class_ids),
                    now,
                    now,
                ),
            )
            # Initialize empty Version A key
            default_items = [
                AnswerKeyItem(question_number=i, primary_choices=["A"], primary_points=1.0).model_dump()
                for i in range(1, qcount + 1)
            ]
            self._conn.execute(
                """
                INSERT INTO answer_keys (id, quiz_id, version_code, is_primary, question_mapping_json, items_json, updated_at)
                VALUES (?, ?, 'A', 1, NULL, ?, ?)
                """,
                (str(uuid.uuid4()), qid, json.dumps(default_items), now),
            )
            self._conn.commit()
        return self.get_quiz(qid)  # type: ignore

    def get_quiz_keys(self, quiz_id: str) -> dict[str, AnswerKey]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM answer_keys WHERE quiz_id = ? AND deleted_at IS NULL", (quiz_id,)
            ).fetchall()
            out: dict[str, AnswerKey] = {}
            for r in rows:
                items = [AnswerKeyItem.model_validate(it) for it in json.loads(r["items_json"])]
                mapping = json.loads(r["question_mapping_json"]) if r["question_mapping_json"] else None
                out[r["version_code"]] = AnswerKey(
                    id=r["id"],
                    quiz_id=r["quiz_id"],
                    version_code=r["version_code"],
                    is_primary=bool(r["is_primary"]),
                    question_mapping=mapping,
                    items=items,
                    updated_at=r["updated_at"],
                )
            return out

    def upsert_quiz_key(self, quiz_id: str, req: AnswerKeyUpsertRequest) -> AnswerKey:
        now = utc_now_iso()
        kid = str(uuid.uuid4())
        items_json = json.dumps([it.model_dump() for it in req.items])
        map_json = json.dumps(req.question_mapping) if req.question_mapping else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO answer_keys (id, quiz_id, version_code, is_primary, question_mapping_json, items_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(quiz_id, version_code) DO UPDATE SET
                    is_primary = excluded.is_primary,
                    question_mapping_json = excluded.question_mapping_json,
                    items_json = excluded.items_json,
                    updated_at = excluded.updated_at,
                    deleted_at = NULL
                """,
                (kid, quiz_id, req.version_code, int(req.is_primary), map_json, items_json, now),
            )
            self._conn.commit()
        return self.get_quiz_keys(quiz_id)[req.version_code]

    def import_zipgrade_keys_csv(
        self,
        quiz_id: str,
        csv_text: str,
        question_mappings: Optional[dict[str, dict[str, int]]] = None,
    ) -> dict[str, Any]:
        """Parse ZipGrade multi-version CSV (Version,Number,Answer,Points) and upsert AnswerKeys."""
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        by_ver: dict[str, list[AnswerKeyItem]] = {}
        for row in reader:
            ver = (row.get("Version") or "A").strip().upper()
            q_num = int(row["Number"])
            ans = [ch.strip().upper() for ch in (row.get("Answer") or "").split(",") if ch.strip()]
            pts = float(row.get("Points") or 1.0)
            by_ver.setdefault(ver, []).append(
                AnswerKeyItem(
                    question_number=q_num,
                    grading_mode="EXACT",
                    primary_choices=ans,
                    primary_points=pts,
                )
            )
        saved_versions: list[str] = []
        for ver, items in sorted(by_ver.items()):
            items.sort(key=lambda x: x.question_number)
            qmap = (question_mappings or {}).get(ver)
            self.upsert_quiz_key(
                quiz_id,
                AnswerKeyUpsertRequest(
                    version_code=ver,
                    is_primary=(ver == "A"),
                    question_mapping=qmap,
                    items=items,
                ),
            )
            saved_versions.append(ver)
        return {"quiz_id": quiz_id, "versions_imported": saved_versions, "total_items": sum(len(v) for v in by_ver.values())}

    # --- Scans & Overrides ---
    def save_scan_image(self, scan_id: str, webp_bytes: bytes) -> str:
        path = self.image_dir / f"{scan_id}.webp"
        path.write_bytes(webp_bytes)
        return f"/api/v1/scans/{scan_id}/image"

    def get_scan_image_path(self, scan_id: str) -> Optional[Path]:
        path = self.image_dir / f"{scan_id}.webp"
        return path if path.exists() else None

    def upsert_scan(self, scan: ScanRecord) -> ScanRecord:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO scans (
                    id, quiz_id, student_id, student_name, source, detected_omr_id, detected_version,
                    raw_score, max_score, percentage, image_url, confidence_score, needs_review,
                    student_match_confidence, diagnostics_json, responses_json, scanned_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    student_id = excluded.student_id,
                    student_name = excluded.student_name,
                    detected_omr_id = excluded.detected_omr_id,
                    detected_version = excluded.detected_version,
                    raw_score = excluded.raw_score,
                    max_score = excluded.max_score,
                    percentage = excluded.percentage,
                    image_url = COALESCE(excluded.image_url, scans.image_url),
                    confidence_score = excluded.confidence_score,
                    needs_review = excluded.needs_review,
                    student_match_confidence = excluded.student_match_confidence,
                    diagnostics_json = excluded.diagnostics_json,
                    responses_json = excluded.responses_json,
                    updated_at = excluded.updated_at
                WHERE excluded.updated_at >= scans.updated_at
                """,
                (
                    scan.id,
                    scan.quiz_id,
                    scan.student_id,
                    scan.student_name,
                    scan.source,
                    scan.detected_omr_id,
                    scan.detected_version,
                    scan.raw_score,
                    scan.max_score,
                    scan.percentage,
                    scan.image_url,
                    scan.confidence_score,
                    int(scan.needs_review),
                    scan.student_match_confidence,
                    json.dumps(scan.diagnostics),
                    json.dumps([r.model_dump() for r in scan.responses]),
                    scan.scanned_at,
                    scan.updated_at,
                ),
            )
            self._conn.commit()
        return self.get_scan(scan.id)  # type: ignore

    def _row_to_scan(self, r: sqlite3.Row) -> ScanRecord:
        return ScanRecord(
            id=r["id"],
            quiz_id=r["quiz_id"],
            student_id=r["student_id"],
            student_name=r["student_name"],
            source=r["source"],
            detected_omr_id=r["detected_omr_id"],
            detected_version=r["detected_version"],
            raw_score=r["raw_score"],
            max_score=r["max_score"],
            percentage=r["percentage"],
            image_url=r["image_url"],
            confidence_score=r["confidence_score"],
            needs_review=bool(r["needs_review"]),
            student_match_confidence=r["student_match_confidence"],
            diagnostics=json.loads(r["diagnostics_json"]),
            responses=json.loads(r["responses_json"]),
            scanned_at=r["scanned_at"],
            updated_at=r["updated_at"],
        )

    def get_scan(self, scan_id: str) -> Optional[ScanRecord]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM scans WHERE id = ? AND deleted_at IS NULL", (scan_id,)).fetchone()
            return self._row_to_scan(r) if r else None

    def list_scans_for_quiz(self, quiz_id: str) -> list[ScanRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scans WHERE quiz_id = ? AND deleted_at IS NULL ORDER BY scanned_at DESC", (quiz_id,)
            ).fetchall()
            return [self._row_to_scan(r) for r in rows]

    def apply_manual_override(self, scan_id: str, req: ManualOverrideRequest) -> Optional[ScanRecord]:
        scan = self.get_scan(scan_id)
        if scan is None:
            return None

        keys = self.get_quiz_keys(scan.quiz_id)
        detected_version = req.detected_version or scan.detected_version
        student_id = req.student_id if req.student_id is not None else scan.student_id
        student_name = scan.student_name
        if req.student_id:
            with self._lock:
                st = self._conn.execute("SELECT * FROM students WHERE id = ?", (req.student_id,)).fetchone()
                if st:
                    student_name = f"{st['first_name']} {st['last_name']}"

        decisions: dict[int, dict[str, Any]] = {}
        overrides_map: dict[int, Optional[list[str]]] = {}
        for r in scan.responses:
            decisions[r.question_number] = {
                "detected_choices": r.detected_choices,
                "fill_scores": r.fill_scores,
                "needs_review": r.needs_review,
                "ocr_raw_text": r.ocr_raw_text,
            }
            overrides_map[r.question_number] = r.manual_override_choices

        for ov in req.overrides:
            overrides_map[ov.question_number] = ov.choices
            if ov.question_number not in decisions:
                decisions[ov.question_number] = {"detected_choices": [], "fill_scores": {}, "needs_review": False}

        new_resps, raw, max_s, pct, _ = grade_scan_responses(detected_version, decisions, keys, overrides_map)
        any_rev = any(it.needs_review for it in new_resps)

        updated = scan.model_copy(
            update={
                "student_id": student_id,
                "student_name": student_name,
                "detected_version": detected_version,
                "raw_score": raw,
                "max_score": max_s,
                "percentage": pct,
                "needs_review": any_rev,
                "responses": new_resps,
                "updated_at": utc_now_iso(),
            }
        )
        return self.upsert_scan(updated)

    def delete_scan(self, scan_id: str) -> bool:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute("UPDATE scans SET deleted_at = ?, updated_at = ? WHERE id = ?", (now, now, scan_id))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Establishment (Apogée) PV imports ---
    def create_establishment_import(
        self,
        kind: str,
        quiz_id: Optional[str],
        file_name: str,
        pv_blob: bytes,
        metadata: dict[str, Any],
        bareme: float = 20.0,
        fill_note_finale: bool = True,
        module_name: str = "",
        professeur: str = "",
        rajout_blob: Optional[bytes] = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        import_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                """INSERT INTO establishment_imports
                   (id, kind, quiz_id, file_name, pv_blob, rajout_blob, metadata_json,
                    bareme, fill_note_finale, module_name, professeur, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    import_id,
                    kind,
                    quiz_id,
                    file_name,
                    pv_blob,
                    rajout_blob,
                    json.dumps(metadata, ensure_ascii=False),
                    bareme,
                    1 if fill_note_finale else 0,
                    module_name,
                    professeur,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_establishment_import(import_id)

    def _est_import_row(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "kind": r["kind"],
            "quiz_id": r["quiz_id"],
            "file_name": r["file_name"],
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "bareme": r["bareme"],
            "fill_note_finale": bool(r["fill_note_finale"]),
            "module_name": r["module_name"],
            "professeur": r["professeur"],
            "created_at": r["created_at"],
            "has_rajout_template": r["rajout_blob"] is not None,
        }

    def get_establishment_import(self, import_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM establishment_imports WHERE id = ? AND deleted_at IS NULL", (import_id,)
            ).fetchone()
            if r is None:
                return None
            return self._est_import_row(r)

    def list_establishment_imports(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM establishment_imports WHERE deleted_at IS NULL ORDER BY created_at DESC"
            ).fetchall()
            return [self._est_import_row(r) for r in rows]

    def get_establishment_blobs(self, import_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM establishment_imports WHERE id = ? AND deleted_at IS NULL", (import_id,)
            ).fetchone()
            if r is None:
                return None
            return {
                "pv_blob": r["pv_blob"],
                "rajout_blob": r["rajout_blob"],
                "file_name": r["file_name"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "module_name": r["module_name"],
                "professeur": r["professeur"],
            }

    def replace_establishment_rows(self, import_id: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("DELETE FROM establishment_rows WHERE import_id = ?", (import_id,))
            for row in rows:
                self._conn.execute(
                    """INSERT INTO establishment_rows
                       (id, import_id, row_index, apogee, last_name, first_name, birth_date,
                        matched_student_id, note, source, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        row.get("id") or str(uuid.uuid4()),
                        import_id,
                        int(row.get("row_index") or 0),
                        row.get("apogee"),
                        row.get("last_name", ""),
                        row.get("first_name", ""),
                        row.get("birth_date"),
                        row.get("matched_student_id"),
                        row.get("note"),
                        row.get("source", "pv"),
                        now,
                    ),
                )
            self._conn.commit()
        return self.list_establishment_rows(import_id)

    def list_establishment_rows(self, import_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM establishment_rows WHERE import_id = ? ORDER BY source, row_index", (import_id,)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "import_id": r["import_id"],
                    "row_index": r["row_index"],
                    "apogee": r["apogee"],
                    "last_name": r["last_name"],
                    "first_name": r["first_name"],
                    "birth_date": r["birth_date"],
                    "matched_student_id": r["matched_student_id"],
                    "note": r["note"],
                    "source": r["source"],
                }
                for r in rows
            ]

    def update_establishment_notes(self, notes: list[dict[str, str]]) -> int:
        now = utc_now_iso()
        with self._lock:
            count = 0
            for item in notes:
                cur = self._conn.execute(
                    "UPDATE establishment_rows SET note = ?, updated_at = ? WHERE id = ?",
                    (item.get("note"), now, item.get("row_id")),
                )
                count += cur.rowcount
            self._conn.commit()
            return count

    def add_establishment_row(
        self, import_id: str, apogee: str, last_name: str, first_name: str, note: Optional[str]
    ) -> dict[str, Any]:
        now = utc_now_iso()
        row_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                """INSERT INTO establishment_rows
                   (id, import_id, row_index, apogee, last_name, first_name, birth_date,
                    matched_student_id, note, source, updated_at)
                   VALUES (?, ?, -1, ?, ?, ?, NULL, NULL, ?, 'rajout', ?)""",
                (row_id, import_id, apogee, last_name, first_name, note, now),
            )
            self._conn.commit()
        rows = [r for r in self.list_establishment_rows(import_id) if r["id"] == row_id]
        return rows[0] if rows else {}

    def delete_establishment_row(self, row_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM establishment_rows WHERE id = ?", (row_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def update_establishment_meta(
        self, import_id: str, module_name: Optional[str] = None, professeur: Optional[str] = None
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            if module_name is not None:
                self._conn.execute(
                    "UPDATE establishment_imports SET module_name = ?, updated_at = ? WHERE id = ?",
                    (module_name, now, import_id),
                )
            if professeur is not None:
                self._conn.execute(
                    "UPDATE establishment_imports SET professeur = ?, updated_at = ? WHERE id = ?",
                    (professeur, now, import_id),
                )
            self._conn.commit()

    # --- Delta Sync ---
    def delta_pull(self, since: Optional[str], tables: list[str]) -> dict[str, Any]:
        cutoff = since or "1970-01-01T00:00:00Z"
        out: dict[str, Any] = {"server_time": utc_now_iso(), "data": {}}
        allowed = {"sheet_templates", "classes", "students", "quizzes", "answer_keys", "scans"}
        with self._lock:
            for tbl in tables:
                if tbl not in allowed:
                    continue
                rows = self._conn.execute(f"SELECT * FROM {tbl} WHERE updated_at > ?", (cutoff,)).fetchall()
                out["data"][tbl] = [dict(r) for r in rows]
        return out
