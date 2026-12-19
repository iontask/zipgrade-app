"""Establishment (Apogée) PV import/export.

Parses the university's Apogée export files (``.xls``, sheet ``imp_exp`` with
``apoL_*`` columns) and the "Rajouts" answer-sheet templates (``.xlsx``),
matches students by numéro Apogée against the platform roster + scans, and
re-emits the original files with the notes filled in.
"""

from __future__ import annotations

import io
import unicodedata
from typing import Any, Optional

import xlrd
import xlwt
from xlutils.copy import copy as xl_copy


def _strip_accents(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", str(text))
        .encode("ascii", "ignore")
        .decode("ascii")
        .strip()
        .lower()
    )


def normalize_apogee(value: Any) -> str:
    """Normalise a numéro Apogée cell (float 23504347.0, '23504347', ' 23504347 ')."""
    if value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value)
    text = str(value).strip().replace(" ", "")
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _cell(sh: xlrd.sheet.Sheet, r: int, c: int) -> Any:
    if r < 0 or c < 0 or r >= sh.nrows or c >= sh.ncols:
        return None
    if sh.cell_type(r, c) == 0:
        return None
    return sh.cell_value(r, c)


def detect_file_kind(data: bytes, filename: str) -> Optional[str]:
    """Return 'apogee_pv' for Apogée exports, 'rajout_template' for Rajouts sheets."""
    name = (filename or "").lower()
    try:
        wb = xlrd.open_workbook(file_contents=data)
        sh = wb.sheet_by_index(0)
        for r in range(min(sh.nrows, 30)):
            for c in range(min(sh.ncols, 12)):
                if _strip_accents(str(_cell(sh, r, c) or "")).startswith("apol_a01_code"):
                    return "apogee_pv"
        return None
    except Exception:
        pass
    try:
        wb = openpyxl_load(data)
        sh = wb.worksheets[0]
        for row in sh.iter_rows(min_row=1, max_row=min(sh.max_row, 25), max_col=6):
            for cell in row:
                if cell.value and "apog" in _strip_accents(str(cell.value)):
                    return "rajout_template"
    except Exception:
        pass
    return None


def openpyxl_load(data: bytes):
    import openpyxl

    return openpyxl.load_workbook(io.BytesIO(data))


def parse_apogee_pv(data: bytes) -> dict[str, Any]:
    """Parse an Apogée export (.xls, sheet imp_exp).

    Layout: metadata rows, then a header row ``Numéro | Nom | Prénom |
    Naissance | Note | Barème`` followed by one row per student. Above it, an
    ``apoL_*`` header marks the underlying columns (apoL_c0001 = note,
    apoL_c0002 = barème, apoL_c0003 = APO_COL_VAL_FIN).
    """
    wb = xlrd.open_workbook(file_contents=data, formatting_info=True)
    sh = wb.sheet_by_index(0)

    hdr_row = None
    for r in range(sh.nrows):
        if _strip_accents(str(_cell(sh, r, 0) or "")) == "numero":
            hdr_row = r
            break
    if hdr_row is None:
        raise ValueError("Apogée export: header row 'Numéro | Nom | Prénom' not found")

    note_col = bareme_col = None
    for c in range(sh.ncols):
        label = _strip_accents(str(_cell(sh, hdr_row, c) or ""))
        if label == "note":
            note_col = c
        elif label in ("bareme", "bareme."):
            bareme_col = c
    if note_col is None:
        raise ValueError("Apogée export: 'Note' column not found")

    valfin_col = None
    for r in range(hdr_row):
        for c in range(sh.ncols):
            label = _strip_accents(str(_cell(sh, r, c) or ""))
            if label.startswith("apol_c0003") or "val_fin" in label or "valfin" in label:
                valfin_col = c
                break
        if valfin_col is not None:
            break

    metadata: dict[str, Any] = {"sheet": sh.name, "n_students": 0}
    title = None
    for r in range(hdr_row):
        label = _strip_accents(str(_cell(sh, r, 0) or ""))
        if not label:
            label = _strip_accents(str(_cell(sh, r, 3) or ""))
        value = _cell(sh, r, 4)
        value_first = _cell(sh, r, 1)
        if label.startswith("fichier") and value_first:
            metadata["fichier"] = str(value_first)
        elif label.startswith("version de diplome"):
            parts = [str(_cell(sh, r, c) or "").strip() for c in (6, 7, 8)]
            metadata["diplome"] = " ".join(p for p in parts if p)
        elif label.startswith("code") and value:
            metadata["code"] = str(value).strip()
        elif label.startswith("annee") and value is not None:
            metadata["annee"] = normalize_apogee(value)
        elif label.startswith("session") and value is not None:
            metadata.setdefault("session", normalize_apogee(value))
        elif label.startswith("type res") and value:
            metadata["type_res"] = str(value).strip()
        if value and isinstance(value, str) and " - " in value and not label:
            title = value.strip()
    if title:
        metadata["titre"] = title
    for r in range(min(sh.nrows, 2)):
        for c in range(min(sh.ncols, 14)):
            v = _cell(sh, r, c)
            if isinstance(v, str) and v.lower().startswith("export apogee"):
                metadata["export"] = v.strip()

    students: list[dict[str, Any]] = []
    for r in range(hdr_row + 1, sh.nrows):
        apogee = normalize_apogee(_cell(sh, r, 0))
        nom = _cell(sh, r, 1)
        if not apogee:
            continue
        students.append(
            {
                "row_index": r,
                "apogee": apogee,
                "last_name": str(nom or "").strip(),
                "first_name": str(_cell(sh, r, 2) or "").strip(),
                "birth_date": str(_cell(sh, r, 3) or "").strip(),
            }
        )
    metadata["n_students"] = len(students)
    return {
        "kind": "apogee_pv",
        "metadata": metadata,
        "students": students,
        "note_col": note_col,
        "bareme_col": bareme_col,
        "valfin_col": valfin_col,
        "header_row": hdr_row,
    }


def parse_rajout_template(data: bytes) -> dict[str, Any]:
    """Parse a 'Rajouts' .xlsx template (Module/Professeur headers + table)."""
    wb = openpyxl_load(data)
    sh = wb.worksheets[0]
    header_row = None
    module_row = prof_row = None
    meta: dict[str, str] = {}
    for r, row in enumerate(sh.iter_rows(min_row=1, max_row=min(sh.max_row, 30), max_col=4), 1):
        for cell in row:
            text = str(cell.value) if cell.value is not None else ""
            low = _strip_accents(text)
            if not text:
                continue
            if "apog" in low and header_row is None:
                header_row = r
            elif low.startswith("module") and module_row is None:
                module_row = r
            elif low.startswith("professeur") and prof_row is None:
                prof_row = r
            elif "session" in low and "session" not in meta:
                meta["session"] = text.strip()
            elif low.startswith("semestre") and "semestre" not in meta:
                meta["semestre"] = text.strip()
            elif low.startswith("a.u") and "au" not in meta:
                meta["au"] = text.strip()
    if header_row is None:
        raise ValueError("Rajouts template: 'Numéro Apogée' header row not found")
    return {
        "kind": "rajout_template",
        "metadata": meta,
        "sheet": sh.title,
        "header_row": header_row,
        "module_row": module_row,
        "prof_row": prof_row,
    }


def match_rows_to_scans(
    rows: list[dict[str, Any]],
    students: list[Any],
    scans: list[Any],
    bareme: float,
    overwrite_entered: bool = False,
) -> int:
    """Match rows to roster students (by Apogée) and auto-fill notes from scans.

    Returns the number of rows auto-filled. Never overwrites a manually entered
    note unless ``overwrite_entered`` is True.
    """
    by_apogee: dict[str, str] = {}
    for s in students:
        for key in (s.omr_student_id, s.external_sis_id):
            norm = normalize_apogee(key)
            if norm:
                by_apogee.setdefault(norm, s.id)

    best: dict[str, Any] = {}
    for scan in scans:
        if not scan.student_id:
            continue
        key = scan.student_id
        cur = best.get(key)
        if cur is None or scan.percentage > cur.percentage:
            best[key] = scan

    filled = 0
    for row in rows:
        student_id = by_apogee.get(normalize_apogee(row.get("apogee")))
        row["matched_student_id"] = student_id
        if not student_id:
            continue
        scan = best.get(student_id)
        if scan is None or scan.max_score <= 0:
            continue
        note = round(scan.raw_score / scan.max_score * bareme, 2)
        if note == int(note):
            note = int(note)
        if not row.get("note") or overwrite_entered:
            row["note"] = str(note)
            row["note_entered"] = 1
            filled += 1
    return filled


def _as_note_value(note: str) -> Any:
    text = str(note).strip().replace(",", ".")
    try:
        value = float(text)
        return int(value) if value.is_integer() else value
    except ValueError:
        return text


def build_pv_xls(
    pv_blob: bytes,
    rows: list[dict[str, Any]],
    note_col: int,
    bareme_col: Optional[int],
    valfin_col: Optional[int],
    bareme: Optional[float] = None,
    fill_valfin: bool = True,
) -> bytes:
    """Return the original Apogée .xls with the Note / Barème / Note-finale filled."""
    rb = xlrd.open_workbook(file_contents=pv_blob, formatting_info=True)
    wb = xl_copy(rb)
    sh = wb.get_sheet(0)
    for row in rows:
        if row.get("source") != "pv" or not row.get("note"):
            continue
        r = int(row.get("row_index") or 0)
        if r <= 0:
            continue
        sh.write(r, note_col, _as_note_value(row["note"]))
        if bareme is not None and bareme_col is not None:
            sh.write(r, bareme_col, bareme)
        if fill_valfin and valfin_col is not None:
            value = _as_note_value(row["note"])
            if isinstance(value, (int, float)):
                sh.write(r, valfin_col, value)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def build_rajout_xlsx(
    template_blob: Optional[bytes],
    module: str,
    professeur: str,
    rows: list[dict[str, Any]],
    fallback_meta: Optional[dict[str, Any]] = None,
) -> bytes:
    """Fill the uploaded Rajouts template (or build a default one) with rows."""
    import openpyxl

    if template_blob:
        wb = openpyxl.load_workbook(io.BytesIO(template_blob))
        sh = wb.worksheets[0]
        parsed = parse_rajout_template(template_blob)
        header_row = parsed["header_row"]
        module_row, prof_row = parsed["module_row"], parsed["prof_row"]
    else:
        wb = openpyxl.Workbook()
        sh = wb.active
        sh.title = "Feuil1"
        meta = fallback_meta or {}
        sh["A1"] = "Fiche Rajout"
        sh["C1"] = meta.get("session_label", "Session Normale")
        sh["A2"] = f"semestre : {meta.get('semestre', '')}"
        sh["C2"] = meta.get("au", "")
        sh["A4"] = f"Module : {module or ''}"
        sh["A5"] = f"Professeur: {professeur or ''}"
        header_row = 7
        module_row, prof_row = 4, 5
        for col, label in enumerate(["Numéro Apogée", "Nom", "Prénom", "Note"], 1):
            sh.cell(row=header_row, column=col, value=label)
    if module_row:
        cell = sh.cell(row=module_row, column=1)
        label = str(cell.value or "").split(":")[0].strip()
        cell.value = f"{label} : {module or ''}" if label else f"Module : {module or ''}"
    if prof_row:
        cell = sh.cell(row=prof_row, column=1)
        label = str(cell.value or "").split(":")[0].strip()
        cell.value = f"{label} : {professeur or ''}" if label else f"Professeur: {professeur or ''}"
    out_rows = [r for r in rows if r.get("source") == "rajout"]
    for i, row in enumerate(out_rows):
        r = header_row + 1 + i
        sh.cell(row=r, column=1, value=row.get("apogee") or None)
        sh.cell(row=r, column=2, value=row.get("last_name") or None)
        sh.cell(row=r, column=3, value=row.get("first_name") or None)
        sh.cell(row=r, column=4, value=_as_note_value(row["note"]) if row.get("note") else None)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
