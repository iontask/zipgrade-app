"""Tests for the establishment (Apogée) PV import/export pipeline."""

from __future__ import annotations

import io
from types import SimpleNamespace

import openpyxl
import xlrd
import xlwt
from openpyxl.styles import Font

from app.establishment import (
    build_pv_xls,
    build_rajout_xlsx,
    detect_file_kind,
    match_rows_to_scans,
    normalize_apogee,
    parse_apogee_pv,
    parse_rajout_template,
)


def _make_apogee_pv() -> bytes:
    """Build a minimal Apogée export mirroring the real layout."""
    wb = xlwt.Workbook()
    sh = wb.add_sheet("imp_exp")
    sh.write(0, 9, "Export Apogée du 08/01")
    sh.write(2, 0, "Fichier :")
    sh.write(2, 1, "jlcx1234.txt")
    sh.write(2, 6, "JLGES")
    sh.write(2, 8, "COMMERCE ET MARKETING")
    sh.write(4, 0, "apoL_a01_code")
    sh.write(4, 1, "apoL_a02_nom")
    sh.write(4, 2, "apoL_a03_prenom")
    sh.write(4, 3, "apoL_a04_naissance")
    sh.write(4, 4, "apoL_c0001")
    sh.write(4, 5, "apoL_c0002")
    sh.write(4, 6, "apoL_c0003")
    sh.write(5, 4, "EPR")
    sh.write(5, 6, "APO_COL_VAL_FIN")
    sh.write(6, 0, "Code")
    sh.write(6, 4, "JLCX1234CF")
    sh.write(8, 0, "Année")
    sh.write(8, 4, 2025)
    sh.write(9, 0, "Session")
    sh.write(9, 4, 1)
    sh.write(11, 0, "Type Rés.")
    sh.write(11, 4, "N")
    sh.write(13, 4, "JLCX1234CF - COMPETENCE TEST")
    sh.write(15, 3, "Admissibilité")
    sh.write(16, 0, "Numéro")
    sh.write(16, 1, "Nom")
    sh.write(16, 2, "Prénom")
    sh.write(16, 3, "Naissance")
    sh.write(16, 4, "Note")
    sh.write(16, 5, "Barème")
    students = [
        (17, 23504347, "ABALLAGH", "LOUBNA", "13/04/2006"),
        (18, 22518524, "ABDOUL", "WARIS", "13/01/2003"),
        (19, 22505744, "ACHELOUNE", "MAROUANE", "26/12/2004"),
    ]
    for r, num, nom, prenom, naissance in students:
        sh.write(r, 0, num)
        sh.write(r, 1, nom)
        sh.write(r, 2, prenom)
        sh.write(r, 3, " " + naissance)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _make_rajout_template() -> bytes:
    wb = openpyxl.Workbook()
    sh = wb.active
    sh.title = "Feuil1"
    sh["A1"] = "CFF - CON GES"
    sh["C1"] = "Session Normale"
    sh["A2"] = "semestre : 05"
    sh["C2"] = "A.U: 2025_2026"
    sh["A4"] = "Module : "
    sh["A5"] = "Professeur: "
    sh["A7"] = "Numéro Apogée "
    sh["B7"] = "Nom"
    sh["C7"] = "Prénom"
    sh["D7"] = "Note"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def test_normalize_apogee():
    assert normalize_apogee(23504347.0) == "23504347"
    assert normalize_apogee(" 22518524 ") == "22518524"
    assert normalize_apogee(None) == ""


def test_detect_and_parse_apogee_pv():
    data = _make_apogee_pv()
    assert detect_file_kind(data, "JLCX1234.xls") == "apogee_pv"
    parsed = parse_apogee_pv(data)
    assert parsed["metadata"]["code"] == "JLCX1234CF"
    assert parsed["metadata"]["annee"] == "2025"
    assert parsed["metadata"]["session"] == "1"
    assert parsed["metadata"]["n_students"] == 3
    assert parsed["note_col"] == 4
    assert parsed["bareme_col"] == 5
    assert parsed["valfin_col"] == 6
    assert parsed["header_row"] == 16
    assert parsed["students"][0]["apogee"] == "23504347"
    assert parsed["students"][0]["row_index"] == 17
    assert parsed["students"][-1]["last_name"] == "ACHELOUNE"


def test_detect_and_parse_rajout_template():
    data = _make_rajout_template()
    assert detect_file_kind(data, "Rajouts.xlsx") == "rajout_template"
    parsed = parse_rajout_template(data)
    assert parsed["header_row"] == 7
    assert parsed["module_row"] == 4
    assert parsed["prof_row"] == 5
    assert parsed["metadata"]["semestre"] == "semestre : 05"


def test_match_rows_to_scans():
    data = _make_apogee_pv()
    parsed = parse_apogee_pv(data)
    rows = [{**s, "source": "pv", "note": None, "matched_student_id": None} for s in parsed["students"]]
    students = [
        SimpleNamespace(id="stu-1", omr_student_id="23504347", external_sis_id=None),
        SimpleNamespace(id="stu-3", omr_student_id="00022505744", external_sis_id="22505744"),
    ]
    scans = [
        SimpleNamespace(student_id="stu-1", raw_score=15.5, max_score=20.0, percentage=77.5),
        SimpleNamespace(student_id="stu-1", raw_score=12.0, max_score=20.0, percentage=60.0),
    ]
    filled = match_rows_to_scans(rows, students, scans, 20.0)
    assert filled == 1
    assert rows[0]["matched_student_id"] == "stu-1"
    assert rows[0]["note"] == "15.5"  # best scan wins (highest percentage)
    assert rows[2]["matched_student_id"] == "stu-3"  # zero-padded apogée matched via SIS id
    assert rows[2]["note"] is None  # matched but no scan -> stays empty for manual entry


def test_export_pv_roundtrip():
    data = _make_apogee_pv()
    parsed = parse_apogee_pv(data)
    rows = [{**s, "source": "pv", "note": None} for s in parsed["students"]]
    rows[0]["note"] = "15.5"
    rows[1]["note"] = "ABI"
    out = build_pv_xls(data, rows, parsed["note_col"], parsed["bareme_col"], parsed["valfin_col"], bareme=20.0)
    sh = xlrd.open_workbook(file_contents=out).sheet_by_index(0)
    assert sh.cell_value(17, 4) == 15.5
    assert sh.cell_value(17, 6) == 15.5  # note finale filled
    assert sh.cell_value(18, 4) == "ABI"
    assert sh.cell_value(18, 6) == ""  # absence codes don't spill into note finale
    assert sh.cell_value(19, 4) == ""  # untouched row stays empty
    assert sh.nrows == 20


def test_export_rajout_roundtrip():
    template = _make_rajout_template()
    rows = [
        {"source": "rajout", "apogee": "23999999", "last_name": "EL RAJOUT", "first_name": "TEST", "note": "14"},
        {"source": "pv", "apogee": "23504347", "last_name": "ABALLAGH", "first_name": "LOUBNA", "note": "15.5"},
        {"source": "rajout", "apogee": "23888888", "last_name": "ABSENT", "first_name": "CODE", "note": "ABI"},
    ]
    out = build_rajout_xlsx(template, module="JLCX1234CF", professeur="Pr. TEST", rows=rows)
    wb = openpyxl.load_workbook(io.BytesIO(out))
    sh = wb["Feuil1"]
    assert sh["A4"].value == "Module : JLCX1234CF"
    assert sh["A5"].value == "Professeur : Pr. TEST"
    assert [sh.cell(row=8, column=c).value for c in range(1, 5)] == ["23999999", "EL RAJOUT", "TEST", 14]
    assert [sh.cell(row=9, column=c).value for c in range(1, 5)] == ["23888888", "ABSENT", "CODE", "ABI"]
