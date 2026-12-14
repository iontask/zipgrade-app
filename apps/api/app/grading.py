from __future__ import annotations

import csv
import io
import math
from typing import Any, Optional

import numpy as np

from .schemas import (
    AnswerKey,
    AnswerKeyItem,
    ItemAnalysisRow,
    Quiz,
    QuizAnalyticsReport,
    ScanRecord,
    ScanResponseItem,
    TagMasteryRow,
)


def _parse_numeric_value(raw: str) -> Optional[float]:
    s = raw.strip()
    if not s:
        return None
    try:
        if "/" in s:
            parts = s.split("/")
            if len(parts) == 2:
                denom = float(parts[1])
                if abs(denom) < 1e-12:
                    return None
                return float(parts[0]) / denom
        return float(s)
    except ValueError:
        return None


def _max_points_for_item(item: AnswerKeyItem) -> float:
    if item.grading_mode == "RUBRIC":
        alt_max = max((alt.points for alt in item.alternate_answers), default=0.0)
        return max(item.primary_points, alt_max)
    return max(0.0, item.primary_points)


def evaluate_question_response(
    effective_choices: list[str],
    item: AnswerKeyItem,
) -> tuple[float, float, bool]:
    """
    Deterministic evaluation across all ZipGrade grading modes.
    Returns (points_awarded, max_points, is_correct).
    """
    max_pts = _max_points_for_item(item)
    eff_clean = [c.strip() for c in effective_choices if c.strip()]
    eff_set = set(eff_clean)
    primary_set = set(item.primary_choices)

    if item.grading_mode == "EXACT":
        if primary_set and eff_set == primary_set:
            return round(item.primary_points, 2), round(max_pts, 2), True
        for alt in item.alternate_answers:
            if eff_set == set(alt.choices):
                return round(alt.points, 2), round(max_pts, 2), (alt.points >= item.primary_points and item.primary_points > 0)
        if not eff_clean:
            return 0.0, round(max_pts, 2), False
        return round(-abs(item.penalty_points), 2), round(max_pts, 2), False

    if item.grading_mode == "ANY_OF":
        if len(eff_clean) == 1 and eff_clean[0] in primary_set:
            return round(item.primary_points, 2), round(max_pts, 2), True
        for alt in item.alternate_answers:
            if len(eff_clean) == 1 and eff_clean[0] in set(alt.choices):
                return round(alt.points, 2), round(max_pts, 2), (alt.points >= item.primary_points)
        if not eff_clean:
            return 0.0, round(max_pts, 2), False
        return round(-abs(item.penalty_points), 2), round(max_pts, 2), False

    if item.grading_mode == "PARTIAL_SET":
        if not primary_set:
            return 0.0, round(max_pts, 2), False
        correct_hits = len(eff_set & primary_set)
        wrong_hits = len(eff_set - primary_set)
        frac = max(0.0, (correct_hits - wrong_hits) / float(len(primary_set)))
        pts = round(item.primary_points * frac, 2)
        return pts, round(max_pts, 2), (eff_set == primary_set)

    if item.grading_mode == "RUBRIC":
        if primary_set and eff_set == primary_set:
            return round(item.primary_points, 2), round(max_pts, 2), (item.primary_points >= max_pts)
        for alt in item.alternate_answers:
            if eff_set == set(alt.choices):
                return round(alt.points, 2), round(max_pts, 2), (alt.points >= max_pts and max_pts > 0)
        return 0.0, round(max_pts, 2), False

    if item.grading_mode == "NUMERIC_GRID":
        if not eff_clean or not item.primary_choices:
            return 0.0, round(max_pts, 2), False
        student_num = _parse_numeric_value(eff_clean[0])
        for target_str in item.primary_choices:
            target_num = _parse_numeric_value(target_str)
            if student_num is not None and target_num is not None:
                if abs(student_num - target_num) <= 1e-4:
                    return round(item.primary_points, 2), round(max_pts, 2), True
            elif eff_clean[0].strip() == target_str.strip():
                return round(item.primary_points, 2), round(max_pts, 2), True
        return round(-abs(item.penalty_points), 2), round(max_pts, 2), False

    if item.grading_mode == "OCR_SCORE":
        if not eff_clean:
            return 0.0, round(max_pts, 2), False
        val = _parse_numeric_value(eff_clean[0])
        if val is None:
            return 0.0, round(max_pts, 2), False
        clamped = max(0.0, min(item.primary_points, val))
        return round(clamped, 2), round(max_pts, 2), (clamped >= item.primary_points)

    return 0.0, round(max_pts, 2), False


def grade_scan_responses(
    detected_version: str,
    question_decisions: dict[int, dict[str, Any]],
    answer_keys_by_version: dict[str, AnswerKey],
    existing_overrides: Optional[dict[int, Optional[list[str]]]] = None,
) -> tuple[list[ScanResponseItem], float, float, float, dict[int, dict[str, Any]]]:
    """
    Grade all detected/overridden responses against the matching AnswerKey version
    (supporting scrambled version -> primary key question mapping).
    """
    existing_overrides = existing_overrides or {}

    primary_key = next((k for k in answer_keys_by_version.values() if k.is_primary), None)
    if primary_key is None and "A" in answer_keys_by_version:
        primary_key = answer_keys_by_version["A"]
    if primary_key is None and answer_keys_by_version:
        primary_key = next(iter(answer_keys_by_version.values()))

    active_key = answer_keys_by_version.get(detected_version) or primary_key
    primary_items = {it.question_number: it for it in primary_key.items} if primary_key else {}
    active_items = {it.question_number: it for it in active_key.items} if active_key else {}
    mapping = (active_key.question_mapping or {}) if active_key else {}

    all_q_nums = sorted(set(question_decisions.keys()) | set(active_items.keys()))
    if active_key and active_key.question_mapping:
        all_q_nums = sorted(set(question_decisions.keys()) | {int(k) for k in active_key.question_mapping.keys()})

    responses: list[ScanResponseItem] = []
    graded_map: dict[int, dict[str, Any]] = {}
    raw_score = 0.0
    max_score = 0.0

    for q_num in all_q_nums:
        q_dec = question_decisions.get(q_num, {})
        detected = q_dec.get("detected_choices", [])
        fill_scores = q_dec.get("fill_scores", {})
        override = existing_overrides.get(q_num)
        eff = override if override is not None else detected

        canonical_q = mapping.get(str(q_num), q_num)
        # Prefer the active version's own items when provided (supports both question + choice shuffling);
        # fall back to mapped Primary Key item when the version only stores a question_mapping.
        key_item = active_items.get(q_num)
        if key_item is None:
            key_item = primary_items.get(canonical_q)

        if key_item is not None:
            pts, max_pts, is_corr = evaluate_question_response(eff, key_item)
            expected = key_item.primary_choices
        else:
            pts, max_pts, is_corr = 0.0, 0.0, False
            expected = []

        raw_score += pts
        max_score += max_pts

        resp_item = ScanResponseItem(
            question_number=q_num,
            canonical_question_number=canonical_q,
            detected_choices=detected,
            fill_scores=fill_scores,
            manual_override_choices=override,
            points_awarded=pts,
            max_points=max_pts,
            is_correct=is_corr,
            needs_review=bool(q_dec.get("needs_review", False)) and (override is None),
            ocr_raw_text=q_dec.get("ocr_raw_text"),
        )
        responses.append(resp_item)
        graded_map[q_num] = {
            "effective_choices": eff,
            "expected_choices": expected,
            "is_correct": is_corr,
        }

    pct = round((raw_score / max_score) * 100.0, 2) if max_score > 0 else 0.0
    return responses, round(raw_score, 2), round(max_score, 2), pct, graded_map


def compute_quiz_analytics(
    quiz: Quiz,
    scans: list[ScanRecord],
    primary_key: Optional[AnswerKey],
) -> QuizAnalyticsReport:
    """Compute cohort summary stats, KR-20, Cronbach's alpha, 27% discrimination, point-biserial, and distractor matrix."""
    n = len(scans)
    primary_items = {it.question_number: it for it in primary_key.items} if primary_key else {}
    max_possible = round(sum(_max_points_for_item(it) for it in primary_items.values()), 2)

    if n == 0:
        return QuizAnalyticsReport(
            quiz_id=quiz.id,
            quiz_title=quiz.title,
            scan_count=0,
            max_possible_score=max_possible,
            min_score=0.0,
            max_score=0.0,
            mean_score=0.0,
            median_score=0.0,
            std_dev=0.0,
            mean_percentage=0.0,
            kr20=None,
            cronbach_alpha=None,
            histogram=[],
            items=[],
            tag_mastery=[],
        )

    scores = np.array([s.raw_score for s in scans], dtype=np.float64)
    pcts = np.array([s.percentage for s in scans], dtype=np.float64)
    min_s = round(float(np.min(scores)), 2)
    max_s = round(float(np.max(scores)), 2)
    mean_s = round(float(np.mean(scores)), 2)
    med_s = round(float(np.median(scores)), 2)
    std_s = round(float(np.std(scores, ddof=1)) if n > 1 else 0.0, 3)
    mean_pct = round(float(np.mean(pcts)), 2)

    # 10-bucket percentage histogram (0-10, 10-20, ..., 90-100)
    histogram = []
    for b in range(10):
        lo, hi = b * 10, (b + 1) * 10
        cnt = int(np.sum((pcts >= lo) & (pcts <= hi if b == 9 else pcts < hi)))
        histogram.append({"range": f"{lo}-{hi}%", "count": cnt})

    # Rank students descending by raw_score for Upper-Lower 27% groups
    ranked_indices = np.argsort(-scores, kind="mergesort")
    n_group = max(1, int(math.floor(0.27 * n)))
    top_set = set(ranked_indices[:n_group].tolist())
    bot_set = set(ranked_indices[-n_group:].tolist())

    # Build lookup scan_idx -> {canonical_q: ScanResponseItem}
    scan_canon_maps: list[dict[int, ScanResponseItem]] = []
    all_canon_qs = set(primary_items.keys())
    for s in scans:
        cmap: dict[int, ScanResponseItem] = {}
        for r in s.responses:
            cmap[r.canonical_question_number] = r
            all_canon_qs.add(r.canonical_question_number)
        scan_canon_maps.append(cmap)

    sorted_qs = sorted(all_canon_qs)
    k_items = len(sorted_qs)

    item_rows: list[ItemAnalysisRow] = []
    item_variances: list[float] = []
    p_times_q_sum = 0.0

    tag_stats: dict[str, dict[str, Any]] = {}

    for q_num in sorted_qs:
        key_it = primary_items.get(q_num)
        max_q_pts = _max_points_for_item(key_it) if key_it else 1.0
        tags = key_it.tags if key_it else []
        prim_choices = key_it.primary_choices if key_it else []

        item_pts = np.zeros(n, dtype=np.float64)
        item_bin = np.zeros(n, dtype=np.float64)

        dist_all: dict[str, int] = {}
        dist_top: dict[str, int] = {}
        dist_bot: dict[str, int] = {}

        def _label_choice(resp: Optional[ScanResponseItem]) -> str:
            if resp is None:
                return "BLANK"
            eff = resp.manual_override_choices if resp.manual_override_choices is not None else resp.detected_choices
            if not eff:
                return "BLANK"
            if len(eff) > 1:
                return "MULTI" if (not key_it or key_it.grading_mode == "EXACT" and len(key_it.primary_choices) == 1) else ",".join(eff)
            return eff[0]

        for s_idx, cmap in enumerate(scan_canon_maps):
            resp = cmap.get(q_num)
            if resp is not None:
                item_pts[s_idx] = resp.points_awarded
                item_bin[s_idx] = 1.0 if resp.is_correct else 0.0
            lbl = _label_choice(resp)
            dist_all[lbl] = dist_all.get(lbl, 0) + 1
            if s_idx in top_set:
                dist_top[lbl] = dist_top.get(lbl, 0) + 1
            if s_idx in bot_set:
                dist_bot[lbl] = dist_bot.get(lbl, 0) + 1

        frac_scores = (item_pts / max_q_pts) if max_q_pts > 0 else item_bin
        facility = round(float(np.mean(frac_scores)), 4)
        p_times_q_sum += facility * max(0.0, 1.0 - facility)
        item_variances.append(float(np.var(item_pts, ddof=1)) if n > 1 else 0.0)

        # Discrimination 27%
        disc_27: Optional[float] = None
        if n >= 4:
            u_mean = float(np.mean([frac_scores[i] for i in top_set]))
            l_mean = float(np.mean([frac_scores[i] for i in bot_set]))
            disc_27 = round(u_mean - l_mean, 4)

        # Point-Biserial Correlation (using corrected total score = total - item_pts when K > 1, or standard total)
        r_pbis: Optional[float] = None
        if n >= 3 and std_s > 0:
            n1 = int(np.sum(item_bin == 1.0))
            n0 = n - n1
            if n1 > 0 and n0 > 0:
                x1 = float(np.mean(scores[item_bin == 1.0]))
                x0 = float(np.mean(scores[item_bin == 0.0]))
                r_val = ((x1 - x0) / std_s) * math.sqrt((n1 * n0) / float(n * (n - 1)))
                r_pbis = round(float(max(-1.0, min(1.0, r_val))), 4)

        def _pct_dict(counts: dict[str, int], denom: int) -> dict[str, float]:
            if denom <= 0:
                return {}
            return {k: round((v / float(denom)) * 100.0, 1) for k, v in sorted(counts.items())}

        d_all_pct = _pct_dict(dist_all, n)
        d_top_pct = _pct_dict(dist_top, len(top_set))
        d_bot_pct = _pct_dict(dist_bot, len(bot_set))

        # Automated Pedagogical Flags
        flags: list[str] = []
        if (disc_27 is not None and disc_27 < 0.0) or (r_pbis is not None and r_pbis < -0.05):
            flags.append("CHECK_KEY")
        if facility < 0.20:
            flags.append("TOO_HARD")
        elif facility > 0.95:
            flags.append("TOO_EASY")
        if disc_27 is not None and 0.0 <= disc_27 < 0.15 and 0.20 <= facility <= 0.85:
            flags.append("LOW_DISCRIMINATION")

        for opt in ("A", "B", "C", "D", "E"):
            if opt not in prim_choices and d_all_pct.get(opt, 0.0) < 5.0 and n >= 10:
                flags.append(f"NON_FUNCTIONAL_DISTRACTOR:{opt}")

        item_rows.append(
            ItemAnalysisRow(
                question_number=q_num,
                primary_choices=prim_choices,
                tags=tags,
                attempts=n,
                facility_index=facility,
                discrimination_27=disc_27,
                point_biserial=r_pbis,
                distractors_all=d_all_pct,
                distractors_top27=d_top_pct,
                distractors_bottom27=d_bot_pct,
                flags=flags,
            )
        )

        # Accumulate Standards Tag mastery
        for t in tags:
            st = tag_stats.setdefault(t, {"q_set": set(), "scores": []})
            st["q_set"].add(q_num)
            st["scores"].extend(frac_scores.tolist())

    # Test Reliability: KR-20 & Cronbach's Alpha
    total_var = float(np.var(scores, ddof=1)) if n > 1 else 0.0
    kr20: Optional[float] = None
    alpha: Optional[float] = None
    if k_items >= 2 and total_var > 1e-9:
        kr20 = round((k_items / float(k_items - 1)) * (1.0 - (p_times_q_sum / total_var)), 4)
        alpha = round((k_items / float(k_items - 1)) * (1.0 - (sum(item_variances) / total_var)), 4)

    tag_mastery = [
        TagMasteryRow(
            tag=t,
            question_count=len(info["q_set"]),
            total_attempts=len(info["scores"]),
            average_mastery_pct=round(float(np.mean(info["scores"])) * 100.0, 2) if info["scores"] else 0.0,
        )
        for t, info in sorted(tag_stats.items())
    ]

    return QuizAnalyticsReport(
        quiz_id=quiz.id,
        quiz_title=quiz.title,
        scan_count=n,
        max_possible_score=max_possible,
        min_score=min_s,
        max_score=max_s,
        mean_score=mean_s,
        median_score=med_s,
        std_dev=std_s,
        mean_percentage=mean_pct,
        kr20=kr20,
        cronbach_alpha=alpha,
        histogram=histogram,
        items=item_rows,
        tag_mastery=tag_mastery,
    )


def export_quiz_csv(quiz: Quiz, scans: list[ScanRecord], fmt: str = "csv_grades") -> str:
    """Generate CSV export compatible with Excel, Canvas, or Google Classroom."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    if fmt == "csv_canvas":
        writer.writerow(["Student", "ID", "SIS User ID", "SIS Login ID", f"{quiz.title} ({quiz.id[:6]})"])
        for s in scans:
            writer.writerow([s.student_name or "Unmatched", s.detected_omr_id or "", s.student_id or "", "", s.raw_score])
        return buf.getvalue()

    if fmt == "csv_google_classroom":
        writer.writerow(["Student Name", "OMR ID", "Score", "Max Score", "Percentage"])
        for s in scans:
            writer.writerow([s.student_name or "Unmatched", s.detected_omr_id or "", s.raw_score, s.max_score, f"{s.percentage:.2f}%"])
        return buf.getvalue()

    # Full detailed csv_grades (default)
    max_q = max((max((r.question_number for r in s.responses), default=0) for s in scans), default=0)
    header = ["Scan ID", "Student Name", "OMR ID", "Version", "Raw Score", "Max Score", "Percentage", "Needs Review"]
    header.extend([f"Q{q}" for q in range(1, max_q + 1)])
    writer.writerow(header)
    for s in scans:
        rmap = {r.question_number: r for r in s.responses}
        row = [
            s.id,
            s.student_name or "Unmatched",
            s.detected_omr_id or "",
            s.detected_version,
            s.raw_score,
            s.max_score,
            s.percentage,
            "YES" if s.needs_review else "NO",
        ]
        for q in range(1, max_q + 1):
            r = rmap.get(q)
            if not r:
                row.append("")
            else:
                eff = r.manual_override_choices if r.manual_override_choices is not None else r.detected_choices
                row.append("".join(eff))
        writer.writerow(row)

    return buf.getvalue()
