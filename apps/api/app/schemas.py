from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


PaperSize = Literal["LETTER", "A4"]
GradingMode = Literal["EXACT", "ANY_OF", "PARTIAL_SET", "RUBRIC", "NUMERIC_GRID", "OCR_SCORE"]


class NormalizedPoint(BaseModel):
    u: float
    v: float


class CornerFiducial(BaseModel):
    id: int
    u: float
    v: float
    size_u: float


class FiducialConfig(BaseModel):
    type: Literal["ARUCO_4X4_50", "SOLID_SQUARE"] = "ARUCO_4X4_50"
    outer_corners: dict[Literal["tl", "tr", "br", "bl"], CornerFiducial]
    mid_fiducials: dict[Literal["ml", "mr"], NormalizedPoint] = Field(default_factory=dict)


class HeaderField(BaseModel):
    key: str
    label: str
    u: float
    v: float
    w: float
    h: float


class StudentIdGrid(BaseModel):
    enabled: bool = True
    digits: int = 6
    orientation: Literal["VERTICAL_COLUMNS"] = "VERTICAL_COLUMNS"
    values: list[str] = Field(default_factory=lambda: [str(i) for i in range(10)])
    bubble_radius_u: float
    block_fiducials: list[NormalizedPoint]
    origin_u: float
    origin_v: float
    col_step_u: float
    row_step_v: float


class KeyVersionGrid(BaseModel):
    enabled: bool = True
    labels: list[str] = Field(default_factory=lambda: ["A", "B", "C", "D", "E"])
    orientation: Literal["HORIZONTAL_ROW"] = "HORIZONTAL_ROW"
    bubble_radius_u: float
    block_fiducials: list[NormalizedPoint]
    origin_u: float
    origin_v: float
    col_step_u: float


class QuestionBlock(BaseModel):
    block_id: str
    block_type: Literal["MULTIPLE_CHOICE", "COMBINATION", "RUBRIC"] = "MULTIPLE_CHOICE"
    question_start: int
    question_end: int
    choices: list[str]
    allow_multi_select: bool = False
    bubble_radius_u: float
    block_fiducials: list[NormalizedPoint]
    origin_u: float
    origin_v: float
    col_step_u: float
    row_step_v: float


class GriddedColumnSpec(BaseModel):
    type: Literal["SIGN", "DIGIT"] = "DIGIT"
    values: list[str]


class GriddedResponseBlock(BaseModel):
    block_id: str
    question_number: int
    columns: list[GriddedColumnSpec]
    bubble_radius_u: float
    block_fiducials: list[NormalizedPoint]
    origin_u: float
    origin_v: float
    col_step_u: float
    row_step_v: float


class OcrScoreBox(BaseModel):
    box_id: str
    question_number: int
    label: str = "Score"
    max_digits: int = 2
    u: float
    v: float
    w: float
    h: float


class SheetLayoutDefinition(BaseModel):
    schema_version: str = "1.0.0"
    template_id: str
    name: str
    paper_size: PaperSize = "LETTER"
    page_dimensions_pt: dict[str, float]
    multi_up: Literal[1, 2, 4] = 1
    canonical_raster_px: dict[str, int]
    fiducials: FiducialConfig
    header_fields: list[HeaderField] = Field(default_factory=list)
    student_id_grid: Optional[StudentIdGrid] = None
    key_version_grid: Optional[KeyVersionGrid] = None
    question_blocks: list[QuestionBlock] = Field(default_factory=list)
    gridded_response_blocks: list[GriddedResponseBlock] = Field(default_factory=list)
    ocr_score_boxes: list[OcrScoreBox] = Field(default_factory=list)


# --- Custom Sheet Wizard Request ---

class CustomSectionSpec(BaseModel):
    section_type: Literal["MULTIPLE_CHOICE", "COMBINATION", "RUBRIC", "NUMERIC_GRID", "OCR_SCORE_BOX"] = "MULTIPLE_CHOICE"
    question_count: int = 10
    choices: list[str] = Field(default_factory=lambda: ["A", "B", "C", "D", "E"])
    numeric_columns: int = 4
    allow_negative: bool = True
    allow_fraction: bool = True
    label: str = "Section"


class CustomSheetWizardRequest(BaseModel):
    name: str
    paper_size: PaperSize = "LETTER"
    multi_up: Literal[1, 2, 4] = 1
    student_id_digits: int = Field(default=6, ge=0, le=10)
    key_version_count: int = Field(default=5, ge=0, le=5)
    sections: list[CustomSectionSpec]


class SheetTemplateRecord(BaseModel):
    id: str
    name: str
    is_system: bool = False
    is_published: bool = True
    question_count: int
    layout_json: SheetLayoutDefinition
    created_at: str
    updated_at: str


# --- Domain Entities: Classes, Students, Quizzes, Keys ---

class ClassRoom(BaseModel):
    id: str
    name: str
    academic_term: Optional[str] = None
    lms_provider: Optional[str] = None
    lms_course_id: Optional[str] = None
    created_at: str
    updated_at: str
    deleted_at: Optional[str] = None


class ClassCreateRequest(BaseModel):
    name: str
    academic_term: Optional[str] = None


class Student(BaseModel):
    id: str
    first_name: str
    last_name: str
    external_sis_id: Optional[str] = None
    omr_student_id: str
    email: Optional[str] = None
    class_ids: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
    deleted_at: Optional[str] = None


class StudentCreateRequest(BaseModel):
    first_name: str
    last_name: str
    omr_student_id: str
    external_sis_id: Optional[str] = None
    email: Optional[str] = None
    class_ids: list[str] = Field(default_factory=list)


class RosterCsvImportRequest(BaseModel):
    class_id: Optional[str] = None
    csv_text: str
    has_header: bool = True


class EstablishmentNoteUpdate(BaseModel):
    row_id: str
    note: Optional[str] = None


class EstablishmentNotesRequest(BaseModel):
    notes: list[EstablishmentNoteUpdate]


class EstablishmentRajoutRequest(BaseModel):
    apogee: str
    last_name: str = ""
    first_name: str = ""
    note: Optional[str] = None


class AlternateAnswer(BaseModel):
    choices: list[str]
    points: float


class AnswerKeyItem(BaseModel):
    question_number: int
    grading_mode: GradingMode = "EXACT"
    primary_choices: list[str] = Field(default_factory=list)
    primary_points: float = 1.0
    penalty_points: float = 0.0
    alternate_answers: list[AlternateAnswer] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class AnswerKey(BaseModel):
    id: str
    quiz_id: str
    version_code: str = "A"
    is_primary: bool = True
    # Maps physical sheet question_number (str) -> canonical primary key question_number (int)
    question_mapping: Optional[dict[str, int]] = None
    items: list[AnswerKeyItem] = Field(default_factory=list)
    updated_at: str


class AnswerKeyUpsertRequest(BaseModel):
    version_code: str = "A"
    is_primary: bool = True
    question_mapping: Optional[dict[str, int]] = None
    items: list[AnswerKeyItem] = Field(default_factory=list)


class ZipgradeKeysCsvImportRequest(BaseModel):
    csv_text: str


class Quiz(BaseModel):
    id: str
    title: str
    sheet_template_id: str
    quiz_date: str
    use_multi_version: bool = False
    portal_enabled: bool = False
    portal_access_code: Optional[str] = None
    assigned_class_ids: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
    deleted_at: Optional[str] = None


class QuizCreateRequest(BaseModel):
    title: str
    sheet_template_id: str
    quiz_date: Optional[str] = None
    use_multi_version: bool = False
    portal_enabled: bool = False
    assigned_class_ids: list[str] = Field(default_factory=list)


# --- Scans & OMR Output ---

class ScanResponseItem(BaseModel):
    question_number: int
    canonical_question_number: int
    detected_choices: list[str] = Field(default_factory=list)
    fill_scores: dict[str, float] = Field(default_factory=dict)
    manual_override_choices: Optional[list[str]] = None
    points_awarded: float = 0.0
    max_points: float = 1.0
    is_correct: bool = False
    needs_review: bool = False
    ocr_raw_text: Optional[str] = None


class ScanRecord(BaseModel):
    id: str
    quiz_id: str
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    source: Literal["MOBILE_OMR", "WEB_PORTAL", "MANUAL", "SIMULATED"] = "MOBILE_OMR"
    detected_omr_id: Optional[str] = None
    detected_version: str = "A"
    raw_score: float = 0.0
    max_score: float = 0.0
    percentage: float = 0.0
    image_url: Optional[str] = None
    annotated_image_base64: Optional[str] = None
    confidence_score: float = 1.0
    needs_review: bool = False
    student_match_confidence: Literal["HIGH", "LOW", "NONE"] = "HIGH"
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    responses: list[ScanResponseItem] = Field(default_factory=list)
    scanned_at: str
    updated_at: str


class ManualOverrideItem(BaseModel):
    question_number: int
    choices: list[str]


class ManualOverrideRequest(BaseModel):
    student_id: Optional[str] = None
    detected_version: Optional[str] = None
    overrides: list[ManualOverrideItem] = Field(default_factory=list)


class RenderPdfRequest(BaseModel):
    template_id: str
    class_id: Optional[str] = None
    paper_size: PaperSize = "LETTER"
    quiz_title: Optional[str] = None


class SimulateSheetRequest(BaseModel):
    template_id: str
    omr_student_id: str = "042189"
    key_version: str = "A"
    answers: dict[str, list[str]] = Field(default_factory=dict)
    student_name: str = "Alex Rivera"
    full_2up_page: bool = False
    perspective_warp: bool = False
    scale_factor: float = 1.0
    shadow_gradient: bool = False
    erasure_noise: bool = False
    occlude_corner: Optional[Literal["tl", "tr", "br", "bl"]] = None


# --- Analytics & Sync ---

class ItemAnalysisRow(BaseModel):
    question_number: int
    primary_choices: list[str]
    tags: list[str]
    attempts: int
    facility_index: float
    discrimination_27: Optional[float] = None
    point_biserial: Optional[float] = None
    distractors_all: dict[str, float]
    distractors_top27: dict[str, float]
    distractors_bottom27: dict[str, float]
    flags: list[str] = Field(default_factory=list)


class TagMasteryRow(BaseModel):
    tag: str
    question_count: int
    total_attempts: int
    average_mastery_pct: float


class QuizAnalyticsReport(BaseModel):
    quiz_id: str
    quiz_title: str
    scan_count: int
    max_possible_score: float
    min_score: float
    max_score: float
    mean_score: float
    median_score: float
    std_dev: float
    mean_percentage: float
    kr20: Optional[float] = None
    cronbach_alpha: Optional[float] = None
    histogram: list[dict[str, Any]]
    items: list[ItemAnalysisRow]
    tag_mastery: list[TagMasteryRow]


class SyncPullRequest(BaseModel):
    since: Optional[str] = None
    tables: list[str] = Field(
        default_factory=lambda: ["sheet_templates", "classes", "students", "quizzes", "answer_keys", "scans"]
    )


class SyncPushMutation(BaseModel):
    entity_type: str
    entity_id: str
    operation: Literal["UPSERT", "DELETE"] = "UPSERT"
    payload: dict[str, Any]
    updated_at: str


class SyncPushRequest(BaseModel):
    mutations: list[SyncPushMutation]


class PortalSubmissionRequest(BaseModel):
    access_code: str
    omr_student_id: str
    version_code: str = "A"
    answers: dict[str, list[str]]
