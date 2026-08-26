from pydantic import BaseModel, Field


LABELS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]


class DatasetSummary(BaseModel):
    data_dir: str
    train_rows: int
    train_series_rows: int
    test_rows: int
    test_series_rows: int
    sample_submission_rows: int
    labels: list[str]
    studies_with_reports: int
    dicom_files_present: int


class StudyPreview(BaseModel):
    study_uid: str
    report: str | None = None
    series_count: int
    series: list[dict]
    labels: dict[str, float | None]


class DicomSeriesPreview(BaseModel):
    study_uid: str
    series_uid: str
    description: str | None = None
    split: str
    slice_count: int
    selected_index: int
    image: str


class PredictionRequest(BaseModel):
    study_uid: str | None = None
    report: str = Field(default="", max_length=20000)
    series_metadata: list[dict] = Field(default_factory=list)


class DiagnosisInsight(BaseModel):
    label: str
    probability: float
    severity: str
    summary: str
    summary_ar: str
    why_it_matters: str
    why_it_matters_ar: str
    evidence: list[str]
    next_step: str
    next_step_ar: str


class PredictionResponse(BaseModel):
    model_name: str
    model_ready: bool
    predictions: dict[str, float]
    insights: list[DiagnosisInsight]
    notes: list[str]


class VoiceExplanationRequest(BaseModel):
    script: str = Field(min_length=20, max_length=4000)
    clinician_approved: bool = False
