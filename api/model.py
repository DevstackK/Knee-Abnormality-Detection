from __future__ import annotations

from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from .image_features import study_feature_vector
from .schema import LABELS, DiagnosisInsight, PredictionResponse


KEYWORDS = {
    "ACL": ["acl", "anterior cruciate"],
    "MCL": ["mcl", "medial collateral"],
    "Medial Meniscus": ["medial meniscus", "posterior horn medial"],
    "Lateral Meniscus": ["lateral meniscus", "posterior horn lateral"],
    "Medial OA": ["medial compartment osteoarthritis", "medial oa", "medial chondrosis"],
    "Lateral OA": ["lateral compartment osteoarthritis", "lateral oa", "lateral chondrosis"],
    "PF OA": ["patellofemoral osteoarthritis", "patellofemoral", "pf oa"],
    "Effusion": ["effusion", "joint fluid"],
    "Synovitis": ["synovitis", "synovial"],
    "Baker's": ["baker", "popliteal cyst"],
    "Contusion": ["contusion", "bone bruise", "marrow edema"],
    "Fracture": ["fracture", "insufficiency fracture"],
}

INSIGHT_COPY = {
    "ACL": {
        "summary": "Possible ACL injury pattern",
        "summary_ar": "اشتباه إصابة في الرباط الصليبي الأمامي",
        "why": "ACL findings can indicate instability after twisting trauma and may change referral urgency.",
        "why_ar": "إصابات الرباط الصليبي قد تشير إلى عدم ثبات الركبة بعد الالتواء وقد تغيّر أولوية الإحالة.",
        "next": "Review sagittal and coronal ligament continuity, fiber laxity, and pivot-shift marrow pattern.",
        "next_ar": "راجع استمرارية الرباط في المقاطع السهمية والإكليلية، ارتخاء الألياف، ونمط كدمة العظم.",
    },
    "MCL": {
        "summary": "Possible MCL sprain or tear",
        "summary_ar": "اشتباه التواء أو تمزق في الرباط الجانبي الإنسي",
        "why": "MCL injury affects medial stability and is commonly graded by edema and fiber disruption.",
        "why_ar": "إصابة الرباط الجانبي الإنسي تؤثر على ثبات الجانب الداخلي للركبة وتُقيّم حسب الوذمة وانقطاع الألياف.",
        "next": "Inspect coronal fluid-sensitive images for periligamentous edema and fiber discontinuity.",
        "next_ar": "افحص صور الإكليل الحساسة للسوائل بحثا عن وذمة حول الرباط أو انقطاع الألياف.",
    },
    "Medial Meniscus": {
        "summary": "Possible medial meniscus tear",
        "summary_ar": "اشتباه تمزق في الغضروف الهلالي الإنسي",
        "why": "Medial meniscus tears are common pain generators and may affect arthroscopy or rehab planning.",
        "why_ar": "تمزقات الغضروف الهلالي الإنسي من أسباب ألم الركبة الشائعة وقد تؤثر على خطة العلاج أو التأهيل.",
        "next": "Check posterior horn, root attachment, displaced fragments, and extrusion on sagittal/coronal views.",
        "next_ar": "راجع القرن الخلفي، جذر الغضروف، الأجزاء المنزاحة، والبروز خارج المفصل في الصور السهمية والإكليلية.",
    },
    "Lateral Meniscus": {
        "summary": "Possible lateral meniscus tear",
        "summary_ar": "اشتباه تمزق في الغضروف الهلالي الوحشي",
        "why": "Lateral meniscus injury can accompany pivot trauma and may be subtle near the root.",
        "why_ar": "إصابة الغضروف الهلالي الوحشي قد ترافق إصابات الالتواء وقد تكون دقيقة قرب الجذر.",
        "next": "Inspect body, posterior horn, anterior horn, and root attachment across sagittal and coronal planes.",
        "next_ar": "افحص جسم الغضروف والقرنين الأمامي والخلفي والجذر عبر المقاطع السهمية والإكليلية.",
    },
    "Medial OA": {
        "summary": "Possible medial compartment osteoarthritis",
        "summary_ar": "اشتباه خشونة في الحجرة الإنسية للركبة",
        "why": "Medial compartment degeneration helps explain chronic pain and load-bearing symptoms.",
        "why_ar": "خشونة الحجرة الإنسية قد تفسر الألم المزمن والأعراض المرتبطة بتحميل الوزن.",
        "next": "Review cartilage loss, osteophytes, subchondral edema, and medial joint-space narrowing.",
        "next_ar": "راجع فقدان الغضروف، النتوءات العظمية، وذمة تحت الغضروف، وضيق المسافة المفصلية الإنسية.",
    },
    "Lateral OA": {
        "summary": "Possible lateral compartment osteoarthritis",
        "summary_ar": "اشتباه خشونة في الحجرة الوحشية للركبة",
        "why": "Lateral degeneration can shift mechanics and may coexist with meniscal extrusion.",
        "why_ar": "خشونة الحجرة الوحشية قد تغير ميكانيكية الركبة وقد تترافق مع بروز الغضروف الهلالي.",
        "next": "Review lateral cartilage surfaces, osteophytes, subchondral marrow change, and alignment.",
        "next_ar": "راجع أسطح الغضروف الوحشي، النتوءات العظمية، تغيرات نخاع العظم تحت الغضروف، ومحاذاة الركبة.",
    },
    "PF OA": {
        "summary": "Possible patellofemoral osteoarthritis",
        "summary_ar": "اشتباه خشونة في مفصل الرضفة والفخذ",
        "why": "Patellofemoral disease often explains anterior knee pain and stair-related symptoms.",
        "why_ar": "خشونة مفصل الرضفة والفخذ قد تفسر ألم مقدمة الركبة والألم عند صعود الدرج.",
        "next": "Review patellar and trochlear cartilage on axial and sagittal sequences.",
        "next_ar": "راجع غضروف الرضفة والبكرة الفخذية في المقاطع المحورية والسهمية.",
    },
    "Effusion": {
        "summary": "Possible joint effusion",
        "summary_ar": "اشتباه وجود ارتشاح داخل مفصل الركبة",
        "why": "Effusion is a sensitive marker of active irritation, trauma, inflammation, or internal derangement.",
        "why_ar": "ارتشاح المفصل مؤشر حساس على تهيج نشط أو إصابة أو التهاب أو اضطراب داخل المفصل.",
        "next": "Estimate suprapatellar recess fluid and look for synovial thickening or associated internal injury.",
        "next_ar": "قدّر كمية السائل في الجيب فوق الرضفة وابحث عن سماكة زليلية أو إصابة داخلية مرافقة.",
    },
    "Synovitis": {
        "summary": "Possible synovitis",
        "summary_ar": "اشتباه التهاب الغشاء الزليلي",
        "why": "Synovitis supports inflammatory or irritated-joint activity beyond simple mechanical findings.",
        "why_ar": "التهاب الغشاء الزليلي يدعم وجود نشاط التهابي أو تهيج داخل المفصل وليس مجرد مشكلة ميكانيكية.",
        "next": "Review synovial thickening, recess distension, and inflammatory signal on fluid-sensitive images.",
        "next_ar": "راجع سماكة الغشاء الزليلي، تمدد الجيوب المفصلية، والإشارة الالتهابية في صور السوائل.",
    },
    "Baker's": {
        "summary": "Possible Baker's cyst",
        "summary_ar": "اشتباه كيس بيكر خلف الركبة",
        "why": "A Baker's cyst can reflect joint fluid tracking into the posteromedial popliteal region.",
        "why_ar": "كيس بيكر قد يعكس انتقال سائل المفصل إلى المنطقة الخلفية الإنسية خلف الركبة.",
        "next": "Inspect the posteromedial popliteal fossa and check for rupture or surrounding edema.",
        "next_ar": "افحص الحفرة المأبضية الخلفية الإنسية وتحقق من التمزق أو الوذمة المحيطة.",
    },
    "Contusion": {
        "summary": "Possible bone contusion",
        "summary_ar": "اشتباه كدمة عظمية",
        "why": "Bone contusions help localize trauma mechanics and may reveal occult injury patterns.",
        "why_ar": "الكدمات العظمية تساعد في فهم آلية الإصابة وقد تكشف إصابات خفية.",
        "next": "Review marrow edema distribution and correlate with ligament or impaction injury patterns.",
        "next_ar": "راجع توزيع وذمة نخاع العظم واربطها بإصابات الأربطة أو انطباع العظم.",
    },
    "Fracture": {
        "summary": "Possible fracture signal",
        "summary_ar": "اشتباه إشارة كسر",
        "why": "Fracture probability should be treated as high-priority for image review even when subtle.",
        "why_ar": "احتمال الكسر يجب اعتباره أولوية عالية في مراجعة الصور حتى لو كان دقيقا.",
        "next": "Escalate review for cortical disruption, linear marrow edema, depression, or insufficiency pattern.",
        "next_ar": "صعّد المراجعة للبحث عن انقطاع القشرة، وذمة خطية في النخاع، انخفاض سطح العظم، أو كسر إجهادي.",
    },
}

NEGATION = re.compile(r"\b(no|without|negative for|intact|unremarkable)\b", re.I)


class KneeModel:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.pipeline = None
        self.artifact = None
        self.encoder = None
        if model_path.exists():
            payload = joblib.load(model_path)
            if isinstance(payload, dict) and payload.get("model_type") in {
                "dicom_image_baseline",
                "dicom_cnn_embedding_baseline",
            }:
                self.artifact = payload
                if payload.get("model_type") == "dicom_cnn_embedding_baseline":
                    config = payload["feature_config"]
                    from .deep_features import TimmSliceEncoder

                    self.encoder = TimmSliceEncoder(config.model_name, device="cpu", pretrained=True)
            else:
                self.pipeline = payload

    @property
    def ready(self) -> bool:
        return self.artifact is not None or self.pipeline is not None

    def predict(
        self,
        report: str,
        series_metadata: list[dict] | None = None,
        study_uid: str | None = None,
        data_dir: Path | None = None,
    ) -> PredictionResponse:
        notes: list[str] = []
        if self.artifact is not None and study_uid and data_dir is not None:
            predictions = self._image_predict(data_dir, study_uid)
            return PredictionResponse(
                model_name=str(self.artifact.get("model_type", "dicom_image_baseline")),
                model_ready=True,
                predictions=predictions,
                insights=build_insights(report or "", predictions),
                notes=[
                    "DICOM image baseline loaded from model artifact.",
                    f"Training studies in artifact: {self.artifact.get('training_studies', 'unknown')}.",
                ],
            )

        if self.pipeline is not None:
            raw = self.pipeline.predict_proba([report or ""])[0]
            predictions = {label: float(raw[i]) for i, label in enumerate(LABELS)}
            return PredictionResponse(
                model_name="report_text_baseline",
                model_ready=True,
                predictions=predictions,
                insights=build_insights(report or "", predictions),
                notes=["Report-text baseline loaded from model artifact."],
            )

        predictions = self._heuristic_predict(report or "")
        notes.append("No trained model artifact found; using deterministic keyword fallback.")
        notes.append("Run `npm run train:reports` after dependencies are installed to create a baseline model.")
        if series_metadata:
            notes.append(f"Received {len(series_metadata)} series metadata rows for future multimodal inference.")
        return PredictionResponse(
            model_name="keyword_fallback",
            model_ready=False,
            predictions=predictions,
            insights=build_insights(report or "", predictions),
            notes=notes,
        )

    def _image_predict(self, data_dir: Path, study_uid: str) -> dict[str, float]:
        assert self.artifact is not None
        series_path = data_dir / "train_series.csv"
        split = "train"
        if not series_path.exists() or study_uid not in set(pd.read_csv(series_path, usecols=["StudyInstanceUID"])["StudyInstanceUID"].astype(str)):
            series_path = data_dir / "test_series.csv"
            split = "test"
        series_table = pd.read_csv(series_path)
        config = self.artifact["feature_config"]
        if self.artifact.get("model_type") == "dicom_cnn_embedding_baseline":
            assert self.encoder is not None
            from .deep_features import study_deep_feature_vector

            features = study_deep_feature_vector(
                data_dir,
                split,
                study_uid,
                series_table,
                self.encoder,
                config,
            ).reshape(1, -1)
        else:
            features = study_feature_vector(data_dir, split, study_uid, series_table, config).reshape(1, -1)
        predictions = {}
        priors = self.artifact.get("priors", {})
        prior_blend = float(self.artifact.get("prior_blend", 0.0))
        clip_low, clip_high = self.artifact.get("clip_range", (0.001, 0.999))
        for label in LABELS:
            value = self.artifact["models"][label].predict_proba(features)[:, 1][0]
            if label in priors:
                value = (1.0 - prior_blend) * value + prior_blend * float(priors[label])
            predictions[label] = float(np.clip(value, clip_low, clip_high))
        return predictions

    def _heuristic_predict(self, report: str) -> dict[str, float]:
        text = report.lower()
        negated = bool(NEGATION.search(text))
        predictions = {}
        for label, terms in KEYWORDS.items():
            hit = any(term in text for term in terms)
            base = 0.12
            if hit:
                base = 0.72
            if hit and negated:
                base = 0.28
            predictions[label] = base
        return predictions


def severity_for_probability(probability: float) -> str:
    if probability >= 0.66:
        return "high"
    if probability >= 0.33:
        return "moderate"
    return "low"


def build_insights(report: str, predictions: dict[str, float]) -> list[DiagnosisInsight]:
    text = report.lower()
    insights: list[DiagnosisInsight] = []
    ranked = sorted(predictions.items(), key=lambda item: item[1], reverse=True)
    for label, probability in ranked[:5]:
        matched_terms = [term for term in KEYWORDS.get(label, []) if term in text]
        copy = INSIGHT_COPY[label]
        if matched_terms:
            evidence = [f"Report mention: {term}" for term in matched_terms[:3]]
        else:
            evidence = ["Driven by model probability; no direct keyword match in the report text."]
        insights.append(
            DiagnosisInsight(
                label=label,
                probability=probability,
                severity=severity_for_probability(probability),
                summary=copy["summary"],
                summary_ar=copy["summary_ar"],
                why_it_matters=copy["why"],
                why_it_matters_ar=copy["why_ar"],
                evidence=evidence,
                next_step=copy["next"],
                next_step_ar=copy["next_ar"],
            )
        )
    return insights[:5]
