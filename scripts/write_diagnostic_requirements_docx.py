from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "diagnostic_ai_requirements.docx"


TITLE = "Diagnostic AI Requirements for Knee MRI Clinician Support"


SECTIONS = [
    (
        "Purpose",
        [
            "This document defines the requirements to evolve the RSNA Knee AI Workbench from a research and competition tool into a clinician-support diagnostic AI product.",
            "The product must not be positioned as autonomous diagnosis. The realistic first intended use is assistive detection and structured review support for qualified clinicians reviewing knee MRI studies.",
        ],
    ),
    (
        "Proposed Intended Use",
        [
            "Assist radiologists or qualified clinicians in reviewing adult knee MRI studies by highlighting suspected findings across predefined labels such as ACL injury, MCL injury, meniscal tear, osteoarthritis, effusion, synovitis, Baker's cyst, contusion, and fracture.",
            "The clinician remains responsible for final interpretation, report content, patient communication, and care decisions.",
        ],
    ),
    (
        "Clinical Safety Position",
        [
            "The system must display original DICOM images and AI outputs together so the clinician can independently verify all findings.",
            "The system must show uncertainty, confidence, model limitations, missing-series warnings, and failure states.",
            "The system must not claim to rule in or rule out disease without regulatory clearance and clinical validation.",
        ],
    ),
    (
        "Data Requirements",
        [
            "Training data should include hundreds to thousands of labeled knee MRI studies, with multi-site, multi-scanner, multi-protocol coverage.",
            "Labels should be derived from radiologist reports and, for validation sets, expert adjudication by qualified readers.",
            "The dataset should include demographic, scanner, protocol, and site metadata where available for bias and robustness analysis.",
            "Train, validation, and test splits must be patient-separated and site-aware where possible.",
        ],
    ),
    (
        "Model Requirements",
        [
            "Use a medical imaging model architecture suitable for MRI volumes, such as 2.5D CNN, 3D CNN, Swin/ViT, or per-plane encoders with study-level aggregation.",
            "The model should process axial, coronal, and sagittal series and account for fluid-sensitive and fat-suppressed sequences.",
            "The model must output calibrated probabilities per label and preserve model version metadata.",
            "The system should provide evidence support, such as key slices, heatmaps, attention maps, or ranked series for review.",
        ],
    ),
    (
        "Validation Requirements",
        [
            "Measure sensitivity, specificity, ROC AUC, PR AUC, log-loss, calibration, false negatives, and false positives per label.",
            "Report performance by scanner vendor, field strength, protocol, age group, sex, site, and image quality where metadata permits.",
            "Run reader studies comparing clinician-alone performance against clinician-with-AI performance.",
            "Define acceptable operating thresholds per clinical use case, especially for high-risk labels such as fracture.",
        ],
    ),
    (
        "Voice Assistant Requirement",
        [
            "A one-to-one voice assistant can be added for clinician-patient communication, but it must be clinician-controlled.",
            "The assistant should help the radiologist explain confirmed findings in plain language, summarize uncertainty, and answer general educational questions.",
            "The assistant must not independently diagnose, contradict the clinician, or provide treatment instructions beyond approved clinician-reviewed content.",
            "ElevenLabs can provide text-to-speech voice output. The app should send only clinician-approved explanation text to ElevenLabs, not raw DICOMs or unnecessary patient identifiers.",
            "For patient privacy, transcripts, generated audio, and API payloads must be logged, secured, minimized, and covered by appropriate consent and data processing agreements.",
        ],
    ),
    (
        "Voice Assistant Workflow",
        [
            "1. AI model generates structured candidate findings and evidence.",
            "2. Radiologist reviews images and confirms, edits, or rejects each finding.",
            "3. The app creates a patient-friendly explanation draft from only confirmed findings.",
            "4. Radiologist approves the exact script.",
            "5. ElevenLabs converts the approved script to speech.",
            "6. Patient hears the explanation and may ask questions.",
            "7. The system answers only within clinician-approved educational boundaries or routes back to the clinician.",
        ],
    ),
    (
        "Regulatory and Quality Requirements",
        [
            "Determine whether the product is regulated as Software as a Medical Device or clinical decision support software in each target market.",
            "For the United States, evaluate FDA medical device and clinical decision support requirements before clinical deployment.",
            "For the UK and EU, evaluate UKCA/CE marking, MDR software classification, clinical evaluation, post-market surveillance, and risk management obligations.",
            "Implement quality controls including design history, requirements traceability, risk management, cybersecurity, validation evidence, change control, and post-market monitoring.",
        ],
    ),
    (
        "Current Gap",
        [
            "The current implementation is suitable for research, competition experimentation, and workflow prototyping.",
            "It is not currently suitable for real clinical diagnosis because local labeled training data is limited, external validation has not been performed, and regulatory clearance has not been obtained.",
        ],
    ),
    (
        "Next Engineering Steps",
        [
            "Add a clinician review mode that separates AI-suggested findings from clinician-confirmed findings.",
            "Add evidence export: key slices, prediction probabilities, model version, and audit trail.",
            "Add a validation report generator for clinical metrics and subgroup analysis.",
            "Add an ElevenLabs-backed voice prototype using clinician-approved scripts only.",
            "Prepare a regulatory-grade risk register and traceability matrix.",
        ],
    ),
]


def paragraph(text: str, style: str | None = None) -> str:
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{style_xml}<w:r><w:t>{escape(text)}</w:t></w:r></w:p>"


def bullet(text: str) -> str:
    return (
        '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        f"<w:r><w:t>{escape(text)}</w:t></w:r></w:p>"
    )


def document_xml() -> str:
    body = [
        paragraph(TITLE, "Title"),
        paragraph(f"Prepared: {date.today().isoformat()}"),
        paragraph("Project: RSNA Knee AI Workbench"),
    ]
    for heading, items in SECTIONS:
        body.append(paragraph(heading, "Heading1"))
        for item in items:
            if item[:2].isdigit() or item.startswith(tuple(str(i) + "." for i in range(1, 10))):
                body.append(paragraph(item))
            else:
                body.append(bullet(item))
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(body)
        + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        + "</w:body></w:document>"
    )


CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
</Types>
"""


RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""


DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>
"""


STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:rPr><w:sz w:val="22"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style>
</w:styles>
"""


NUMBERING = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:abstractNum w:abstractNumId="0">
    <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="*"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl>
  </w:abstractNum>
  <w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
</w:numbering>
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUT, "w", ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", CONTENT_TYPES)
        docx.writestr("_rels/.rels", RELS)
        docx.writestr("word/_rels/document.xml.rels", DOC_RELS)
        docx.writestr("word/document.xml", document_xml())
        docx.writestr("word/styles.xml", STYLES)
        docx.writestr("word/numbering.xml", NUMBERING)
    print(OUT)


if __name__ == "__main__":
    main()
