import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { Activity, Brain, CheckCircle2, Database, Download, FileText, HeartPulse, Image, Languages, RefreshCw, ShieldAlert, Volume2 } from "lucide-react";
import { createRoot } from "react-dom/client";
import heroImage from "../hero-radiology.png";
import "./styles.css";

const labels = [
  "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
  "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"
];

type Language = "en" | "ar";
type Summary = { train_rows: number; train_series_rows: number; studies_with_reports: number; dicom_files_present: number };
type Study = { StudyInstanceUID: string; Report: string; [key: string]: string | number | null };
type SeriesRow = { StudyInstanceUID: string; SeriesInstanceUID: string; series_description?: string | null; [key: string]: string | number | null | undefined };
type DicomSeriesPreview = { image: string; slice_count: number; selected_index: number; description?: string | null };
type Insight = {
  label: string;
  probability: number;
  severity: string;
  summary: string;
  summary_ar: string;
  why_it_matters: string;
  why_it_matters_ar: string;
  evidence: string[];
  next_step: string;
  next_step_ar: string;
};
type Prediction = { model_name: string; model_ready: boolean; predictions: Record<string, number>; insights: Insight[]; notes: string[] };

const fallbackReport =
  "MRI knee demonstrates moderate joint effusion, medial meniscus posterior horn tear, and mild patellofemoral chondrosis. ACL and MCL are intact. No fracture.";

const copy = {
  en: {
    appName: "RSNA Knee AI Workbench",
    title: "Knee MRI review with diagnosis insight",
    source: "MRI source: RSNA Knee Abnormality Detection competition on Kaggle. These are research DICOM scans downloaded after your account accepted the competition rules.",
    mode: "Current model uses report text for inference. DICOM upload is preview-only until the image model is trained and connected.",
    run: "Run Inference",
    scoring: "Scoring",
    exam: "MRI Exam",
    diagnosis: "Diagnosis Insight",
    noInsight: "Run inference to show the diagnosis summary here.",
    mostRelevant: "Most relevant",
    knownLabels: "Known labels",
    report: "Report Context",
    manual: "manual input",
    dicom: "DICOM Preview",
    uploadDicom: "Upload DICOM",
    localSeries: "Local MRI series",
    autoPreview: "Middle slice from extracted dataset",
    risk: "Risk Output",
    confidence: "Confidence",
    notice: "Research use only. Not for clinical diagnosis.",
    export: "Export Contract",
    voice: "Patient Voice Review",
    draft: "Draft Script",
    approve: "Clinician Approved",
    speak: "Generate Voice",
    speaking: "Generating",
    voiceUnavailable: "Configure ELEVENLABS_API_KEY on the backend to generate audio.",
    voiceGuard: "Voice output uses only clinician-approved text. It is not an autonomous diagnosis.",
    production: "Production Path",
    productionCopy: "Replace the baseline adapter with a trained multimodal model, keep the /api/predict contract, and export Kaggle-ready CSVs from validated predictions.",
    train: "Train Exams",
    series: "Series Rows",
    reports: "Reports",
    dicoms: "DICOM Files"
  },
  ar: {
    appName: "منصة تحليل رنين الركبة",
    title: "مراجعة رنين الركبة مع تفسير التشخيص",
    source: "مصدر الصور: مسابقة RSNA Knee Abnormality Detection على Kaggle. هذه ملفات DICOM بحثية تم تنزيلها بعد قبول قواعد المسابقة من حسابك.",
    mode: "النموذج الحالي يستخدم نص التقرير للتحليل. رفع DICOM للمعاينة فقط حتى يتم تدريب وربط نموذج الصور.",
    run: "تشغيل التحليل",
    scoring: "جار التحليل",
    exam: "فحص الرنين",
    diagnosis: "تفسير التشخيص",
    noInsight: "شغّل التحليل لعرض ملخص التشخيص هنا.",
    mostRelevant: "الأكثر احتمالا",
    knownLabels: "التسميات المعروفة",
    report: "نص التقرير",
    manual: "إدخال يدوي",
    dicom: "معاينة DICOM",
    uploadDicom: "رفع DICOM",
    localSeries: "سلاسل الرنين المحلية",
    autoPreview: "الشريحة الوسطى من البيانات المستخرجة",
    risk: "درجات الاحتمال",
    confidence: "الثقة",
    notice: "للبحث فقط. ليس للتشخيص الطبي.",
    export: "عقد التصدير",
    voice: "مراجعة صوتية للمريض",
    draft: "مسودة الشرح",
    approve: "اعتماد الطبيب",
    speak: "توليد الصوت",
    speaking: "جار التوليد",
    voiceUnavailable: "أضف ELEVENLABS_API_KEY في الخادم لتوليد الصوت.",
    voiceGuard: "الصوت يستخدم النص المعتمد من الطبيب فقط. ليس تشخيصا مستقلا.",
    production: "مسار الإنتاج",
    productionCopy: "استبدل نموذج النص الأساسي بنموذج متعدد الوسائط يقرأ صور DICOM والتقرير، مع الحفاظ على عقد API وتصدير ملف Kaggle.",
    train: "فحوصات التدريب",
    series: "سلاسل الصور",
    reports: "تقارير",
    dicoms: "ملفات DICOM"
  }
};

function probabilityColor(value: number) {
  if (value >= 0.66) return "high";
  if (value >= 0.33) return "medium";
  return "low";
}

function App() {
  const [language, setLanguage] = useState<Language>("en");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [studies, setStudies] = useState<Study[]>([]);
  const [seriesRows, setSeriesRows] = useState<SeriesRow[]>([]);
  const [selectedUid, setSelectedUid] = useState("");
  const [selectedSeriesUid, setSelectedSeriesUid] = useState("");
  const [report, setReport] = useState(fallbackReport);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [voiceScript, setVoiceScript] = useState("");
  const [voiceApproved, setVoiceApproved] = useState(false);
  const [voiceLoading, setVoiceLoading] = useState(false);
  const [voiceError, setVoiceError] = useState("");
  const [audioUrl, setAudioUrl] = useState("");
  const [dicomPreview, setDicomPreview] = useState<string | null>(null);
  const [dicomMeta, setDicomMeta] = useState<DicomSeriesPreview | null>(null);
  const t = copy[language];

  async function loadData() {
    const [summaryResponse, studiesResponse] = await Promise.all([
      fetch("/api/dataset"),
      fetch("/api/studies?limit=40")
    ]);
    setSummary(await summaryResponse.json());
    const rows = await studiesResponse.json();
    setStudies(rows);
    if (rows[0]) {
      setSelectedUid(rows[0].StudyInstanceUID);
      setReport(rows[0].Report || fallbackReport);
    }
  }

  useEffect(() => {
    loadData().catch(console.error);
  }, []);

  useEffect(() => {
    if (!selectedUid) return;
    loadStudyDetail(selectedUid).catch(console.error);
  }, [selectedUid]);

  useEffect(() => {
    if (!selectedSeriesUid || !selectedUid) return;
    previewSeries(selectedUid, selectedSeriesUid).catch(console.error);
  }, [selectedUid, selectedSeriesUid]);

  useEffect(() => {
    if (!selectedUid) return;
    const timer = window.setTimeout(() => {
      runPrediction().catch(console.error);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [selectedUid]);

  const selectedStudy = useMemo(
    () => studies.find((study) => study.StudyInstanceUID === selectedUid),
    [selectedUid, studies]
  );

  function chooseStudy(uid: string) {
    const study = studies.find((item) => item.StudyInstanceUID === uid);
    setSelectedUid(uid);
    setReport(study?.Report || "");
    setPrediction(null);
  }

  async function loadStudyDetail(uid: string) {
    const response = await fetch(`/api/studies/${encodeURIComponent(uid)}`);
    const detail = await response.json();
    const rows = detail.series ?? [];
    setSeriesRows(rows);
    setSelectedSeriesUid(rows[0]?.SeriesInstanceUID ?? "");
    if (detail.report) setReport(detail.report);
  }

  async function runPrediction() {
    setLoading(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ study_uid: selectedUid || null, report })
      });
      const payload = await response.json();
      setPrediction(payload);
      setVoiceScript(buildPatientScript(payload, language));
      setVoiceApproved(false);
      setAudioUrl("");
      setVoiceError("");
    } finally {
      setLoading(false);
    }
  }

  async function generateVoice() {
    setVoiceLoading(true);
    setVoiceError("");
    try {
      const response = await fetch("/api/voice/explanation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ script: voiceScript, clinician_approved: voiceApproved })
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({ detail: t.voiceUnavailable }));
        throw new Error(payload.detail ?? t.voiceUnavailable);
      }
      const blob = await response.blob();
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      setAudioUrl(URL.createObjectURL(blob));
    } catch (error) {
      setVoiceError(error instanceof Error ? error.message : t.voiceUnavailable);
    } finally {
      setVoiceLoading(false);
    }
  }

  async function previewDicom(file: File) {
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/api/dicom-preview", { method: "POST", body });
    const payload = await response.json();
    setDicomPreview(payload.image);
    setDicomMeta(null);
  }

  async function previewSeries(studyUid: string, seriesUid: string) {
    const response = await fetch(
      `/api/studies/${encodeURIComponent(studyUid)}/series/${encodeURIComponent(seriesUid)}/dicom-preview`
    );
    if (!response.ok) {
      setDicomPreview(null);
      setDicomMeta(null);
      return;
    }
    const payload: DicomSeriesPreview = await response.json();
    setDicomPreview(payload.image);
    setDicomMeta(payload);
  }

  return (
    <main dir={language === "ar" ? "rtl" : "ltr"}>
      <section className="appHeader">
        <div className="headerIdentity">
          <img src={heroImage} alt="" />
          <div>
            <div className="productMark">
              <HeartPulse size={20} />
              <span>{t.appName}</span>
            </div>
            <h1>{t.title}</h1>
          </div>
        </div>
        <div className="headerActions">
          <button onClick={() => setLanguage(language === "en" ? "ar" : "en")} aria-label="Toggle language">
            <Languages size={16} />
            <span>{language === "en" ? "العربية" : "English"}</span>
          </button>
        </div>
      </section>

      <section className="statusBand">
        <Metric icon={<Database />} label={t.train} value={summary?.train_rows ?? "-"} />
        <Metric icon={<Image />} label={t.series} value={summary?.train_series_rows ?? "-"} />
        <Metric icon={<FileText />} label={t.reports} value={summary?.studies_with_reports ?? "-"} />
        <Metric icon={<Activity />} label={t.dicoms} value={summary?.dicom_files_present ?? "-"} />
      </section>

      <section className="workspace">
        <aside className="studyRail">
          <div className="panelHeader">
            <h2>{t.exam}</h2>
            <button aria-label="Refresh dataset" onClick={() => loadData()}>
              <RefreshCw size={16} />
            </button>
          </div>
          <select value={selectedUid} onChange={(event) => chooseStudy(event.target.value)}>
            {studies.map((study) => (
              <option key={study.StudyInstanceUID} value={study.StudyInstanceUID}>
                {study.StudyInstanceUID.slice(-18)}
              </option>
            ))}
          </select>
          <p className="sourceNote">{t.source}</p>
          <p className="modeNote">{t.mode}</p>
          <button className="railAnalyze" onClick={runPrediction} disabled={loading}>
            <Brain size={16} />
            <span>{loading ? t.scoring : t.run}</span>
          </button>

          <div className="dicomPanel">
            <div className="panelHeader compactHeader">
              <h2>{t.dicom}</h2>
            </div>
            {seriesRows.length > 0 && (
              <div className="seriesPicker">
                <span>{t.localSeries}</span>
                <select value={selectedSeriesUid} onChange={(event) => setSelectedSeriesUid(event.target.value)}>
                  {seriesRows.map((series) => (
                    <option key={series.SeriesInstanceUID} value={series.SeriesInstanceUID}>
                      {(series.series_description || series.SeriesInstanceUID).toString().slice(0, 46)}
                    </option>
                  ))}
                </select>
                {dicomMeta && (
                  <small>
                    {t.autoPreview} - {dicomMeta.selected_index + 1}/{dicomMeta.slice_count}
                  </small>
                )}
              </div>
            )}
            <label className="fileButton fullWidth">
              <Image size={16} />
              <span>{t.uploadDicom}</span>
              <input type="file" accept=".dcm,application/dicom" onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) previewDicom(file).catch(console.error);
              }} />
            </label>
            {dicomPreview ? (
              <img className="dicomPreview" src={dicomPreview} alt="Uploaded DICOM preview" />
            ) : (
              <div className="dicomEmpty">
                <Image size={22} />
                <span>{language === "ar" ? "ارفع ملف DICOM لعرض الشريحة هنا." : "Upload a DICOM slice to preview it here."}</span>
              </div>
            )}
          </div>

          <details className="labelSnapshot">
            <summary>{t.knownLabels}</summary>
            <p className="debugHint">
              {language === "ar" ? "بيانات تدريب فقط للمقارنة، وليست نتيجة النموذج." : "Training labels for comparison only, not the model result."}
            </p>
            {selectedStudy &&
              labels.map((label) => (
                <div key={label}>
                  <span>{label}</span>
                  <strong>{selectedStudy[label] == null ? "-" : Number(selectedStudy[label]).toFixed(0)}</strong>
                </div>
              ))}
          </details>
        </aside>

        <section className="diagnosisPane">
          <DiagnosisInsights insights={prediction?.insights ?? []} language={language} copy={t} expanded />
          <div className="notice">
            <ShieldAlert size={16} />
            <span>{t.notice}</span>
          </div>
        </section>

        <section className="reviewPane">
          <div className="predictions">
            <div className="panelHeader">
              <h2>{t.confidence}</h2>
              <span>{prediction?.model_name ?? "pending"}</span>
            </div>
            <div className="riskGrid ranked">
              {(prediction ? Object.entries(prediction.predictions).sort((a, b) => b[1] - a[1]) : labels.map((label) => [label, 0] as [string, number])).slice(0, 6).map(([label, value]) => {
                return (
                  <div className="riskRow" key={label}>
                    <div>
                      <span>{label}</span>
                      <strong>{prediction ? `${Math.round(value * 100)}%` : "--"}</strong>
                    </div>
                    <div className="bar">
                      <i className={probabilityColor(value)} style={{ width: `${Math.max(value * 100, 2)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="reader">
          <div className="panelHeader">
            <h2>{t.report}</h2>
            <span>{selectedUid ? selectedUid.slice(-24) : t.manual}</span>
          </div>
          <textarea value={report} onChange={(event) => setReport(event.target.value)} />
          {prediction?.notes.map((note) => <p className="note" key={note}>{note}</p>)}
          </div>

          <div className="voicePanel">
            <div className="panelHeader">
              <h2>{t.voice}</h2>
              <Volume2 size={17} />
            </div>
            <p className="voiceGuard">{t.voiceGuard}</p>
            <label className="fieldLabel" htmlFor="voice-script">{t.draft}</label>
            <textarea
              id="voice-script"
              className="voiceScript"
              value={voiceScript}
              onChange={(event) => {
                setVoiceScript(event.target.value);
                setVoiceApproved(false);
                setAudioUrl("");
              }}
              placeholder={language === "ar" ? "شغّل التحليل لإنشاء مسودة يراجعها الطبيب." : "Run inference to draft a clinician-reviewed patient explanation."}
            />
            <label className="approvalCheck">
              <input
                type="checkbox"
                checked={voiceApproved}
                onChange={(event) => setVoiceApproved(event.target.checked)}
              />
              <CheckCircle2 size={16} />
              <span>{t.approve}</span>
            </label>
            <button
              className="primary fullWidth"
              onClick={generateVoice}
              disabled={!voiceApproved || voiceLoading || voiceScript.trim().length < 20}
            >
              <Volume2 size={16} />
              <span>{voiceLoading ? t.speaking : t.speak}</span>
            </button>
            {voiceError && <p className="voiceError">{voiceError}</p>}
            {audioUrl && <audio className="voiceAudio" src={audioUrl} controls />}
          </div>
        </section>
      </section>

      <section className="pipeline">
        <div>
          <Brain size={18} />
          <h2>{t.production}</h2>
          <p>{t.productionCopy}</p>
        </div>
        <button onClick={() => window.open("/api/submission", "_blank")} title="Submission export endpoint expects posted predictions">
          <Download size={16} />
          <span>{t.export}</span>
        </button>
      </section>
    </main>
  );
}

function buildPatientScript(prediction: Prediction, language: Language) {
  const top = prediction.insights.slice(0, 3);
  if (language === "ar") {
    const findings = top.map((item) => `${item.summary_ar} بنسبة تقريبية ${Math.round(item.probability * 100)} بالمئة`).join("، ");
    return `سأشرح نتائج مراجعة الرنين بطريقة مبسطة. هذه أداة مساعدة للطبيب وليست تشخيصا مستقلا. بعد مراجعة الطبيب للصور، أهم النقاط المقترحة هي: ${findings || "لا توجد نتيجة بارزة بعد"}. القرار النهائي والتوصيات الطبية يجب أن تأتي من الطبيب المعالج بعد مراجعة الصور والسياق السريري.`;
  }
  const findings = top.map((item) => `${item.summary} at about ${Math.round(item.probability * 100)} percent confidence`).join("; ");
  return `I will explain the knee MRI review in plain language. This is clinician-reviewed support, not an independent diagnosis. After the radiologist checks the images, the main AI-suggested points to review are: ${findings || "no dominant finding yet"}. The final diagnosis and medical advice must come from the clinician after reviewing the images and clinical history.`;
}

function DiagnosisInsights({ insights, language, copy: t, expanded = false }: { insights: Insight[]; language: Language; copy: typeof copy.en; expanded?: boolean }) {
  const topInsight = insights[0];
  return (
    <div className={`insights ${expanded ? "expanded" : ""}`}>
      <h3>{t.diagnosis}</h3>
      {topInsight ? (
        <div className={`diagnosisHero ${topInsight.severity}`}>
          <span>{t.mostRelevant}</span>
          <strong>{language === "ar" ? topInsight.summary_ar : topInsight.summary}</strong>
          <b>{Math.round(topInsight.probability * 100)}%</b>
        </div>
      ) : (
        <p className="note">{t.noInsight}</p>
      )}
      {insights.slice(0, expanded ? 5 : 3).map((insight) => (
        <article className={`insight ${insight.severity}`} key={insight.label}>
          <div>
            <strong>{insight.label}</strong>
            <span>{Math.round(insight.probability * 100)}%</span>
          </div>
          <p>{language === "ar" ? insight.why_it_matters_ar : insight.why_it_matters}</p>
          <small>{language === "ar" ? insight.next_step_ar : insight.next_step}</small>
        </article>
      ))}
    </div>
  );
}

function Metric({ icon, label, value }: { icon: ReactNode; label: string; value: number | string }) {
  return (
    <div className="metric">
      {icon}
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
