from __future__ import annotations

from pathlib import Path
import re
import sys
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schema import LABELS

DATA = ROOT / "data" / "raw" / "train.csv"
OUT = ROOT / "data" / "processed" / "train_report_weak_labels.csv"


NEGATION = re.compile(
    r"\b("
    r"no|not|without|negative for|intact|normal|unremarkable|absent|"
    r"sin|no hay|ausencia|conservad[ao]s?|normal(?:es)?|"
    r"pas de|aucun|aucune|sans|normal|"
    r"geen|zonder|normaal|"
    r"няма|без|нормал|нет|без признаков"
    r")\b",
    re.I,
)


PATTERNS = {
    "ACL": [
        r"\bacl\b",
        r"anterior cruciate",
        r"ligamento cruzado anterior",
        r"\blca\b",
        r"ligament croise anterieur",
        r"voorste kruisband",
        r"predna kr[aă]stna",
        r"peredn\w+ krestoobrazn",
    ],
    "MCL": [
        r"\bmcl\b",
        r"medial collateral",
        r"ligamento colateral medial",
        r"ligamento colateral interno",
        r"ligament collateral medial",
        r"collateral medial",
    ],
    "Medial Meniscus": [
        r"medial meniscus",
        r"menisco medial",
        r"menisco interno",
        r"menisque medial",
        r"menisque interne",
        r"mediale meniscus",
        r"medialn\w+ menisk",
    ],
    "Lateral Meniscus": [
        r"lateral meniscus",
        r"menisco lateral",
        r"menisque lateral",
        r"laterale meniscus",
        r"lateraln\w+ menisk",
    ],
    "Medial OA": [
        r"medial compartment osteoarthritis",
        r"medial compartment.*(?:chondrosis|chondropathy|cartilage loss|degenerative)",
        r"(?:osteoarthritis|arthrosis|artrosis|osteoartrosis|chondrosis|condropatia|chondropathie).*medial",
        r"femorotibial medial",
        r"compartimento medial.*(?:artrosis|condropatia)",
    ],
    "Lateral OA": [
        r"lateral compartment osteoarthritis",
        r"lateral compartment.*(?:chondrosis|chondropathy|cartilage loss|degenerative)",
        r"(?:osteoarthritis|arthrosis|artrosis|osteoartrosis|chondrosis|condropatia|chondropathie).*lateral",
        r"femorotibial lateral",
        r"compartimento lateral.*(?:artrosis|condropatia)",
    ],
    "PF OA": [
        r"patellofemoral.*(?:osteoarthritis|arthrosis|chondrosis|chondropathy|cartilage|degenerative)",
        r"retropatellar.*(?:chondropathy|chondrosis|cartilage)",
        r"chondromalacia patella",
        r"condromalacia rotuliana",
        r"condropatia.*rotul",
        r"chondropathie.*(?:patella|rotul)",
        r"femoropatellar",
    ],
    "Effusion": [
        r"\beffusion\b",
        r"joint fluid",
        r"derrame",
        r"derrame articular",
        r"epanchement",
        r"ставен излив",
        r"\bizliv\b",
        r"\bvypot\b",
    ],
    "Synovitis": [
        r"synovitis",
        r"synovial thickening",
        r"sinovitis",
        r"synovite",
        r"синовит",
    ],
    "Baker's": [
        r"baker",
        r"popliteal cyst",
        r"quiste popliteo",
        r"kyste poplite",
        r"бекер",
    ],
    "Contusion": [
        r"contusion",
        r"bone bruise",
        r"marrow edema",
        r"bone marrow edema",
        r"edema oseo",
        r"oedeme osseux",
        r"костномозъчен едем",
    ],
    "Fracture": [
        r"fracture",
        r"cortical break",
        r"insufficiency fracture",
        r"fractura",
        r"fracture",
        r"фрактур",
    ],
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.lower()


def local_negated(text: str, start: int) -> bool:
    window = text[max(0, start - 90) : start + 90]
    return bool(NEGATION.search(window))


def score_label(text: str, label: str) -> tuple[int, str]:
    matches = []
    negated = 0
    for pattern in PATTERNS[label]:
        for match in re.finditer(pattern, text, re.I):
            matches.append(match.group(0))
            if local_negated(text, match.start()):
                negated += 1
    if not matches:
        return 0, ""
    if negated >= len(matches):
        return 0, "; ".join(sorted(set(matches))[:4])
    return 1, "; ".join(sorted(set(matches))[:4])


def main() -> None:
    train = pd.read_csv(DATA)
    rows = []
    for _, row in train.iterrows():
        output = row.to_dict()
        source = "gold" if row[LABELS].notna().all() else "weak_report"
        evidence = {}
        text = normalize(str(row.get("Report", "")))
        for label in LABELS:
            if pd.notna(row[label]):
                output[label] = int(row[label])
                evidence[label] = "gold"
                continue
            value, reason = score_label(text, label)
            output[label] = value
            evidence[label] = reason
        output["label_source"] = source
        output["weak_label_evidence"] = " | ".join(
            f"{label}: {evidence[label]}" for label in LABELS if evidence[label]
        )
        rows.append(output)

    frame = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(f"saved {OUT}")
    print("label_source counts")
    print(frame["label_source"].value_counts().to_string())
    print("positive counts")
    print(frame[LABELS].sum().astype(int).to_string())


if __name__ == "__main__":
    main()
