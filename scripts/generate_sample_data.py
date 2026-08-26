from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sample"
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
PLANES = ("Axial", "Coronal", "Sagittal")


def uid(seed: int) -> str:
    return f"1.2.826.0.1.3680043.8.498.900000000000000000000000000000{seed:05d}"


def make_pixels(plane: str, study_index: int, slice_index: int) -> np.ndarray:
    y, x = np.mgrid[0:64, 0:64]
    radius = 18 + study_index
    base = np.exp(-(((x - 32) ** 2 + (y - 32) ** 2) / (2 * radius**2)))
    if plane == "Sagittal":
        detail = np.sin((x + slice_index * 4) / 8)
    elif plane == "Coronal":
        detail = np.cos((y + slice_index * 3) / 7)
    else:
        detail = np.sin((x + y + slice_index * 5) / 9)
    pixels = (base * 1800 + detail * 120 + 300).clip(0, 4095)
    return pixels.astype(np.uint16)


def write_dicom(path: Path, study_uid: str, series_uid: str, plane: str, study_index: int, slice_index: int) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = uid(80000 + study_index * 1000 + slice_index)
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = uid(99000)

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = "MR"
    ds.PatientName = "Synthetic^Knee"
    ds.PatientID = f"SAMPLE{study_index:03d}"
    ds.BodyPartExamined = "KNEE"
    ds.SeriesDescription = f"Synthetic {plane} knee sample"
    ds.ImageType = ["ORIGINAL", "PRIMARY", plane.upper()]
    ds.InstanceNumber = slice_index + 1
    ds.ImagePositionPatient = [0, 0, slice_index * 3]
    ds.Rows = 64
    ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.PixelData = make_pixels(plane, study_index, slice_index).tobytes()
    ds.save_as(path)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    studies = [
        {
            "StudyInstanceUID": uid(1),
            "Report": "Synthetic knee MRI shows moderate joint effusion and medial meniscus posterior horn tear. ACL and MCL are intact. No fracture.",
            "ACL": 0,
            "MCL": 0,
            "Medial Meniscus": 1,
            "Lateral Meniscus": 0,
            "Medial OA": 0,
            "Lateral OA": 0,
            "PF OA": 1,
            "Effusion": 1,
            "Synovitis": 0,
            "Baker's": 0,
            "Contusion": 0,
            "Fracture": 0,
        },
        {
            "StudyInstanceUID": uid(2),
            "Report": "Synthetic knee MRI demonstrates ACL sprain pattern with bone contusion and small Baker's cyst. No meniscal tear is identified.",
            "ACL": 1,
            "MCL": 0,
            "Medial Meniscus": 0,
            "Lateral Meniscus": 0,
            "Medial OA": 0,
            "Lateral OA": 0,
            "PF OA": 0,
            "Effusion": 1,
            "Synovitis": 0,
            "Baker's": 1,
            "Contusion": 1,
            "Fracture": 0,
        },
    ]
    pd.DataFrame(studies, columns=["StudyInstanceUID", "Report", *LABELS]).to_csv(DATA_DIR / "train.csv", index=False)

    series_rows = []
    for study_index, study in enumerate(studies, start=1):
        study_uid = study["StudyInstanceUID"]
        for plane_index, plane in enumerate(PLANES, start=1):
            series_uid = uid(study_index * 10 + plane_index)
            series_rows.append(
                {
                    "StudyInstanceUID": study_uid,
                    "SeriesInstanceUID": series_uid,
                    "Fluid_Sensitive": int(plane != "Coronal"),
                    "Fat_Suppression": int(plane == "Sagittal"),
                    "Anatomical_Plane": plane,
                }
            )
            folder = DATA_DIR / "train_series" / study_uid / series_uid
            folder.mkdir(parents=True, exist_ok=True)
            for slice_index in range(3):
                write_dicom(folder / f"slice_{slice_index + 1:03d}.dcm", study_uid, series_uid, plane, study_index, slice_index)
    pd.DataFrame(series_rows).to_csv(DATA_DIR / "train_series.csv", index=False)

    test_uid = uid(101)
    pd.DataFrame([{"StudyInstanceUID": test_uid}]).to_csv(DATA_DIR / "test.csv", index=False)
    test_rows = []
    for plane_index, plane in enumerate(PLANES, start=1):
        series_uid = uid(1010 + plane_index)
        test_rows.append(
            {
                "StudyInstanceUID": test_uid,
                "SeriesInstanceUID": series_uid,
                "Fluid_Sensitive": int(plane != "Coronal"),
                "Fat_Suppression": int(plane == "Sagittal"),
                "Anatomical_Plane": plane,
            }
        )
        folder = DATA_DIR / "test_series" / test_uid / series_uid
        folder.mkdir(parents=True, exist_ok=True)
        for slice_index in range(3):
            write_dicom(folder / f"slice_{slice_index + 1:03d}.dcm", test_uid, series_uid, plane, 3, slice_index)
    pd.DataFrame(test_rows).to_csv(DATA_DIR / "test_series.csv", index=False)

    sample_rows = [{"row_id": f"{test_uid}_{label}", "prediction": 0.5} for label in LABELS]
    pd.DataFrame(sample_rows).to_csv(DATA_DIR / "sample_submission.csv", index=False)


if __name__ == "__main__":
    main()
