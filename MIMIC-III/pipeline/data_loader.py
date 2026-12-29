"""Discover source records and read PPG without losing patient provenance."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from pipeline.config import ARCHIVE_DIR, FS_HZ


@dataclass(frozen=True)
class Record:
    data_path: Path
    metadata_path: Path
    patient_id: str
    record_id: str
    target: int
    sampling_rate_hz: float


def discover_records(archive_dir: Path = ARCHIVE_DIR) -> list[Record]:
    records = []
    for folder, target in (("non-af", 0), ("af", 1)):
        directory = archive_dir / folder
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing class folder: {directory}")
        for data_path in sorted(directory.glob("*_data.csv")):
            record_id = data_path.name.removesuffix("_data.csv")
            metadata_path = data_path.with_name(f"{record_id}_fix.txt")
            if not metadata_path.exists():
                raise FileNotFoundError(f"Missing source metadata: {metadata_path}")
            text = metadata_path.read_text(encoding="utf-8", errors="replace")
            subject = re.search(r"Original Subject ID:\s*(\S+)", text)
            rate = re.search(r"Sampling frequency:\s*([\d.]+)\s*Hz", text)
            records.append(Record(
                data_path, metadata_path,
                subject.group(1) if subject else record_id,
                record_id, target,
                float(rate.group(1)) if rate else FS_HZ,
            ))
    if not records:
        raise FileNotFoundError(f"No *_data.csv files found under {archive_dir}")
    rates = {record.sampling_rate_hz for record in records}
    if len(rates) != 1 or not np.isclose(next(iter(rates)), FS_HZ):
        raise ValueError(f"Expected all records at {FS_HZ:g} Hz; found {sorted(rates)}")
    return records


def cohort_frame(records: list[Record]) -> pd.DataFrame:
    return pd.DataFrame([{
        "patient_id": r.patient_id, "record_id": r.record_id,
        "class": "AF" if r.target else "Non-AF", "target": r.target,
        "sampling_rate_hz": r.sampling_rate_hz,
    } for r in records])


def read_signal(data_path: Path, channel: str = "ppg") -> tuple[np.ndarray, np.ndarray]:
    """Return one channel with gaps linearly interpolated, and the gap mask.

    Interpolation is done over the whole recording, before segmentation.
    ``copy=True`` is required: pandas >= 3 otherwise returns a read-only view.
    """
    columns = pd.read_csv(data_path, nrows=0).columns
    column = next((c for c in columns if c.strip().lower() == channel), None)
    if column is None:
        raise ValueError(f"No {channel} column found in {data_path}")
    values = pd.to_numeric(
        pd.read_csv(data_path, usecols=[column])[column], errors="coerce",
    ).to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    missing = np.isnan(values)
    if missing.all():
        raise ValueError(f"No finite {channel} samples in {data_path}")
    if missing.any():
        positions = np.arange(values.size)
        values[missing] = np.interp(
            positions[missing], positions[~missing], values[~missing]
        )
    return values, missing


def read_ppg(data_path: Path) -> np.ndarray:
    return read_signal(data_path, "ppg")[0]
