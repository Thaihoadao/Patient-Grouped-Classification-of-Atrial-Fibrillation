"""Tai song PPG cua cac ca co nhan nhip trong VitalDB arrhythmia database.

Chay tren may cua ban (can mang):
    pip install vitaldb
    python tai_ppg_vitaldb.py vitaldb-arrhythmia-1.0.0.zip

Script chi giu doan da duoc bac si gan nhan (khoang 20 phut moi ca):
  - PPG  (SNUADC/PLETH)  125 mau/giay, ca doan
  - ECG  (SNUADC/ECG_II) 125 mau/giay, 2 phut dau, de kiem tra PPG va nhan co khop thoi gian
Ket qua nam trong thu muc vitaldb_ppg/ va cac file vitaldb_ppg_phan_1.zip, _2.zip, ...
Neu bi ngat giua chung, chay lai cung lenh: ca nao da tai xong se duoc bo qua.
"""
import argparse
import csv
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

FS = 125                    # samples per second
MARGIN = 10                 # seconds kept before and after the annotated part
ECG_SECONDS = 120
PART_BYTES = 25_000_000     # size of one zip part
TRACKS = ["SNUADC/PLETH", "SNUADC/ECG_II"]
MISSING = -32768


def read_cases(source):
    """(case_id, start, end) from metadata.csv in the PhysioNet zip or its unpacked folder."""
    source = Path(source)
    if source.is_dir():
        found = sorted(source.rglob("metadata.csv"))
        if not found:
            sys.exit(f"Khong thay metadata.csv trong {source}")
        text = found[0].read_text(encoding="utf-8-sig")
    else:
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if n.endswith("metadata.csv")]
            if not names:
                sys.exit(f"Khong thay metadata.csv trong {source}")
            text = z.read(names[0]).decode("utf-8-sig")
    return [(int(r["case_id"]), float(r["analysis_start_time_sec"]), float(r["analysis_end_time_sec"]))
            for r in csv.DictReader(io.StringIO(text))]


def pack(x):
    """Signal as 16-bit integers with offset and scale. Missing samples become MISSING."""
    x = np.asarray(x, dtype=np.float64)
    good = np.isfinite(x)
    if not good.any():
        return np.full(len(x), MISSING, np.int16), 0.0, 1.0
    low, high = x[good].min(), x[good].max()
    scale = (high - low) / 60000 or 1.0
    out = np.full(len(x), MISSING, np.int16)
    out[good] = np.round((x[good] - low) / scale - 30000).astype(np.int16)
    return out, float(low + 30000 * scale), float(scale)


def unpack(values, offset, scale):
    return np.where(values == MISSING, np.nan, values * scale + offset)


def download(case_id, start, end, load_case, tries=3):
    for attempt in range(1, tries + 1):
        try:
            data = load_case(case_id, TRACKS, 1 / FS)
            if data is not None and 0 < len(data) < (end - 1) * FS:
                raise OSError("file tai ve bi thieu phan cuoi")     # the library does not report a cut download
            break
        except Exception as error:                      # network errors come in many types
            if attempt == tries:
                raise
            print(f"   lan {attempt} loi ({error}), thu lai sau {10 * attempt} giay", flush=True)
            time.sleep(10 * attempt)
    if data is None or len(data) == 0:
        return None
    data = np.asarray(data, dtype=np.float64).reshape(len(data), -1)
    first = max(0, int((start - MARGIN) * FS))
    piece = data[first:int((end + MARGIN) * FS) + 1]
    if len(piece) == 0 or piece.shape[1] < 2 or not np.isfinite(piece[:, 0]).any():
        return None
    return first / FS, piece[:, 0], piece[:ECG_SECONDS * FS, 1]


def make_zips(folder):
    for old in folder.parent.glob(f"{folder.name}_phan_*.zip"):
        old.unlink()
    part, size, archive = 0, PART_BYTES + 1, None
    for path in sorted(folder.glob("*.npz")) + sorted(folder.glob("khong_co_ppg.txt")):
        if size + path.stat().st_size > PART_BYTES:
            if archive:
                archive.close()
            part, size = part + 1, 0
            archive = zipfile.ZipFile(folder.parent / f"{folder.name}_phan_{part}.zip", "w", zipfile.ZIP_STORED)
        archive.write(path, path.name)
        size += path.stat().st_size
    if archive:
        archive.close()
    return part


def main():
    parser = argparse.ArgumentParser(description="Tai song PPG cua VitalDB arrhythmia database")
    parser.add_argument("nhan", help="file vitaldb-arrhythmia-1.0.0.zip hoac thu muc da giai nen")
    parser.add_argument("--thu-muc", default="vitaldb_ppg", help="noi luu ket qua")
    parser.add_argument("--so-ca", type=int, default=0, help="chi tai N ca dau de chay thu")
    args = parser.parse_args()
    try:
        from vitaldb import load_case
    except ImportError:
        sys.exit("Chua co thu vien vitaldb. Chay: pip install vitaldb")

    folder = Path(args.thu_muc).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    cases = read_cases(args.nhan)
    if args.so_ca:
        cases = cases[:args.so_ca]
    log = folder / "khong_co_ppg.txt"
    empty = set(log.read_text().split()) if log.exists() else set()
    failed, begin = [], time.time()
    for number, (case_id, start, end) in enumerate(cases, 1):
        target = folder / f"case_{case_id}.npz"
        if target.exists() or str(case_id) in empty:
            continue
        print(f"[{number}/{len(cases)}] ca {case_id}", flush=True)
        try:
            result = download(case_id, start, end, load_case)
        except Exception as error:
            print(f"   khong tai duoc: {error}", flush=True)
            failed.append(case_id)
            if len(failed) >= 5 and not any(folder.glob("*.npz")):
                sys.exit("5 ca dau deu loi. Kiem tra mang (api.vitaldb.net) roi chay lai.")
            continue
        if result is None:
            empty.add(str(case_id))
            log.write_text("\n".join(sorted(empty, key=int)))
            continue
        first, ppg, ecg = result
        (p, p0, ps), (e, e0, es) = pack(ppg), pack(ecg)
        partial = target.with_suffix(".tmp")
        with open(partial, "wb") as f:
            np.savez_compressed(f, ppg=p, ppg_offset=p0, ppg_scale=ps, ecg=e, ecg_offset=e0, ecg_scale=es,
                                start_s=first, fs=FS)
        partial.replace(target)
    done = len(list(folder.glob("*.npz")))
    parts = make_zips(folder)
    print(f"\nXong sau {(time.time() - begin) / 60:.0f} phut: {done} ca co PPG, {len(empty)} ca khong co PPG, "
          f"{len(failed)} ca loi. Da nen thanh {parts} file zip trong {folder.parent}")
    if failed:
        print("Cac ca loi:", *failed, "\nChay lai cung lenh de tai tiep.")


if __name__ == "__main__":
    main()
