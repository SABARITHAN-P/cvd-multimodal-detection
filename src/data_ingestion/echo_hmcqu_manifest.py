"""
HMC-QU Patient-Level Manifest Builder (inventory only)
======================================================
Read-only audit tooling for the HMC-QU echocardiography dataset. It builds:

    patient_manifest.csv       exactly one row per patient ID
    video_inventory.csv        one row per video (hashes, properties, derived label)
    label_disagreements.csv    patients whose A4C and A2C video-level labels differ
    near_duplicate_candidates.csv  non-identical pairs with very similar 32x32 frame signatures
    duplicate_groups.csv       one row per video in any duplicate group
    label_rule_check.json      independent verification of the video-level label rule

It performs NO preprocessing, resizing, normalisation, frame export, splitting
or modelling. Videos are decoded only to (a) verify readability / frame count
and (b) hash the decoded pixel content for duplicate detection. No dataset
file is modified, and the source spreadsheets are never rewritten.

No label decision beyond the documented video-level rule is made here: the
patient-level label is deliberately NOT produced.
"""

import argparse
import hashlib
import json
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = REPO_ROOT / "datasets" / "HMC-QU Dataset-Kaggle v1.0" / "HMC-QU Dataset-Kaggle v1.0"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "reports" / "echo_hmcqu"

VIEW_DIRS = {
    "A4C": ("A4C", Path("HMC-QU") / "A4C"),
    "A2C": ("A2C", Path("HMC-QU") / "A2C"),
    "A2C_TAU": ("A2C", Path("HMC-QU-TAU") / "2CH_Extension"),
}
SEGMENT_COLUMNS = ["B", "C", "D", "E", "F", "G"]
SEGMENT_NAMES = {"A4C": ["SEG3", "SEG9", "SEG14", "SEG16", "SEG12", "SEG6"],
                 "A2C": ["SEG4", "SEG10", "SEG15", "SEG13", "SEG7", "SEG1"]}
VALID_SEGMENT_VALUES = {"MI", "non-MI"}
NAME_PATTERN = re.compile(r"^ES(\d+)(\s*)([Nn])?_(4CH|CH2|2CH)_(\d+)$")
# Empirical gap on the real data: the closest non-identical pair correlates 0.970, the next 0.905
# (99.9th percentile of all pairs: 0.862), so 0.95 flags candidates for review without noise.
NEAR_DUP_CORRELATION = 0.95
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


# ----------------------------------------------------------------------------
# Spreadsheet reader (stdlib only; the source .xlsx is opened read-only)
# ----------------------------------------------------------------------------
def read_xlsx_rows(path: Path) -> List[Tuple[int, Dict[str, Optional[str]]]]:
    """Returns [(row_number, {column_letter: text})] for the first worksheet."""
    with zipfile.ZipFile(path) as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{_NS}row"):
        cells: Dict[str, Optional[str]] = {}
        for c in row.findall(f"{_NS}c"):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            v = c.find(f"{_NS}v")
            if c.get("t") == "s" and v is not None:
                cells[col] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                cells[col] = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
            else:
                cells[col] = v.text if v is not None else None
        rows.append((int(row.get("r")), cells))
    return rows


def parse_video_name(stem: str) -> Dict[str, object]:
    """Splits a video stem into its encoded parts; raises on unexpected patterns."""
    m = NAME_PATTERN.match(stem)
    if not m:
        raise FeatureExtractionError(f"Unrecognised HMC-QU video name: {stem!r}")
    digits, space, flag, token, k = m.groups()
    return {
        "patient_id": f"ES{int(digits):06d}",
        "patient_number": int(digits),
        "name_has_space": bool(space),
        "filename_flag": flag or "",
        "view_token": token,
        "clip_suffix": int(k),
    }


def read_label_sheet(path: Path, view: str) -> Dict[str, Dict[str, object]]:
    """Reads one label sheet into {video_stem: fields}; drops the footnote row, strips '*'."""
    out: Dict[str, Dict[str, object]] = {}
    for row_no, cells in read_xlsx_rows(path):
        name = (cells.get("A") or "").strip()
        if row_no < 3 or not name or name.startswith("* indicates"):
            continue
        stem = name.rstrip("*").strip()
        segments = [cells.get(c) for c in SEGMENT_COLUMNS]
        out[stem] = {
            "sheet_name": name,
            "tau_marker": name.endswith("*"),
            "segments": segments,
            "cycle_start": int(cells["H"]) if cells.get("H") else None,
            "cycle_end": int(cells["I"]) if cells.get("I") else None,
            "sheet_row": row_no,
        }
    return out


# ----------------------------------------------------------------------------
# Video reading
# ----------------------------------------------------------------------------
def parse_avi_header(path: Path) -> Dict[str, object]:
    """Reads container/codec fields from the AVI header (no decoding)."""
    with open(path, "rb") as f:
        head = f.read(4096)
    info: Dict[str, object] = {}
    i = head.find(b"avih")
    if i > 0:
        us, _, _, _, total, _, _, _, w, h = struct.unpack("<IIIIIIIIII", head[i + 8:i + 48])
        info.update(header_frames=total, header_width=w, header_height=h,
                    header_fps=round(1e6 / us, 3) if us else None)
    i = head.find(b"strf")
    if i > 0:
        _, _, _, _, bits, comp = struct.unpack("<IiiHH4s", head[i + 8:i + 28])
        info["bit_depth"] = bits
        info["codec"] = "RGB(uncompressed)" if comp == b"\x00\x00\x00\x00" else comp.decode("latin1")
    return info


def hash_and_signatures(path: Path) -> Dict[str, object]:
    """
    Decodes a video once to obtain: decoded frame count, an MD5 over the decoded
    pixel content (detects identical content even when bytes differ), and two
    tiny 32x32 grayscale signatures (first frame, mean frame) used ONLY to flag
    near-duplicates. No frame is written to disk.
    """
    try:
        import cv2
    except ImportError as exc:
        raise FeatureExtractionError("opencv-python is required for duplicate checking (see requirements.txt)") from exc
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"readable": False}
    md5, n = hashlib.md5(), 0
    first, acc = None, None
    shape = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        shape = frame.shape
        md5.update(frame.tobytes())
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)
        first = small if first is None else first
        acc = small if acc is None else acc + small
    cap.release()
    return {"readable": n > 0, "decoded_frames": n, "width": shape[1] if shape else None,
            "height": shape[0] if shape else None, "content_md5": md5.hexdigest(),
            "sig_first": first.ravel() if first is not None else None,
            "sig_mean": (acc / n).ravel() if n else None}


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Label rule verification
# ----------------------------------------------------------------------------
def video_label_documented_rule(segments: List[Optional[str]]) -> str:
    """
    Documented rule (COMPARE.m: encode non-MI=1, MI=2; the recording is 'normal'
    iff the six codes sum to 6, i.e. all six are non-MI; otherwise MI).
    """
    if any(s not in VALID_SEGMENT_VALUES for s in segments):
        raise FeatureExtractionError(f"Invalid/missing segment label(s): {segments}")
    codes = [1 if s == "non-MI" else 2 for s in segments]
    return "non-MI" if sum(codes) == 6 else "MI"


# ----------------------------------------------------------------------------
# Duplicate detection
# ----------------------------------------------------------------------------
class _UnionFind:
    def __init__(self, items: List[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def assign_duplicate_groups(videos: List[Dict[str, object]]) -> None:
    """Groups videos sharing a file MD5 or a decoded-content MD5 (exact duplicates only)."""
    uf = _UnionFind([v["video_id"] for v in videos])
    for key in ("file_md5", "content_md5"):
        seen: Dict[str, str] = {}
        for v in videos:
            if v[key] in seen:
                uf.union(v["video_id"], seen[v[key]])
            else:
                seen[v[key]] = v["video_id"]
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for v in videos:
        groups[uf.find(v["video_id"])].append(v)
    dup_sets = [m for m in groups.values() if len(m) > 1]
    dup_sets.sort(key=lambda m: min(x["video_id"] for x in m))
    for n, members in enumerate(dup_sets, start=1):
        same_bytes = len({m["file_md5"] for m in members}) == 1
        for v in members:
            v["dup_group_id"] = f"DUP{n:02d}"
            v["dup_match"] = "identical_file_bytes" if same_bytes else "identical_decoded_frames_only"
    for v in videos:
        v.setdefault("dup_group_id", "")
        v.setdefault("dup_match", "")


def near_duplicate_pairs(videos: List[Dict[str, object]], sigs: Dict[str, Dict[str, np.ndarray]]) -> List[Dict[str, object]]:
    """Pairs NOT already exact duplicates whose 32x32 first-frame or mean-frame signature correlates >= threshold."""
    ids = [v["video_id"] for v in videos]
    exact = {v["video_id"]: v["dup_group_id"] for v in videos}
    out = []
    for kind in ("sig_first", "sig_mean"):
        M = np.stack([sigs[i][kind] for i in ids])
        M = M - M.mean(1, keepdims=True)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        C = M @ M.T
        for a, b in zip(*np.where(np.triu(C >= NEAR_DUP_CORRELATION, k=1))):
            if exact[ids[a]] and exact[ids[a]] == exact[ids[b]]:
                continue
            out.append({"video_a": ids[a], "video_b": ids[b], "signature": kind, "correlation": round(float(C[a, b]), 4)})
    return out


# ----------------------------------------------------------------------------
# Main build
# ----------------------------------------------------------------------------
def _view_columns(prefix: str, v: Optional[Dict[str, object]]) -> Dict[str, object]:
    names = SEGMENT_NAMES["A4C" if prefix == "a4c" else "A2C"]
    d: Dict[str, object] = {f"{prefix}_available": v is not None}
    keys = ["video_id", "path", "video_label", "cycle_start", "cycle_end", "decoded_frames", "header_fps",
            "width", "height", "codec", "bit_depth", "view_token", "filename_flag", "name_has_space", "file_md5",
            "dup_group_id"]
    for k in keys:
        d[f"{prefix}_{k}"] = v.get(k, "") if v else ""
    for i, n in enumerate(names):
        d[f"{prefix}_{n}"] = v["segments"][i] if v else ""
    d[f"{prefix}_mask_available"] = bool(v and v.get("mask_available"))
    d[f"{prefix}_tau_extension"] = bool(v and v["source_folder"] == "A2C_TAU")
    return d


def build(dataset_root: Path = DEFAULT_DATASET_ROOT, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sheets = {"A4C": read_label_sheet(dataset_root / "A4C.xlsx", "A4C"),
              "A2C": read_label_sheet(dataset_root / "A2C.xlsx", "A2C")}
    mask_stems = {p.name[len("Mask_"):-len(".mat")]
                  for p in (dataset_root / "LV Ground-truth Segmentation Masks").glob("Mask_*.mat")}

    videos: List[Dict[str, object]] = []
    sigs: Dict[str, Dict[str, np.ndarray]] = {}
    for folder_key, (view, rel) in VIEW_DIRS.items():
        for path in sorted((dataset_root / rel).glob("*.avi")):
            stem = path.stem
            sheet = sheets[view].get(stem)
            rec: Dict[str, object] = {
                "video_id": stem, "view": view, "source_folder": folder_key,
                "path": path.relative_to(REPO_ROOT).as_posix(), "bytes": path.stat().st_size,
                **parse_video_name(stem), "in_label_sheet": sheet is not None,
                "tau_marker": bool(sheet and sheet["tau_marker"]),
                "file_md5": file_md5(path), **parse_avi_header(path),
            }
            dec = hash_and_signatures(path)
            sigs[stem] = {"sig_first": dec.pop("sig_first"), "sig_mean": dec.pop("sig_mean")}
            rec.update(dec)
            if sheet:
                rec.update(segments=sheet["segments"], cycle_start=sheet["cycle_start"],
                           cycle_end=sheet["cycle_end"], sheet_row=sheet["sheet_row"],
                           video_label=video_label_documented_rule(sheet["segments"]),
                           mask_available=(view == "A4C" and stem in mask_stems))
            videos.append(rec)
    assign_duplicate_groups(videos)
    near = near_duplicate_pairs(videos, sigs)

    # -- label rule verification -------------------------------------------
    check: Dict[str, object] = {
        "rule": "video is non-MI iff all six segment labels are non-MI, else MI (COMPARE.m: sum(codes)==6 => normal)"}
    for view in ("A4C", "A2C"):
        rows = [v for v in videos if v["view"] == view]
        counts = Counter(v["video_label"] for v in rows)
        any_mi = Counter("MI" if "MI" in v["segments"] else "non-MI" for v in rows)
        check[view] = {
            "videos": len(rows),
            "segment_value_counts": dict(Counter(s for v in rows for s in v["segments"])),
            "video_label_counts": dict(counts),
            "comparecm_rule_equals_any_mi_rule_per_video": all(
                v["video_label"] == ("MI" if "MI" in v["segments"] else "non-MI") for v in rows),
            "videos_without_sheet_row": sum(not v["in_label_sheet"] for v in rows)}
    expected = {"A4C": {"MI": 93, "non-MI": 69}, "A2C": {"MI": 80, "non-MI": 80}}
    check["readme_expectation"] = expected
    check["matches_readme"] = {vw: {k: check[vw]["video_label_counts"].get(k) == expected[vw][k]
                                    for k in ("MI", "non-MI")} for vw in expected}
    check["labels_mat_shipped_with_dataset"] = (dataset_root / "labels.mat").exists()

    # -- patient manifest (one row per patient) ----------------------------
    per_patient: Dict[str, Dict[str, Dict[str, object]]] = defaultdict(dict)
    for v in videos:
        if v["view"] in per_patient[v["patient_id"]]:
            raise FeatureExtractionError(f"Patient {v['patient_id']} has more than one {v['view']} video")
        per_patient[v["patient_id"]][v["view"]] = v
    by_group: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for v in videos:
        if v["dup_group_id"]:
            by_group[v["dup_group_id"]].append(v)

    rows = []
    for pid in sorted(per_patient):
        a4, a2 = per_patient[pid].get("A4C"), per_patient[pid].get("A2C")
        present = [v for v in (a4, a2) if v]
        flags = {v["filename_flag"] for v in present}
        r: Dict[str, object] = {"patient_id": pid, "patient_number": present[0]["patient_number"]}
        r.update(_view_columns("a4c", a4))
        r.update(_view_columns("a2c", a2))
        if a4 and a2:
            r["label_agreement"] = "AGREE" if a4["video_label"] == a2["video_label"] else "DISAGREE"
        else:
            r["label_agreement"] = "A2C_MISSING" if a4 else "A4C_MISSING"
        r["filename_flag"] = "/".join(sorted(f for f in flags if f)) or "none"
        r["filename_flag_consistent_across_views"] = len(flags) == 1  # exact-case comparison (N vs n differ)
        r["view_name_variant_a2c"] = a2["view_token"] if a2 else ""
        r["name_has_space_a4c"] = a4["name_has_space"] if a4 else ""
        r["dup_group_ids"] = ";".join(sorted({v["dup_group_id"] for v in present if v["dup_group_id"]}))
        status = []
        for v in present:
            others = [o for o in by_group.get(v["dup_group_id"], []) if o["video_id"] != v["video_id"]]
            if any(o["patient_id"] != v["patient_id"] for o in others):
                status.append(f"{v['view']}:same_content_as_other_patient")
            if any(o["patient_id"] == v["patient_id"] for o in others):
                status.append(f"{v['view']}:same_content_as_own_other_view")
        r["duplicate_status"] = ";".join(status) if status else "none"
        q = []
        if not a2:
            q.append("MISSING_A2C")
        if r["label_agreement"] == "DISAGREE":
            q.append("VIEW_LABEL_DISAGREE")
        if status:
            q.append("DUPLICATE_CONTENT")
        for v in present:
            if (v["width"], v["height"]) not in {(636, 422), (636, 434)}:
                q.append(f"{v['view']}_NONSTANDARD_RESOLUTION")
            if v["header_fps"] != 30.0:
                q.append(f"{v['view']}_NONSTANDARD_FPS")
            if v["codec"] != "RGB(uncompressed)":
                q.append(f"{v['view']}_NONSTANDARD_CODEC")
            if v["header_frames"] != v["decoded_frames"]:
                q.append(f"{v['view']}_FRAMECOUNT_MISMATCH")
        if a4 and not a4.get("mask_available"):
            q.append("A4C_NO_MASK")
        if a2 and a2["source_folder"] == "A2C_TAU":
            q.append("A2C_TAU_EXTENSION")
        if not r["filename_flag_consistent_across_views"]:
            q.append("FLAG_INCONSISTENT_ACROSS_VIEWS")
        r["quality_flags"] = ";".join(q)
        rows.append(r)
    manifest = pd.DataFrame(rows)

    # -- disagreement table -------------------------------------------------
    dis = manifest[manifest["label_agreement"] == "DISAGREE"].copy()
    seg4, seg2 = SEGMENT_NAMES["A4C"], SEGMENT_NAMES["A2C"]
    dis["a4c_segment_labels"] = dis.apply(lambda r: ";".join(f"{n}={r['a4c_' + n]}" for n in seg4), axis=1)
    dis["a2c_segment_labels"] = dis.apply(lambda r: ";".join(f"{n}={r['a2c_' + n]}" for n in seg2), axis=1)
    dis["a4c_mi_segments"] = dis.apply(lambda r: sum(r["a4c_" + n] == "MI" for n in seg4), axis=1)
    dis["a2c_mi_segments"] = dis.apply(lambda r: sum(r["a2c_" + n] == "MI" for n in seg2), axis=1)
    dis = dis[["patient_id", "a4c_video_label", "a2c_video_label", "a4c_segment_labels", "a2c_segment_labels",
               "a4c_mi_segments", "a2c_mi_segments", "filename_flag", "a2c_tau_extension", "view_name_variant_a2c",
               "duplicate_status", "dup_group_ids", "quality_flags"]]

    # -- duplicate table ------------------------------------------------------
    dup_rows = [{"duplicate_group_id": v["dup_group_id"], "patient_id": v["patient_id"], "view": v["view"],
                 "video_id": v["video_id"], "path": v["path"], "file_md5": v["file_md5"],
                 "content_md5": v["content_md5"], "match_type": v["dup_match"], "bytes": v["bytes"],
                 "width": v["width"], "height": v["height"], "header_fps": v["header_fps"],
                 "decoded_frames": v["decoded_frames"], "bit_depth": v["bit_depth"], "codec": v["codec"],
                 "filename_flag": v["filename_flag"], "video_label": v["video_label"],
                 "segments": ";".join(v["segments"]), "cycle_start": v["cycle_start"], "cycle_end": v["cycle_end"]}
                for v in videos if v["dup_group_id"]]
    dups = pd.DataFrame(dup_rows).sort_values(["duplicate_group_id", "view", "patient_id"])
    dups["labels_in_group"] = dups.groupby("duplicate_group_id")["video_label"].transform(
        lambda s: "AGREE" if s.nunique() == 1 else "CONFLICT")
    dups["segments_in_group"] = dups.groupby("duplicate_group_id")["segments"].transform(
        lambda s: "IDENTICAL" if s.nunique() == 1 else "DIFFER")

    # -- write (outputs only; dataset untouched) -----------------------------
    manifest.to_csv(output_dir / "patient_manifest.csv", index=False)
    pd.DataFrame([{k: (";".join(v[k]) if k == "segments" else v[k]) for k in v} for v in videos]).to_csv(
        output_dir / "video_inventory.csv", index=False)
    dis.to_csv(output_dir / "label_disagreements.csv", index=False)
    dups.to_csv(output_dir / "duplicate_groups.csv", index=False)
    pd.DataFrame(near, columns=["video_a", "video_b", "signature", "correlation"]).to_csv(
        output_dir / "near_duplicate_candidates.csv", index=False)
    check.update(patients=len(manifest), videos=len(videos), disagreements=len(dis),
                 duplicate_groups=int(dups["duplicate_group_id"].nunique()), near_duplicate_candidate_pairs=len(near))
    (output_dir / "label_rule_check.json").write_text(json.dumps(check, indent=2, default=str), encoding="utf-8")
    return check


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the HMC-QU patient-level manifest (read-only inventory).")
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = ap.parse_args()
    print(json.dumps(build(args.dataset_root, args.output_dir), indent=2, default=str))


if __name__ == "__main__":
    main()
