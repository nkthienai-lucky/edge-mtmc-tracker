"""Download, extract, and normalize VisDrone2019-MOT sequences into TrackEval layout."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import yaml

from eval.class_mapping import convert_visdrone_gt_lines

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
_DEFAULT_DATASET_CONFIG = Path("configs/datasets/visdrone_mot_val.yaml")


def _resolve_raw_root(raw_dir: Path) -> Path:
    """Locate the directory containing ``sequences/`` and ``annotations/``."""
    if (raw_dir / "sequences").is_dir() and (raw_dir / "annotations").is_dir():
        return raw_dir

    subdirs = [p for p in sorted(raw_dir.iterdir()) if p.is_dir()]
    for subdir in subdirs:
        if (subdir / "sequences").is_dir() and (subdir / "annotations").is_dir():
            return subdir

    raise FileNotFoundError(
        f"Expected 'sequences/' and 'annotations/' inside {raw_dir} (or a direct subdirectory)."
    )


def _list_sequence_frames(seq_dir: Path) -> list[Path]:
    """Return sorted frame paths and validate non-empty contiguous 1-based numbering."""
    frames = sorted(
        (p for p in seq_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS),
        key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
    )
    if not frames:
        raise ValueError(f"No image frames found in {seq_dir}")

    if all(p.stem.isdigit() for p in frames):
        indices = [int(p.stem) for p in frames]
        if indices != list(range(1, len(frames) + 1)):
            raise ValueError(
                f"Expected contiguous 1-based frame indices 1..{len(frames)} in {seq_dir}, "
                f"got {indices[:5]}...{indices[-3:]}"
            )
    return frames


def _prepare_single_sequence(
    raw_root: Path,
    out_dir: Path,
    seq_name: str,
    frame_rate: int,
) -> Path:
    """Normalize one VisDrone sequence to ``<out_dir>/<seq>/{img1,gt/gt.txt,seqinfo.ini}``."""
    src_seq_dir = raw_root / "sequences" / seq_name
    src_ann_file = raw_root / "annotations" / f"{seq_name}.txt"
    if not src_seq_dir.is_dir():
        raise FileNotFoundError(f"Missing VisDrone sequence directory: {src_seq_dir}")
    if not src_ann_file.is_file():
        raise FileNotFoundError(f"Missing VisDrone annotation file: {src_ann_file}")

    frames = _list_sequence_frames(src_seq_dir)
    first_image = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first_image is None or first_image.size == 0:
        raise ValueError(f"Failed to decode first frame image: {frames[0]}")
    im_height, im_width = first_image.shape[:2]

    dst_seq_dir = out_dir / seq_name
    dst_img_dir = dst_seq_dir / "img1"
    dst_gt_dir = dst_seq_dir / "gt"
    if dst_img_dir.exists():
        shutil.rmtree(dst_img_dir)
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_gt_dir.mkdir(parents=True, exist_ok=True)

    for frame_path in frames:
        shutil.copy2(frame_path, dst_img_dir / frame_path.name)

    raw_lines = src_ann_file.read_text(encoding="utf-8").splitlines()
    converted_lines = convert_visdrone_gt_lines(raw_lines)
    gt_text = "\n".join(converted_lines) + ("\n" if converted_lines else "")
    (dst_gt_dir / "gt.txt").write_text(gt_text, encoding="utf-8")

    im_ext = frames[0].suffix
    seqinfo_content = (
        "[Sequence]\n"
        f"name={seq_name}\n"
        "imDir=img1\n"
        f"frameRate={int(frame_rate)}\n"
        f"seqLength={len(frames)}\n"
        f"imWidth={int(im_width)}\n"
        f"imHeight={int(im_height)}\n"
        f"imExt={im_ext}\n"
    )
    (dst_seq_dir / "seqinfo.ini").write_text(seqinfo_content, encoding="utf-8")
    return dst_seq_dir


def prepare_visdrone_mot(
    raw_dir: Path | str,
    out_dir: Path | str,
    expected_sequences: Sequence[str] | None = None,
    frame_rate: int = 30,
) -> list[Path]:
    """Prepare VisDrone2019-MOT sequences into ``VisDroneMot2DBox`` directory layout."""
    raw_root = _resolve_raw_root(Path(raw_dir))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if expected_sequences is not None:
        seq_names = list(expected_sequences)
    else:
        seq_names = sorted(p.name for p in (raw_root / "sequences").iterdir() if p.is_dir())

    if not seq_names:
        raise ValueError(f"No sequences found to prepare in {raw_root / 'sequences'}")

    return [
        _prepare_single_sequence(raw_root, out_path, seq_name, frame_rate=frame_rate)
        for seq_name in seq_names
    ]


def extract_visdrone_zip(zip_path: Path | str, extract_dir: Path | str) -> Path:
    """Safely extract a VisDrone zip archive and return the resolved raw dataset root."""
    archive_path = Path(zip_path)
    target_dir = Path(extract_dir)
    if not archive_path.is_file():
        raise FileNotFoundError(f"VisDrone archive not found: {archive_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_dest = (resolved_target / member.filename).resolve()
            if not member_dest.is_relative_to(resolved_target):
                raise ValueError(f"Unsafe zip member path outside target dir: {member.filename}")
        zf.extractall(resolved_target)

    return _resolve_raw_root(resolved_target)


def download_visdrone_archive(
    dest_zip: Path | str,
    gdrive_id: str | None = None,
    hf_mirror_url: str | None = None,
    official_repo_url: str | None = None,
) -> Path:
    """Download ``VisDrone2019-MOT-val.zip`` via ``gdown`` or HuggingFace mirror fallback."""
    dest_path = Path(dest_zip)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(f"{dest_path}.part")

    errors: list[str] = []
    if gdrive_id:
        try:
            import gdown

            part_path.unlink(missing_ok=True)
            downloaded = gdown.download(id=gdrive_id, output=str(part_path), quiet=False)
            if downloaded and part_path.is_file() and zipfile.is_zipfile(part_path):
                os.replace(part_path, dest_path)
                return dest_path
            errors.append("gdown returned an empty or non-zip file.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"gdown failed: {exc}")
        finally:
            part_path.unlink(missing_ok=True)

    if hf_mirror_url:
        mirror_zip_url = (
            hf_mirror_url
            if hf_mirror_url.endswith(".zip")
            else f"{hf_mirror_url.rstrip('/')}/resolve/main/{dest_path.name}"
        )
        try:
            import httpx

            part_path.unlink(missing_ok=True)
            with httpx.stream("GET", mirror_zip_url, follow_redirects=True, timeout=60.0) as resp:
                resp.raise_for_status()
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            if part_path.is_file() and zipfile.is_zipfile(part_path):
                os.replace(part_path, dest_path)
                return dest_path
            errors.append(f"Downloaded file from {mirror_zip_url} is not a valid zip.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"HuggingFace mirror download failed ({mirror_zip_url}): {exc}")
        finally:
            part_path.unlink(missing_ok=True)

    repo_hint = official_repo_url or "https://github.com/VisDrone/VisDrone-Dataset"
    mirror_hint = hf_mirror_url or "https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT"
    detail = "; ".join(errors) if errors else "No gdrive_id or hf_mirror_url configured."
    raise RuntimeError(
        f"Unable to automatically download {dest_path.name} ({detail}). "
        f"Download the archive manually from Task 4 of {repo_hint} or {mirror_hint}, "
        "then pass --source-zip <path/to/VisDrone2019-MOT-val.zip> or --source-dir <extracted_dir>."
    )


def _load_dataset_config(config_path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for VisDrone2019-MOT dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare VisDrone2019-MOT for TrackEval.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_DATASET_CONFIG,
        help="Dataset YAML config path.",
    )
    parser.add_argument("--source-dir", type=Path, default=None, help="Extracted raw VisDrone dir.")
    parser.add_argument("--source-zip", type=Path, default=None, help="Local VisDrone zip archive.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Attempt automatic download via gdrive_id or HuggingFace mirror.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output prepared dataset directory (overrides config prepared_dir).",
    )
    parser.add_argument(
        "--gdrive-id",
        type=str,
        default=None,
        help="Optional Google Drive file ID override for --download.",
    )
    args = parser.parse_args(argv)

    cfg = _load_dataset_config(args.config)
    out_dir = args.out_dir if args.out_dir is not None else Path(cfg["prepared_dir"])
    expected_sequences = cfg.get("sequences")
    frame_rate = int(cfg.get("frame_rate", 30))

    raw_dir: Path
    if args.source_dir is not None:
        raw_dir = args.source_dir
    elif args.source_zip is not None:
        extract_dir = out_dir.parent / "_raw_extracted"
        raw_dir = extract_visdrone_zip(args.source_zip, extract_dir)
    elif args.download:
        archive_name = str(cfg.get("raw_archive_name", "VisDrone2019-MOT-val.zip"))
        raw_zip = out_dir.parent / "_downloads" / archive_name
        gdrive_id = args.gdrive_id or cfg.get("gdrive_id") or None
        download_visdrone_archive(
            raw_zip,
            gdrive_id=gdrive_id,
            hf_mirror_url=cfg.get("hf_mirror_url"),
            official_repo_url=cfg.get("official_repo_url"),
        )
        raw_dir = extract_visdrone_zip(raw_zip, out_dir.parent / "_raw_extracted")
    else:
        raise SystemExit(
            "Provide one of --source-dir, --source-zip, or --download."
        )

    prepared = prepare_visdrone_mot(
        raw_dir=raw_dir,
        out_dir=out_dir,
        expected_sequences=expected_sequences,
        frame_rate=frame_rate,
    )
    print(f"Prepared {len(prepared)} VisDrone sequences under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
