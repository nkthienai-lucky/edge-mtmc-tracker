"""Export Synthehicle MTMC world trajectories, camera boxes, ROIs, and RuleEngine alerts to Rerun .rrd."""

from __future__ import annotations

import argparse
import configparser
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import rerun as rr

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analytics.rules import RuleEngine, load_rule_config
from analytics.state_machine import AlertRecord, RuleObservation
from tracking.mtmc.topology import CameraTopology
from tracking.types import CANONICAL_ID_TO_NAME

_DEFAULT_FPS = 10.0
_TRAIL_MAX_LEN = 30
_RULE_COLORS: dict[str, tuple[int, int, int, int]] = {
    "no_parking": (255, 165, 0, 220),
    "restricted_zone": (255, 60, 60, 220),
    "virtual_fence": (255, 220, 40, 240),
    "sensitive_zone": (190, 90, 255, 220),
    "abandon_zone": (0, 200, 255, 220),
}


def read_seq_fps(seq_dir: Path | str, default_fps: float = _DEFAULT_FPS) -> float:
    """Read native FPS from seqinfo.ini under seq_dir, falling back to default_fps."""
    root = Path(seq_dir)
    candidates: list[Path] = [root / "seqinfo.ini"]
    if root.is_dir():
        candidates.extend(sorted(p / "seqinfo.ini" for p in root.iterdir() if p.is_dir()))

    for ini_path in candidates:
        if not ini_path.is_file():
            continue
        parser = configparser.ConfigParser()
        try:
            parser.read(ini_path, encoding="utf-8")
        except (OSError, configparser.Error):
            continue
        if not parser.has_section("Sequence"):
            continue
        raw_fps = parser["Sequence"].get("framerate")
        if raw_fps is None:
            continue
        try:
            fps = float(raw_fps)
        except ValueError:
            continue
        if math.isfinite(fps) and fps > 0.0:
            return fps
    return float(default_fps)


def _gid_color(gid: int) -> tuple[int, int, int, int]:
    r = (gid * 67 + 70) % 200 + 55
    g = (gid * 131 + 90) % 200 + 55
    b = (gid * 197 + 110) % 200 + 55
    return (r, g, b, 255)


def export_rerun_rrd(
    seq_dir: Path | str,
    rules_config: Path | str,
    out_rrd: Path | str,
    *,
    max_frames: int = 400,
) -> dict[str, Any]:
    """Export world tracks, ROIs, camera boxes, and RuleEngine alerts to a Rerun .rrd file."""
    seq_path = Path(seq_dir)
    gt_path = seq_path / "gt_mtmc.txt"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Missing gt_mtmc.txt at {gt_path}")

    fps = read_seq_fps(seq_path, default_fps=_DEFAULT_FPS)
    rule_cfg = load_rule_config(rules_config)
    engine = RuleEngine(rule_cfg)

    topology_path = seq_path / "topology.yaml"
    topology = CameraTopology.from_yaml(topology_path) if topology_path.is_file() else None

    # Parse gt_mtmc.txt while filtering non-finite world coords and optional frame cap.
    by_frame_cam: dict[int, dict[str, list[tuple[int, tuple[float, float, float, float], tuple[float, float], int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    nonfinite_filtered = 0
    total_rows_read = 0

    for raw_line in gt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        total_rows_read += 1
        cam_id = parts[0]
        try:
            gid = int(float(parts[1]))
            frame_id = int(float(parts[2]))
            x, y, w, h = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            wx, wy = float(parts[7]), float(parts[8])
            cls_id = int(float(parts[9]))
        except ValueError:
            nonfinite_filtered += 1
            continue

        if not all(math.isfinite(v) for v in (x, y, w, h, wx, wy)) or w <= 0.0 or h <= 0.0:
            nonfinite_filtered += 1
            continue
        if max_frames > 0 and frame_id > max_frames:
            continue
        by_frame_cam[frame_id][cam_id].append((gid, (x, y, w, h), (wx, wy), cls_id))

    out_path = Path(out_rrd)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rec = rr.RecordingStream("edge_mtmc_m5")
    rec.save(str(out_path))

    # Static ROIs
    for cam_id, zones in sorted(rule_cfg.cameras.items()):
        for zone in zones:
            if len(zone.vertices) < 2:
                continue
            pts = [[float(px), float(py)] for px, py in zone.vertices]
            if zone.zone_type != "virtual_fence":
                pts = pts + [pts[0]]
            color = _RULE_COLORS.get(zone.zone_type, (200, 200, 200, 200))
            entity = (
                f"world/rois/{cam_id}/{zone.zone_id}"
                if zone.coord_space == "world"
                else f"cameras/{cam_id}/rois/{zone.zone_id}"
            )
            rec.log(
                entity,
                rr.LineStrips2D([pts], colors=[color], labels=[f"{cam_id}:{zone.zone_id}"]),
                static=True,
            )

    # Static camera origins
    if topology is not None:
        for cam_id, calib in sorted(topology.cameras.items()):
            if calib.cam_origin_xyz is not None and len(calib.cam_origin_xyz) >= 2:
                ox, oy = float(calib.cam_origin_xyz[0]), float(calib.cam_origin_xyz[1])
                if math.isfinite(ox) and math.isfinite(oy):
                    rec.log(
                        f"world/cameras/{cam_id}",
                        rr.Points2D([[ox, oy]], radii=[1.2], colors=[(90, 180, 255, 255)], labels=[cam_id]),
                        static=True,
                    )

    trails: dict[int, deque[list[float]]] = defaultdict(lambda: deque(maxlen=_TRAIL_MAX_LEN))
    alerts_emitted: list[AlertRecord] = []
    frames_logged = 0

    for fr in sorted(by_frame_cam):
        frames_logged += 1
        ts_ms = round((fr - 1) * 1000.0 / fps)
        rec.set_time("frame", sequence=fr)
        rec.set_time("sim_time", duration=fr / fps)

        world_positions: list[list[float]] = []
        world_labels: list[str] = []
        world_colors: list[tuple[int, int, int, int]] = []
        seen_world_gids: set[int] = set()

        cam_map = by_frame_cam[fr]
        for cam_id in sorted(cam_map):
            cam_rows = cam_map[cam_id]
            mins: list[list[float]] = []
            sizes: list[list[float]] = []
            box_labels: list[str] = []
            box_colors: list[tuple[int, int, int, int]] = []
            obs_list: list[RuleObservation] = []

            for gid, (x, y, w, h), (wx, wy), cls_id in cam_rows:
                mins.append([x, y])
                sizes.append([w, h])
                box_labels.append(f"G{gid}")
                box_colors.append(_gid_color(gid))

                if gid not in seen_world_gids:
                    seen_world_gids.add(gid)
                    trails[gid].append([wx, wy])
                    world_positions.append([wx, wy])
                    world_labels.append(f"G{gid}")
                    world_colors.append(_gid_color(gid))

                obs_list.append(
                    RuleObservation(
                        global_id=f"G{gid}",
                        cam_id=cam_id,
                        local_id=gid,
                        cls_name=CANONICAL_ID_TO_NAME.get(cls_id, "car"),
                        ts_ms=ts_ms,
                        foot_xy=(x + 0.5 * w, y + h),
                        world_xy=(wx, wy),
                        coord_space="world",
                        bbox_xywh=(x, y, w, h),
                    )
                )

            if mins:
                rec.log(
                    f"cameras/{cam_id}/boxes",
                    rr.Boxes2D(mins=mins, sizes=sizes, labels=box_labels, colors=box_colors),
                )

            emitted = engine.process_observations(cam_id, ts_ms, obs_list)
            for alert in emitted:
                alerts_emitted.append(alert)
                rec.log(
                    f"alerts/{alert.rule_type}",
                    rr.TextLog(
                        f"[{alert.rule_type}] cam={alert.cam_id} zone={alert.zone_id} "
                        f"gid={alert.global_id} dwell={alert.dwell_sec}s id={alert.alert_id}",
                        level="WARN",
                    ),
                )

        if world_positions:
            rec.log(
                "world/tracks",
                rr.Points2D(world_positions, radii=[0.9], colors=world_colors, labels=world_labels),
            )
            trail_strips = [list(trails[gid]) for gid in sorted(seen_world_gids) if len(trails[gid]) >= 2]
            trail_colors = [_gid_color(gid) for gid in sorted(seen_world_gids) if len(trails[gid]) >= 2]
            if trail_strips:
                rec.log(
                    "world/trails",
                    rr.LineStrips2D(trail_strips, radii=[0.25], colors=trail_colors),
                )

    rec.flush()
    rec.disconnect()

    file_size = out_path.stat().st_size
    with out_path.open("rb") as fh:
        header_magic = fh.read(4).decode("ascii", errors="replace")
    return {
        "out_rrd": str(out_path),
        "bytes": file_size,
        "header_magic": header_magic,
        "fps": fps,
        "frames_logged": frames_logged,
        "total_rows_read": total_rows_read,
        "nonfinite_rows_filtered": nonfinite_filtered,
        "alerts_emitted": len(alerts_emitted),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MTMC & RuleEngine results to Rerun .rrd")
    parser.add_argument("--seq-dir", type=Path, required=True)
    parser.add_argument("--rules-config", type=Path, required=True)
    parser.add_argument("--out-rrd", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=400)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = export_rerun_rrd(
        seq_dir=args.seq_dir,
        rules_config=args.rules_config,
        out_rrd=args.out_rrd,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
