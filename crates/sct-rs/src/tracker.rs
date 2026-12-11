//! Stateful single-camera C-BIoU + NSA Kalman tracker core (`RustSCTCore`).

use crate::cbiou::{self, compute_iou_matrix, linear_match, validate_size_ratio_max};
use crate::kalman::{
    mean_to_bbox_xywh_and_foot, mean_to_xyxy, warp_kalman_state, KalmanConfig, KalmanEngine,
    IDENTITY_WARP_ATOL, MIN_WARP_DET,
};

pub const NUM_CANONICAL_CLASSES: usize = 6;
pub const CANONICAL_NAMES: [&str; NUM_CANONICAL_CLASSES] =
    ["person", "bicycle", "car", "truck", "bus", "motorcycle"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackLifecycle {
    Tentative,
    Tracked,
    Lost,
}

#[derive(Debug, Clone)]
pub struct TrackerConfig {
    pub conf_low: f64,
    pub track_activation_threshold: f64,
    pub high_conf_det_threshold: f64,
    pub minimum_consecutive_frames: usize,
    pub frame_rate: f64,
    pub lost_track_buffer: Option<usize>,
    pub buffer_seconds: Option<f64>,
    pub cbiou_beta1: f64,
    pub cbiou_beta2: f64,
    pub size_ratio_max: Option<f64>,
    pub stage1_iou_threshold: f64,
    pub stage2_iou_threshold: f64,
    pub stage3_iou_threshold: f64,
    pub tentative_iou_threshold: f64,
    pub occlusion_iou_threshold: f64,
    pub kalman: KalmanConfig,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            conf_low: 0.15,
            track_activation_threshold: 0.55,
            high_conf_det_threshold: 0.55,
            minimum_consecutive_frames: 3,
            frame_rate: 30.0,
            lost_track_buffer: None,
            buffer_seconds: None,
            cbiou_beta1: 0.50,
            cbiou_beta2: 0.85,
            size_ratio_max: Some(2.5),
            stage1_iou_threshold: 0.20,
            stage2_iou_threshold: 0.15,
            stage3_iou_threshold: 0.20,
            tentative_iou_threshold: 0.20,
            occlusion_iou_threshold: 0.30,
            kalman: KalmanConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ActiveTrackOut {
    pub local_id: u64,
    pub bbox_xywh: (f64, f64, f64, f64),
    pub foot_xy: (f64, f64),
    pub conf: f64,
    pub cls_id: usize,
    pub cls_name: &'static str,
    pub is_occluded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosedEventOut {
    pub local_id: u64,
    pub start_ts_ms: i64,
    pub end_ts_ms: i64,
    pub total_frames: u64,
}

#[derive(Debug, Clone)]
struct FilteredDet {
    xyxy: [f64; 4],
    z: [f64; 4],
    conf: f64,
}

#[derive(Debug, Clone)]
struct Tracklet {
    state: TrackLifecycle,
    mean: [f64; 8],
    cov: [[f64; 8]; 8],
    hits: usize,
    time_since_update: usize,
    last_matched_conf: f64,
    local_id: Option<u64>,
    start_ts_ms: i64,
    end_ts_ms: i64,
    total_frames: u64,
}

pub struct RustSCTCore {
    conf_low: f64,
    track_activation_threshold: f64,
    high_conf_det_threshold: f64,
    minimum_consecutive_frames: usize,
    frame_rate: f64,
    lost_track_buffer: usize,
    cbiou_beta1: f64,
    cbiou_beta2: f64,
    size_ratio_max: Option<f64>,
    stage1_iou_threshold: f64,
    stage2_iou_threshold: f64,
    stage3_iou_threshold: f64,
    tentative_iou_threshold: f64,
    occlusion_iou_threshold: f64,
    kalman: KalmanEngine,
    tracks: [Vec<Tracklet>; NUM_CANONICAL_CLASSES],
    next_local_id: u64,
}

type StageMatchResult = (
    Vec<(Tracklet, FilteredDet)>,
    Vec<Tracklet>,
    Vec<FilteredDet>,
);

fn check_unit_range(val: f64, name: &str, min_inclusive: bool) -> Result<f64, String> {
    if !val.is_finite() {
        return Err(format!("{name} must be finite, got {val}"));
    }
    if min_inclusive {
        if !(0.0..=1.0).contains(&val) {
            return Err(format!("{name} must be in [0.0, 1.0], got {val}"));
        }
    } else if val <= 0.0 || val > 1.0 {
        return Err(format!("{name} must be in (0.0, 1.0], got {val}"));
    }
    Ok(val)
}

fn is_non_identity_warp(warp: Option<[[f64; 3]; 2]>) -> bool {
    let Some(w) = warp else {
        return false;
    };
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for r in 0..2 {
        for c in 0..3 {
            if (w[r][c] - id[r][c]).abs() >= IDENTITY_WARP_ATOL {
                return true;
            }
        }
    }
    false
}

fn validate_warp(warp: [[f64; 3]; 2]) -> Result<[[f64; 3]; 2], String> {
    if !warp.iter().flatten().all(|v| v.is_finite()) {
        return Err("warp_matrix must contain only finite values".to_string());
    }
    let det_a = warp[0][0] * warp[1][1] - warp[0][1] * warp[1][0];
    if !det_a.is_finite() || det_a <= MIN_WARP_DET {
        return Err(format!(
            "warp_matrix linear part must have det(A) > {MIN_WARP_DET}, got {det_a}"
        ));
    }
    Ok(warp)
}

impl RustSCTCore {
    pub fn new(cfg: TrackerConfig) -> Result<Self, String> {
        let conf_low = check_unit_range(cfg.conf_low, "conf_low", true)?;
        let high_conf =
            check_unit_range(cfg.high_conf_det_threshold, "high_conf_det_threshold", true)?;
        let act_thresh = check_unit_range(
            cfg.track_activation_threshold,
            "track_activation_threshold",
            true,
        )?;
        if !(conf_low <= high_conf && high_conf <= act_thresh) {
            return Err(format!(
                "Thresholds must satisfy 0.0 <= conf_low <= high_conf_det_threshold <= track_activation_threshold <= 1.0, got ({conf_low}, {high_conf}, {act_thresh})"
            ));
        }
        if cfg.minimum_consecutive_frames < 1 {
            return Err(format!(
                "minimum_consecutive_frames must be >= 1, got {}",
                cfg.minimum_consecutive_frames
            ));
        }
        if !cfg.frame_rate.is_finite() || cfg.frame_rate <= 0.0 {
            return Err(format!("frame_rate must be > 0.0, got {}", cfg.frame_rate));
        }
        if cfg.lost_track_buffer.is_some() && cfg.buffer_seconds.is_some() {
            return Err("Cannot specify both lost_track_buffer and buffer_seconds".to_string());
        }
        let lost_track_buffer = if let Some(ltb) = cfg.lost_track_buffer {
            ltb
        } else {
            let buf_sec = cfg.buffer_seconds.unwrap_or(2.0);
            if !buf_sec.is_finite() || buf_sec <= 0.0 {
                return Err(format!("buffer_seconds must be > 0.0, got {buf_sec}"));
            }
            let buf_frames_raw = buf_sec * cfg.frame_rate;
            if !buf_frames_raw.is_finite() {
                return Err("buffer_seconds * frame_rate must be finite".to_string());
            }
            let rounded = buf_frames_raw.round_ties_even();
            #[cfg(target_pointer_width = "32")]
            const MAX_BUFFER_FRAMES_F64: f64 = u32::MAX as f64;
            #[cfg(not(target_pointer_width = "32"))]
            const MAX_BUFFER_FRAMES_F64: f64 = 9_007_199_254_740_991.0; // (1 << 53) - 1
            if rounded > MAX_BUFFER_FRAMES_F64 {
                return Err(format!(
                    "buffer_seconds * frame_rate exceeds maximum supported buffer frames: {rounded}"
                ));
            }
            let rounded_usize = if rounded <= 0.0 { 0 } else { rounded as usize };
            rounded_usize.max(5)
        };

        let cbiou_beta1 = cbiou::validate_beta(cfg.cbiou_beta1)?;
        let cbiou_beta2 = cbiou::validate_beta(cfg.cbiou_beta2)?;
        let size_ratio_max = validate_size_ratio_max(cfg.size_ratio_max)?;
        let stage1_iou_threshold =
            check_unit_range(cfg.stage1_iou_threshold, "stage1_iou_threshold", false)?;
        let stage2_iou_threshold =
            check_unit_range(cfg.stage2_iou_threshold, "stage2_iou_threshold", false)?;
        let stage3_iou_threshold =
            check_unit_range(cfg.stage3_iou_threshold, "stage3_iou_threshold", false)?;
        let tentative_iou_threshold = check_unit_range(
            cfg.tentative_iou_threshold,
            "tentative_iou_threshold",
            false,
        )?;
        let occlusion_iou_threshold =
            check_unit_range(cfg.occlusion_iou_threshold, "occlusion_iou_threshold", true)?;

        let kalman = KalmanEngine::new(cfg.kalman)?;

        Ok(Self {
            conf_low,
            track_activation_threshold: act_thresh,
            high_conf_det_threshold: high_conf,
            minimum_consecutive_frames: cfg.minimum_consecutive_frames,
            frame_rate: cfg.frame_rate,
            lost_track_buffer,
            cbiou_beta1,
            cbiou_beta2,
            size_ratio_max,
            stage1_iou_threshold,
            stage2_iou_threshold,
            stage3_iou_threshold,
            tentative_iou_threshold,
            occlusion_iou_threshold,
            kalman,
            tracks: std::array::from_fn(|_| Vec::new()),
            next_local_id: 1,
        })
    }

    pub fn frame_rate(&self) -> f64 {
        self.frame_rate
    }

    pub fn lost_track_buffer(&self) -> usize {
        self.lost_track_buffer
    }

    pub fn alive_track_count(&self) -> usize {
        self.tracks
            .iter()
            .flat_map(|v| v.iter())
            .filter(|t| matches!(t.state, TrackLifecycle::Tracked | TrackLifecycle::Lost))
            .count()
    }

    pub fn pending_track_count(&self) -> usize {
        self.tracks
            .iter()
            .flat_map(|v| v.iter())
            .filter(|t| t.state == TrackLifecycle::Tentative)
            .count()
    }

    fn allocate_local_id(&mut self) -> u64 {
        let id = self.next_local_id;
        self.next_local_id += 1;
        id
    }

    fn filter_per_class_detections(
        &self,
        bboxes_xyxy: &[[f64; 4]],
        scores: &[f64],
        cls_ids: &[Option<usize>],
    ) -> [(Vec<FilteredDet>, Vec<FilteredDet>); NUM_CANONICAL_CLASSES] {
        let mut per_class: [(Vec<FilteredDet>, Vec<FilteredDet>); NUM_CANONICAL_CLASSES] =
            std::array::from_fn(|_| (Vec::new(), Vec::new()));
        for idx in 0..bboxes_xyxy.len() {
            let [x1, y1, x2, y2] = bboxes_xyxy[idx];
            let w = x2 - x1;
            let h = y2 - y1;
            if w <= 0.0 || h <= 0.0 {
                continue;
            }
            let det_conf = scores[idx];
            if det_conf < self.conf_low {
                continue;
            }
            let Some(cid) = cls_ids[idx] else {
                continue;
            };
            if cid >= NUM_CANONICAL_CLASSES {
                continue;
            }
            let det = FilteredDet {
                xyxy: [x1, y1, x2, y2],
                z: [0.5 * (x1 + x2), 0.5 * (y1 + y2), w, h],
                conf: det_conf,
            };
            if det_conf >= self.high_conf_det_threshold {
                per_class[cid].0.push(det);
            } else {
                per_class[cid].1.push(det);
            }
        }
        per_class
    }

    fn match_stage(
        &self,
        tracks: Vec<Tracklet>,
        dets: Vec<FilteredDet>,
        beta: f64,
        min_biou: f64,
    ) -> Result<StageMatchResult, String> {
        if tracks.is_empty() || dets.is_empty() {
            return Ok((Vec::new(), tracks, dets));
        }
        let mut trk_boxes = Vec::with_capacity(tracks.len());
        for t in &tracks {
            trk_boxes.push(mean_to_xyxy(t.mean)?);
        }
        let det_boxes: Vec<[f64; 4]> = dets.iter().map(|d| d.xyxy).collect();
        let (matched_idx, unmatched_r, unmatched_c) =
            linear_match(&trk_boxes, &det_boxes, beta, min_biou, self.size_ratio_max)?;

        let mut trk_opts: Vec<Option<Tracklet>> = tracks.into_iter().map(Some).collect();
        let mut det_opts: Vec<Option<FilteredDet>> = dets.into_iter().map(Some).collect();

        let mut matched = Vec::with_capacity(matched_idx.len());
        for (r, c) in matched_idx {
            let t = trk_opts[r].take().expect("unique matched row");
            let d = det_opts[c].take().expect("unique matched col");
            matched.push((t, d));
        }

        let unmatched_tracks = unmatched_r
            .into_iter()
            .map(|r| trk_opts[r].take().expect("unique unmatched row"))
            .collect();
        let unmatched_dets = unmatched_c
            .into_iter()
            .map(|c| det_opts[c].take().expect("unique unmatched col"))
            .collect();
        Ok((matched, unmatched_tracks, unmatched_dets))
    }

    fn update_matched_track(
        &mut self,
        track: &mut Tracklet,
        det: &FilteredDet,
        ts_ms: i64,
    ) -> Result<(), String> {
        let clamped_conf = det.conf.clamp(0.0, 1.0);
        let (mean, cov) = self
            .kalman
            .update(track.mean, track.cov, det.z, clamped_conf)?;
        track.mean = mean;
        track.cov = cov;
        track.time_since_update = 0;
        track.last_matched_conf = clamped_conf;
        track.hits += 1;

        if matches!(track.state, TrackLifecycle::Tracked | TrackLifecycle::Lost) {
            track.state = TrackLifecycle::Tracked;
            track.end_ts_ms = track.end_ts_ms.max(ts_ms);
            track.total_frames += 1;
            return Ok(());
        }

        if track.hits >= self.minimum_consecutive_frames {
            track.state = TrackLifecycle::Tracked;
            track.local_id = Some(self.allocate_local_id());
            track.start_ts_ms = ts_ms;
            track.end_ts_ms = ts_ms;
            track.total_frames = 1;
        }
        Ok(())
    }

    fn spawn_track(&mut self, det: &FilteredDet, ts_ms: i64) -> Result<Tracklet, String> {
        let (mean, cov) = self.kalman.initiate(det.z)?;
        let clamped_conf = det.conf.clamp(0.0, 1.0);
        if self.minimum_consecutive_frames <= 1 {
            Ok(Tracklet {
                state: TrackLifecycle::Tracked,
                mean,
                cov,
                hits: 1,
                time_since_update: 0,
                last_matched_conf: clamped_conf,
                local_id: Some(self.allocate_local_id()),
                start_ts_ms: ts_ms,
                end_ts_ms: ts_ms,
                total_frames: 1,
            })
        } else {
            Ok(Tracklet {
                state: TrackLifecycle::Tentative,
                mean,
                cov,
                hits: 1,
                time_since_update: 0,
                last_matched_conf: clamped_conf,
                local_id: None,
                start_ts_ms: 0,
                end_ts_ms: 0,
                total_frames: 0,
            })
        }
    }

    pub fn step(
        &mut self,
        bboxes_xyxy: &[[f64; 4]],
        scores: &[f64],
        cls_ids: &[Option<usize>],
        ts_ms: i64,
        warp_matrix: Option<[[f64; 3]; 2]>,
    ) -> Result<(Vec<ActiveTrackOut>, Vec<ClosedEventOut>), String> {
        if ts_ms < 0 {
            return Err(format!("ts_ms must be >= 0, got {ts_ms}"));
        }
        if bboxes_xyxy.len() != scores.len() || scores.len() != cls_ids.len() {
            return Err(format!(
                "Detection arrays must have equal length: xyxy={}, conf={}, cls_id={}",
                bboxes_xyxy.len(),
                scores.len(),
                cls_ids.len()
            ));
        }
        for b in bboxes_xyxy {
            if !b.iter().all(|v| v.is_finite()) {
                return Err(
                    "Detection xyxy, conf, and cls_id must contain finite values only".to_string(),
                );
            }
        }
        if !scores.iter().all(|v| v.is_finite()) {
            return Err(
                "Detection xyxy, conf, and cls_id must contain finite values only".to_string(),
            );
        }
        let validated_warp = match warp_matrix {
            Some(w) => Some(validate_warp(w)?),
            None => None,
        };
        let apply_warp = is_non_identity_warp(validated_warp);

        let per_class_dets = self.filter_per_class_detections(bboxes_xyxy, scores, cls_ids);

        let mut active_tracks: Vec<ActiveTrackOut> = Vec::new();
        let mut emitted_xyxy: Vec<[f64; 4]> = Vec::new();
        let mut closed_events: Vec<ClosedEventOut> = Vec::new();

        for (cls_id, (high_dets, low_dets)) in per_class_dets.into_iter().enumerate() {
            // Step 2 & 3: Predict & CMC-warp into lifecycle buckets without clearing `self.tracks[cls_id]`
            // until all fallible operations for this class succeed.
            let mut confirmed_active = Vec::new();
            let mut lost_tracks = Vec::new();
            let mut unconfirmed_tracks = Vec::new();
            for trk in &self.tracks[cls_id] {
                let is_lost = trk.state == TrackLifecycle::Lost;
                let (m_pred, c_pred) = self.kalman.predict(trk.mean, trk.cov, is_lost, None)?;
                let (mean, cov) = if let (true, Some(w)) = (apply_warp, validated_warp) {
                    warp_kalman_state(m_pred, c_pred, w)?
                } else {
                    (m_pred, c_pred)
                };
                let mut next_trk = trk.clone();
                next_trk.mean = mean;
                next_trk.cov = cov;
                match next_trk.state {
                    TrackLifecycle::Tracked => confirmed_active.push(next_trk),
                    TrackLifecycle::Lost => lost_tracks.push(next_trk),
                    TrackLifecycle::Tentative => unconfirmed_tracks.push(next_trk),
                }
            }

            let (matched_s1, mut unmatched_active_s1, high_after_s1) = self.match_stage(
                confirmed_active,
                high_dets,
                self.cbiou_beta1,
                self.stage1_iou_threshold,
            )?;
            unmatched_active_s1.extend(lost_tracks);

            let (matched_s2, unmatched_s2, high_after_s2) = self.match_stage(
                unmatched_active_s1,
                high_after_s1,
                self.cbiou_beta2,
                self.stage2_iou_threshold,
            )?;

            let mut unmatched_active_s2 = Vec::new();
            let mut unmatched_lost_s2 = Vec::new();
            for trk in unmatched_s2 {
                match trk.state {
                    TrackLifecycle::Tracked => unmatched_active_s2.push(trk),
                    TrackLifecycle::Lost => unmatched_lost_s2.push(trk),
                    TrackLifecycle::Tentative => {}
                }
            }

            let (matched_s3, mut unmatched_active_s3, _) = self.match_stage(
                unmatched_active_s2,
                low_dets,
                self.cbiou_beta1,
                self.stage3_iou_threshold,
            )?;

            let (matched_s4, _unmatched_tentative_s4, high_after_s4) = self.match_stage(
                unconfirmed_tracks,
                high_after_s2,
                self.cbiou_beta1,
                self.tentative_iou_threshold,
            )?;

            // Step 4: Update matched pairs in order s1 -> s2 -> s3 -> s4.
            let mut surviving_tracks = Vec::new();
            for (mut trk, det) in matched_s1
                .into_iter()
                .chain(matched_s2)
                .chain(matched_s3)
                .chain(matched_s4)
            {
                self.update_matched_track(&mut trk, &det, ts_ms)?;
                surviving_tracks.push(trk);
            }

            // Step 5: Drop unmatched TENTATIVE silently; coast/expire confirmed tracks; spawn new.
            unmatched_active_s3.extend(unmatched_lost_s2);
            for mut trk in unmatched_active_s3 {
                trk.state = TrackLifecycle::Lost;
                trk.time_since_update += 1;
                if trk.time_since_update > self.lost_track_buffer {
                    if let Some(lid) = trk.local_id {
                        closed_events.push(ClosedEventOut {
                            local_id: lid,
                            start_ts_ms: trk.start_ts_ms,
                            end_ts_ms: trk.end_ts_ms,
                            total_frames: trk.total_frames,
                        });
                    }
                } else {
                    surviving_tracks.push(trk);
                }
            }

            for det in high_after_s4 {
                if det.conf >= self.track_activation_threshold {
                    surviving_tracks.push(self.spawn_track(&det, ts_ms)?);
                }
            }

            // Step 6: Emit matched TRACKED tracks (time_since_update == 0).
            for trk in &surviving_tracks {
                if trk.state != TrackLifecycle::Tracked || trk.time_since_update != 0 {
                    continue;
                }
                let Some(lid) = trk.local_id else {
                    continue;
                };
                let (bbox_xywh, foot_xy) = mean_to_bbox_xywh_and_foot(trk.mean)?;
                let xyxy = mean_to_xyxy(trk.mean)?;
                active_tracks.push(ActiveTrackOut {
                    local_id: lid,
                    bbox_xywh,
                    foot_xy,
                    conf: trk.last_matched_conf.clamp(0.0, 1.0),
                    cls_id,
                    cls_name: CANONICAL_NAMES[cls_id],
                    is_occluded: false,
                });
                emitted_xyxy.push(xyxy);
            }

            self.tracks[cls_id] = surviving_tracks;
        }

        // Cross-class unbuffered IoU occlusion check.
        let n_active = active_tracks.len();
        if n_active >= 2 {
            let iou_mat = compute_iou_matrix(&emitted_xyxy, &emitted_xyxy)?;
            for (i, trk_out) in active_tracks.iter_mut().enumerate() {
                let row_off = i * n_active;
                let occluded = (0..n_active)
                    .any(|j| j != i && iou_mat[row_off + j] > self.occlusion_iou_threshold);
                trk_out.is_occluded = occluded;
            }
        }

        closed_events.sort_by_key(|ev| ev.local_id);
        Ok((active_tracks, closed_events))
    }

    pub fn flush_closed(&mut self) -> Vec<ClosedEventOut> {
        let mut flushed = Vec::new();
        for cls_tracks in &mut self.tracks {
            for trk in cls_tracks.iter() {
                if !matches!(trk.state, TrackLifecycle::Tracked | TrackLifecycle::Lost) {
                    continue;
                }
                if let Some(lid) = trk.local_id {
                    flushed.push(ClosedEventOut {
                        local_id: lid,
                        start_ts_ms: trk.start_ts_ms,
                        end_ts_ms: trk.end_ts_ms,
                        total_frames: trk.total_frames,
                    });
                }
            }
            cls_tracks.clear();
        }
        flushed.sort_by_key(|ev| ev.local_id);
        flushed
    }

    pub fn reset(&mut self) {
        self.next_local_id = 1;
        for v in &mut self.tracks {
            v.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RustSCTCore, TrackerConfig};

    #[test]
    fn confirms_tracks_handles_occlusion_and_closes_after_buffer() {
        let cfg = TrackerConfig {
            lost_track_buffer: Some(2),
            minimum_consecutive_frames: 3,
            ..Default::default()
        };
        let mut trk = RustSCTCore::new(cfg).unwrap();

        let boxes = [[10.0, 10.0, 50.0, 50.0], [15.0, 10.0, 55.0, 50.0]];
        let scores = [0.9, 0.85];
        let cls_ids = [Some(2), Some(2)];

        // Frame 1 & 2: tentative
        let (a1, c1) = trk.step(&boxes, &scores, &cls_ids, 33, None).unwrap();
        assert!(a1.is_empty() && c1.is_empty());
        assert_eq!(trk.pending_track_count(), 2);

        let (a2, c2) = trk.step(&boxes, &scores, &cls_ids, 66, None).unwrap();
        assert!(a2.is_empty() && c2.is_empty());

        // Frame 3: confirmed (hits == 3), overlapping boxes => occluded = true
        let (a3, c3) = trk.step(&boxes, &scores, &cls_ids, 99, None).unwrap();
        assert_eq!(a3.len(), 2);
        assert!(c3.is_empty());
        assert_eq!(a3[0].local_id, 1);
        assert_eq!(a3[1].local_id, 2);
        assert!(a3[0].is_occluded);
        assert!(a3[1].is_occluded);

        // Frames 4, 5, 6 empty => after lost_track_buffer=2, expires on 3rd missed frame (frame 6)
        assert!(trk.step(&[], &[], &[], 132, None).unwrap().1.is_empty());
        assert!(trk.step(&[], &[], &[], 165, None).unwrap().1.is_empty());
        let (a6, c6) = trk.step(&[], &[], &[], 198, None).unwrap();
        assert!(a6.is_empty());
        assert_eq!(c6.len(), 2);
        assert_eq!(c6[0].local_id, 1);
        assert_eq!(c6[1].local_id, 2);
        assert_eq!(c6[0].total_frames, 1);
    }

    #[test]
    fn fps_invariant_buffer_uses_round_ties_even_min_5() {
        let cfg = TrackerConfig {
            frame_rate: 10.0,
            buffer_seconds: Some(0.25), // 2.5 -> round_ties_even = 2 -> max(5, 2) = 5
            ..Default::default()
        };
        let trk = RustSCTCore::new(cfg).unwrap();
        assert_eq!(trk.lost_track_buffer(), 5);
    }

    #[test]
    fn extreme_finite_buffer_seconds_is_rejected_cleanly() {
        for bad_sec in [1e20_f64, 9_007_199_254_740_992.0_f64 / 30.0] {
            let cfg = TrackerConfig {
                frame_rate: 30.0,
                buffer_seconds: Some(bad_sec),
                ..Default::default()
            };
            let res = RustSCTCore::new(cfg);
            assert!(res.is_err(), "expected Err for buffer_seconds={bad_sec}");
        }
    }

    #[test]
    fn reset_restarts_local_id_allocation() {
        let cfg = TrackerConfig {
            minimum_consecutive_frames: 1,
            ..Default::default()
        };
        let mut trk = RustSCTCore::new(cfg).unwrap();
        let (a1, _) = trk
            .step(&[[0.0, 0.0, 20.0, 20.0]], &[0.9], &[Some(0)], 33, None)
            .unwrap();
        assert_eq!(a1[0].local_id, 1);
        trk.reset();
        let (a2, _) = trk
            .step(&[[0.0, 0.0, 20.0, 20.0]], &[0.9], &[Some(0)], 66, None)
            .unwrap();
        assert_eq!(a2[0].local_id, 1);
    }
}
