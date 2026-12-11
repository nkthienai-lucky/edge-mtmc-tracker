# 0011: Port the single-camera tracker core to Rust (PyO3), gated on exact parity with Python

- **Status:** Accepted
- **Date:** 2026-12-09
- **Introduced in:** `ea4bc9e` (Rust crate), `225926a` (Python adapter and `backend=` switch), `97cecc6` (parity/pipeline benchmark)
- **Code:** `crates/sct-rs/` (`edge_mtmc_sct_rs`), `tracking/sct/rust_backend.py`, `tracking/sct/improved_tracker.py`, `tests/unit/test_rust_sct_parity.py`, `eval/bench_rust_sct.py`
- **Related:** M6 design spec, section 2 (`docs/superpowers/specs/2026-12-09-m6-rust-sct-tier2-verifier-live-demo-design.md`); [ADR-005](./ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md); `LESSONS.md` 2026-12-09 (Crouse LSAP parity)

## Context

The improved single-camera tracker (C-BIoU matching, NSA Kalman, linear
assignment) was written in Python/NumPy/SciPy and validated against TrackEval
in M2. On the edge it runs once per frame per camera, next to the GPU models.
A faster core is useful only if it produces *the same tracks*: tiny
differences in assignment tie-breaking or Kalman pivoting accumulate over
hundreds of frames into different track IDs and ID switches (`LESSONS.md`).

## Options considered

1. **Keep Python** as the only implementation.
2. **Rust using an off-the-shelf assignment crate** (e.g. `pathfinding`):
   integer costs and a different tie order from SciPy, so IDs drift.
3. **Rust port of SciPy's algorithms:** the Crouse (2016) shortest
   augmenting path LSAP from `scipy/optimize/_lsap.cpp` and a 4×4 LU solve with
   partial pivoting (fallbacks: regularised LU, then Jacobi SVD pseudo-inverse),
   exposed through PyO3, with the Python implementation kept as reference.

## Decision

Option 3.

- `edge_mtmc_sct_rs` (PyO3 0.28, `numpy` 0.28) exposes both the individual
  functions (IoU/BIoU matrices, `linear_match`, Kalman engine) and a stateful
  `PyRustSCTCore` that processes a whole frame in one FFI call.
- `ImprovedSCTTracker(backend="python" | "rust" | "auto")` selects the core;
  `python` is the default and `auto` uses Rust only if the extension imports.
  The `rust` extra only adds `maturin` (`uv sync --extra rust`); the extension
  is then built with `maturin develop -m crates/sct-rs/Cargo.toml`.
  Environments without a Rust toolchain use the Python core.
- Two gates protect parity: unit tests comparing Rust and Python on
  tie-heavy and rectangular cost matrices and full tracker sequences, and
  `eval/bench_rust_sct.py --strict-gate`, which fails unless the track ID match
  rate is exactly 1.0, max box difference ≤ 1e-6, closed-event match rate is
  1.0, |HOTA diff| and |IDF1 diff| ≤ 1e-12, the IDSW difference is exactly 0,
  and (for the pipeline part) no camera falls back from NVDEC decoding.

## Trade-offs

- **Gains:** on VisDrone2019-MOT-val (2,846 frames) the Rust core matches
  Python exactly (`exact_id_match_rate = 1.0`, `max_abs_bbox_diff = 9.09e-13`,
  identical HOTA/IDF1/IDSW) and runs 28.90× faster for the tracker alone
  (537.92 → 15,548.03 FPS) (`STATUS.md`, M6).
- **Costs / risks:** two implementations of the same algorithm must change
  together; any change to `tracking/sct/` needs the parity tests and the
  benchmark gate re-run. Building needs Rust and maturin. The FFI boundary
  needs explicit input validation (e.g. rejecting 0-D NumPy booleans,
  `LESSONS.md` M6 entry). The 28.90× figure is for the tracker alone; the
  measured end-to-end M6 pipeline (NVDEC + TensorRT FP16 + Rust SCT, batch 4)
  runs at 35.48 FPS per stream.
