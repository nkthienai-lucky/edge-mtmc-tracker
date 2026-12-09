"""Unit tests for BaseReIDEmbedder (ONNX/Torch), f16 wire codec, and ReIDEmbeddingCache."""

from __future__ import annotations

import ast
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_sample_metadata(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "det_cache_key": "det123456789abcd",
        "sct_config_hash": "sct123456789abcd",
        "reid_model_hash": "reid123456789abc",
        "reid_preprocess_version": "v1_rgb_imagenet_256x256",
        "embedding_dim": 512,
    }
    meta.update(overrides)
    return meta


def test_extract_bbox_crop_and_preprocess_clamps_and_normalizes() -> None:
    """Verify bbox clamping, <2px/non-uint8 rejection, and exact ImageNet NCHW normalization."""
    from tracking.reid import extract_bbox_crop, preprocess_crops_nchw

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    # Fill known BGR values: B=255, G=128, R=64 inside region.
    frame[:, :] = (255, 128, 64)

    # Out-of-frame box clamped to [0, 120] x [0, 100]: x=-10, y=-5, w=30, h=25 -> [0..20] x [0..20].
    crop = extract_bbox_crop(frame, (-10.0, -5.0, 30.0, 25.0))
    assert crop is not None
    assert crop.dtype == np.uint8
    assert crop.shape == (20, 20, 3)

    # Right/bottom boundary clamping: x=105, y=90, w=30, h=20 -> [105..120] x [90..100] = 15x10.
    crop_rb = extract_bbox_crop(frame, (105.0, 90.0, 30.0, 20.0))
    assert crop_rb is not None
    assert crop_rb.shape == (10, 15, 3)

    # Reject < 2 px width or height (after clamping or directly).
    assert extract_bbox_crop(frame, (10.0, 10.0, 1.0, 20.0)) is None
    assert extract_bbox_crop(frame, (10.0, 10.0, 20.0, 1.0)) is None
    assert extract_bbox_crop(frame, (-19.0, 10.0, 20.0, 20.0)) is None  # clamped width == 1
    assert extract_bbox_crop(frame, (119.0, 10.0, 10.0, 20.0)) is None  # clamped width == 1
    assert extract_bbox_crop(frame, (150.0, 10.0, 20.0, 20.0)) is None  # completely outside

    # Reject non-uint8 / wrong shape / non-finite bbox.
    assert extract_bbox_crop(frame.astype(np.float32), (10.0, 10.0, 20.0, 20.0)) is None
    assert extract_bbox_crop(np.zeros((100, 120), dtype=np.uint8), (10.0, 10.0, 20.0, 20.0)) is None
    assert extract_bbox_crop(frame, (np.nan, 10.0, 20.0, 20.0)) is None

    # Preprocess empty sequence -> (0, 3, H, W).
    empty_tensor = preprocess_crops_nchw([], (64, 32))
    assert empty_tensor.shape == (0, 3, 64, 32)
    assert empty_tensor.dtype == np.float32

    # Preprocess solid BGR=(255, 128, 64) -> RGB=(64, 128, 255).
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    tensor = preprocess_crops_nchw([crop, crop_rb], (32, 48), to_rgb=True, mean=mean, std=std)
    assert tensor.shape == (2, 3, 32, 48)
    assert tensor.dtype == np.float32

    expected_r = (64.0 / 255.0 - mean[0]) / std[0]
    expected_g = (128.0 / 255.0 - mean[1]) / std[1]
    expected_b = (255.0 / 255.0 - mean[2]) / std[2]
    assert np.allclose(tensor[:, 0, :, :], expected_r, atol=1e-5)
    assert np.allclose(tensor[:, 1, :, :], expected_g, atol=1e-5)
    assert np.allclose(tensor[:, 2, :, :], expected_b, atol=1e-5)


def test_f16_b64_roundtrip_length_precision_and_validation() -> None:
    """Verify f16 little-endian Base64 wire codec length (1368), cosine >0.9999, and errors."""
    from tracking.reid import decode_embedding_f16_b64, encode_embedding_f16_b64

    rng = np.random.default_rng(123)
    raw_vec = rng.normal(size=512).astype(np.float32) * 3.5
    unit_orig = raw_vec / np.linalg.norm(raw_vec)

    b64 = encode_embedding_f16_b64(raw_vec, expected_dim=512)
    assert isinstance(b64, str)
    assert len(b64) == 1368

    decoded = decode_embedding_f16_b64(b64, expected_dim=512)
    assert decoded.dtype == np.float32
    assert decoded.shape == (512,)
    assert np.linalg.norm(decoded) == pytest.approx(1.0, abs=1e-5)
    cos = float(np.dot(unit_orig, decoded))
    assert cos > 0.9999

    # Wrong byte length on decode.
    short_b64 = encode_embedding_f16_b64(rng.normal(size=256).astype(np.float32), expected_dim=256)
    with pytest.raises(ValueError):
        decode_embedding_f16_b64(short_b64, expected_dim=512)

    # Corrupt Base64 / empty string.
    with pytest.raises(ValueError):
        decode_embedding_f16_b64("", expected_dim=512)
    with pytest.raises(ValueError):
        decode_embedding_f16_b64("not!valid!base64", expected_dim=512)

    # NaN / Inf / zero-norm on encode.
    nan_vec = unit_orig.copy()
    nan_vec[0] = np.nan
    with pytest.raises(ValueError):
        encode_embedding_f16_b64(nan_vec)
    with pytest.raises(ValueError):
        encode_embedding_f16_b64(np.zeros(512, dtype=np.float32))
    with pytest.raises(ValueError):
        encode_embedding_f16_b64(np.ones((2, 512), dtype=np.float32))  # type: ignore[arg-type]

    # NaN / zero-norm in f16 wire bytes on decode.
    bad_f16 = np.zeros(512, dtype=np.dtype("<f2"))
    zero_b64 = base64.b64encode(bad_f16.tobytes()).decode("ascii")
    with pytest.raises(ValueError):
        decode_embedding_f16_b64(zero_b64, expected_dim=512)

    nan_f16 = np.ones(512, dtype=np.dtype("<f2"))
    nan_f16[10] = np.float16(np.nan)
    nan_b64 = base64.b64encode(nan_f16.tobytes()).decode("ascii")
    with pytest.raises(ValueError):
        decode_embedding_f16_b64(nan_b64, expected_dim=512)


def test_normalize_and_detect_embedding_collapse() -> None:
    """Verify valid_mask filtering and batch collapse detection (M >= 4 vs M < 4)."""
    from tracking.reid import detect_embedding_collapse, normalize_and_validate_embeddings

    rng = np.random.default_rng(99)
    v_valid_1 = rng.normal(size=512).astype(np.float32) * 5.0
    v_valid_2 = rng.normal(size=512).astype(np.float32) * 0.1
    v_nan = rng.normal(size=512).astype(np.float32)
    v_nan[7] = np.nan
    v_inf = rng.normal(size=512).astype(np.float32)
    v_inf[3] = np.inf
    v_zero = np.zeros(512, dtype=np.float32)

    raw = np.stack([v_valid_1, v_nan, v_zero, v_inf, v_valid_2], axis=0)
    normed, valid_mask = normalize_and_validate_embeddings(raw, expected_dim=512)
    assert normed.shape == (5, 512)
    assert normed.dtype == np.float32
    assert valid_mask.tolist() == [True, False, False, False, True]
    assert np.linalg.norm(normed[0]) == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(normed[4]) == pytest.approx(1.0, abs=1e-6)

    # Wrong dimension flags all invalid without crashing.
    bad_dim_normed, bad_dim_mask = normalize_and_validate_embeddings(
        np.ones((3, 128), dtype=np.float32), expected_dim=512
    )
    assert bad_dim_normed.shape == (3, 512)
    assert bad_dim_mask.tolist() == [False, False, False]

    # Collapse detection ignores M < 4 even if vectors are identical.
    base_vec = np.ones((1, 512), dtype=np.float32)
    base_vec /= np.linalg.norm(base_vec)
    collapsed_3, _ = detect_embedding_collapse(np.repeat(base_vec, 3, axis=0), threshold=0.95)
    assert collapsed_3 is False

    # M >= 4 near-identical vectors -> collapsed=True, mean_cos > 0.95.
    near_identical = np.repeat(base_vec, 4, axis=0) + rng.normal(scale=1e-3, size=(4, 512)).astype(
        np.float32
    )
    near_identical, _ = normalize_and_validate_embeddings(near_identical, expected_dim=512)
    collapsed_4, mean_cos_4 = detect_embedding_collapse(near_identical, threshold=0.95)
    assert collapsed_4 is True
    assert mean_cos_4 > 0.95

    # M >= 4 diverse random vectors -> collapsed=False.
    diverse = rng.normal(size=(6, 512)).astype(np.float32)
    diverse, _ = normalize_and_validate_embeddings(diverse, expected_dim=512)
    collapsed_div, mean_cos_div = detect_embedding_collapse(diverse, threshold=0.95)
    assert collapsed_div is False
    assert mean_cos_div < 0.95


def test_onnx_and_torch_reid_embedders_respect_static_and_dynamic_batches(tmp_path: Path) -> None:
    """Export synthetic Conv+AdaptiveAvgPool+Linear(512) to ONNX & TorchScript and test batching."""
    import torch

    from tracking.reid import (
        BaseReIDEmbedder,
        OnnxReIDEmbedder,
        TorchReIDEmbedder,
        create_reid_embedder,
    )

    torch.manual_seed(42)

    class TinyReIDNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Conv2d(3, 16, kernel_size=3, padding=1),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d((1, 1)),
                torch.nn.Flatten(),
                torch.nn.Linear(16, 512),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.features(x)

    net = TinyReIDNet().eval()
    dummy = torch.randn(1, 3, 64, 64)

    static_onnx = tmp_path / "tiny_static.onnx"
    dynamic_onnx = tmp_path / "tiny_dynamic.onnx"
    ts_pt = tmp_path / "tiny_deploy.pt"

    torch.onnx.export(
        net,
        dummy,
        str(static_onnx),
        input_names=["input"],
        output_names=["embedding"],
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        net,
        dummy,
        str(dynamic_onnx),
        input_names=["input"],
        output_names=["embedding"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        dynamo=False,
    )
    scripted = torch.jit.trace(net, dummy)
    scripted.save(str(ts_pt))

    rng = np.random.default_rng(7)
    crops = [rng.integers(0, 256, size=(48, 80, 3), dtype=np.uint8) for _ in range(5)]

    # 1. Static batch-1 ONNX embedder chunks 5 crops into 5 calls of batch=1.
    onnx_static = OnnxReIDEmbedder(
        static_onnx,
        max_batch_size=32,
        providers=["CPUExecutionProvider"],
    )
    assert isinstance(onnx_static, BaseReIDEmbedder)
    assert onnx_static.embedding_dim == 512
    assert onnx_static.input_size_hw == (64, 64)
    assert onnx_static.effective_max_batch == 1
    onnx_static.warmup()

    # Spy on session.run to confirm chunk size == 1 for each call.
    orig_static_run = onnx_static._session.run
    static_batch_sizes: list[int] = []

    def spy_static_run(output_names: Any, input_feed: dict[str, np.ndarray]) -> Any:
        arr = next(iter(input_feed.values()))
        static_batch_sizes.append(int(arr.shape[0]))
        return orig_static_run(output_names, input_feed)

    onnx_static._session.run = spy_static_run  # type: ignore[method-assign]
    emb_static = onnx_static.extract_batch(crops)
    assert static_batch_sizes == [1, 1, 1, 1, 1]
    assert emb_static.shape == (5, 512)
    assert emb_static.dtype == np.float32
    assert np.allclose(np.linalg.norm(emb_static, axis=1), 1.0, atol=1e-5)

    # 2. Dynamic batch ONNX embedder chunks 5 crops into [3, 2] when max_batch_size=3.
    onnx_dyn = create_reid_embedder(
        {
            "backend": "onnx",
            "model_path": str(dynamic_onnx),
            "max_batch_size": 3,
            "providers": ["CPUExecutionProvider"],
        }
    )
    assert isinstance(onnx_dyn, OnnxReIDEmbedder)
    assert onnx_dyn.input_size_hw == (64, 64)
    assert onnx_dyn.effective_max_batch == 3
    onnx_dyn.warmup()

    orig_dyn_run = onnx_dyn._session.run
    dyn_batch_sizes: list[int] = []

    def spy_dyn_run(output_names: Any, input_feed: dict[str, np.ndarray]) -> Any:
        arr = next(iter(input_feed.values()))
        dyn_batch_sizes.append(int(arr.shape[0]))
        return orig_dyn_run(output_names, input_feed)

    onnx_dyn._session.run = spy_dyn_run  # type: ignore[method-assign]
    emb_dyn = onnx_dyn.extract_batch(crops)
    assert dyn_batch_sizes == [3, 2]
    assert emb_dyn.shape == (5, 512)
    assert np.allclose(emb_dyn, emb_static, atol=1e-5)

    # Empty batch returns (0, 512).
    assert onnx_dyn.extract_batch([]).shape == (0, 512)

    # 3. TorchReIDEmbedder via factory matches ONNX output.
    torch_emb = create_reid_embedder(
        {
            "backend": "torch",
            "model_path": str(ts_pt),
            "input_size_hw": (64, 64),
            "max_batch_size": 2,
            "device": "cpu",
            "use_fp16": False,
        }
    )
    assert isinstance(torch_emb, TorchReIDEmbedder)
    assert torch_emb.embedding_dim == 512
    assert torch_emb.input_size_hw == (64, 64)
    torch_emb.warmup()
    emb_torch = torch_emb.extract_batch(crops)
    assert emb_torch.shape == (5, 512)
    assert emb_torch.dtype == np.float32
    assert np.allclose(np.linalg.norm(emb_torch, axis=1), 1.0, atol=1e-5)
    assert np.allclose(emb_torch, emb_static, atol=1e-4)

    # Cache metadata includes required reid hash & preprocess version fields.
    meta = torch_emb.cache_metadata()
    assert "reid_model_hash" in meta
    assert "reid_preprocess_version" in meta

    # Invalid factory config raises ValueError.
    with pytest.raises(ValueError):
        create_reid_embedder({"backend": "onnx", "model_path": str(static_onnx), "unknown": 1})


def test_reid_embedding_cache_roundtrip_and_strict_metadata(tmp_path: Path) -> None:
    """Verify pickle-free .npz cache, atomic write, and strict metadata/dimension validation."""
    from tracking.reid import ReIDEmbeddingCache, compute_reid_cache_key

    meta = _make_sample_metadata()
    key = compute_reid_cache_key(meta)
    assert len(key) == 16
    assert key != compute_reid_cache_key(_make_sample_metadata(det_cache_key="other_det"))
    assert key != compute_reid_cache_key(_make_sample_metadata(sct_config_hash="other_sct"))
    assert key != compute_reid_cache_key(_make_sample_metadata(reid_model_hash="other_reid"))
    assert key != compute_reid_cache_key(_make_sample_metadata(reid_preprocess_version="v2"))

    # Missing required metadata key must fail fast.
    incomplete_meta = dict(meta)
    del incomplete_meta["reid_model_hash"]
    with pytest.raises(ValueError):
        compute_reid_cache_key(incomplete_meta)

    rng = np.random.default_rng(55)
    e1 = rng.normal(size=512).astype(np.float32)
    e1 /= np.linalg.norm(e1)
    e2 = rng.normal(size=512).astype(np.float32)
    e2 /= np.linalg.norm(e2)

    entries = {
        (1, 1): (e1, (10.0, 20.0, 50.0, 40.0)),
        (5, 2): (e2, (100.0, 120.0, 80.0, 60.0)),
    }

    cache = ReIDEmbeddingCache(tmp_path, key, expected_meta=meta)
    assert cache.exists("C01") is False

    out_path = cache.save_sequence("C01", entries, meta)
    assert cache.exists("C01") is True
    assert out_path.suffix == ".npz"

    # Must load cleanly with allow_pickle=False and contain expected flat arrays.
    with np.load(out_path, allow_pickle=False) as arc:
        assert set(arc.files) == {"frame_ids", "local_ids", "bboxes_xywh", "embeddings", "meta_json"}
        assert arc["meta_json"].dtype == np.uint8

    loaded = cache.load_sequence("C01")
    assert set(loaded.keys()) == {(1, 1), (5, 2)}
    assert np.allclose(loaded[(1, 1)][0], e1)
    assert loaded[(1, 1)][1] == pytest.approx((10.0, 20.0, 50.0, 40.0))
    assert np.allclose(loaded[(5, 2)][0], e2)
    assert loaded[(5, 2)][1] == pytest.approx((100.0, 120.0, 80.0, 60.0))

    # Empty sequence roundtrip works cleanly.
    cache.save_sequence("C02", {}, meta)
    assert cache.load_sequence("C02") == {}

    # Metadata mismatch must fail.
    with pytest.raises(ValueError):
        ReIDEmbeddingCache(
            tmp_path,
            key,
            expected_meta=_make_sample_metadata(reid_model_hash="tampered"),
        ).load_sequence("C01")

    # Corrupted embedding dimension or NaN in .npz must fail.
    bad_npz = tmp_path / key / "C03.npz"
    bad_meta_bytes = np.frombuffer(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        dtype=np.uint8,
    )
    np.savez(
        bad_npz,
        frame_ids=np.array([1], dtype=np.int64),
        local_ids=np.array([1], dtype=np.int64),
        bboxes_xywh=np.array([[1.0, 2.0, 10.0, 10.0]], dtype=np.float32),
        embeddings=np.ones((1, 128), dtype=np.float32),
        meta_json=bad_meta_bytes,
    )
    with pytest.raises(ValueError):
        cache.load_sequence("C03")


def test_reid_embedder_has_no_eager_heavy_imports() -> None:
    """Ensure importing tracking.reid and wire codec loads ONLY stdlib + numpy."""
    embedder_src = (_REPO_ROOT / "tracking" / "reid" / "embedder.py").read_text(encoding="utf-8")
    tree = ast.parse(embedder_src)
    forbidden = {
        "cv2",
        "torch",
        "torchvision",
        "tensorrt",
        "onnxruntime",
        "onnx",
        "torchreid",
        "fastreid",
        "mmdet",
        "motmetrics",
        "huggingface_hub",
    }
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, (
                    f"Top-level forbidden import {alias.name!r} in embedder.py"
                )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in forbidden, (
                f"Top-level forbidden import from {node.module!r} in embedder.py"
            )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import tracking.reid; "
                "from tracking.reid.embedder import decode_embedding_f16_b64, encode_embedding_f16_b64; "
                "from tracking.reid.cache import ReIDEmbeddingCache, compute_reid_cache_key; "
                "bad = [m for m in ('cv2', 'torch', 'torchvision', 'tensorrt', 'onnxruntime', 'onnx') "
                "if m in sys.modules]; "
                "assert not bad, f'Heavy modules eagerly imported: {bad}'"
            ),
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr or proc.stdout}"


def test_torch_reid_embedder_loads_state_dict_deploy_checkpoint(tmp_path: Path) -> None:
    """Verify TorchReIDEmbedder reconstructs torchvision ResNet state_dict deploy checkpoints."""
    torch = pytest.importorskip("torch")
    tv_models = pytest.importorskip("torchvision.models")

    from tracking.reid.embedder import TorchReIDEmbedder

    backbone = tv_models.resnet34(weights=None)
    backbone.fc = torch.nn.Identity()
    ckpt_path = tmp_path / "resnet34_deploy.pt"
    torch.save(
        {
            "model_name": "resnet34",
            "feat_dim": 512,
            "state_dict": backbone.state_dict(),
        },
        ckpt_path,
    )

    emb = TorchReIDEmbedder(
        model_path=ckpt_path,
        embedding_dim=512,
        input_size_hw=(256, 256),
        device="cpu",
        use_fp16=False,
        to_rgb=False,
    )
    emb.warmup()
    crop = np.full((64, 48, 3), 127, dtype=np.uint8)
    out = emb.extract_batch([crop])
    assert out.shape == (1, 512)
    assert out.dtype == np.float32
    assert np.isclose(np.linalg.norm(out[0]), 1.0, atol=1e-5)

    bad_path = tmp_path / "bad_dict.pt"
    torch.save({"foo": "bar"}, bad_path)
    with pytest.raises(TypeError, match="Unsupported PyTorch checkpoint"):
        TorchReIDEmbedder(model_path=bad_path, device="cpu", use_fp16=False)


def test_build_torch_model_from_state_dict_ddp_validation_and_strict(tmp_path: Path) -> None:
    """_build_torch_model_from_state_dict strips module., validates feat_dim/fc.in_features, enforces strict=True, and reports state_dict."""
    torch = pytest.importorskip("torch")
    tv_models = pytest.importorskip("torchvision.models")

    from tracking.reid.embedder import TorchReIDEmbedder

    backbone = tv_models.resnet34(weights=None)
    backbone.fc = torch.nn.Identity()
    ddp_sd = {f"module.{k}": v for k, v in backbone.state_dict().items()}

    ddp_path = tmp_path / "ddp_resnet34.pt"
    torch.save({"model_name": "resnet34", "feat_dim": 512, "state_dict": ddp_sd}, ddp_path)
    emb = TorchReIDEmbedder(model_path=ddp_path, embedding_dim=512, device="cpu", use_fp16=False)
    out = emb.extract_batch([np.full((32, 32, 3), 100, dtype=np.uint8)])
    assert out.shape == (1, 512)

    # Invalid feat_dim values: bool, str, non-positive, mismatch
    for bad_feat_dim, exc_cls in (
        (True, TypeError),
        ("abc", TypeError),
        (0, ValueError),
        (256, ValueError),
    ):
        p = tmp_path / f"bad_feat_{bad_feat_dim}.pt"
        torch.save({"model_name": "resnet34", "feat_dim": bad_feat_dim, "state_dict": ddp_sd}, p)
        with pytest.raises(exc_cls):
            TorchReIDEmbedder(model_path=p, embedding_dim=512, device="cpu", use_fp16=False)

    # resnet50 has fc.in_features == 2048 != embedding_dim == 512 even when feat_dim is omitted
    r50 = tv_models.resnet50(weights=None)
    r50.fc = torch.nn.Identity()
    r50_path = tmp_path / "r50_omit_feat.pt"
    torch.save({"model_name": "resnet50", "state_dict": r50.state_dict()}, r50_path)
    with pytest.raises(ValueError, match="2048"):
        TorchReIDEmbedder(model_path=r50_path, embedding_dim=512, device="cpu", use_fp16=False)

    # strict=True rejects missing/mismatched state_dict keys with RuntimeError
    incomplete_sd = dict(backbone.state_dict())
    incomplete_sd.pop("conv1.weight")
    strict_path = tmp_path / "incomplete_sd.pt"
    torch.save({"model_name": "resnet34", "feat_dim": 512, "state_dict": incomplete_sd}, strict_path)
    with pytest.raises(RuntimeError):
        TorchReIDEmbedder(model_path=strict_path, embedding_dim=512, device="cpu", use_fp16=False)

    # Non-module/non-dict checkpoint error mentions state_dict
    non_dict_path = tmp_path / "string_ckpt.pt"
    torch.save("just-a-string", non_dict_path)
    with pytest.raises(TypeError, match="state_dict"):
        TorchReIDEmbedder(model_path=non_dict_path, device="cpu", use_fp16=False)
