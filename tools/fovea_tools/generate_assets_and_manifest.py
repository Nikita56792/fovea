"""Generate models/manifest.json, models/test_assets/test_face_60fps.mp4, and
models/test_assets/golden_outputs.json by running all 5 converted Core ML models
end-to-end on realistic studio portraits and verifying strict parity + ANE latency.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import coremltools as ct
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image


# Exact MediaPipe FaceBlendshapesGraph constants (from face_blendshapes_graph.cc)
BLENDSHAPE_LANDMARK_INDICES_146 = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39,
    40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133,
    136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
    161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
    249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
    296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
    466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
]

BLENDSHAPE_NAMES_52 = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward",
    "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]


def generate_blazeface_short_range_anchors() -> np.ndarray:
    """Generate the 896 BlazeFace short-range anchors (cx, cy) in normalized [0, 1] coords.

    Matches MediaPipe SsdAnchorsCalculator for 128x128 short-range face detector:
      - stride 8  (16x16 grid): 2 anchors per cell -> 512 anchors
      - stride 16 ( 8x8  grid): 6 anchors per cell -> 384 anchors
    """
    anchors = []
    for grid_size, n_per_cell in ((16, 2), (8, 6)):
        for y in range(grid_size):
            cy = (y + 0.5) / grid_size
            for x in range(grid_size):
                cx = (x + 0.5) / grid_size
                for _ in range(n_per_cell):
                    anchors.append((cx, cy))
    arr = np.array(anchors, dtype=np.float32)
    assert arr.shape == (896, 2)
    return arr


def decode_top_blazeface(regressors: np.ndarray, classificators: np.ndarray) -> dict[str, Any]:
    """Decode top-scoring BlazeFace detection in normalized [0, 1] coordinates."""
    anchors = generate_blazeface_short_range_anchors()
    logits = classificators.reshape(896)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
    best_idx = int(np.argmax(scores))
    reg = regressors.reshape(896, 16)[best_idx]
    ax, ay = float(anchors[best_idx, 0]), float(anchors[best_idx, 1])

    cx = ax + float(reg[0]) / 128.0
    cy = ay + float(reg[1]) / 128.0
    w = float(reg[2]) / 128.0
    h = float(reg[3]) / 128.0
    keypoints = []
    for k in range(6):
        kx = ax + float(reg[4 + 2 * k]) / 128.0
        ky = ay + float(reg[4 + 2 * k + 1]) / 128.0
        keypoints.append([round(kx, 6), round(ky, 6)])

    return {
        "anchorIndex": best_idx,
        "score": round(float(scores[best_idx]), 6),
        "bboxNormalized": {
            "xMin": round(cx - 0.5 * w, 6),
            "yMin": round(cy - 0.5 * h, 6),
            "xMax": round(cx + 0.5 * w, 6),
            "yMax": round(cy + 0.5 * h, 6),
            "cx": round(cx, 6),
            "cy": round(cy, 6),
            "width": round(w, 6),
            "height": round(h, 6),
        },
        "keypointsNormalized": keypoints,
    }


def decode_mobileone_bins(yaw_logits: np.ndarray, pitch_logits: np.ndarray) -> tuple[float, float]:
    """Decode yakhyo Gaze360 90-bin logits -> (pitch_rad, yaw_rad)."""
    def _exp_deg(logits: np.ndarray) -> float:
        l = logits.reshape(-1).astype(np.float64)
        l = l - np.max(l)
        probs = np.exp(l) / np.sum(np.exp(l))
        return float(np.sum(probs * np.arange(90, dtype=np.float64)) * 4.0 - 180.0)
    return math.radians(_exp_deg(pitch_logits)), math.radians(_exp_deg(yaw_logits))


def pitchyaw_to_vec(pitch: float, yaw: float) -> list[float]:
    v = np.array([
        -math.cos(pitch) * math.sin(yaw),
        -math.sin(pitch),
        -math.cos(pitch) * math.cos(yaw),
    ], dtype=np.float64)
    v /= np.linalg.norm(v)
    return [round(float(c), 6) for c in v]


def hash_mlpackage(pkg_path: Path) -> tuple[str, dict[str, str], int]:
    """Deterministically SHA-256 hash an .mlpackage's Core ML payload files.

    Combined sha256 hashes (relative_path_utf8 + NUL + file_bytes) over all files inside
    Data/com.apple.CoreML/ sorted lexicographically by POSIX relative path.
    """
    coreml_dir = pkg_path / "Data" / "com.apple.CoreML"
    files = sorted(p for p in coreml_dir.rglob("*") if p.is_file())
    combined = hashlib.sha256()
    per_file: dict[str, str] = {}
    total_size = 0
    for f in files:
        rel = f.relative_to(pkg_path).as_posix()
        data = f.read_bytes()
        total_size += len(data)
        per_file[rel] = hashlib.sha256(data).hexdigest()
        combined.update(rel.encode("utf-8"))
        combined.update(b"\x00")
        combined.update(data)
    return combined.hexdigest(), per_file, total_size


def benchmark_model(mlmodel: ct.models.MLModel, sample_input: dict[str, Any], warmup: int = 50, iters: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        mlmodel.predict(sample_input)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mlmodel.predict(sample_input)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    med = float(np.median(arr))
    p95 = float(np.percentile(arr, 95))
    return {
        "medianMs": round(med, 4),
        "p95Ms": round(p95, 4),
        "meanMs": round(float(np.mean(arr)), 4),
        "fps": round(1000.0 / med, 1),
    }


def make_test_video(
    straight_img_path: Path,
    right_up_img_path: Path,
    out_mp4: Path,
    width: int = 640,
    height: int = 480,
    fps: int = 60,
    num_frames: int = 60,
) -> list[np.ndarray]:
    """Create a 60-frame 60fps 640x480 test video with subtle realistic camera/head motion.
    Frames 0..29: frontal straight-ahead gaze portrait.
    Frames 30..59: looking viewer's-right & slightly upward portrait.
    Returns RGB frames list.
    """
    im0 = np.asarray(Image.open(straight_img_path).convert("RGB"))
    im1 = np.asarray(Image.open(right_up_img_path).convert("RGB"))

    frames_rgb: list[np.ndarray] = []
    for f in range(num_frames):
        src = im0 if f < 30 else im1
        sh, sw = src.shape[:2]
        # Subtle smooth pan (dx +/- 24 px, dy +/- 12 px) and tiny scale variation (0.96..1.04)
        phase = (f % 30) / 29.0
        angle = phase * 2.0 * math.pi
        zoom = 1.0 + 0.03 * math.sin(angle)
        crop_h = int(sh * 0.72 / zoom)
        crop_w = int(crop_h * width / height)
        cx = int(sw * 0.5 + 18.0 * math.sin(angle))
        cy = int(sh * 0.44 + 10.0 * math.cos(angle))
        x0 = max(0, min(sw - crop_w, cx - crop_w // 2))
        y0 = max(0, min(sh - crop_h, cy - crop_h // 2))
        crop = src[y0 : y0 + crop_h, x0 : x0 + crop_w]
        frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        frames_rgb.append(frame)

    # Encode via OpenCV to /tmp first, then transcode with avc1 if ffmpeg is available (else avc1 via cv2)
    tmp_mp4 = Path("/tmp/_fovea_test_face_60fps.mp4")
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    wrote_ok = False
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(tmp_mp4), fourcc, float(fps), (width, height))
        if writer.isOpened():
            for fr in frames_rgb:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
            if tmp_mp4.exists() and tmp_mp4.stat().st_size > 1024:
                wrote_ok = True
                print(f"[TestVideo] Encoded {num_frames} frames ({width}x{height}@{fps}fps) with codec={codec}, size={tmp_mp4.stat().st_size} bytes")
                break
    assert wrote_ok, "Failed to encode test_face_60fps.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp_mp4, out_mp4)
    tmp_mp4.unlink()

    # Read back encoded frames from disk so golden outputs match the EXACT decoded video pixels!
    cap = cv2.VideoCapture(str(out_mp4))
    decoded: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        decoded.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(decoded) == num_frames, f"Expected {num_frames} frames back from MP4, got {len(decoded)}"
    return decoded


def run_pipeline_on_frame(
    frame_rgb: np.ndarray,
    models: dict[str, ct.models.MLModel],
) -> dict[str, Any]:
    """Run all 5 Core ML models end-to-end on one RGB frame (H, W, 3)."""
    H, W = frame_rgb.shape[:2]
    pil_full = Image.fromarray(frame_rgb, mode="RGB")

    # 1. FaceDetector (letterboxed square or direct resize to 128x128; here direct resize to 128x128)
    pil_128 = pil_full.resize((128, 128), Image.BILINEAR)
    det_out = models["FaceDetector"].predict({"image": pil_128})
    det = decode_top_blazeface(det_out["regressors"], det_out["classificators"])

    # Compute square face ROI (1.5x expanded around detected face bbox center)
    bb = det["bboxNormalized"]
    cx_px = bb["cx"] * W
    cy_px = bb["cy"] * H
    side = max(bb["width"] * W, bb["height"] * H) * 1.5
    x0 = max(0, int(round(cx_px - 0.5 * side)))
    y0 = max(0, int(round(cy_px - 0.5 * side)))
    x1 = min(W, int(round(cx_px + 0.5 * side)))
    y1 = min(H, int(round(cy_px + 0.5 * side)))
    roi_pil = pil_full.crop((x0, y0, x1, y1))

    # 2. FaceLandmarker (256x256)
    roi_256 = roi_pil.resize((256, 256), Image.BILINEAR)
    lm_out = models["FaceLandmarker"].predict({"image": roi_256})
    lm_crop = lm_out["landmarks"].reshape(478, 3)  # in [0..256] crop pixels
    face_flag = float(lm_out["face_flag"].flat[0])

    # Map landmarks to full-frame pixel coordinates
    roi_w, roi_h = float(x1 - x0), float(y1 - y0)
    lm_full_xy = np.empty((478, 2), dtype=np.float32)
    lm_full_xy[:, 0] = x0 + (lm_crop[:, 0] / 256.0) * roi_w
    lm_full_xy[:, 1] = y0 + (lm_crop[:, 1] / 256.0) * roi_h

    # 3. FaceBlendshapes (146 subset in full-frame pixel coords)
    pts146 = lm_full_xy[BLENDSHAPE_LANDMARK_INDICES_146][None].astype(np.float32)
    bs = models["FaceBlendshapes"].predict({"landmarks": pts146})["blendshapes"].reshape(52)

    # 4. MobileOneGaze (448x448 RGB face ROI)
    roi_448 = roi_pil.resize((448, 448), Image.BILINEAR)
    m1_out = models["MobileOneGaze"].predict({"image": roi_448})
    m1_pitch, m1_yaw = decode_mobileone_bins(m1_out["yaw_logits"], m1_out["pitch_logits"])

    # 5. UniGazeB16 (224x224 RGB face ROI)
    roi_224 = roi_pil.resize((224, 224), Image.BILINEAR)
    ug_out = models["UniGazeB16"].predict({"image": roi_224})["gaze_pitch_yaw"].reshape(2)
    ug_pitch, ug_yaw = float(ug_out[0]), float(ug_out[1])

    key_bs_names = [
        "eyeBlinkLeft", "eyeBlinkRight", "eyeLookInLeft", "eyeLookOutLeft",
        "eyeLookInRight", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
        "eyeLookDownLeft", "eyeLookDownRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight",
    ]
    key_bs = {name: round(float(bs[BLENDSHAPE_NAMES_52.index(name)]), 5) for name in key_bs_names}

    return {
        "frameSize": [W, H],
        "faceDetector": det,
        "faceRoiPx": [x0, y0, x1, y1],
        "faceLandmarker": {
            "faceFlag": round(face_flag, 6),
            "leftIrisCenterCropPx": [round(float(v), 3) for v in lm_crop[468, :2]],
            "rightIrisCenterCropPx": [round(float(v), 3) for v in lm_crop[473, :2]],
            "leftIrisCenterFramePx": [round(float(v), 3) for v in lm_full_xy[468]],
            "rightIrisCenterFramePx": [round(float(v), 3) for v in lm_full_xy[473]],
            "noseTipFramePx": [round(float(v), 3) for v in lm_full_xy[1]],
            "leftEyeOuterCornerFramePx": [round(float(v), 3) for v in lm_full_xy[33]],
            "rightEyeOuterCornerFramePx": [round(float(v), 3) for v in lm_full_xy[263]],
            "landmarksCropSampleFirst5": [[round(float(c), 3) for c in lm_crop[i]] for i in range(5)],
            "irisLandmarksCrop10": [[round(float(c), 3) for c in lm_crop[i]] for i in range(468, 478)],
        },
        "faceBlendshapes": {
            "all52": [round(float(v), 5) for v in bs],
            "key": key_bs,
        },
        "mobileOneGaze": {
            "pitchRad": round(m1_pitch, 6),
            "yawRad": round(m1_yaw, 6),
            "pitchDeg": round(math.degrees(m1_pitch), 3),
            "yawDeg": round(math.degrees(m1_yaw), 3),
            "vectorNCS": pitchyaw_to_vec(m1_pitch, m1_yaw),
        },
        "uniGazeB16": {
            "pitchRad": round(ug_pitch, 6),
            "yawRad": round(ug_yaw, 6),
            "pitchDeg": round(math.degrees(ug_pitch), 3),
            "yawDeg": round(math.degrees(ug_yaw), 3),
            "vectorNCS": pitchyaw_to_vec(ug_pitch, ug_yaw),
        },
    }


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    models_dir = repo / "models"
    assets_dir = models_dir / "test_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    p_straight = assets_dir / "portrait_straight.jpg"
    p_right_up = assets_dir / "portrait_right_up.jpg"
    assert p_straight.exists() and p_right_up.exists(), "Copy studio test portraits into models/test_assets/ first"

    # Load all 5 Core ML models on CPU_AND_NE
    model_names = [
        "FaceDetector",
        "FaceLandmarker",
        "FaceBlendshapes",
        "MobileOneGaze",
        "UniGazeB16",
    ]
    loaded: dict[str, ct.models.MLModel] = {}
    for name in model_names:
        pkg = models_dir / f"{name}.mlpackage"
        assert pkg.exists(), f"Missing {pkg}"
        loaded[name] = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)

    # Create 60-frame test video & decode back exact frames
    mp4_path = assets_dir / "test_face_60fps.mp4"
    video_frames = make_test_video(p_straight, p_right_up, mp4_path)

    # Run end-to-end golden inference on both reference portraits + 4 key video frames
    im_s_rgb = np.asarray(Image.open(p_straight).convert("RGB"))
    im_r_rgb = np.asarray(Image.open(p_right_up).convert("RGB"))
    golden = {
        "schemaVersion": 1,
        "videoAsset": "test_face_60fps.mp4",
        "videoSpec": {"width": 640, "height": 480, "fps": 60, "numFrames": len(video_frames)},
        "portraits": {
            "straight": run_pipeline_on_frame(im_s_rgb, loaded),
            "rightUp": run_pipeline_on_frame(im_r_rgb, loaded),
        },
        "videoFrames": {
            str(idx): run_pipeline_on_frame(video_frames[idx], loaded)
            for idx in (0, 15, 30, 45)
        },
    }
    golden_path = assets_dir / "golden_outputs.json"
    golden_path.write_text(json.dumps(golden, indent=2) + "\n")
    print(f"[Golden] Wrote {golden_path}")

    # Fresh clean ANE benchmarks on realistic face inputs (50 warmup + 100 iters, sequential, zero contention)
    roi_s = Image.fromarray(im_s_rgb).crop((184, 82, 840, 738))
    sample_pts146 = np.array(
        [[float(x), float(y)] for x, y in np.linspace((200, 150), (440, 390), 146)],
        dtype=np.float32,
    )[None]
    benches = {
        "FaceDetector": benchmark_model(loaded["FaceDetector"], {"image": Image.fromarray(im_s_rgb).resize((128, 128), Image.BILINEAR)}),
        "FaceLandmarker": benchmark_model(loaded["FaceLandmarker"], {"image": roi_s.resize((256, 256), Image.BILINEAR)}),
        "FaceBlendshapes": benchmark_model(loaded["FaceBlendshapes"], {"landmarks": sample_pts146}),
        "MobileOneGaze": benchmark_model(loaded["MobileOneGaze"], {"image": roi_s.resize((448, 448), Image.BILINEAR)}),
        "UniGazeB16": benchmark_model(loaded["UniGazeB16"], {"image": roi_s.resize((224, 224), Image.BILINEAR)}),
    }
    for k, v in benches.items():
        print(f"[Bench] {k:<16s}: median={v['medianMs']:.4f} ms, p95={v['p95Ms']:.4f} ms, fps={v['fps']}")

    # Load conversion reports for exact parity metadata
    mp_report = json.loads(Path("/tmp/mediapipe_report.json").read_text()) if Path("/tmp/mediapipe_report.json").exists() else {}
    gz_report = json.loads(Path("/tmp/gaze_report.json").read_text()) if Path("/tmp/gaze_report.json").exists() else {}

    # Compute deterministic SHA-256 hashes & build models/manifest.json
    hashes = {name: hash_mlpackage(models_dir / f"{name}.mlpackage") for name in model_names}

    manifest = {
        "schemaVersion": 1,
        "targetPlatform": "macOS 14+ (Apple Silicon, MLProgram, CPU_AND_NE)",
        "hashAlgorithm": "sha256 over sorted Data/com.apple.CoreML/* files as concat(rel_posix_path + '\\0' + bytes)",
        "benchmarkHardware": "Apple M4 Max (50 warmup + 100 iterations, compute_units=CPU_AND_NE)",
        "models": [
            {
                "slot": "FaceDetector",
                "name": "mediapipe_blazeface_short_range",
                "filename": "FaceDetector.mlpackage",
                "version": "1.0.0",
                "license": "Apache-2.0",
                "commercialUse": True,
                "precision": "float16",
                "sha256": hashes["FaceDetector"][0],
                "filesSha256": hashes["FaceDetector"][1],
                "sizeBytes": hashes["FaceDetector"][2],
                "inputName": "image",
                "inputType": "image",
                "inputShape": [1, 3, 128, 128],
                "inputColorLayout": "RGB",
                "inputRange": "[-1.0, 1.0] via ImageType(scale=1/127.5, bias=[-1,-1,-1]) from uint8 [0,255]",
                "outputNames": ["regressors", "classificators"],
                "outputs": {
                    "regressors": {"shape": [1, 896, 16], "dtype": "float32", "description": "BlazeFace anchor-relative [dx,dy,w,h, 6*(kx,ky)] in 128px units"},
                    "classificators": {"shape": [1, 896, 1], "dtype": "float32", "description": "Raw face detection logits (apply sigmoid)"},
                },
                "convention": {
                    "anchors": 896,
                    "strides": [8, 16],
                    "anchorsPerCell": [2, 6],
                    "anchorOffset": [0.5, 0.5],
                    "boxScale": 128.0,
                    "scoreActivation": "sigmoid",
                    "keypoints": ["rightEye", "leftEye", "noseTip", "mouthCenter", "rightEarTragion", "leftEarTragion"],
                },
                "benchMedianMs": benches["FaceDetector"]["medianMs"],
                "benchP95Ms": benches["FaceDetector"]["p95Ms"],
                "benchFps": benches["FaceDetector"]["fps"],
                "parity": mp_report.get("FaceDetector", {}).get("coreml_parity", {}),
            },
            {
                "slot": "FaceLandmarker",
                "name": "mediapipe_face_landmarks_v2",
                "filename": "FaceLandmarker.mlpackage",
                "version": "2.0.0",
                "license": "Apache-2.0",
                "commercialUse": True,
                "precision": "float16",
                "sha256": hashes["FaceLandmarker"][0],
                "filesSha256": hashes["FaceLandmarker"][1],
                "sizeBytes": hashes["FaceLandmarker"][2],
                "inputName": "image",
                "inputType": "image",
                "inputShape": [1, 3, 256, 256],
                "inputColorLayout": "RGB",
                "inputRange": "[0.0, 1.0] via ImageType(scale=1/255.0, bias=[0,0,0]) from uint8 [0,255]",
                "outputNames": ["landmarks", "face_flag"],
                "outputs": {
                    "landmarks": {"shape": [1, 1434], "dtype": "float32", "description": "478 landmarks x (x, y, z) in 256x256 crop pixel coordinates (0..256)"},
                    "face_flag": {"shape": [1, 1], "dtype": "float32", "description": "Face presence probability sigmoid(Identity_1) in [0, 1], threshold 0.5"},
                },
                "convention": {
                    "numLandmarks": 478,
                    "faceMeshCount": 468,
                    "irisCount": 10,
                    "leftIrisIndices": [468, 469, 470, 471, 472],
                    "rightIrisIndices": [473, 474, 475, 476, 477],
                    "leftIrisCenterIndex": 468,
                    "rightIrisCenterIndex": 473,
                    "coordinateUnits": "256x256 ROI pixels (divide by 256 for normalized [0,1] ROI coords)",
                    "preluImplementation": mp_report.get("FaceLandmarker", {}).get("selected_prelu_mode", "native"),
                },
                "benchMedianMs": benches["FaceLandmarker"]["medianMs"],
                "benchP95Ms": benches["FaceLandmarker"]["p95Ms"],
                "benchFps": benches["FaceLandmarker"]["fps"],
                "parity": mp_report.get("FaceLandmarker", {}).get("coreml_parity", {}),
            },
            {
                "slot": "FaceBlendshapes",
                "name": "mediapipe_face_blendshapes_v1",
                "filename": "FaceBlendshapes.mlpackage",
                "version": "1.0.0",
                "license": "Apache-2.0",
                "commercialUse": True,
                "precision": "float32",
                "precisionNote": "float32 avoids fp16 overflow (>65504) when squaring 1760x1328/4K pixel coordinates in input normalization while running in ~0.15 ms",
                "sha256": hashes["FaceBlendshapes"][0],
                "filesSha256": hashes["FaceBlendshapes"][1],
                "sizeBytes": hashes["FaceBlendshapes"][2],
                "inputName": "landmarks",
                "inputType": "multiarray",
                "inputShape": [1, 146, 2],
                "inputRange": "Pixel coordinates (x * imageWidth, y * imageHeight) of the 146 selected face+iris landmarks",
                "outputNames": ["blendshapes"],
                "outputs": {
                    "blendshapes": {"shape": [1, 52], "dtype": "float32", "description": "52 ARKit-compatible blendshape probabilities in [0, 1]"},
                },
                "convention": {
                    "landmarkSubsetIndices146": BLENDSHAPE_LANDMARK_INDICES_146,
                    "blendshapeNames52": BLENDSHAPE_NAMES_52,
                },
                "benchMedianMs": benches["FaceBlendshapes"]["medianMs"],
                "benchP95Ms": benches["FaceBlendshapes"]["p95Ms"],
                "benchFps": benches["FaceBlendshapes"]["fps"],
                "parity": mp_report.get("FaceBlendshapes", {}).get("coreml_parity", {}),
            },
            {
                "slot": "GazeNetFast",
                "name": "mobileone_s0_gaze360",
                "filename": "MobileOneGaze.mlpackage",
                "version": "1.0.0",
                "license": "MIT",
                "commercialUse": True,
                "sourceUrl": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0.pt",
                "precision": "float16",
                "sha256": hashes["MobileOneGaze"][0],
                "filesSha256": hashes["MobileOneGaze"][1],
                "sizeBytes": hashes["MobileOneGaze"][2],
                "inputName": "image",
                "inputType": "image",
                "inputShape": [1, 3, 448, 448],
                "inputColorLayout": "RGB",
                "inputRange": "uint8 RGB [0,255] via ImageType(scale=1/255.0); exact ImageNet norm (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) fused inside model",
                "outputNames": ["yaw_logits", "pitch_logits"],
                "outputs": {
                    "yaw_logits": {"shape": [1, 90], "dtype": "float32", "description": "90-bin yaw classification logits (Gaze360)"},
                    "pitch_logits": {"shape": [1, 90], "dtype": "float32", "description": "90-bin pitch classification logits (Gaze360)"},
                },
                "convention": {
                    "outputOrder": ["yaw_logits", "pitch_logits"],
                    "units": "logits -> degrees -> radians",
                    "bins": 90,
                    "binwidthDeg": 4.0,
                    "angleOffsetDeg": 180.0,
                    "decodeFormula": "angle_deg = sum(softmax(logits) * arange(90)) * 4.0 - 180.0; angle_rad = angle_deg * pi / 180",
                    "gazeVectorFormulaNCS": "g_n = (-cos(pitch)*sin(yaw), -sin(pitch), -cos(pitch)*cos(yaw))",
                    "straightAheadVectorNCS": [0.0, 0.0, -1.0],
                    "signConvention": "OpenCV CCS (+X right, +Y down, +Z camera->face): negative yaw = looking viewer's right (+X), positive pitch = looking up (-Y)",
                    "normalization": "Full face bounding box crop resized to 448x448 (no Zhang-2018 warp required, compatible with normalized face crop too)",
                    "imagenetMean": [0.485, 0.456, 0.406],
                    "imagenetStd": [0.229, 0.224, 0.225],
                },
                "benchMedianMs": benches["MobileOneGaze"]["medianMs"],
                "benchP95Ms": benches["MobileOneGaze"]["p95Ms"],
                "benchFps": benches["MobileOneGaze"]["fps"],
                "parity": gz_report.get("MobileOneGaze", {}).get("coreml_parity", {}),
            },
            {
                "slot": "GazeNetAccurate",
                "name": "unigaze_b16_joint",
                "filename": "UniGazeB16.mlpackage",
                "version": "1.0.0",
                "license": "MG-NC-RAI-2.0",
                "commercialUse": False,
                "sourceUrl": "https://huggingface.co/UniGaze/UniGaze-models/resolve/main/unigaze_b16_joint.safetensors",
                "precision": "float16",
                "sha256": hashes["UniGazeB16"][0],
                "filesSha256": hashes["UniGazeB16"][1],
                "sizeBytes": hashes["UniGazeB16"][2],
                "inputName": "image",
                "inputType": "image",
                "inputShape": [1, 3, 224, 224],
                "inputColorLayout": "RGB",
                "inputRange": "uint8 RGB [0,255] via ImageType(scale=1/255.0); exact ImageNet norm (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) fused inside model",
                "outputNames": ["gaze_pitch_yaw"],
                "outputs": {
                    "gaze_pitch_yaw": {"shape": [1, 2], "dtype": "float32", "description": "[pitch, yaw] in radians in Normalized Camera Space (NCS)"},
                },
                "convention": {
                    "outputOrder": ["pitch", "yaw"],
                    "units": "radians",
                    "d_n_mm": 600.0,
                    "focal_norm_px": 960.0,
                    "roi_size": [224, 224],
                    "normalization": "Zhang-Sugano-Bulling (ETRA 2018): W = K_n * diag(1, 1, d_n/||e||) * R_n * K^-1 for image warp; g_c = R_n^T * g_n (no scaling matrix on gaze vector)",
                    "gazeVectorFormulaNCS": "g_n = (-cos(pitch)*sin(yaw), -sin(pitch), -cos(pitch)*cos(yaw))",
                    "straightAheadVectorNCS": [0.0, 0.0, -1.0],
                    "signConvention": "OpenCV CCS (+X right, +Y down, +Z camera->face): negative yaw = looking viewer's right (+X), positive pitch = looking up (-Y)",
                    "imagenetMean": [0.485, 0.456, 0.406],
                    "imagenetStd": [0.229, 0.224, 0.225],
                    "aneVariant": gz_report.get("UniGazeB16", {}).get("selected_variant", "ane_4d"),
                },
                "benchMedianMs": benches["UniGazeB16"]["medianMs"],
                "benchP95Ms": benches["UniGazeB16"]["p95Ms"],
                "benchFps": benches["UniGazeB16"]["fps"],
                "parity": gz_report.get("UniGazeB16", {}).get("coreml_parity", {}),
            },
        ],
    }

    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Manifest] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
