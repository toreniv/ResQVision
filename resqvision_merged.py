# ============================================================
# הערות קריאה בעברית - מפת הקוד
# ============================================================
# הקובץ ארוך כי הוא מרכז כמה שכבות של המערכת במקום אחד:
#
# 1) Vision:
#    YOLO מזהה אנשים ומחזיר Bounding Boxes.
#    YOLO-Pose מוסיף 17 נקודות שלד לכל אדם.
#    CLIP בודק Crops של גוף/גפיים ומפיק ציון חזותי לכיוון WOUNDED/HEALTHY.
#    Relation-aware correction מנסה להבדיל בין פצוע לבין אדם שמטפל בו.
#
# 2) ResQBand + Feature Fusion:
#    לכל חייל נבנים 8 פיצ'רים:
#    HR risk, SpO2 risk, HRV risk, PPG quality,
#    CV confidence, bbox area, bbox aspect ratio, visual injury score.
#
# 3) Live Attention בפייתון/PyTorch:
#    X[N,8] מוכפל בשלוש מטריצות הקרנה WQ/WK/WV בגודל [8,64].
#    מתקבלים Q,K,V בגודל [N,64].
#    לאחר מכן מחושב Scaled Dot-Product Attention על ה-device הזמין.
#
# 4) Custom CUDA Benchmark:
#    בתוך RESQVISION_CUDA_CODE נמצא המימוש העצמי ב-CUDA C/C++.
#    יש CPU reference, CUDA Basic ו-CUDA Tiled עם Shared Memory.
#    זהו החלק המרכזי של עבודת ההאצה בקורס.
#
# 5) Flask + Dashboard:
#    Flask חושף API. הדשבורד שולח תמונה, מקבל detections + telemetry + risk,
#    ומציג תוצאות, טבלאות, מפה וגרפים.
#
# חשוב: לא שיניתי כאן את הלוגיקה. ההערות נועדו להסביר מה כל חלק עושה בפועל.
# ============================================================

# ============================================================
# ResQVision - FINAL TWO-FILE VERSION (Local PC + Colab)
# Browser Transformers.js primary detection + CUDA fusion server
# V7: clickable tactical-map soldiers + instant medical drill-down + casualty-aware simulated telemetry
# Server runs adaptive High-Res YOLO in Server Accuracy Mode
# ============================================================

# ----------------------------
# 1. Install dependencies
# ----------------------------
# !pip -q install flask flask-cors pillow ultralytics

# ----------------------------
# 2. Imports
# ----------------------------
import json
import time
import math
import socket
import threading
import traceback
import csv
import os
import random
import shutil
import subprocess
import zipfile
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import google.colab  # type: ignore
    IN_COLAB = True
except Exception:
    IN_COLAB = Path("/content").exists()

# הסבר: לפני שהמערכת עולה, בודקים אילו ספריות חסרות.
# רק ספרייה שלא קיימת מותקנת. כך אותו קובץ יכול לרוץ גם מקומית וגם ב-Colab.
def _ensure_python_dependencies() -> None:
    """Install only missing runtime packages. Keeps the project to a single .py file."""
    import importlib.util
    module_to_package = {
        "flask": "flask",
        "flask_cors": "flask-cors",
        "PIL": "pillow",
        "ultralytics": "ultralytics",
        "torch": "torch",
        "matplotlib": "matplotlib",
        "transformers": "transformers",
    }
    missing = [pkg for mod, pkg in module_to_package.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[SETUP] Installing missing packages: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

_ensure_python_dependencies()

import torch
import torch.nn.functional as F
from PIL import Image

from flask import Flask, request, jsonify, send_file, Response
from werkzeug.utils import secure_filename
import uuid
import traceback
from flask_cors import CORS

try:
    from IPython.display import HTML, display
except Exception:
    HTML = None
    display = None


# ============================================================
# 3. Configuration
# ============================================================

APP_NAME = "ResQVision"
D_MODEL = 64
SEED = 42

RUNTIME_DIR   = Path("/content/resqvision_runtime") if IN_COLAB else Path("resqvision_runtime")
UPLOAD_DIR    = RUNTIME_DIR / "uploads"
OUTPUT_DIR    = RUNTIME_DIR / "outputs"
DEBUG_DIR     = RUNTIME_DIR / "debug"

RISK_JSON_PATH  = OUTPUT_DIR / "risk_scores.json"
FUSED_JSON_PATH = OUTPUT_DIR / "fused_output.json"
BROWSER_JSON_PATH = DEBUG_DIR / "browser_detections.json"
LAST_IMAGE_POINTER_PATH = DEBUG_DIR / "last_uploaded_image.json"
SERVER_ACCURACY_JSON_PATH = DEBUG_DIR / "server_accuracy_detections.json"
RESQBAND_TELEMETRY_JSON_PATH = DEBUG_DIR / "resqband_telemetry.json"
RESQBAND_TELEMETRY_META_PATH = DEBUG_DIR / "resqband_telemetry_meta.json"

# The live multimodal ranking is an academic prototype, not a clinical device.
# ResQBand telemetry can come from:
# - "demo": deterministic synthetic vital signs for presentation/testing
# - "external": JSON records posted by a future LoRa/BG95 gateway
DEFAULT_TELEMETRY_SOURCE = "demo"

RUN_CUDA_ON_STARTUP = False
CUDA_SOURCE_MODE = "embedded_or_upload"
CUDA_EXE_PATH = RUNTIME_DIR / "resqvision_cuda"
CUDA_SOURCE_PATH = RUNTIME_DIR / "resqvision.cu"

BENCHMARK_RESULTS_CSV = OUTPUT_DIR / "benchmark_results.csv"
BENCHMARK_RESULTS_JSON = OUTPUT_DIR / "benchmark_results.json"
RISK_RANKING_CSV = OUTPUT_DIR / "risk_ranking.csv"
RISK_RANKING_JSON = OUTPUT_DIR / "risk_ranking.json"
ATTENTION_STATS_CSV = OUTPUT_DIR / "attention_stats.csv"
ATTENTION_STATS_JSON = OUTPUT_DIR / "attention_stats.json"
BENCHMARK_SUMMARY_JSON = OUTPUT_DIR / "benchmark_summary.json"
PERFORMANCE_REPORT_MD = OUTPUT_DIR / "performance_report.md"
FULL_ARTIFACTS_ZIP = OUTPUT_DIR / "resqvision_full_artifacts.zip"
PLOTS_DIR = OUTPUT_DIR / "plots"
BENCHMARK_VALIDATION_JSON = OUTPUT_DIR / "benchmark_validation.json"

YOLO_MODEL = None
YOLO_MODEL_NAME = None
YOLO_LOAD_ERROR = None

# Zero-shot visual injury classifier used after person detection.
# This is intended for the academic demo only. It detects visual cues associated
# with injury; it is not a medical diagnosis and is not clinically validated.
INJURY_MODEL = None
INJURY_PROCESSOR = None
INJURY_MODEL_ERROR = None
INJURY_MODEL_NAME = "openai/clip-vit-base-patch32"
INJURY_CLASSIFIER_VERSION = "pose_localized_relation_v4"

# Lightweight pose model used as an auxiliary signal. It is intentionally small
# because the main server detector may already be running a large YOLO model.
# If pose weights cannot be loaded, the pipeline falls back to CLIP-only mode.
POSE_MODEL = None
POSE_MODEL_ERROR = None
POSE_MODEL_NAME = "yolov8n-pose.pt"
POSE_CONF = 0.12
POSE_KPT_CONF = 0.20
POSE_IMGSZ = 1280


# V4 keeps the stable V1-style baseline, but adds two signals that are much
# better localized than scene-level CLIP prompts:
#   1) YOLO pose keypoints, used to crop the detected soldier's own limbs/torso.
#   2) Pairwise person relations, used to distinguish a casualty from the helper
#      standing or kneeling next to that casualty.
# This specifically avoids treating two nearby real people as "duplicate boxes".
INJURY_BASE_PAD_RATIO = 0.05
INJURY_TIGHT_PAD_RATIO = 0.01
INJURY_CONTEXT_PAD_RATIO = 0.12
INJURY_WOUNDED_THRESHOLD = 0.50

# Baseline prompts are intentionally close to V1 because that version separated
# active soldiers well in the current demo scene.
INJURY_BASE_WOUNDED_PROMPTS = [
    "a wounded soldier needing medical assistance",
    "an injured soldier lying on the ground",
    "a soldier receiving medical treatment for an injury",
    "a soldier holding or protecting an injured arm or leg",
]
INJURY_BASE_HEALTHY_PROMPTS = [
    "a healthy uninjured soldier in combat",
    "an alert soldier standing or moving normally",
    "an uninjured soldier aiming a weapon",
    "a healthy soldier kneeling or taking cover",
]

# Strong self-injury cues. These are used as a BOOST only when CLIP sees visual
# evidence on the detected person's own body.
INJURY_SELF_PROMPTS = [
    "a wounded soldier with a blood stained bandage on his own arm or leg",
    "a wounded soldier clutching his own bandaged injured arm in pain",
    "a soldier pressing his own bleeding wound",
    "a visibly injured soldier with blood or a medical dressing on his own body",
    "an injured soldier lying down with a visible bandage or blood stain",
    "a wounded seated soldier protecting his own injured limb",
]

# Clear active/healthy actions. These act as a VETO against weak false-positive
# injury evidence caused by kneeling, crouching or weapon-ready postures.
INJURY_ACTIVE_PROMPTS = [
    "an uninjured soldier actively aiming a rifle",
    "an alert healthy soldier kneeling behind cover with a weapon",
    "an uninjured soldier standing and walking normally",
    "a healthy soldier moving tactically with a rifle",
    "an uninjured soldier crouching in a combat position",
]

# Special helper/medic semantics. This is aimed at the classic crowded-scene
# failure where the medic is labeled wounded because the casualty is nearby.
INJURY_HELPER_PROMPTS = [
    "an uninjured medic treating another wounded soldier",
    "a healthy soldier helping another injured soldier",
    "an uninjured soldier kneeling beside a casualty and giving first aid",
    "a soldier treating another person's injured leg while remaining uninjured",
]

# Conservative correction strengths. The baseline still owns the decision.
INJURY_SELF_BOOST_START = 0.62
INJURY_SELF_BOOST_MAX = 0.32
INJURY_ACTIVE_VETO_START = 0.60
INJURY_ACTIVE_VETO_MAX = 0.24
INJURY_HELPER_VETO_START = 0.58
INJURY_HELPER_VETO_MAX = 0.28

# Localized wound prompts are evaluated on pose-guided body-part crops.
# This is the key V4 change: a small bandage on an arm/leg is no longer diluted
# by the entire person crop or by a nearby casualty inside the context crop.
INJURY_LOCAL_WOUND_PROMPTS = [
    "a blood stained medical bandage wrapped around a soldier's arm",
    "a blood stained medical bandage wrapped around a soldier's leg",
    "visible bleeding on a soldier's injured arm",
    "visible bleeding on a soldier's injured leg",
    "a medical dressing covering a wound on a soldier's limb",
    "blood on a wound or bandage on military clothing",
]
INJURY_LOCAL_CLEAN_PROMPTS = [
    "a clean uninjured soldier's arm in military uniform",
    "a clean uninjured soldier's leg in military uniform",
    "military clothing without blood or a medical bandage",
    "a normal uninjured limb in combat uniform",
    "clean tactical clothing with no visible wound",
]

# V4 calibration. Local body evidence is allowed to recover a missed casualty,
# while helper suppression becomes strong only when another nearby person has
# clearly stronger casualty evidence.
INJURY_LOCAL_BOOST_START = 0.56
INJURY_LOCAL_STRONG = 0.66
INJURY_RELATION_HELPER_START = 0.54
INJURY_RELATION_VETO_MAX = 0.34
INJURY_RELATION_NEAR_MIN = 0.22


YOLO_ALLOWED_MODELS = {
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
}

def default_yolo_model_name() -> str:
    """Automatic YOLO choice for the current Python runtime."""
    if IN_COLAB and torch.cuda.is_available():
        return "yolov8x.pt"
    if torch.cuda.is_available():
        return "yolov8m.pt"
    return "yolov8s.pt"

for _d in [UPLOAD_DIR, OUTPUT_DIR, DEBUG_DIR, PLOTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Live multimodal Attention projection.
# The raw multimodal vector has 8 meaningful features. Instead of repeating it
# eight times to reach d=64, the prototype now uses three explicit linear
# projections:
#
#   Q = X W_Q,  K = X W_K,  V = X W_V
#
# W_Q/W_K/W_V are deterministic fixed Xavier-initialized matrices in the demo.
# In a trained Transformer these matrices would be learned from data.
_QKV_PROJECTION_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

# הסבר על Linear Projection ל-Q/K/V:
# וקטור הקלט לכל חייל מכיל 8 פיצ'רים בלבד, אבל Attention עובד כאן בממד 64.
# לכן יוצרים שלוש מטריצות WQ, WK, WV בגודל 8x64 ומבצעים:
# Q=X@WQ, K=X@WK, V=X@WV.
# בדמו המשקולות אינן נלמדות. הן נוצרות פעם אחת בצורה דטרמיניסטית
# (אותו SEED -> אותן מטריצות), כדי שהדמו יחזיר תוצאה שחוזרת על עצמה.
def _fixed_qkv_projection_matrices(
    input_dim: int,
    d_model: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic fixed 8->64 Q/K/V projection matrices.

    This removes the previous artificial feature repetition while keeping the
    live prototype reproducible. The matrices are fixed, not trained.
    """
    key = (int(input_dim), int(d_model), str(device))
    if key in _QKV_PROJECTION_CACHE:
        return _QKV_PROJECTION_CACHE[key]

    bound = math.sqrt(6.0 / float(input_dim + d_model))
    matrices = []

    # Separate deterministic seeds give Q, K and V distinct projections.
    for seed_offset in (101, 202, 303):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(SEED + seed_offset)

        weight_cpu = torch.empty(
            (input_dim, d_model),
            dtype=torch.float32,
            device="cpu",
        )
        weight_cpu.uniform_(-bound, bound, generator=generator)
        matrices.append(weight_cpu.to(device))

    result = (matrices[0], matrices[1], matrices[2])
    _QKV_PROJECTION_CACHE[key] = result
    return result


DEFAULT_EXPECTED_COUNT  = 5
CONFIRMED_MIN_DEFAULT   = 0.30
CANDIDATE_MIN_DEFAULT   = 0.05
MAP_SIZE = 1000

MAP_OBJECTS = {
    "uav": {"x": 510, "y": 130, "label": "UAV-1"},
    "evac_zones": [
        {"x": 200, "y": 800, "label": "EVAC A"},
        {"x": 850, "y": 750, "label": "EVAC D"},
        {"x": 150, "y": 500, "label": "EVAC C"},
    ],
    "squads": [
        {"x": 400, "y": 300, "label": "Alpha"},
        {"x": 700, "y": 250, "label": "Bravo"},
        {"x": 550, "y": 450, "label": "Charlie"},
        {"x": 300, "y": 600, "label": "Delta"},
        {"x": 800, "y": 400, "label": "Echo"},
    ],
    "relays": [
        {"x": 300, "y": 500, "label": "R2"},
        {"x": 600, "y": 350, "label": "R4"},
        {"x": 650, "y": 500, "label": "R5"},
    ],
    "risk_zones": [
        {"x": 450, "y": 350, "radius": 90, "level": "urgent"},
        {"x": 250, "y": 550, "radius": 70, "level": "urgent"},
    ],
}

print(f"[INIT] {APP_NAME}")
print(f"[INIT] Device : {DEVICE}")
print(f"[INIT] Runtime: {RUNTIME_DIR}")


# ============================================================
# 4. Utility functions
# ============================================================

def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))

def priority_from_score(score: float) -> str:
    s = clamp(score)
    if s >= 0.75: return "critical"
    if s >= 0.55: return "high"
    if s >= 0.35: return "medium"
    return "low"

def safe_json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def find_free_port(start_port: int = 5000, max_tries: int = 50) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port found")

# הסבר על המפה הטקטית:
# זה אינו GPS. לוקחים את מרכז ה-Bounding Box בתמונה,
# מנרמלים אותו לפי רוחב/גובה הפריים ומקרינים ל-Grid של המפה.
# לדוגמה: center_x / frame_width * 1000.
def bbox_to_map_coords(bbox, frame_width, frame_height, map_size=MAP_SIZE):
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    x_map = round((center_x / max(frame_width, 1)) * map_size, 1)
    y_map = round((center_y / max(frame_height, 1)) * map_size, 1)
    return x_map, y_map

def fallback_map_coords(index, total, map_size=MAP_SIZE):
    uav = MAP_OBJECTS.get("uav", {"x": map_size * 0.5, "y": map_size * 0.15})
    squads = MAP_OBJECTS.get("squads", [])
    anchors = [uav] + squads if squads else [uav]
    anchor = anchors[index % len(anchors)]
    rng = random.Random(1000 + index)
    offset_x = rng.uniform(-70, 70)
    offset_y = rng.uniform(-60, 90)
    x_map = max(20, min(map_size - 20, anchor["x"] + offset_x))
    y_map = max(20, min(map_size - 20, anchor["y"] + offset_y))
    return round(x_map, 1), round(y_map, 1)

def last_frame_size() -> Tuple[int, int]:
    try:
        if LAST_IMAGE_POINTER_PATH.exists():
            info = json.loads(LAST_IMAGE_POINTER_PATH.read_text(encoding="utf-8"))
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            if width > 0 and height > 0:
                return width, height
            stored_path = info.get("stored_path")
            if stored_path and Path(stored_path).exists():
                with Image.open(stored_path) as img:
                    return img.size
    except Exception:
        pass
    return MAP_SIZE, MAP_SIZE

# ============================================================
# 4b. YOLO Server High-Res Setup
# ============================================================

def box_iou_xyxy(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0: return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)

def box_center(box: List[int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0

def center_distance(a: List[int], b: List[int]) -> float:
    ax, ay = box_center(a)
    bx, by = box_center(b)
    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)

def resolve_yolo_model_name(requested_model: Optional[str] = None) -> str:
    requested = str(requested_model or "auto").strip()
    if requested.lower() == "auto":
        return default_yolo_model_name()
    if requested in YOLO_ALLOWED_MODELS:
        return requested
    raise ValueError(
        f"Unsupported YOLO model '{requested}'. "
        f"Choose one of: auto, {', '.join(sorted(YOLO_ALLOWED_MODELS))}"
    )

# הסבר על טעינת YOLO:
# המודל נטען פעם אחת ונשמר בזיכרון. אם המשתמש בוחר מודל אחר,
# המודל הקודם משתחרר. אם CUDA זמין, inference יישלח ל-GPU.
def load_yolo_model(requested_model: Optional[str] = None):
    """Load the selected Ultralytics model on the Python host.

    Local execution means local CPU/GPU. Colab execution means Colab CPU/GPU.
    Only one large YOLO model is kept loaded at a time.
    """
    global YOLO_MODEL, YOLO_MODEL_NAME, YOLO_LOAD_ERROR

    model_name = resolve_yolo_model_name(requested_model)
    if YOLO_MODEL is not None and YOLO_MODEL_NAME == model_name:
        return YOLO_MODEL

    if YOLO_MODEL is not None:
        YOLO_MODEL = None
        YOLO_MODEL_NAME = None
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    from ultralytics import YOLO
    try:
        print(f"[YOLO] Loading selected model: {model_name}")
        YOLO_MODEL = YOLO(model_name)
        YOLO_MODEL_NAME = model_name
        YOLO_LOAD_ERROR = None
        print(f"[YOLO] Loaded {model_name} on {'CUDA GPU' if torch.cuda.is_available() else 'CPU'}")
        return YOLO_MODEL
    except Exception as exc:
        YOLO_LOAD_ERROR = str(exc)
        YOLO_MODEL = None
        YOLO_MODEL_NAME = None
        raise RuntimeError(f"Could not load YOLO model {model_name}: {exc}") from exc



# הסבר על זיהוי האנשים:
# שלב 1: מריצים YOLO על התמונה המלאה.
# שלב 2: לפי גודל/כמות האנשים מחליטים אם צריך גם Tiles חופפים.
# Tiles עוזרים כאשר אנשים קטנים/רחוקים ועלולים להיעלם בהקטנת התמונה.
# שלב 3: מסננים Bounding Boxes לא תקינים ומסירים זיהויים כפולים.
# הפלט הוא רשימת אנשים, לכל אחד bbox + confidence.
def run_server_tiled_yolo(
    image_path: str,
    expected_count: Optional[int] = None,
    model_name: Optional[str] = None,
    detection_profile: str = "auto",
):
    """YOLO detection with scene-adaptive post-processing.

    Profiles:
      - auto: run one full-frame pass first, analyze the scene, then decide
              whether overlapping tiles are useful.
      - fast: low-latency full-frame pass, tiles only when an explicit
              expected_count is not reached.
      - balanced: high-quality full-frame pass plus conditional tiles.
      - crowd: high-recall full-frame pass plus overlapping tiles.

    In AUTO, expected_count=None means "do not force the detector to find more
    people". This avoids the previous behavior where a single close person could
    be rediscovered several times by overlapping tiles.
    """
    selected_model_name = resolve_yolo_model_name(model_name)
    model = load_yolo_model(selected_model_name)
    if not model:
        raise RuntimeError(f"Could not load any YOLO model: {YOLO_LOAD_ERROR}")

    profile = str(detection_profile or "auto").strip().lower()
    if profile not in {"auto", "fast", "balanced", "crowd"}:
        profile = "auto"

    expected_target: Optional[int]
    if expected_count is None:
        expected_target = None
    else:
        try:
            expected_target = max(1, int(expected_count))
        except Exception:
            expected_target = None

    started = time.perf_counter()
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    raw_boxes: List[Dict[str, Any]] = []
    pass_stats: List[Dict[str, Any]] = []

    # AUTO starts with a strong but not excessive full-frame pass.
    if profile == "auto":
        full_imgsz = min(1280, max(w, h))
        tile_imgsz = 960
        tile_overlap = 0.22
        max_tiles = 10
        detector_conf = 0.04
    elif profile == "fast":
        full_imgsz = min(960, max(w, h))
        tile_imgsz = 768
        tile_overlap = 0.18
        max_tiles = 4
        detector_conf = 0.07
    elif profile == "balanced":
        full_imgsz = min(1280, max(w, h))
        tile_imgsz = 896
        tile_overlap = 0.22
        max_tiles = 8
        detector_conf = 0.05
    else:
        full_imgsz = min(1536, max(w, h))
        tile_imgsz = 1024
        tile_overlap = 0.25
        max_tiles = 12
        detector_conf = 0.03

    def run_crop(
        crop_img: Image.Image,
        ox: int,
        oy: int,
        inference_size: int,
        pass_name: str,
    ) -> None:
        before = len(raw_boxes)
        size = max(320, min(int(inference_size), 1536))
        crop_started = time.perf_counter()

        results = model(
            crop_img,
            conf=detector_conf,
            imgsz=size,
            iou=0.50,
            classes=[0],
            device=0 if torch.cuda.is_available() else "cpu",
            max_det=300,
            verbose=False,
        )

        for result in results:
            for box in result.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                raw_boxes.append({
                    "bbox": [bx1 + ox, by1 + oy, bx2 + ox, by2 + oy],
                    "confidence": float(box.conf[0]),
                    "class": "person",
                    "source": f"server_yolo_{profile}",
                    "pass": pass_name,
                })

        pass_stats.append({
            "name": pass_name,
            "new_boxes": len(raw_boxes) - before,
            "imgsz": size,
            "elapsed_ms": round((time.perf_counter() - crop_started) * 1000.0, 2),
        })

    # --------------------------------------------------------
    # PASS 1: Full frame only.
    # --------------------------------------------------------
    run_crop(img, 0, 0, full_imgsz, "full_frame")
    full_frame_boxes = list(raw_boxes)

    full_confident = [
        d for d in full_frame_boxes if float(d["confidence"]) >= 0.10
    ]
    full_confident_count = len(full_confident)

    relative_heights: List[float] = []
    relative_areas: List[float] = []

    for det in full_confident:
        x1, y1, x2, y2 = det["bbox"]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        relative_heights.append(bh / max(float(h), 1.0))
        relative_areas.append((bw * bh) / max(float(w * h), 1.0))

    median_relative_height = (
        sorted(relative_heights)[len(relative_heights) // 2]
        if relative_heights else 0.0
    )
    max_bbox_area_ratio = max(relative_areas) if relative_areas else 0.0

    # --------------------------------------------------------
    # Scene analysis.
    # --------------------------------------------------------
    # A large near-field person is a strong signal that tiles are unnecessary.
    close_single_scene = (
        full_confident_count <= 2
        and (
            max_bbox_area_ratio >= 0.18
            or median_relative_height >= 0.45
        )
    )

    # Small people indicate that full-frame resizing may have lost detail.
    distant_or_crowded_scene = (
        full_confident_count >= 2
        and median_relative_height > 0.0
        and median_relative_height < 0.20
    )

    if close_single_scene:
        scene_type = "single_close"
    elif distant_or_crowded_scene:
        scene_type = "crowd_or_distant"
    elif full_confident_count == 0:
        scene_type = "uncertain"
    else:
        scene_type = "general"

    # --------------------------------------------------------
    # Decide whether to run tiles.
    # --------------------------------------------------------
    use_tiles = False
    if min(w, h) >= 512:
        if profile == "crowd":
            use_tiles = True

        elif profile == "balanced":
            count_shortfall = (
                expected_target is not None
                and full_confident_count < expected_target
            )
            use_tiles = count_shortfall or (
                median_relative_height > 0.0
                and median_relative_height < 0.16
            )

        elif profile == "fast":
            use_tiles = (
                expected_target is not None
                and full_confident_count < expected_target
            )

        else:  # TRUE AUTO
            if close_single_scene:
                use_tiles = False
            else:
                count_shortfall = (
                    expected_target is not None
                    and full_confident_count < expected_target
                )
                small_people = (
                    median_relative_height > 0.0
                    and median_relative_height < 0.18
                )
                # If nothing was found at all, one tile pass is also useful.
                use_tiles = (
                    count_shortfall
                    or small_people
                    or full_confident_count == 0
                )

    adaptive_tiles_used = bool(use_tiles)

    # --------------------------------------------------------
    # Optional overlapping tile coverage.
    # --------------------------------------------------------
    if use_tiles:
        if profile == "crowd":
            tile_size = min(800, max(576, int(min(w, h) * 0.72)))
        else:
            tile_size = min(896, max(640, int(min(w, h) * 0.75)))

        step = max(1, int(tile_size * (1.0 - tile_overlap)))

        def positions(length: int, tile: int, stride: int) -> List[int]:
            if length <= tile:
                return [0]
            vals = list(range(0, max(1, length - tile + 1), stride))
            last = max(0, length - tile)
            if not vals or vals[-1] != last:
                vals.append(last)
            return sorted(set(vals))

        xs = positions(w, tile_size, step)
        ys = positions(h, tile_size, step)

        candidates = []
        for y in ys:
            for x in xs:
                tw = min(tile_size, w - x)
                th = min(tile_size, h - y)
                if tw < 256 or th < 256:
                    continue
                tcx, tcy = x + tw / 2.0, y + th / 2.0
                dist2 = (tcx - w / 2.0) ** 2 + (tcy - h / 2.0) ** 2
                candidates.append((dist2, x, y, tw, th))

        selected_tiles = (
            candidates
            if len(candidates) <= max_tiles
            else sorted(candidates, key=lambda item: item[0])[:max_tiles]
        )

        for tile_index, (_, x, y, tw, th) in enumerate(selected_tiles, start=1):
            crop = img.crop((x, y, x + tw, y + th))
            run_crop(
                crop,
                x,
                y,
                min(tile_imgsz, max(tw, th)),
                f"{profile}_tile_{tile_index}",
            )

    # --------------------------------------------------------
    # Geometry filtering.
    # --------------------------------------------------------
    valid_boxes: List[Dict[str, Any]] = []
    for detection in raw_boxes:
        bx1, by1, bx2, by2 = detection["bbox"]
        bx1, bx2 = max(0.0, bx1), min(float(w), bx2)
        by1, by2 = max(0.0, by1), min(float(h), by2)
        bw = bx2 - bx1
        bh = by2 - by1

        if bw < 6 or bh < 10:
            continue
        if bw / max(bh, 1.0) > 2.2:
            continue

        detection["bbox"] = [bx1, by1, bx2, by2]
        valid_boxes.append(detection)

    # --------------------------------------------------------
    # Scene-adaptive de-duplication / NMS.
    # --------------------------------------------------------
    # Close single-person scenes can be aggressive because multiple highly
    # overlapping boxes are almost certainly duplicate views of the same person.
    if scene_type == "single_close":
        iou_threshold = 0.35
        containment_threshold = 0.55
        center_threshold = 0.34
        size_ratio_threshold = 0.40
    elif scene_type == "crowd_or_distant":
        iou_threshold = 0.55
        containment_threshold = 0.86
        center_threshold = 0.24
        size_ratio_threshold = 0.60
    else:
        iou_threshold = 0.48
        containment_threshold = 0.76
        center_threshold = 0.28
        size_ratio_threshold = 0.50

    valid_boxes.sort(key=lambda item: item["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []

    for detection in valid_boxes:
        duplicate = False
        dx1, dy1, dx2, dy2 = detection["bbox"]
        dw, dh = dx2 - dx1, dy2 - dy1
        d_area = max(1.0, dw * dh)
        dcx, dcy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0

        for kept_detection in kept:
            kx1, ky1, kx2, ky2 = kept_detection["bbox"]
            kw, kh = kx2 - kx1, ky2 - ky1
            k_area = max(1.0, kw * kh)
            kcx, kcy = (kx1 + kx2) / 2.0, (ky1 + ky2) / 2.0

            ix1, iy1 = max(dx1, kx1), max(dy1, ky1)
            ix2, iy2 = min(dx2, kx2), min(dy2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

            iou = inter / max(1.0, d_area + k_area - inter)

            # IoM / containment: overlap relative to the smaller box.
            iom = inter / max(1.0, min(d_area, k_area))

            center_distance_norm = math.sqrt(
                ((dcx - kcx) / max(min(dw, kw), 1.0)) ** 2
                + ((dcy - kcy) / max(min(dh, kh), 1.0)) ** 2
            )
            size_ratio = min(d_area, k_area) / max(d_area, k_area)

            if (
                iou >= iou_threshold
                or iom >= containment_threshold
                or (
                    iou >= 0.18
                    and center_distance_norm < center_threshold
                    and size_ratio > size_ratio_threshold
                )
            ):
                duplicate = True
                break

        if not duplicate:
            kept.append(detection)

    return kept, {
        "raw_count": len(raw_boxes),
        "kept_count": len(kept),
        "full_confident_count": full_confident_count,
        "expected_count": expected_target,
        "adaptive_tiles_used": adaptive_tiles_used,
        "detection_profile": profile,
        "scene_type": scene_type,
        "detector_conf": detector_conf,
        "median_relative_person_height": round(float(median_relative_height), 4),
        "max_bbox_area_ratio": round(float(max_bbox_area_ratio), 4),
        "nms": {
            "iou_threshold": iou_threshold,
            "iom_threshold": containment_threshold,
            "center_threshold": center_threshold,
            "size_ratio_threshold": size_ratio_threshold,
        },
        "model_name": YOLO_MODEL_NAME,
        "requested_model": str(model_name or "auto"),
        "inference_device": "cuda" if torch.cuda.is_available() else "cpu",
        "runtime_location": "colab" if IN_COLAB else "local_pc",
        "passes": pass_stats,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }

# ============================================================
# 4c. Visual injury classification (zero-shot CLIP demo)
# ============================================================

# הסבר על CLIP:
# YOLO יודע לענות "איפה יש אדם", אבל לא "האם הוא נראה פצוע".
# לכן CLIP משמש כאן כ-Zero-Shot classifier: משווים את התמונה לטקסטים
# שמתארים פציעה מול טקסטים שמתארים חייל תקין.
def load_injury_classifier():
    """Load a zero-shot CLIP model for wounded-vs-uninjured visual cues.

    The model is deliberately separate from YOLO. YOLO answers "where is a
    person?" while CLIP classifies the cropped person region as visually more
    consistent with wounded or uninjured prompts.
    """
    global INJURY_MODEL, INJURY_PROCESSOR, INJURY_MODEL_ERROR
    if INJURY_MODEL is not None and INJURY_PROCESSOR is not None:
        return INJURY_MODEL, INJURY_PROCESSOR

    try:
        from transformers import CLIPModel, CLIPProcessor
        print(f"[INJURY] Loading zero-shot classifier: {INJURY_MODEL_NAME}")
        INJURY_PROCESSOR = CLIPProcessor.from_pretrained(INJURY_MODEL_NAME)
        INJURY_MODEL = CLIPModel.from_pretrained(INJURY_MODEL_NAME)
        INJURY_MODEL.eval()
        INJURY_MODEL.to(DEVICE)
        INJURY_MODEL_ERROR = None
        print(f"[INJURY] Loaded on {DEVICE}")
        return INJURY_MODEL, INJURY_PROCESSOR
    except Exception as exc:
        INJURY_MODEL = None
        INJURY_PROCESSOR = None
        INJURY_MODEL_ERROR = str(exc)
        print(f"[INJURY] Classifier unavailable: {exc}")
        return None, None


# הסבר: חותכים אזור סביב אדם מזוהה לפי ה-Bounding Box.
# pad_ratio מוסיף שוליים. יש Crop רגיל, Tight Crop ו-Context Crop,
# כי כל אחד מתאים לסוג אחר של ראיה חזותית.
def _injury_crop(
    source: Image.Image,
    bbox: List[float],
    pad_ratio: float,
) -> Optional[Image.Image]:
    """Return a padded person crop clipped to image boundaries."""
    width, height = source.size
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = float(pad_ratio) * bw
    pad_y = float(pad_ratio) * bh
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(width, int(x2 + pad_x))
    bottom = min(height, int(y2 + pad_y))
    if right <= left or bottom <= top:
        return None
    return source.crop((left, top, right, bottom)).copy()


def _clip_prompt_logits(
    model,
    processor,
    crops: List[Image.Image],
    prompts: List[str],
) -> torch.Tensor:
    """Return raw CLIP logits for crops x prompts."""
    if not crops:
        return torch.empty((0, len(prompts)), dtype=torch.float32, device=DEVICE)
    inputs = processor(text=prompts, images=crops, return_tensors="pt", padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        return model(**inputs).logits_per_image.float()


# הסבר: CLIP מחזיר logits מול רשימת prompts.
# Softmax הופך אותם למשקלים, ואז מסכמים את כל ה-prompts של WOUNDED
# מול כל ה-prompts של HEALTHY כדי לקבל score בינארי 0..1.
def _legacy_binary_wounded_scores(
    model,
    processor,
    crops: List[Image.Image],
) -> torch.Tensor:
    """V1-style score: softmax over all prompts, then sum class probability mass.

    This is intentionally retained because it separated active vs injured people
    better in the current controlled demo than the V2 group-mean formulation.
    """
    prompts = INJURY_BASE_WOUNDED_PROMPTS + INJURY_BASE_HEALTHY_PROMPTS
    wounded_count = len(INJURY_BASE_WOUNDED_PROMPTS)
    logits = _clip_prompt_logits(model, processor, crops, prompts)
    probs = torch.softmax(logits, dim=1)
    wounded_mass = probs[:, :wounded_count].sum(dim=1)
    healthy_mass = probs[:, wounded_count:].sum(dim=1)
    return wounded_mass / (wounded_mass + healthy_mass + 1e-8)


# הסבר: פונקציה כללית שמשווה שתי קבוצות טקסטים.
# לדוגמה: wound-prompts מול clean-prompts, או helper-prompts מול self-injury.
# ממוצע logits לכל קבוצה -> Softmax בינארי -> הסתברות יחסית לקבוצה החיובית.
def _binary_group_probability(
    model,
    processor,
    crops: List[Image.Image],
    positive_prompts: List[str],
    negative_prompts: List[str],
) -> torch.Tensor:
    """Compare two semantic prompt groups using mean logits and binary softmax."""
    prompts = positive_prompts + negative_prompts
    pos_n = len(positive_prompts)
    logits = _clip_prompt_logits(model, processor, crops, prompts)
    pos = logits[:, :pos_n].mean(dim=1)
    neg = logits[:, pos_n:].mean(dim=1)
    return torch.softmax(torch.stack([neg, pos], dim=1), dim=1)[:, 1]


def _ramp(value: float, start: float, max_amount: float) -> float:
    """Smooth 0..max_amount correction above a semantic evidence threshold."""
    if value <= start:
        return 0.0
    return clamp((value - start) / max(1e-6, 1.0 - start)) * max_amount


# הסבר על Pose Estimation:
# YOLO-Pose מחזיר עד 17 Keypoints של גוף האדם (כתפיים, מרפקים, ברכיים וכו').
# המידע הזה משמש כדי להבין תנוחה ולבנות Crops מקומיים של ידיים/רגליים/torso.
def load_pose_model():
    """Load a lightweight Ultralytics pose model.

    Pose is an auxiliary cue only. Failure to download/load the weights must not
    break the demo, so callers can safely fall back to CLIP-only classification.
    """
    global POSE_MODEL, POSE_MODEL_ERROR
    if POSE_MODEL is not None:
        return POSE_MODEL
    try:
        from ultralytics import YOLO
        print(f"[POSE] Loading auxiliary pose model: {POSE_MODEL_NAME}")
        POSE_MODEL = YOLO(POSE_MODEL_NAME)
        POSE_MODEL_ERROR = None
        print(f"[POSE] Loaded {POSE_MODEL_NAME}")
        return POSE_MODEL
    except Exception as exc:
        POSE_MODEL = None
        POSE_MODEL_ERROR = str(exc)
        print(f"[POSE] Auxiliary model unavailable: {exc}")
        return None


def _bbox_geometry(box: List[float]) -> Dict[str, float]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "w": w, "h": h,
        "cx": (x1 + x2) * 0.5,
        "cy": (y1 + y2) * 0.5,
        "area": w * h,
        "diag": math.sqrt(w * w + h * h),
    }


def _bbox_pair_metrics(a: List[float], b: List[float]) -> Dict[str, float]:
    ga = _bbox_geometry(a)
    gb = _bbox_geometry(b)
    ix1 = max(ga["x1"], gb["x1"])
    iy1 = max(ga["y1"], gb["y1"])
    ix2 = min(ga["x2"], gb["x2"])
    iy2 = min(ga["y2"], gb["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1.0, ga["area"] + gb["area"] - inter)
    iou = inter / union
    iom = inter / max(1.0, min(ga["area"], gb["area"]))
    dist = math.sqrt((ga["cx"] - gb["cx"]) ** 2 + (ga["cy"] - gb["cy"]) ** 2)
    dist_norm = dist / max(1.0, 0.5 * (ga["diag"] + gb["diag"]))
    near = max(iou, 0.72 * iom, clamp(1.0 - dist_norm))
    size_ratio = min(ga["area"], gb["area"]) / max(ga["area"], gb["area"])
    return {
        "iou": float(iou),
        "iom": float(iom),
        "distance_norm": float(dist_norm),
        "near": float(clamp(near)),
        "size_ratio": float(size_ratio),
    }


def _point_in_box(x: float, y: float, box: List[float]) -> bool:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return x1 <= x <= x2 and y1 <= y <= y2


def _pose_keypoint_valid(kpts: List[List[float]], idx: int, min_conf: float = POSE_KPT_CONF) -> bool:
    if idx < 0 or idx >= len(kpts):
        return False
    item = kpts[idx]
    if len(item) < 3:
        return False
    return float(item[2]) >= float(min_conf) and float(item[0]) >= 0.0 and float(item[1]) >= 0.0


def _angle_degrees(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Angle ABC in degrees, robust to short vectors."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    na = math.sqrt(bax * bax + bay * bay)
    nc = math.sqrt(bcx * bcx + bcy * bcy)
    if na < 1e-6 or nc < 1e-6:
        return 180.0
    dot = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (na * nc)))
    return math.degrees(math.acos(dot))


# הסבר על תנוחה:
# מה-Keypoints נגזרים כאן מדדים חלשים כמו lying/seated.
# חשוב: תנוחה לבדה לא קובעת פציעה. היא רק מחזקת/מחלישה ראיות אחרות.
def _pose_metrics(kpts: List[List[float]], bbox: List[float]) -> Dict[str, float]:
    """Return weak posture features; posture alone never declares an injury."""
    g = _bbox_geometry(bbox)

    def xy(i: int) -> Optional[Tuple[float, float]]:
        if not _pose_keypoint_valid(kpts, i):
            return None
        return float(kpts[i][0]), float(kpts[i][1])

    shoulders = [p for p in (xy(5), xy(6)) if p is not None]
    hips = [p for p in (xy(11), xy(12)) if p is not None]
    torso_horizontal = 0.0
    if shoulders and hips:
        sx = sum(p[0] for p in shoulders) / len(shoulders)
        sy = sum(p[1] for p in shoulders) / len(shoulders)
        hx = sum(p[0] for p in hips) / len(hips)
        hy = sum(p[1] for p in hips) / len(hips)
        dx, dy = abs(hx - sx), abs(hy - sy)
        torso_horizontal = clamp(dx / max(1e-6, dx + dy))

    aspect = g["w"] / max(g["h"], 1.0)
    aspect_lying = clamp((aspect - 0.62) / 0.75)
    lying_score = clamp(0.62 * torso_horizontal + 0.38 * aspect_lying)

    knee_flex = []
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        a, b, c = xy(hip), xy(knee), xy(ankle)
        if a is not None and b is not None and c is not None:
            angle = _angle_degrees(a, b, c)
            knee_flex.append(clamp((165.0 - angle) / 90.0))
    flex = sum(knee_flex) / len(knee_flex) if knee_flex else 0.0
    upright_torso = 1.0 - torso_horizontal
    seated_score = clamp(flex * upright_torso)

    visible = sum(1 for i in range(min(17, len(kpts))) if _pose_keypoint_valid(kpts, i))
    return {
        "lying": round(float(lying_score), 4),
        "seated": round(float(seated_score), 4),
        "torso_horizontal": round(float(torso_horizontal), 4),
        "visible_keypoints": float(visible),
    }


# הסבר על התאמת Pose ל-YOLO:
# YOLO הרגיל ו-YOLO-Pose יכולים להחזיר Boxes בסדר שונה.
# לכן מחשבים overlap ומרחק בין כל bbox של אדם לבין bbox של Pose,
# ואז עושים התאמה חד-חד-ערכית כדי שכל שלד יוצמד לאדם הנכון.
def analyze_pose_for_detections(
    image_path: str,
    detections: List[Dict[str, Any]],
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, Any]]:
    """Run one full-frame pose pass and associate poses one-to-one with YOLO boxes."""
    started = time.perf_counter()
    output: List[Optional[Dict[str, Any]]] = [None] * len(detections)
    model = load_pose_model()
    if model is None or not detections:
        return output, {
            "status": "unavailable" if model is None else "empty",
            "model": POSE_MODEL_NAME,
            "error": POSE_MODEL_ERROR,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    try:
        with Image.open(image_path) as im:
            w, h = im.size
        imgsz = max(640, min(POSE_IMGSZ, max(w, h)))
        results = model(
            image_path,
            conf=POSE_CONF,
            imgsz=imgsz,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )
        if not results:
            return output, {
                "status": "no_pose_results",
                "model": POSE_MODEL_NAME,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }
        result = results[0]
        if result.boxes is None or result.keypoints is None:
            return output, {
                "status": "no_keypoints",
                "model": POSE_MODEL_NAME,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }

        pose_boxes = result.boxes.xyxy.detach().cpu().tolist()
        pose_conf = result.boxes.conf.detach().cpu().tolist() if result.boxes.conf is not None else [1.0] * len(pose_boxes)
        xy = result.keypoints.xy.detach().cpu().tolist()
        conf_tensor = getattr(result.keypoints, "conf", None)
        if conf_tensor is not None:
            kp_conf = conf_tensor.detach().cpu().tolist()
        else:
            kp_conf = [[1.0] * len(row) for row in xy]

        poses = []
        for pidx, pbox in enumerate(pose_boxes):
            points = []
            for kidx, p in enumerate(xy[pidx]):
                c = float(kp_conf[pidx][kidx]) if pidx < len(kp_conf) and kidx < len(kp_conf[pidx]) else 1.0
                points.append([float(p[0]), float(p[1]), c])
            poses.append({
                "pose_index": pidx,
                "bbox": [float(v) for v in pbox],
                "confidence": float(pose_conf[pidx]) if pidx < len(pose_conf) else 1.0,
                "keypoints": points,
            })

        pairs = []
        for didx, det in enumerate(detections):
            dbox = det.get("bbox")
            if not isinstance(dbox, (list, tuple)) or len(dbox) < 4:
                continue
            dg = _bbox_geometry(list(dbox))
            for pidx, pose in enumerate(poses):
                pm = _bbox_pair_metrics(list(dbox), pose["bbox"])
                pg = _bbox_geometry(pose["bbox"])
                inside = 1.0 if (_point_in_box(pg["cx"], pg["cy"], list(dbox)) or _point_in_box(dg["cx"], dg["cy"], pose["bbox"])) else 0.0
                match_score = 0.72 * pm["iou"] + 0.18 * clamp(1.0 - pm["distance_norm"]) + 0.10 * inside
                if pm["iou"] >= 0.08 or inside > 0.0:
                    pairs.append((match_score, didx, pidx, pm))

        used_d = set()
        used_p = set()
        for match_score, didx, pidx, pm in sorted(pairs, key=lambda x: x[0], reverse=True):
            if didx in used_d or pidx in used_p:
                continue
            pose = dict(poses[pidx])
            pose["match_score"] = round(float(match_score), 4)
            pose["match_geometry"] = {k: round(float(v), 4) for k, v in pm.items()}
            pose["metrics"] = _pose_metrics(pose["keypoints"], list(detections[didx]["bbox"]))
            output[didx] = pose
            used_d.add(didx)
            used_p.add(pidx)

        return output, {
            "status": "ok",
            "model": POSE_MODEL_NAME,
            "pose_count": len(poses),
            "matched_count": sum(1 for p in output if p is not None),
            "imgsz": imgsz,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
    except Exception as exc:
        return output, {
            "status": "inference_error",
            "model": POSE_MODEL_NAME,
            "error": str(exc),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }


# הסבר על Localized Crops:
# במקום לשלוח ל-CLIP את כל האדם, בונים Crop סביב קבוצת Keypoints מסוימת.
# לדוגמה כתף-מרפק-כף יד -> Crop של זרוע.
# כך תחבושת קטנה או דם לא "נבלעים" בתוך כל הגוף/הרקע.
def _region_crop_from_keypoints(
    source: Image.Image,
    keypoints: List[List[float]],
    indices: List[int],
    bbox: List[float],
    pad_ratio: float = 0.42,
) -> Optional[Image.Image]:
    """Square-ish crop centered on a candidate's own pose-defined body region."""
    pts = []
    for idx in indices:
        if _pose_keypoint_valid(keypoints, idx):
            pts.append((float(keypoints[idx][0]), float(keypoints[idx][1])))
    if len(pts) < 2:
        return None

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    dg = _bbox_geometry(bbox)
    span = max(x2 - x1, y2 - y1, 0.14 * max(dg["w"], dg["h"]), 28.0)
    side = span * (1.0 + 2.0 * pad_ratio)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    # Keep the body-part crop mostly inside the matched person's own YOLO box.
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    left = max(0.0, bx1 - 0.03 * dg["w"], cx - side * 0.5)
    top = max(0.0, by1 - 0.03 * dg["h"], cy - side * 0.5)
    right = min(float(source.width), bx2 + 0.03 * dg["w"], cx + side * 0.5)
    bottom = min(float(source.height), by2 + 0.03 * dg["h"], cy + side * 0.5)
    if right - left < 20 or bottom - top < 20:
        return None
    return source.crop((int(left), int(top), int(right), int(bottom))).copy()


# הסבר: יוצרים Crops לחמש קבוצות גוף: שתי ידיים, שתי רגליים ו-torso.
# כל Crop מקבל score של wound-vs-clean מ-CLIP.
# לאחר מכן משלבים את האזור החזק ביותר עם הממוצע, כדי שאזור רועש אחד
# לא ישלוט לבדו בהחלטה.
def _localized_wound_scores(
    image_path: str,
    detections: List[Dict[str, Any]],
    pose_infos: List[Optional[Dict[str, Any]]],
    model,
    processor,
) -> Tuple[List[Optional[float]], List[int]]:
    """Score pose-guided arms/legs/torso crops for visible wound evidence."""
    owners: List[int] = []
    crops: List[Image.Image] = []
    counts = [0] * len(detections)
    region_sets = [
        [5, 7, 9],   # left arm
        [6, 8, 10],  # right arm
        [11, 13, 15],# left leg
        [12, 14, 16],# right leg
        [5, 6, 11, 12], # torso
    ]
    with Image.open(image_path) as source:
        source = source.convert("RGB")
        for didx, det in enumerate(detections):
            pose = pose_infos[didx] if didx < len(pose_infos) else None
            bbox = det.get("bbox")
            if pose is None or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                continue
            for region in region_sets:
                crop = _region_crop_from_keypoints(source, pose["keypoints"], region, list(bbox))
                if crop is not None:
                    owners.append(didx)
                    crops.append(crop)
                    counts[didx] += 1

    values: List[Optional[float]] = [None] * len(detections)
    if not crops:
        return values, counts

    scores = _binary_group_probability(
        model, processor, crops,
        INJURY_LOCAL_WOUND_PROMPTS, INJURY_LOCAL_CLEAN_PROMPTS,
    )
    per_owner: Dict[int, List[float]] = {}
    for owner, score in zip(owners, scores.detach().cpu().tolist()):
        per_owner.setdefault(owner, []).append(clamp(float(score)))
    for owner, vals in per_owner.items():
        vals = sorted(vals, reverse=True)
        # One noisy region should not dominate. Keep the strongest region but
        # stabilize it with the average of the remaining body evidence.
        strongest = vals[0]
        mean_val = sum(vals) / len(vals)
        values[owner] = clamp(0.72 * strongest + 0.28 * mean_val)
    return values, counts


# זהו הלב של סיווג הפציעה הוויזואלי.
# התהליך בפועל:
# 1) CLIP baseline על האדם השלם.
# 2) CLIP על Tight/Context crops לקבלת self-injury / active / helper evidence.
# 3) Pose + Crops של איברי גוף לקבלת localized wound evidence.
# 4) Boosts/Vetos מתקנים את ה-score, למשל active soldier veto.
# 5) Pass שני בודק יחסים בין אנשים סמוכים ומפעיל Helper Veto בעת הצורך.
# 6) score >= threshold -> WOUNDED, אחרת HEALTHY.
# זהו מנגנון Heuristic/Zero-Shot של Proof of Concept, לא מודל רפואי מאומן.
def classify_visual_injury(
    image_path: str,
    detections: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """V4 pose-localized and relation-aware visual injury classifier.

    Why V4 exists:
      - Whole-person CLIP crops can miss a small bandage/bleeding arm.
      - Context crops can wrongly mark a medic/helper as wounded because the
        actual casualty is inside the same scene crop.
      - Two close YOLO boxes are not automatically duplicates. In the demo
        scene S-05 and S-06 are two different people, so V4 models their
        relationship instead of deleting one of them.

    Pipeline:
      1. V1-style CLIP baseline on the person crop.
      2. Tight-crop self-injury / active / helper semantics.
      3. YOLO pose association for each detected person.
      4. Pose-guided arm/leg/torso crops for localized wound evidence.
      5. Weak posture cue (lying/seated) that never declares injury alone.
      6. Pairwise helper-vs-casualty correction after all people are scored.

    This remains an academic visual demo and is not a clinical diagnosis.
    """
    started = time.perf_counter()
    enriched = [dict(d) for d in detections]
    if not enriched:
        return enriched, {
            "model": INJURY_MODEL_NAME,
            "classifier_version": INJURY_CLASSIFIER_VERSION,
            "count": 0,
            "elapsed_ms": 0.0,
            "status": "empty",
        }

    model, processor = load_injury_classifier()
    if model is None or processor is None:
        for d in enriched:
            d.update({
                "injury_status": "unknown",
                "injury_score": 0.5,
                "injury_confidence": 0.0,
                "injury_model": "unavailable",
                "injury_classifier_version": INJURY_CLASSIFIER_VERSION,
            })
        return enriched, {
            "model": INJURY_MODEL_NAME,
            "classifier_version": INJURY_CLASSIFIER_VERSION,
            "count": len(enriched),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "status": "unavailable",
            "error": INJURY_MODEL_ERROR,
        }

    base_crops: List[Image.Image] = []
    tight_crops: List[Image.Image] = []
    context_crops: List[Image.Image] = []
    valid_indices: List[int] = []

    with Image.open(image_path) as source:
        source = source.convert("RGB")
        for idx, det in enumerate(enriched):
            bbox = det.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                det.update({
                    "injury_status": "unknown",
                    "injury_score": 0.5,
                    "injury_confidence": 0.0,
                    "injury_model": INJURY_MODEL_NAME,
                    "injury_classifier_version": INJURY_CLASSIFIER_VERSION,
                })
                continue

            base = _injury_crop(source, list(bbox), INJURY_BASE_PAD_RATIO)
            tight = _injury_crop(source, list(bbox), INJURY_TIGHT_PAD_RATIO)
            context = _injury_crop(source, list(bbox), INJURY_CONTEXT_PAD_RATIO)
            if base is None or tight is None or context is None:
                det.update({
                    "injury_status": "unknown",
                    "injury_score": 0.5,
                    "injury_confidence": 0.0,
                    "injury_model": INJURY_MODEL_NAME,
                    "injury_classifier_version": INJURY_CLASSIFIER_VERSION,
                })
                continue

            base_crops.append(base)
            tight_crops.append(tight)
            context_crops.append(context)
            valid_indices.append(idx)

    if not valid_indices:
        return enriched, {
            "model": INJURY_MODEL_NAME,
            "classifier_version": INJURY_CLASSIFIER_VERSION,
            "count": len(enriched),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "status": "no_valid_crops",
        }

    pose_infos, pose_meta = analyze_pose_for_detections(image_path, enriched)

    try:
        baseline_scores = _legacy_binary_wounded_scores(model, processor, base_crops)
        self_scores = _binary_group_probability(
            model, processor, tight_crops,
            INJURY_SELF_PROMPTS, INJURY_ACTIVE_PROMPTS,
        )
        active_scores = _binary_group_probability(
            model, processor, tight_crops,
            INJURY_ACTIVE_PROMPTS, INJURY_SELF_PROMPTS,
        )
        helper_scores = _binary_group_probability(
            model, processor, context_crops,
            INJURY_HELPER_PROMPTS, INJURY_SELF_PROMPTS,
        )

        local_scores, local_region_counts = _localized_wound_scores(
            image_path, enriched, pose_infos, model, processor
        )

        # First pass: independent evidence for each person.
        pre_scores: List[float] = [0.5] * len(enriched)
        evidence: List[Dict[str, float]] = [dict() for _ in enriched]

        for local_idx, det_idx in enumerate(valid_indices):
            baseline = clamp(float(baseline_scores[local_idx].item()))
            self_ev = clamp(float(self_scores[local_idx].item()))
            active_ev = clamp(float(active_scores[local_idx].item()))
            helper_ev = clamp(float(helper_scores[local_idx].item()))
            local_ev_opt = local_scores[det_idx] if det_idx < len(local_scores) else None
            local_ev = clamp(float(local_ev_opt)) if local_ev_opt is not None else None

            pose = pose_infos[det_idx] if det_idx < len(pose_infos) else None
            pose_metrics = (pose or {}).get("metrics", {}) if pose else {}
            lying = clamp(float(pose_metrics.get("lying", 0.0)))
            seated = clamp(float(pose_metrics.get("seated", 0.0)))

            # Trust localized body evidence more than whole-person self prompts.
            if local_ev is not None:
                effective_self = clamp(0.68 * local_ev + 0.32 * self_ev)
            else:
                effective_self = self_ev

            score = baseline
            self_boost = _ramp(effective_self, 0.60, 0.24)
            if self_boost > 0.0:
                score = max(score, baseline + self_boost * (1.0 - baseline))

            local_boost = 0.0
            if local_ev is not None and local_ev > INJURY_LOCAL_BOOST_START:
                # A visible wound on the candidate's own pose-defined limb is
                # strong evidence. Map it to a target score rather than simply
                # adding a constant, so borderline localized evidence stays mild.
                target = clamp(0.34 + 0.64 * local_ev)
                if local_ev >= INJURY_LOCAL_STRONG:
                    target = max(target, 0.60)
                local_boost = max(0.0, target - score)
                score = max(score, target)

            # Pose is weak supporting evidence only. Lying is useful, sitting is
            # ambiguous because healthy soldiers may kneel/sit in combat.
            pose_boost = 0.0
            if lying > 0.55 and (effective_self > 0.48 or baseline > 0.42):
                pose_boost += 0.10 * lying
            if seated > 0.58 and effective_self > 0.58:
                pose_boost += 0.045 * seated
            score = clamp(score + pose_boost)

            # Strong active behavior can veto only when the candidate's own body
            # does not show convincing local wound evidence.
            active_veto = 0.0
            if effective_self < 0.64 and (local_ev is None or local_ev < 0.60) and lying < 0.55:
                active_veto = _ramp(active_ev, INJURY_ACTIVE_VETO_START, 0.22)
                score = clamp(score - active_veto)

            # Keep direct helper veto small here. The stronger helper correction
            # is relational and happens only if another nearby person is more
            # clearly injured.
            helper_veto_base = 0.0
            if effective_self < 0.58 and helper_ev > 0.64:
                helper_veto_base = min(0.06, _ramp(helper_ev, 0.64, 0.06))
                score = clamp(score - helper_veto_base)

            pre_scores[det_idx] = score
            evidence[det_idx] = {
                "baseline": baseline,
                "self": self_ev,
                "local": local_ev if local_ev is not None else -1.0,
                "effective_self": effective_self,
                "active": active_ev,
                "helper": helper_ev,
                "lying": lying,
                "seated": seated,
                "self_boost": self_boost,
                "local_boost": local_boost,
                "pose_boost": pose_boost,
                "active_veto": active_veto,
                "helper_veto_base": helper_veto_base,
            }

        # Second pass: relation-aware helper suppression.
        relation_vetoes = [0.0] * len(enriched)
        relation_neighbors: List[Optional[int]] = [None] * len(enriched)
        relation_strengths = [0.0] * len(enriched)

        for i in valid_indices:
            ei = evidence[i]
            if not ei:
                continue
            helper_ev = ei.get("helper", 0.0)
            local_i = ei.get("local", -1.0)
            own_wound = max(ei.get("effective_self", 0.0), 0.0 if local_i < 0 else local_i)
            if helper_ev < INJURY_RELATION_HELPER_START or own_wound >= 0.62:
                continue

            best = None
            for j in valid_indices:
                if j == i or not evidence[j]:
                    continue
                box_i = enriched[i].get("bbox")
                box_j = enriched[j].get("bbox")
                if not isinstance(box_i, (list, tuple)) or not isinstance(box_j, (list, tuple)):
                    continue
                pm = _bbox_pair_metrics(list(box_i), list(box_j))
                near = pm["near"]
                if near < INJURY_RELATION_NEAR_MIN:
                    continue

                ej = evidence[j]
                local_j = ej.get("local", -1.0)
                casualty_j = max(
                    pre_scores[j],
                    ej.get("effective_self", 0.0),
                    0.0 if local_j < 0 else local_j,
                    0.65 * ej.get("lying", 0.0),
                )
                # The nearby person must be meaningfully more casualty-like than
                # the candidate helper. This prevents suppressing two real wounded
                # people merely because their boxes overlap.
                gap = casualty_j - max(pre_scores[i], own_wound)
                if casualty_j < 0.61 or gap < 0.08:
                    continue
                relation_score = near * (0.55 * casualty_j + 0.45 * helper_ev) * clamp(gap / 0.35)
                if best is None or relation_score > best[0]:
                    best = (relation_score, j, near, casualty_j, gap)

            if best is not None:
                relation_score, j, near, casualty_j, gap = best
                helper_gate = clamp((helper_ev - INJURY_RELATION_HELPER_START) / max(1e-6, 1.0 - INJURY_RELATION_HELPER_START))
                veto = INJURY_RELATION_VETO_MAX * clamp(0.45 * helper_gate + 0.35 * near + 0.20 * clamp(gap / 0.35))
                relation_vetoes[i] = veto
                relation_neighbors[i] = j
                relation_strengths[i] = relation_score

        # Finalize labels and store engineering evidence.
        for det_idx in valid_indices:
            score = clamp(pre_scores[det_idx] - relation_vetoes[det_idx])
            status = "wounded" if score >= INJURY_WOUNDED_THRESHOLD else "healthy"
            confidence = max(score, 1.0 - score)
            e = evidence[det_idx]
            pose = pose_infos[det_idx] if det_idx < len(pose_infos) else None

            enriched[det_idx]["injury_status"] = status
            enriched[det_idx]["injury_score"] = round(score, 4)
            enriched[det_idx]["injury_confidence"] = round(confidence, 4)
            enriched[det_idx]["injury_model"] = INJURY_MODEL_NAME
            enriched[det_idx]["injury_classifier_version"] = INJURY_CLASSIFIER_VERSION
            enriched[det_idx]["injury_score_baseline"] = round(e.get("baseline", 0.5), 4)
            enriched[det_idx]["injury_score_self"] = round(e.get("self", 0.5), 4)
            enriched[det_idx]["injury_score_local"] = None if e.get("local", -1.0) < 0 else round(e.get("local", 0.5), 4)
            enriched[det_idx]["injury_score_active"] = round(e.get("active", 0.5), 4)
            enriched[det_idx]["injury_score_helper"] = round(e.get("helper", 0.5), 4)
            enriched[det_idx]["pose_model"] = POSE_MODEL_NAME if pose is not None else None
            enriched[det_idx]["pose_match_score"] = round(float((pose or {}).get("match_score", 0.0)), 4) if pose else 0.0
            enriched[det_idx]["pose_metrics"] = (pose or {}).get("metrics", {}) if pose else {}
            enriched[det_idx]["injury_local_region_count"] = int(local_region_counts[det_idx]) if det_idx < len(local_region_counts) else 0
            enriched[det_idx]["injury_adjustments"] = {
                "self_boost": round(e.get("self_boost", 0.0), 4),
                "local_boost": round(e.get("local_boost", 0.0), 4),
                "pose_boost": round(e.get("pose_boost", 0.0), 4),
                "active_veto": round(e.get("active_veto", 0.0), 4),
                "helper_veto_base": round(e.get("helper_veto_base", 0.0), 4),
                "relation_helper_veto": round(relation_vetoes[det_idx], 4),
            }
            if relation_neighbors[det_idx] is not None:
                enriched[det_idx]["helper_relation"] = {
                    "neighbor_detection_index": int(relation_neighbors[det_idx]),
                    "relation_strength": round(relation_strengths[det_idx], 4),
                }

    except Exception as exc:
        for det_idx in valid_indices:
            enriched[det_idx].update({
                "injury_status": "unknown",
                "injury_score": 0.5,
                "injury_confidence": 0.0,
                "injury_model": INJURY_MODEL_NAME,
                "injury_classifier_version": INJURY_CLASSIFIER_VERSION,
            })
        return enriched, {
            "model": INJURY_MODEL_NAME,
            "classifier_version": INJURY_CLASSIFIER_VERSION,
            "count": len(enriched),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "status": "inference_error",
            "error": str(exc),
            "pose": pose_meta,
        }

    wounded = sum(1 for d in enriched if d.get("injury_status") == "wounded")
    healthy = sum(1 for d in enriched if d.get("injury_status") == "healthy")
    unknown = len(enriched) - wounded - healthy
    return enriched, {
        "model": INJURY_MODEL_NAME,
        "classifier_version": INJURY_CLASSIFIER_VERSION,
        "count": len(enriched),
        "wounded_count": wounded,
        "healthy_count": healthy,
        "unknown_count": unknown,
        "thresholds": {"wounded_min": INJURY_WOUNDED_THRESHOLD},
        "strategy": "v1_baseline_plus_pose_localized_wound_evidence_plus_pairwise_helper_relation",
        "pose": pose_meta,
        "crop_strategy": {
            "baseline_pad_ratio": INJURY_BASE_PAD_RATIO,
            "tight_pad_ratio": INJURY_TIGHT_PAD_RATIO,
            "context_pad_ratio": INJURY_CONTEXT_PAD_RATIO,
            "localized_regions": "pose-guided arms, legs and torso",
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "status": "ok",
        "note": "zero-shot visual cue classifier with pose localization; academic demo only",
    }

# ============================================================
# 5. CUDA/PyTorch risk engine
# ============================================================


def _normalized_bbox_features(det: Dict[str, Any], frame_width: int, frame_height: int) -> Tuple[float, float, float]:
    """Return normalized bbox area and center coordinates."""
    bbox = det.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return 0.0, 0.5, 0.5
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    area = clamp((bw * bh) / max(1.0, float(frame_width * frame_height)))
    cx = clamp(((x1 + x2) * 0.5) / max(1.0, float(frame_width)))
    cy = clamp(((y1 + y2) * 0.5) / max(1.0, float(frame_height)))
    return area, cx, cy


# הסבר על הפיצ'רים הפיזיולוגיים:
# המדידות HR/SpO2/HRV מומרות ל-risk features בתחום 0..1.
# המשקלים כאן הם Heuristic לצורך הדמו בלבד, לא כלל רפואי מוסמך.
# PPG quality מייצג אמינות אות ולא חומרת פציעה.
def physiological_risk_components(record: Dict[str, Any]) -> Dict[str, float]:
    """Convert ResQBand telemetry into normalized demo features.

    ResQBand signals used here:
      - Heart Rate
      - SpO2
      - HRV
      - PPG signal quality

    The thresholds/weights below are heuristic presentation values only.
    They are not medical triage rules or clinically validated thresholds.

    PPG itself is the source waveform from which physiological metrics can be
    derived. In this prototype we use a normalized PPG signal-quality feature
    rather than treating a raw PPG amplitude as a direct injury/risk score.
    """
    hr = _to_float(record.get("heart_rate", record.get("hr", 80.0)), 80.0)
    spo2 = _to_float(record.get("spo2", 98.0), 98.0)
    hrv_ms = _to_float(record.get("hrv_ms", record.get("hrv", 50.0)), 50.0)
    ppg_quality = clamp(_to_float(record.get("ppg_quality", 1.0), 1.0))

    # Heuristic normalized demo features.
    hr_risk = clamp(abs(hr - 85.0) / 85.0)
    spo2_risk = clamp((95.0 - spo2) / 15.0)

    # Low HRV is represented as a larger demo feature. This is deliberately
    # heuristic and is NOT a clinical decision rule.
    hrv_risk = clamp((45.0 - hrv_ms) / 35.0)

    # PPG quality represents signal reliability, not medical severity.
    ppg_signal_uncertainty = clamp(1.0 - ppg_quality)

    physiological = clamp(
        0.55 * spo2_risk +
        0.30 * hr_risk +
        0.15 * hrv_risk
    )

    return {
        "hr_risk": hr_risk,
        "spo2_risk": spo2_risk,
        "hrv_risk": hrv_risk,
        "ppg_quality": ppg_quality,
        "ppg_signal_uncertainty": ppg_signal_uncertainty,
        "physiological_risk": physiological,
    }

def _demo_profile_for_detection(det: Optional[Dict[str, Any]], wounded_rank: Optional[int], index: int) -> str:
    """Assign a deterministic presentation profile.

    Demo telemetry is deliberately tied to the visual classification so that
    every detected casualty has a coherent ResQBand snapshot. This is NOT a
    clinical mapping and the values are explicitly marked simulated.
    """
    if det is not None and str(det.get("injury_status", "")).lower() == "wounded":
        # Rank wounded detections by visual injury evidence. In the current demo
        # this naturally gives the most obvious casualty the severe profile,
        # then high, then moderate.
        if wounded_rank == 0:
            return "severe_demo"
        if wounded_rank == 1:
            return "high_demo"
        return "moderate_demo"
    return "stable_demo"


def _demo_history_30s(
    soldier_id: str,
    profile_name: str,
    base: Dict[str, float],
    seed: int = SEED,
    samples: int = 16,
) -> List[Dict[str, float]]:
    """Create a deterministic 30-second synthetic telemetry trend.

    Samples are spaced at two-second intervals and always end at the current
    displayed values. The history exists only to make the academic dashboard
    behave like a monitoring interface during a still-image demo.
    """
    rng = random.Random(seed + sum(ord(c) for c in soldier_id) * 37 + len(profile_name) * 101)
    profile_amp = {
        "severe_demo": (7.0, 1.5, 4.5, 0.035),
        "high_demo": (5.5, 1.1, 3.6, 0.030),
        "moderate_demo": (4.0, 0.8, 2.8, 0.024),
        "stable_demo": (3.0, 0.45, 2.2, 0.018),
    }.get(profile_name, (3.0, 0.6, 2.5, 0.02))
    hr_amp, spo2_amp, hrv_amp, ppg_amp = profile_amp

    rows: List[Dict[str, float]] = []
    for i in range(samples):
        phase = i / max(1, samples - 1)
        # Earlier samples drift slightly away from the final value, then converge.
        decay = 1.0 - 0.45 * phase
        wave = math.sin(i * 0.72 + rng.uniform(-0.10, 0.10))
        hr = float(base["heart_rate"]) + decay * (wave * hr_amp * 0.55 + rng.uniform(-hr_amp * 0.35, hr_amp * 0.35))
        spo2 = float(base["spo2"]) + decay * (math.sin(i * 0.55 + 1.1) * spo2_amp * 0.45 + rng.uniform(-spo2_amp * 0.30, spo2_amp * 0.30))
        hrv = float(base["hrv_ms"]) + decay * (math.sin(i * 0.48 + 0.4) * hrv_amp * 0.50 + rng.uniform(-hrv_amp * 0.35, hrv_amp * 0.35))
        ppg = float(base["ppg_quality"]) + decay * (math.sin(i * 0.80 + 0.7) * ppg_amp * 0.45 + rng.uniform(-ppg_amp * 0.35, ppg_amp * 0.35))
        rows.append({
            "t_s": float(-2 * (samples - 1 - i)),
            "heart_rate": round(max(35.0, min(190.0, hr)), 1),
            "spo2": round(max(70.0, min(100.0, spo2)), 1),
            "hrv_ms": round(max(5.0, min(120.0, hrv)), 1),
            "ppg_quality": round(clamp(ppg), 3),
        })

    # Make the last history point exactly equal the current snapshot.
    rows[-1].update({
        "t_s": 0.0,
        "heart_rate": float(base["heart_rate"]),
        "spo2": float(base["spo2"]),
        "hrv_ms": float(base["hrv_ms"]),
        "ppg_quality": float(base["ppg_quality"]),
    })
    return rows


def _demo_summary_30s(history: List[Dict[str, float]]) -> Dict[str, Any]:
    if not history:
        return {}
    hrs = [float(x["heart_rate"]) for x in history]
    spo2s = [float(x["spo2"]) for x in history]
    hrvs = [float(x["hrv_ms"]) for x in history]
    ppgs = [float(x["ppg_quality"]) for x in history]
    return {
        "heart_rate": {
            "current": round(hrs[-1], 1),
            "avg": round(sum(hrs) / len(hrs), 1),
            "max": round(max(hrs), 1),
        },
        "spo2": {
            "current": round(spo2s[-1], 1),
            "avg": round(sum(spo2s) / len(spo2s), 1),
            "min": round(min(spo2s), 1),
        },
        "hrv_ms": {
            "current": round(hrvs[-1], 1),
            "avg": round(sum(hrvs) / len(hrvs), 1),
            "min": round(min(hrvs), 1),
        },
        "ppg_quality": {
            "current": round(ppgs[-1], 3),
            "avg": round(sum(ppgs) / len(ppgs), 3),
            "min": round(min(ppgs), 3),
        },
    }


# הסבר על Demo Telemetry:
# כשאין ResQBand אמיתי מחובר, נוצרים ערכים סינתטיים ודטרמיניסטיים.
# לפצועים מקצים profile חמור/גבוה/בינוני לפי ציון הפציעה הוויזואלי,
# ולבריאים profile יציב. הערכים מיועדים להדגמת ה-Fusion בלבד.
def generate_demo_resqband_telemetry(
    n_soldiers: int,
    seed: int = SEED,
    detections: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Generate deterministic ResQBand-style telemetry for the academic demo.

    V6 improvement:
      - every detected casualty receives a coherent simulated medical profile;
      - wounded profiles are ranked severe -> high -> moderate using the visual
        injury evidence already produced by the CV pipeline;
      - healthy detections receive stable profiles;
      - every row includes a deterministic 30-second trend and Current/Avg/
        Min-or-Max statistics for the drill-down UI.

    These are presentation values only. They are intentionally marked simulated
    and are NOT medical triage thresholds or clinically validated measurements.
    """
    n_soldiers = max(0, int(n_soldiers))
    detections = list(detections or [])

    wounded_indices = [
        i for i in range(min(n_soldiers, len(detections)))
        if str(detections[i].get("injury_status", "")).lower() == "wounded"
    ]
    wounded_indices.sort(
        key=lambda i: float(detections[i].get("injury_score", 0.5) or 0.5),
        reverse=True,
    )
    wounded_rank = {idx: rank for rank, idx in enumerate(wounded_indices)}

    templates: Dict[str, Dict[str, float]] = {
        "severe_demo": {
            "heart_rate": 148, "spo2": 84, "hrv_ms": 18,
            "ppg_ir": 93200, "ppg_red": 61800, "ppg_quality": 0.91,
        },
        "high_demo": {
            "heart_rate": 128, "spo2": 89, "hrv_ms": 24,
            "ppg_ir": 90100, "ppg_red": 60100, "ppg_quality": 0.94,
        },
        "moderate_demo": {
            "heart_rate": 110, "spo2": 93, "hrv_ms": 34,
            "ppg_ir": 88400, "ppg_red": 59200, "ppg_quality": 0.96,
        },
        "stable_demo": {
            "heart_rate": 82, "spo2": 98, "hrv_ms": 58,
            "ppg_ir": 84600, "ppg_red": 56600, "ppg_quality": 0.98,
        },
    }

    rows: List[Dict[str, Any]] = []
    for i in range(n_soldiers):
        det = detections[i] if i < len(detections) else None
        profile = _demo_profile_for_detection(det, wounded_rank.get(i), i)
        base = dict(templates[profile])

        sid = f"S-{i + 1:02d}"
        rng = random.Random(seed + (i + 1) * 7919)
        if profile == "stable_demo":
            # Stable soldiers should not all look artificially identical.
            base["heart_rate"] = int(round(base["heart_rate"] + rng.uniform(-7, 8)))
            base["spo2"] = round(max(96.0, min(99.5, base["spo2"] + rng.uniform(-0.8, 1.0))), 1)
            base["hrv_ms"] = round(max(42.0, min(72.0, base["hrv_ms"] + rng.uniform(-9, 10))), 1)
            base["ppg_quality"] = round(max(0.94, min(0.995, base["ppg_quality"] + rng.uniform(-0.025, 0.012))), 3)
            base["ppg_ir"] = int(base["ppg_ir"] + rng.uniform(-2600, 2600))
            base["ppg_red"] = int(base["ppg_red"] + rng.uniform(-1800, 1800))

        history = _demo_history_30s(sid, profile, base, seed=seed)
        summary = _demo_summary_30s(history)
        rows.append({
            "soldier_id": sid,
            **base,
            "finger_present": True,
            "source": "resqband_demo_simulated",
            "telemetry_mode": "simulated_demo",
            "simulated": True,
            "demo_profile": profile,
            "history_30s": history,
            "summary_30s": summary,
            "transport": "LoRa -> Gateway -> BG95/LTE -> GPU unit",
            "signal_age_s": round(0.4 + 0.15 * i, 2),
            "demo_note": "Synthetic deterministic telemetry for academic presentation only; not clinically validated.",
        })

    return rows

def _normalize_external_telemetry(records: Any) -> List[Dict[str, Any]]:
    if isinstance(records, dict):
        if isinstance(records.get("telemetry"), list):
            records = records["telemetry"]
        else:
            records = [records]

    if not isinstance(records, list):
        raise ValueError("Telemetry payload must be a record or a list of records")

    normalized: List[Dict[str, Any]] = []

    for i, item in enumerate(records):
        if not isinstance(item, dict):
            continue

        soldier_id = str(item.get("soldier_id") or item.get("id") or f"S-{i + 1:02d}")

        ppg_ir = _to_float(
            item.get("ppg_ir", item.get("ir", item.get("ir_raw", 0.0))),
            0.0,
        )
        ppg_red = _to_float(
            item.get("ppg_red", item.get("red", item.get("red_raw", 0.0))),
            0.0,
        )

        finger_raw = item.get("finger_present", item.get("finger", True))
        if isinstance(finger_raw, str):
            finger_present = finger_raw.strip().lower() not in {"0", "false", "no", "off"}
        else:
            finger_present = bool(finger_raw)

        explicit_quality = item.get("ppg_quality", None)
        if explicit_quality is None:
            # Presence/absence proxy only. No medical interpretation is made
            # from a single raw PPG sample.
            ppg_quality = 1.0 if finger_present and ppg_ir > 0 and ppg_red > 0 else 0.0
        else:
            ppg_quality = clamp(_to_float(explicit_quality, 1.0))

        normalized.append({
            "soldier_id": soldier_id,
            "heart_rate": _to_float(item.get("heart_rate", item.get("hr", item.get("bpm", 80))), 80),
            "spo2": _to_float(item.get("spo2", 98), 98),
            "hrv_ms": _to_float(item.get("hrv_ms", item.get("hrv", item.get("rmssd_ms", 50))), 50),
            "ppg_ir": ppg_ir,
            "ppg_red": ppg_red,
            "ppg_quality": ppg_quality,
            "finger_present": finger_present,
            "signal_age_s": max(0.0, _to_float(item.get("signal_age_s", 0.0), 0.0)),
            "source": str(item.get("source") or "resqband_external"),
            "transport": str(item.get("transport") or "LoRa -> Gateway -> Cellular/IP"),
        })

    return normalized

def save_external_resqband_telemetry(records: Any) -> List[Dict[str, Any]]:
    normalized = _normalize_external_telemetry(records)
    safe_json_write(RESQBAND_TELEMETRY_JSON_PATH, normalized)
    safe_json_write(RESQBAND_TELEMETRY_META_PATH, {
        "mode": "external",
        "count": len(normalized),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Academic prototype telemetry input. Not a clinical data interface.",
    })
    return normalized


# הסבר: כאן בוחרים את מקור הטלמטריה.
# external -> משתמשים ב-JSON שהגיע מ-Gateway, ואם חסר חייל משלימים Demo.
# demo -> משתמשים ישירות בנתונים הסינתטיים.
def get_resqband_telemetry(
    n_soldiers: int,
    source: str = DEFAULT_TELEMETRY_SOURCE,
    detections: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Resolve telemetry for the current detections.

    Demo mode uses deterministic simulated profiles aligned with the current
    visual injury classification. External mode uses the latest gateway JSON
    and fills only missing entities with those same simulated demo profiles.
    """
    n_soldiers = max(0, int(n_soldiers))
    source = str(source or DEFAULT_TELEMETRY_SOURCE).strip().lower()

    demo = generate_demo_resqband_telemetry(n_soldiers, detections=detections)

    if source == "external" and RESQBAND_TELEMETRY_JSON_PATH.exists():
        try:
            external = _normalize_external_telemetry(
                json.loads(RESQBAND_TELEMETRY_JSON_PATH.read_text(encoding="utf-8"))
            )
        except Exception:
            external = []
        if external:
            by_id = {str(r["soldier_id"]): r for r in external}
            resolved = []
            for i in range(n_soldiers):
                sid = f"S-{i + 1:02d}"
                resolved.append(dict(by_id.get(sid, demo[i])))
            return resolved, "external_resqband_gateway_with_demo_fallback"

    return demo, "demo_resqband_telemetry_v6"


# זהו ה-Live Attention בפייתון/PyTorch.
# שימו לב להפרדה מה-Custom CUDA Benchmark שבהמשך הקובץ.
# כאן המטרה היא אינטגרציה יציבה עם ה-Live Application.
#
# לכל חייל נבנית שורה של 8 פיצ'רים -> X[N,8].
# לאחר Linear Projection מתקבלים Q,K,V בגודל N x 64.
# QK^T יוצר מטריצת N x N, כלומר השוואה של כל חייל מול כל חייל אחר.
# Scaling מחלק ב-sqrt(64), Softmax הופך כל שורה למשקלים שסכומם 1,
# ו-Attention x V יוצר ייצוג משוקלל לפי ההקשר של הקבוצה.
def build_multimodal_attention_scores(
    detections: List[Dict[str, Any]],
    telemetry: List[Dict[str, Any]],
    d_model: int = D_MODEL,
) -> Dict[str, Any]:
    """Compute the live multimodal Attention-based priority score.

    Raw feature vector per detected person:
      [HR risk, SpO2 risk, HRV risk, PPG quality,
       CV confidence, bbox area, bbox aspect ratio, visual injury score]

    Instead of repeating these 8 features to artificially fill d=64, the
    prototype now performs explicit Transformer-style linear projections:

        Q = X W_Q
        K = X W_K
        V = X W_V

    where:
        X               : [N, 8]
        W_Q, W_K, W_V   : [8, 64]
        Q, K, V         : [N, 64]

    The demo projection matrices are deterministic fixed Xavier-initialized
    matrices so the presentation is reproducible. They are NOT trained.
    In a full learned model, W_Q/W_K/W_V would be optimized from labeled data.

    PPG quality is a signal-reliability feature. Raw PPG amplitude is not
    treated as a direct injury/risk score.

    This is an academic fusion demo, not a trained or clinically validated
    triage model.
    """
    n = len(detections)
    if n <= 0:
        return {
            "scores": [],
            "attention_importance": [],
            "physiological_risk": [],
            "attention_matrix": [],
            "projection": {},
        }

    frame_width, frame_height = last_frame_size()
    rows: List[List[float]] = []
    physio_scores: List[float] = []

    for i, det in enumerate(detections):
        tel = telemetry[i] if i < len(telemetry) else generate_demo_resqband_telemetry(1)[0]
        comp = physiological_risk_components(tel)

        conf = clamp(_to_float(det.get("confidence", 0.0)))
        area, cx, cy = _normalized_bbox_features(
            det,
            frame_width,
            frame_height,
        )
        bbox = det.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            aspect_ratio = clamp((bw / bh) / 2.5)
        else:
            aspect_ratio = 0.4

        visual_injury_score = clamp(_to_float(det.get("injury_score", 0.5), 0.5))

        # כאן נבנית בפועל שורה אחת של X עבור חייל אחד.
        # בסוף הלולאה rows תהיה מטריצה N x 8.
        rows.append([
            comp["hr_risk"],
            comp["spo2_risk"],
            comp["hrv_risk"],
            comp["ppg_quality"],
            conf,
            area,
            aspect_ratio,
            visual_injury_score,
        ])
        physio_scores.append(comp["physiological_risk"])

    # X is the real multimodal input matrix: N people x 8 meaningful features.
    # העברת רשימת הפיצ'רים ל-Tensor על CPU או GPU לפי DEVICE.
    x = torch.tensor(rows, dtype=torch.float32, device=DEVICE)
    input_dim = int(x.shape[1])

    # Transformer-style 8 -> 64 linear projections.
    w_q, w_k, w_v = _fixed_qkv_projection_matrices(
        input_dim=input_dim,
        d_model=d_model,
        device=DEVICE,
    )

    # שלוש מכפלות מטריצה מבצעות את ה-Linear Projection מ-8 ל-64.
    # הצורות אחרי הכפל: [N,8] @ [8,64] = [N,64].
    q_2d = x @ w_q
    k_2d = x @ w_k
    v_2d = x @ w_v

    # scaled_dot_product_attention expects a batch/head dimension.
    q = q_2d.unsqueeze(0)  # [1, N, 64]
    k = k_2d.unsqueeze(0)  # [1, N, 64]
    v = v_2d.unsqueeze(0)  # [1, N, 64]

    with torch.no_grad():
        # Actual SDPA output used by the live prototype.
        sdpa_output = F.scaled_dot_product_attention(q, k, v)

        # Reconstruct the Attention matrix explicitly for visualization,
        # contextual importance and explanation in the dashboard.
        # Q @ K^T: כל שורה מול כל שורה אחרת -> מטריצת קשרים N x N.
        # החלוקה ב-sqrt(d)=8 מונעת ערכים גדולים מדי לפני Softmax.
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(float(d_model))
        # Softmax נעשה על כל שורה: כל שורה הופכת למשקלי Attention שסכומם 1.
        attn = F.softmax(logits, dim=-1)[0]

        # Incoming Attention: how much contextual weight each detected person
        # receives from the current group.
        incoming = attn.mean(dim=0)
        mn, mx = incoming.min(), incoming.max()

        if float((mx - mn).abs().item()) < 1e-8:
            attention_importance = torch.full_like(incoming, 0.5)
        else:
            attention_importance = (incoming - mn) / (mx - mn)

    attention_scores = attention_importance.detach().cpu().tolist()

    # Physiological data remains the dominant part of the academic priority
    # score. Attention contributes contextual ranking among the current group.
    visual_injury_scores = [
        clamp(_to_float(detections[i].get("injury_score", 0.5), 0.5))
        for i in range(n)
    ]

    # The visual injury classifier now participates directly in the demo risk
    # score instead of treating every detected person as equivalent.
    # הציון הסופי בדמו אינו Attention בלבד.
    # Attention הוא רכיב הקשרי של 15%, והמידע הפיזיולוגי/חזותי נשאר דומיננטי.
    combined = [
        clamp(
            0.50 * physio_scores[i]
            + 0.35 * visual_injury_scores[i]
            + 0.15 * attention_scores[i]
        )
        for i in range(n)
    ]

    return {
        "scores": combined,
        "attention_importance": [float(v) for v in attention_scores],
        "physiological_risk": [float(v) for v in physio_scores],
        "visual_injury_score": [float(v) for v in visual_injury_scores],
        "attention_matrix": attn.detach().cpu().tolist(),
        "attention_output_shape": list(sdpa_output.shape),
        "device": DEVICE,
        "feature_definition": [
            "hr_risk",
            "spo2_risk",
            "hrv_risk",
            "ppg_quality",
            "cv_confidence",
            "bbox_area",
            "bbox_aspect_ratio",
            "visual_injury_score",
        ],
        "projection": {
            "input_dim": input_dim,
            "d_model": int(d_model),
            "x_shape": [n, input_dim],
            "wq_shape": [input_dim, int(d_model)],
            "wk_shape": [input_dim, int(d_model)],
            "wv_shape": [input_dim, int(d_model)],
            "q_shape": [n, int(d_model)],
            "k_shape": [n, int(d_model)],
            "v_shape": [n, int(d_model)],
            "method": "fixed_deterministic_xavier_linear_qkv",
            "trained": False,
            "note": (
                "Transformer-style projection is implemented, but the demo "
                "projection matrices are fixed and not learned from clinical data."
            ),
        },
    }



# פונקציה ותיקה/נפרדת לבניית Risk Scores סינתטיים מ-Attention אקראי.
# היא אינה ה-Fusion המולטימודלי המרכזי של הדמו. ה-Fusion המרכזי נמצא
# ב-build_multimodal_attention_scores וב-fuse_detections_with_cuda_scores.
def build_attention_risk_scores(n_soldiers: int, d_model: int = D_MODEL, seed: int = SEED) -> List[float]:
    n_soldiers = int(n_soldiers)
    if n_soldiers <= 0:
        safe_json_write(RISK_JSON_PATH, [])
        return []

    torch.manual_seed(seed + n_soldiers)
    with torch.no_grad():
        q = torch.randn(1, n_soldiers, d_model, device=DEVICE)
        k = torch.randn(1, n_soldiers, d_model, device=DEVICE)
        v = torch.randn(1, n_soldiers, d_model, device=DEVICE)
        _ = F.scaled_dot_product_attention(q, k, v)
        logits = q @ k.transpose(-2, -1) / math.sqrt(d_model)
        attn = F.softmax(logits, dim=-1)
        importance = attn[0].mean(dim=0)
        vital = torch.linspace(0.15, 0.95, n_soldiers, device=DEVICE)
        vital = torch.roll(vital, shifts=max(1, n_soldiers // 4))
        raw = 0.65 * importance + 0.35 * vital
        mn, mx = raw.min(), raw.max()
        normalized = (raw - mn) / (mx - mn + 1e-8)

    scores = [round(clamp(x), 4) for x in normalized.detach().cpu().tolist()]
    safe_json_write(RISK_JSON_PATH, scores)
    return scores

print("[CUDA] Risk engine ready")

RESQVISION_CUDA_CODE = r'''
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::cerr<<"CUDA "<<cudaGetErrorString(e)<<" line "<<__LINE__<<"\n"; std::exit(1);} } while(0)
// D הוא ממד Q/K/V. TILE=16 אומר שכל Block בסיסי הוא 16x16 = 256 Threads.
// בגרסת Tiled שני אריחים של 16x16 float תופסים יחד 2KB Shared Memory.
static constexpr int D = 64;
static constexpr int TILE = 16;

struct GpuTiming {
  float total_ms;
  float qk_ms;
  float scale_ms;
  float softmax_ms;
  float av_ms;
};

struct CpuTiming {
  double total_ms;
  double qk_ms;
  double softmax_ms;
  double av_ms;
};

// ============================================================
// KERNEL 1 - QK^T, גרסה בסיסית
// כל Thread אחראי לתא אחד S[row,col].
// הוא מבצע Dot Product באורך D=64 בין שורה של Q לשורה של K.
// אין תלות בין תאים שונים, ולכן אפשר לחשב הרבה תאים במקביל על ה-GPU.
// ============================================================
__global__ void qk_basic_kernel(const float* Q,const float* K,float* S,int N){
  // מיפוי Thread דו-ממדי לאינדקס של מטריצת התוצאה.
  int row=blockIdx.y*blockDim.y+threadIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
  // Boundary Check: Blocks בקצה יכולים להכיל Threads מעבר ל-N.
  if(row>=N||col>=N) return;
  float acc=0; for(int k=0;k<D;k++) acc+=Q[row*D+k]*K[col*D+k];
  S[row*N+col]=acc;
}
// KERNEL 2 - Scaling
// כאן העבודה פשוטה: Thread אחד לכל איבר במטריצת S.
// scale = 1/sqrt(D), וב-D=64 מתקבל 1/8.
__global__ void scale_kernel(float* S,int total,float scale){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<total) S[i]*=scale;
}
// ============================================================
// KERNEL 3 - Row-wise Softmax
// Block אחד מטפל בשורה אחת של S, ו-256 Threads משתפים פעולה.
// שלב א: מוצאים max של השורה ב-Reduction מקבילי.
// שלב ב: מחשבים exp(x-max) כדי לקבל יציבות נומרית.
// שלב ג: עושים Reduction נוסף כדי למצוא את סכום האקספוננטים.
// שלב ד: מחלקים כל איבר בסכום. לכן סכום כל שורה הופך ל-1.
// ============================================================
__global__ void softmax_kernel(float* S,int N){
  extern __shared__ float sh[]; float* mx=sh; float* sm=sh+blockDim.x;
  int row=blockIdx.x, tid=threadIdx.x; float m=-1e30f;
  for(int j=tid;j<N;j+=blockDim.x) m=fmaxf(m,S[row*N+j]);
  // כל Thread כתב maximum מקומי ל-Shared Memory.
  // חייבים להמתין שכל ה-Threads יסיימו לפני ה-Reduction.
  mx[tid]=m; __syncthreads();
  for(int s=blockDim.x/2;s;s>>=1){ if(tid<s) mx[tid]=fmaxf(mx[tid],mx[tid+s]); __syncthreads(); }
  float sum=0, rowMax=mx[0];
  for(int j=tid;j<N;j+=blockDim.x){ float e=expf(S[row*N+j]-rowMax); S[row*N+j]=e; sum+=e; }
  sm[tid]=sum; __syncthreads();
  for(int s=blockDim.x/2;s;s>>=1){ if(tid<s) sm[tid]+=sm[tid+s]; __syncthreads(); }
  for(int j=tid;j<N;j+=blockDim.x) S[row*N+j]/=(sm[0]+1e-20f);
}
// KERNEL 4 - P x V (כאשר P היא מטריצת ה-Softmax שנמצאת ב-S)
// כל Thread מחשב איבר O[row,d].
// כלומר סכום משוקלל של Values לפי משקלי ה-Attention של אותה שורה.
__global__ void av_basic_kernel(const float* S,const float* V,float* O,int N){
  int row=blockIdx.y*blockDim.y+threadIdx.y, d=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=N||d>=D) return;
  float acc=0; for(int j=0;j<N;j++) acc+=S[row*N+j]*V[j*D+d];
  O[row*D+d]=acc;
}
// ============================================================
// QK^T - גרסת Shared Memory Tiling
// במקום שכל Thread יקרא שוב ושוב מ-Global Memory, ה-Block טוען Tiles
// של Q ושל K ל-Shared Memory. כל הערכים שנקראו פעם אחת משמשים כמה Threads.
// זה מגדיל Data Reuse ומקטין Global Memory Traffic.
// ============================================================
__global__ void qk_tiled_kernel(const float* Q,const float* K,float* S,int N){
  __shared__ float qs[TILE][TILE], ks[TILE][TILE];
  int row=blockIdx.y*TILE+threadIdx.y, col=blockIdx.x*TILE+threadIdx.x;
  float acc=0;
  for(int t=0;t<D;t+=TILE){
    // כל Thread טוען איבר אחד מכל Tile. מחוץ לגבול טוענים 0.
    qs[threadIdx.y][threadIdx.x]=(row<N && t+threadIdx.x<D)?Q[row*D+t+threadIdx.x]:0;
    ks[threadIdx.y][threadIdx.x]=(col<N && t+threadIdx.y<D)?K[col*D+t+threadIdx.y]:0;
    // רק אחרי שכל ה-Tile נטען אפשר להתחיל להשתמש בו.
    __syncthreads();
    // עכשיו כל Thread משתמש 16 פעמים בנתונים שכבר נמצאים ב-Shared Memory.
    for(int k=0;k<TILE;k++) acc+=qs[threadIdx.y][k]*ks[k][threadIdx.x];
    // ממתינים לפני שממחזרים את אותו Shared Memory ל-Tile הבא.
    __syncthreads();
  }
  if(row<N&&col<N) S[row*N+col]=acc;
}
// P x V - גרסת Shared Memory Tiling
// אותו רעיון כמו QK^T: טוענים Tile של P ו-Tile של V פעם אחת,
// ואז כל ה-Threads ב-Block משתמשים בהם מחדש.
__global__ void av_tiled_kernel(const float* S,const float* V,float* O,int N){
  __shared__ float ss[TILE][TILE], vs[TILE][TILE];
  int row=blockIdx.y*TILE+threadIdx.y, d=blockIdx.x*TILE+threadIdx.x;
  float acc=0;
  for(int t=0;t<N;t+=TILE){
    ss[threadIdx.y][threadIdx.x]=(row<N && t+threadIdx.x<N)?S[row*N+t+threadIdx.x]:0;
    vs[threadIdx.y][threadIdx.x]=(t+threadIdx.y<N && d<D)?V[(t+threadIdx.y)*D+d]:0;
    __syncthreads();
    for(int k=0;k<TILE;k++) acc+=ss[threadIdx.y][k]*vs[k][threadIdx.x];
    __syncthreads();
  }
  if(row<N&&d<D) O[row*D+d]=acc;
}
static void make_inputs(int N,std::vector<float>& Q,std::vector<float>& K,std::vector<float>& V){
  std::mt19937 g(42+N); std::uniform_real_distribution<float> u(-1,1);
  Q.resize(N*D); K.resize(N*D); V.resize(N*D);
  for(float& x:Q)x=u(g); for(float& x:K)x=u(g); for(float& x:V)x=u(g);
}
// ============================================================
// CPU REFERENCE
// אותו Attention בדיוק, אבל בלולאות רגילות על ה-CPU.
// הוא משמש גם Baseline לזמן וגם Ground Truth לבדיקת נכונות ה-CUDA.
// ============================================================
static CpuTiming cpu_attention(const std::vector<float>& Q,const std::vector<float>& K,const std::vector<float>& V,std::vector<float>& O){
  int N=Q.size()/D; std::vector<float> S(N*N); float sc=1.0f/std::sqrt((float)D);
  auto total0=std::chrono::high_resolution_clock::now();
  auto qk0=std::chrono::high_resolution_clock::now();
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){float a=0;for(int k=0;k<D;k++)a+=Q[i*D+k]*K[j*D+k];S[i*N+j]=a*sc;}
  auto qk1=std::chrono::high_resolution_clock::now();
  auto soft0=std::chrono::high_resolution_clock::now();
  for(int i=0;i<N;i++){ float m=-1e30f; for(int j=0;j<N;j++)m=std::max(m,S[i*N+j]);
    float sum=0; for(int j=0;j<N;j++){S[i*N+j]=std::exp(S[i*N+j]-m);sum+=S[i*N+j];} for(int j=0;j<N;j++)S[i*N+j]/=sum; }
  auto soft1=std::chrono::high_resolution_clock::now();
  auto av0=std::chrono::high_resolution_clock::now();
  O.assign(N*D,0); for(int i=0;i<N;i++)for(int d=0;d<D;d++){float a=0;for(int j=0;j<N;j++)a+=S[i*N+j]*V[j*D+d];O[i*D+d]=a;}
  auto total1=std::chrono::high_resolution_clock::now();
  CpuTiming t;
  t.total_ms=std::chrono::duration<double,std::milli>(total1-total0).count();
  t.qk_ms=std::chrono::duration<double,std::milli>(qk1-qk0).count();
  t.softmax_ms=std::chrono::duration<double,std::milli>(soft1-soft0).count();
  t.av_ms=std::chrono::duration<double,std::milli>(total1-av0).count();
  return t;
}

static float elapsed(cudaEvent_t a,cudaEvent_t b){ float ms=0; cudaEventElapsedTime(&ms,a,b); return ms; }

// ============================================================
// פונקציית Host שמנהלת ריצה מלאה על ה-GPU.
// 1) cudaMalloc מקצה Global Memory על ה-Device.
// 2) cudaMemcpy מעביר Q/K/V מה-Host ל-Device.
// 3) משיקים 4 Kernels לפי הסדר.
// 4) cudaEvent מודד זמן על ה-GPU.
// 5) מעתיקים את O חזרה ל-CPU ובסוף משחררים זיכרון.
// tiled=true בוחר Kernels עם Shared Memory; false בוחר Basic.
// ============================================================
static GpuTiming run_gpu(const std::vector<float>& Q,const std::vector<float>& K,const std::vector<float>& V,std::vector<float>& O,std::vector<float>* attn,bool tiled){
  int N=Q.size()/D; size_t nd=(size_t)N*D*sizeof(float), nn=(size_t)N*N*sizeof(float);
  // הקצאה ב-Device Global Memory. S היא מטריצת N x N ולכן היא החלק שגדל הכי מהר.
  float *q,*k,*v,*s,*o; CUDA_CHECK(cudaMalloc(&q,nd)); CUDA_CHECK(cudaMalloc(&k,nd)); CUDA_CHECK(cudaMalloc(&v,nd)); CUDA_CHECK(cudaMalloc(&s,nn)); CUDA_CHECK(cudaMalloc(&o,nd));
  // Host -> Device: רק אחרי ההעתקה ה-Kernels יכולים לקרוא את Q/K/V מה-GPU.
  CUDA_CHECK(cudaMemcpy(q,Q.data(),nd,cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(k,K.data(),nd,cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(v,V.data(),nd,cudaMemcpyHostToDevice));
  cudaEvent_t st,e1,e2,e3,en; CUDA_CHECK(cudaEventCreate(&st)); CUDA_CHECK(cudaEventCreate(&e1)); CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3)); CUDA_CHECK(cudaEventCreate(&en)); CUDA_CHECK(cudaEventRecord(st));
  dim3 b(TILE,TILE), g((N+TILE-1)/TILE,(N+TILE-1)/TILE);
  // Kernel 1. Grid מכסה את מטריצת N x N ב-Blocks של 16 x 16 Threads.
  if(tiled) qk_tiled_kernel<<<g,b>>>(q,k,s,N); else qk_basic_kernel<<<g,b>>>(q,k,s,N); CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(e1));
  scale_kernel<<<(N*N+255)/256,256>>>(s,N*N,1.0f/std::sqrt((float)D)); CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(e2));
  // Kernel 3. N Blocks, Block אחד לכל שורה. 512 floats ב-Shared Memory:
  // 256 ל-max reduction ועוד 256 ל-sum reduction.
  softmax_kernel<<<N,256,512*sizeof(float)>>>(s,N); CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(e3));
  dim3 ag((D+TILE-1)/TILE,(N+TILE-1)/TILE);
  if(tiled) av_tiled_kernel<<<ag,b>>>(s,v,o,N); else av_basic_kernel<<<ag,b>>>(s,v,o,N); CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(en)); CUDA_CHECK(cudaEventSynchronize(en));
  GpuTiming gt{elapsed(st,en),elapsed(st,e1),elapsed(e1,e2),elapsed(e2,e3),elapsed(e3,en)};
  O.resize(N*D); CUDA_CHECK(cudaMemcpy(O.data(),o,nd,cudaMemcpyDeviceToHost));
  if(attn){attn->resize(N*N); CUDA_CHECK(cudaMemcpy(attn->data(),s,nn,cudaMemcpyDeviceToHost));}
  cudaFree(q);cudaFree(k);cudaFree(v);cudaFree(s);cudaFree(o);cudaEventDestroy(st);cudaEventDestroy(e1);cudaEventDestroy(e2);cudaEventDestroy(e3);cudaEventDestroy(en);return gt;
}
static void err(const std::vector<float>& a,const std::vector<float>& b,double& mx,double& mean,double& rmse){
  mx=mean=rmse=0; for(size_t i=0;i<a.size();i++){double e=std::abs((double)a[i]-b[i]);mx=std::max(mx,e);mean+=e;rmse+=e*e;} mean/=a.size(); rmse=std::sqrt(rmse/a.size());
}
// ============================================================
// BENCHMARK MAIN
// בודק כמה גדלי N, עושה Warm-up, מריץ כל גרסה 3 פעמים ולוקח median.
// לאחר מכן משווה את פלטי ה-GPU ל-CPU בעזרת max error ו-RMSE.
// כך לא מודדים רק "מהיר", אלא גם מוודאים שהאופטימיזציה לא שברה את הנכונות.
// ============================================================
int main(){
  int cnt=0;
  CUDA_CHECK(cudaGetDeviceCount(&cnt));
  if(cnt<=0){ std::cerr<<"No CUDA device available\n"; return 2; }
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p,0));

  const int kRepeats = 3;
  std::vector<int> Ns={128,256,512,768,1024};
  std::ofstream b("benchmark_results.csv");
  b<<"N,d,gpu_device,cpu_total_ms,cpu_qk_ms,cpu_softmax_ms,cpu_av_ms,"
     "cuda_basic_total_ms,cuda_tiled_total_ms,basic_qk_ms,basic_scale_ms,"
     "basic_softmax_ms,basic_av_ms,tiled_qk_ms,tiled_scale_ms,tiled_softmax_ms,"
     "tiled_av_ms,speedup_basic,speedup_tiled,tiled_improvement,max_abs_error_basic,"
     "max_abs_error_tiled,mean_abs_error_basic,mean_abs_error_tiled,rmse_basic,rmse_tiled,"
     "correctness_basic,correctness_tiled,gflops_basic,gflops_tiled,score_matrix_mb,"
     "total_memory_mb,tiled_top10_overlap,repeats,timing_method\n";

  // Warm-up: הריצה הראשונה ב-CUDA כוללת עלויות חד-פעמיות כמו יצירת Context/JIT.
  // אם היינו מודדים אותה, ה-Benchmark היה לא הוגן. לכן מריצים פעם אחת לפני המדידות.
  {
    std::vector<float> wq,wk,wv,wo;
    make_inputs(64,wq,wk,wv);
    run_gpu(wq,wk,wv,wo,nullptr,false);
    run_gpu(wq,wk,wv,wo,nullptr,true);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  auto median_gpu = [](std::vector<GpuTiming> runs)->GpuTiming{
    std::sort(runs.begin(),runs.end(),[](const GpuTiming& a,const GpuTiming& b){
      return a.total_ms < b.total_ms;
    });
    return runs[runs.size()/2];
  };
  auto median_cpu = [](std::vector<CpuTiming> runs)->CpuTiming{
    std::sort(runs.begin(),runs.end(),[](const CpuTiming& a,const CpuTiming& b){
      return a.total_ms < b.total_ms;
    });
    return runs[runs.size()/2];
  };
  auto top10_overlap = [](const std::vector<float>& a,const std::vector<float>& b,int N)->double{
    std::vector<float> ra(N,0.0f), rb(N,0.0f);
    for(int j=0;j<N;j++){
      for(int i=0;i<N;i++){
        ra[j]+=a[(size_t)i*N+j];
        rb[j]+=b[(size_t)i*N+j];
      }
    }
    std::vector<int> ia(N),ib(N);
    std::iota(ia.begin(),ia.end(),0);
    std::iota(ib.begin(),ib.end(),0);
    std::sort(ia.begin(),ia.end(),[&](int x,int y){return ra[x]>ra[y];});
    std::sort(ib.begin(),ib.end(),[&](int x,int y){return rb[x]>rb[y];});
    int k=std::min(10,N), hits=0;
    for(int x=0;x<k;x++) for(int y=0;y<k;y++) if(ia[x]==ib[y]){hits++;break;}
    return k?((double)hits/k):1.0;
  };

  std::vector<float> lastAttn;
  int lastN=0;
  for(int N:Ns){
    std::vector<float> Q,K,V,C,B,T,A_basic,A_tiled;
    make_inputs(N,Q,K,V);

    std::vector<CpuTiming> cpu_runs;
    for(int r=0;r<kRepeats;r++) cpu_runs.push_back(cpu_attention(Q,K,V,C));
    CpuTiming cpu=median_cpu(cpu_runs);

    std::vector<GpuTiming> basic_runs,tiled_runs;
    for(int r=0;r<kRepeats;r++) basic_runs.push_back(run_gpu(Q,K,V,B,nullptr,false));
    for(int r=0;r<kRepeats;r++) tiled_runs.push_back(run_gpu(Q,K,V,T,nullptr,true));
    GpuTiming gb=median_gpu(basic_runs);
    GpuTiming gt=median_gpu(tiled_runs);

    // One unreported correctness/evidence pass captures both attention matrices.
    run_gpu(Q,K,V,B,&A_basic,false);
    run_gpu(Q,K,V,T,&A_tiled,true);

    double mxB,meB,rmB,mxT,meT,rmT;
    err(C,B,mxB,meB,rmB);
    err(C,T,mxT,meT,rmT);
    // בדיקת Correctness מול CPU reference. לא מספיק שה-GPU מהיר, הוא חייב להחזיר אותה תוצאה בקירוב נומרי.
    bool okB=mxB<1e-3 && rmB<1e-4;
    bool okT=mxT<1e-3 && rmT<1e-4;
    double overlap=top10_overlap(A_basic,A_tiled,N);

    double flops=4.0*N*N*D;
    double gflopsB=flops/(gb.total_ms/1000.0)/1e9;
    double gflopsT=flops/(gt.total_ms/1000.0)/1e9;
    double scoreMb=(double)N*N*4.0/1024.0/1024.0;
    double qkvMb=3.0*N*D*4.0/1024.0/1024.0;
    double outMb=(double)N*D*4.0/1024.0/1024.0;
    double totalMb=qkvMb+2.0*scoreMb+outMb;

    b<<N<<","<<D<<",\""<<p.name<<"\","<<cpu.total_ms<<","<<cpu.qk_ms<<","<<cpu.softmax_ms<<","<<cpu.av_ms<<","<<gb.total_ms<<","<<gt.total_ms<<","<<gb.qk_ms<<","<<gb.scale_ms<<","<<gb.softmax_ms<<","<<gb.av_ms<<","<<gt.qk_ms<<","<<gt.scale_ms<<","<<gt.softmax_ms<<","<<gt.av_ms<<","<<cpu.total_ms/gb.total_ms<<","<<cpu.total_ms/gt.total_ms<<","<<gb.total_ms/gt.total_ms<<","<<mxB<<","<<mxT<<","<<meB<<","<<meT<<","<<rmB<<","<<rmT<<","<<(okB?"true":"false")<<","<<(okT?"true":"false")<<","<<gflopsB<<","<<gflopsT<<","<<scoreMb<<","<<totalMb<<","<<overlap<<","<<kRepeats<<",median_after_warmup\n";

    lastAttn=A_tiled;
    lastN=N;
    std::cout<<"N="<<N<<" CPU="<<cpu.total_ms<<" basic="<<gb.total_ms<<" tiled="<<gt.total_ms<<" speedup="<<(cpu.total_ms/gt.total_ms)<<" overlap="<<overlap<<"\n";
  }

  std::vector<float> risk(lastN,0);
  for(int j=0;j<lastN;j++) for(int i=0;i<lastN;i++) risk[j]+=lastAttn[(size_t)i*lastN+j];
  float mn=*std::min_element(risk.begin(),risk.end()), mx=*std::max_element(risk.begin(),risk.end());
  for(float& x:risk) x=(x-mn)/(mx-mn+1e-8f);
  std::vector<int> idx(lastN);
  std::iota(idx.begin(),idx.end(),0);
  std::sort(idx.begin(),idx.end(),[&](int a,int b){return risk[a]>risk[b];});
  std::ofstream r("risk_ranking.csv");
  r<<"rank,soldier_id,risk_score,priority\n";
  for(int i=0;i<lastN;i++){
    float s=risk[idx[i]];
    const char* pr=s>=.75?"critical":(s>=.55?"high":(s>=.35?"medium":"low"));
    r<<i+1<<",S-"<<idx[i]+1<<","<<s<<","<<pr<<"\n";
  }

  std::ofstream st("attention_stats.csv");
  st<<"row,entropy,max_attention,mean_attention\n";
  for(int i=0;i<lastN;i++){
    float e=0,m=0,avg=0;
    for(int j=0;j<lastN;j++){
      float a=lastAttn[(size_t)i*lastN+j];
      if(a>0)e-=a*std::log(a);
      m=std::max(m,a);
      avg+=a;
    }
    st<<i<<","<<e<<","<<m<<","<<avg/lastN<<"\n";
  }
  std::cout<<"Wrote benchmark_results.csv risk_ranking.csv attention_stats.csv\n";
  return 0;
}
'''

def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default

def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "pass", "passed"}

def read_csv_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if v is None:
                    parsed[k] = v
                elif v.strip().lower() in {"true", "false"}:
                    parsed[k] = v.strip().lower() == "true"
                else:
                    try:
                        parsed[k] = float(v) if "." in v or "e" in v.lower() else int(v)
                    except Exception:
                        parsed[k] = v
            rows.append(parsed)
        return rows

def load_cuda_benchmark_risk(k: int) -> Optional[List[Dict[str, Any]]]:
    if k <= 0 or not RISK_RANKING_JSON.exists():
        return None
    try:
        rows = json.loads(RISK_RANKING_JSON.read_text(encoding="utf-8"))
        return rows[:k] if isinstance(rows, list) and rows else None
    except Exception:
        return None

# הסבר על Feature Fusion וה-Risk הסופי:
# כאן מחברים את שלושת מקורות המידע לכל חייל:
# 1) Detection + visual injury מה-CV
# 2) ResQBand telemetry
# 3) contextual importance מה-Attention
# הנוסחה בדמו: 50% physiological + 35% visual + 15% attention.
# לאחר מכן ממירים את הציון ל-priority ומצרפים bbox/מפה/telemetry ל-JSON אחד.
def fuse_detections_with_cuda_scores(
    detections: List[Dict[str, Any]],
    confirmed_min: float = CONFIRMED_MIN_DEFAULT,
    candidate_min: float = CANDIDATE_MIN_DEFAULT,
    telemetry_source: str = DEFAULT_TELEMETRY_SOURCE,
) -> Dict[str, Any]:
    """Fuse CV detections with ResQBand telemetry and Attention context.

    Association is sequential in the demo: S-01 telemetry is paired with the
    first kept detection, S-02 with the second, etc. A real deployment requires
    an identity-association layer such as authenticated wearable ID + GNSS/UWB
    or another explicit tracking mechanism.
    """
    confirmed_min = clamp(confirmed_min, 0.01, 0.99)
    candidate_min = clamp(candidate_min, 0.01, confirmed_min)

    telemetry, telemetry_resolved_source = get_resqband_telemetry(
        len(detections), telemetry_source, detections=detections
    )
    multimodal = build_multimodal_attention_scores(detections, telemetry)
    scores = multimodal["scores"]

    fused: List[Dict[str, Any]] = []
    confirmed_count = candidate_count = 0
    frame_width, frame_height = last_frame_size()

    for idx, det in enumerate(detections):
        tel = telemetry[idx] if idx < len(telemetry) else {}
        score = scores[idx] if idx < len(scores) else 0.0
        attention_importance = (
            multimodal["attention_importance"][idx]
            if idx < len(multimodal["attention_importance"]) else 0.0
        )
        physiological_risk = (
            multimodal["physiological_risk"][idx]
            if idx < len(multimodal["physiological_risk"]) else 0.0
        )
        visual_injury_score = (
            multimodal.get("visual_injury_score", [0.5] * len(detections))[idx]
            if idx < len(multimodal.get("visual_injury_score", [])) else 0.5
        )
        priority = priority_from_score(score)
        confidence = float(det.get("confidence", 0.0))
        status = "confirmed" if confidence >= confirmed_min else "candidate"

        if status == "confirmed":
            confirmed_count += 1
        else:
            candidate_count += 1

        bbox = det.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            x_map, y_map = bbox_to_map_coords(bbox[:4], frame_width, frame_height)
        else:
            x_map, y_map = fallback_map_coords(idx, len(detections))

        fused.append({
            "id": f"S-{idx + 1:02d}",
            "class": det.get("class", det.get("classname", "person")),
            "confidence": round(confidence, 4),
            "bbox": bbox,
            "x_map": x_map,
            "y_map": y_map,
            "cuda_risk_score": round(score, 4),
            "priority": priority,
            "risk_rank": 0,  # filled after sorting
            "detection_status": status,
            "source": det.get("source", "unknown"),
            "injury_status": det.get("injury_status", "unknown"),
            "injury_score": round(_to_float(det.get("injury_score", visual_injury_score), visual_injury_score), 4),
            "injury_score_tight": round(_to_float(det.get("injury_score_tight", 0.5), 0.5), 4),
            "injury_score_context": round(_to_float(det.get("injury_score_context", 0.5), 0.5), 4),
            "injury_classifier_version": det.get("injury_classifier_version", INJURY_CLASSIFIER_VERSION),
            "injury_confidence": round(_to_float(det.get("injury_confidence", 0.0), 0.0), 4),
            "injury_model": det.get("injury_model", "unknown"),
            "telemetry": {
                "heart_rate": _to_float(tel.get("heart_rate", 0.0)),
                "spo2": _to_float(tel.get("spo2", 0.0)),
                "hrv_ms": _to_float(tel.get("hrv_ms", 0.0)),
                "ppg_ir": _to_float(tel.get("ppg_ir", 0.0)),
                "ppg_red": _to_float(tel.get("ppg_red", 0.0)),
                "ppg_quality": clamp(_to_float(tel.get("ppg_quality", 0.0))),
                "finger_present": bool(tel.get("finger_present", False)),
                "signal_age_s": _to_float(tel.get("signal_age_s", 0.0)),
                "source": tel.get("source", telemetry_resolved_source),
                "transport": tel.get("transport", "unknown"),
                "telemetry_mode": tel.get("telemetry_mode", "external"),
                "simulated": bool(tel.get("simulated", False)),
                "demo_profile": tel.get("demo_profile"),
                "history_30s": tel.get("history_30s", []),
                "summary_30s": tel.get("summary_30s", {}),
                "demo_note": tel.get("demo_note"),
            },
            "physiological_risk": round(physiological_risk, 4),
            "visual_injury_score": round(visual_injury_score, 4),
            "attention_importance": round(attention_importance, 4),
        })

    fused.sort(key=lambda item: (-item["cuda_risk_score"], item["id"]))
    for rank, item in enumerate(fused, start=1):
        item["risk_rank"] = rank

    response = {
        "detections": fused,
        "metadata": {
            "device": DEVICE,
            "soldier_count": len(fused),
            "confirmed_count": confirmed_count,
            "candidate_count": candidate_count,
            "confirmed_min": confirmed_min,
            "candidate_min": candidate_min,
            "risk_engine": "multimodal_scaled_dot_product_attention",
            "risk_source": "resqband_telemetry_plus_visual_injury_plus_cv_attention",
            "telemetry_source": telemetry_resolved_source,
            "demo_telemetry_note": "Synthetic deterministic values are used when telemetry_source=demo; not clinically validated.",
            "association_mode": "sequential_demo_mapping",
            "attention_device": DEVICE,
            "attention_features": multimodal.get("feature_definition", []),
            "attention_projection": multimodal.get("projection", {}),
            "attention_output_shape": multimodal.get("attention_output_shape", []),
            "priority_formula": "0.50 * physiological_risk + 0.35 * visual_injury_score + 0.15 * attention_importance",
            "visual_injury_classifier": INJURY_MODEL_NAME,
            "visual_pose_model": POSE_MODEL_NAME,
            "clinical_status": "academic prototype - not clinically validated",
            "custom_cuda_note": "The custom CUDA C/C++ Attention implementation is benchmarked separately; live fusion uses the same SDPA formulation through PyTorch on the available device.",
        },
    }
    safe_json_write(FUSED_JSON_PATH, response)
    return response


def ensure_cuda_source() -> Path:
    CUDA_SOURCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CUDA_SOURCE_PATH.write_text(RESQVISION_CUDA_CODE, encoding="utf-8")
    return CUDA_SOURCE_PATH

# הסבר: קוד ה-CUDA נמצא כמחרוזת C++ בתוך קובץ הפייתון.
# כאן כותבים אותו ל-resqvision.cu ומפעילים nvcc.
# אם אין nvcc או NVIDIA GPU, הדשבורד עדיין יכול לרוץ, אבל Benchmark CUDA לא.
def compile_cuda_attention() -> Dict[str, Any]:
    """Compile the native CUDA benchmark when a CUDA toolchain is available.

    The rest of the dashboard can still run in CPU mode. This function returns a
    structured status instead of crashing when nvcc or a CUDA-capable GPU is absent.
    """
    src = ensure_cuda_source()
    nvcc_path = shutil.which("nvcc")
    if nvcc_path is None:
        return {
            "ok": False,
            "compiled": False,
            "reason": "nvcc_not_found",
            "message": "CUDA benchmark unavailable: nvcc was not found. Use a Colab GPU runtime or install the NVIDIA CUDA Toolkit.",
            "source": str(src),
            "executable": str(CUDA_EXE_PATH),
            "attempts": [],
        }
    if not torch.cuda.is_available():
        return {
            "ok": False,
            "compiled": False,
            "reason": "cuda_gpu_not_available",
            "message": "CUDA benchmark unavailable: PyTorch cannot see a CUDA-capable NVIDIA GPU.",
            "source": str(src),
            "executable": str(CUDA_EXE_PATH),
            "attempts": [],
        }

    exe = CUDA_EXE_PATH.name
    attempts = []
    for cmd in [
        [nvcc_path, "-O3", "-std=c++17", "--expt-relaxed-constexpr", src.name, "-o", exe],
        [nvcc_path, "-O3", src.name, "-o", exe],
    ]:
        try:
            proc = subprocess.run(cmd, cwd=str(src.parent), text=True, capture_output=True)
        except OSError as exc:
            attempts.append({"command": " ".join(cmd), "returncode": -1, "stdout": "", "stderr": str(exc)})
            continue
        attempts.append({"command": " ".join(cmd), "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
        if proc.returncode == 0:
            return {"ok": True, "compiled": True, "source": str(src), "executable": str(CUDA_EXE_PATH), "attempts": attempts}
    return {
        "ok": False,
        "compiled": False,
        "reason": "nvcc_compile_failed",
        "message": "nvcc was found, but compilation failed. Inspect the attempts field for compiler output.",
        "source": str(src),
        "executable": str(CUDA_EXE_PATH),
        "attempts": attempts,
    }

def export_csv_to_json(csv_path: Path, json_path: Path) -> List[Dict[str, Any]]:
    rows = read_csv_records(csv_path)
    safe_json_write(json_path, rows)
    return rows

def create_benchmark_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Benchmark rows are empty")
    largest = max(rows, key=lambda r: _to_float(r.get("N", 0)))
    cpu_ms = _to_float(largest.get("cpu_total_ms", largest.get("cpu_time_ms")))
    basic_ms = _to_float(largest.get("cuda_basic_total_ms", largest.get("cuda_basic_time_ms")))
    tiled_ms = _to_float(largest.get("cuda_tiled_total_ms", largest.get("cuda_tiled_time_ms")))
    all_correct = all(_to_bool(r.get("correctness_basic")) and _to_bool(r.get("correctness_tiled")) for r in rows)
    summary = {
        "gpu_device": largest.get("gpu_device", "unknown"),
        "largest_N": int(_to_float(largest.get("N", 0))),
        "d": int(_to_float(largest.get("d", D_MODEL))),
        "tested_N": [int(_to_float(r.get("N", 0))) for r in rows],
        "cpu_time_ms": cpu_ms,
        "cuda_basic_time_ms": basic_ms,
        "cuda_tiled_time_ms": tiled_ms,
        "cpu_total_ms": cpu_ms,
        "cuda_basic_total_ms": basic_ms,
        "cuda_tiled_total_ms": tiled_ms,
        "basic_qk_ms": _to_float(largest.get("basic_qk_ms")),
        "basic_scale_ms": _to_float(largest.get("basic_scale_ms")),
        "basic_softmax_ms": _to_float(largest.get("basic_softmax_ms")),
        "basic_av_ms": _to_float(largest.get("basic_av_ms")),
        "tiled_qk_ms": _to_float(largest.get("tiled_qk_ms")),
        "tiled_scale_ms": _to_float(largest.get("tiled_scale_ms")),
        "tiled_softmax_ms": _to_float(largest.get("tiled_softmax_ms")),
        "tiled_av_ms": _to_float(largest.get("tiled_av_ms")),
        "speedup_basic": _to_float(largest.get("speedup_basic")),
        "speedup_tiled": _to_float(largest.get("speedup_tiled")),
        "tiled_improvement": _to_float(largest.get("tiled_improvement")),
        "correctness_pass": all_correct,
        "basic_correctness": _to_bool(largest.get("correctness_basic")),
        "tiled_correctness": _to_bool(largest.get("correctness_tiled")),
        "max_abs_error_basic": _to_float(largest.get("max_abs_error_basic")),
        "max_abs_error_tiled": _to_float(largest.get("max_abs_error_tiled")),
        "rmse_basic": _to_float(largest.get("rmse_basic")),
        "rmse_tiled": _to_float(largest.get("rmse_tiled")),
        "gflops_basic": _to_float(largest.get("gflops_basic")),
        "gflops_tiled": _to_float(largest.get("gflops_tiled")),
        "score_matrix_mb": _to_float(largest.get("score_matrix_mb")),
        "total_memory_mb": _to_float(largest.get("total_memory_mb")),
        "tiled_top10_overlap": _to_float(largest.get("tiled_top10_overlap")),
        "repeats": int(_to_float(largest.get("repeats", 1))),
        "timing_method": largest.get("timing_method", "single_run"),
        "best_speedup": max(_to_float(r.get("speedup_tiled")) for r in rows),
        "advanced_feature": "Shared Memory Tiling for QK^T and Attention x V",
        "future_work": ["Kernel Fusion", "Warp-level Softmax", "Tensor Cores / WMMA"],
        "bottleneck_note": "N^2 score matrix memory, global-memory traffic, row-wise softmax reduction, kernel-launch overhead, and shared-memory synchronization.",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    safe_json_write(BENCHMARK_SUMMARY_JSON, summary)

    report = f"""# ResQVision CUDA Attention Performance Report

## Scope

The benchmark implements Scaled Dot-Product Attention:

`Attention(Q,K,V) = softmax((Q*K^T)/sqrt(d))*V`

Tested problem sizes: `{summary['tested_N']}`, with `d={summary['d']}`.
Measurements use a CUDA warm-up and the median of `{summary['repeats']}` repeated runs.

## Implementations

- CPU Naive: nested-loop reference implementation.
- CUDA Basic: separate QK^T, scaling, row-wise softmax and Attention x V kernels.
- CUDA Tiled: Shared Memory tiling for QK^T and Attention x V.

## Thread Mapping

- QK^T: one CUDA thread computes one score element `S[row,col]`.
- Scaling: one thread scales one score element.
- Softmax: one CUDA block per row with 256 threads reducing maximum and sum.
- Attention x V: one CUDA thread computes one output element `O[row,d]`.

## Data Movement and Memory

1. Q, K and V are created in Host memory.
2. `cudaMalloc` allocates Q, K, V, score and output buffers in Device Global Memory.
3. `cudaMemcpy` transfers Q, K and V from Host to Device.
4. Basic kernels read Global Memory directly.
5. Tiled kernels cooperatively load tiles into per-block Shared Memory, synchronize, reuse data and write results back to Global Memory.
6. The output and optional attention matrix are copied back to Host memory.
7. CSV and JSON evidence files are produced for the notebook and dashboard.

## Largest Test Result

- GPU: {summary['gpu_device']}
- N: {summary['largest_N']}
- CPU: {summary['cpu_time_ms']:.4f} ms
- CUDA Basic: {summary['cuda_basic_time_ms']:.4f} ms
- CUDA Tiled: {summary['cuda_tiled_time_ms']:.4f} ms
- Tiled speedup over CPU: {summary['speedup_tiled']:.2f}x
- Tiled improvement over Basic: {summary['tiled_improvement']:.2f}x
- Correctness: {summary['correctness_pass']}
- Tiled RMSE: {summary['rmse_tiled']:.3e}
- Basic/Tiled top-10 risk overlap: {summary['tiled_top10_overlap']:.2%}

## Bottlenecks

- The score matrix grows as O(N^2).
- Global-memory bandwidth remains important because scores are stored in Global Memory.
- Softmax requires two reductions and synchronization per row.
- Separate kernels introduce launch overhead, especially for small N.
- Shared Memory tiling improves locality but adds `__syncthreads()` barriers.

## Advanced Requirement Coverage

Shared Memory Tiling is the implemented advanced optimization. Kernel Fusion, Warp-level Softmax and Tensor Cores are future work rather than missing mandatory requirements.
"""
    PERFORMANCE_REPORT_MD.write_text(report, encoding="utf-8")
    return summary


def generate_benchmark_plots() -> Dict[str, Any]:
    """Generate report-ready figures from the real benchmark JSON.

    Kept inside this file so the complete project needs only this Python file
    plus the notebook.
    """
    if not BENCHMARK_RESULTS_JSON.exists():
        return {"ok": False, "error": "benchmark_results.json does not exist"}
    try:
        import matplotlib.pyplot as plt

        rows = json.loads(BENCHMARK_RESULTS_JSON.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            return {"ok": False, "error": "benchmark_results.json is empty"}

        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        ns = [int(_to_float(r.get("N", 0))) for r in rows]
        cpu = [_to_float(r.get("cpu_total_ms", r.get("cpu_time_ms"))) for r in rows]
        basic = [_to_float(r.get("cuda_basic_total_ms", r.get("cuda_basic_time_ms"))) for r in rows]
        tiled = [_to_float(r.get("cuda_tiled_total_ms", r.get("cuda_tiled_time_ms"))) for r in rows]
        speed_basic = [_to_float(r.get("speedup_basic")) for r in rows]
        speed_tiled = [_to_float(r.get("speedup_tiled")) for r in rows]
        rmse_basic = [_to_float(r.get("rmse_basic")) for r in rows]
        rmse_tiled = [_to_float(r.get("rmse_tiled")) for r in rows]
        memory = [_to_float(r.get("total_memory_mb")) for r in rows]

        outputs = []

        def save_current(name: str) -> None:
            path = PLOTS_DIR / name
            plt.tight_layout()
            plt.savefig(path, dpi=180, bbox_inches="tight")
            plt.close()
            outputs.append(path)

        plt.figure(figsize=(8, 5))
        plt.plot(ns, cpu, marker="o", label="CPU Naive")
        plt.plot(ns, basic, marker="o", label="CUDA Basic")
        plt.plot(ns, tiled, marker="o", label="CUDA Tiled")
        plt.xlabel("N")
        plt.ylabel("Runtime [ms]")
        plt.title("Attention Runtime Scaling")
        plt.grid(True, alpha=0.25)
        plt.legend()
        save_current("runtime_scaling.png")

        plt.figure(figsize=(8, 5))
        plt.plot(ns, speed_basic, marker="o", label="Basic speedup")
        plt.plot(ns, speed_tiled, marker="o", label="Tiled speedup")
        plt.axhline(1.0, linewidth=1, linestyle="--")
        plt.xlabel("N")
        plt.ylabel("Speedup vs CPU [x]")
        plt.title("GPU Speedup")
        plt.grid(True, alpha=0.25)
        plt.legend()
        save_current("speedup.png")

        largest = rows[-1]
        stage_names = ["QK Basic", "Scale Basic", "Softmax Basic", "AV Basic",
                       "QK Tiled", "Scale Tiled", "Softmax Tiled", "AV Tiled"]
        stage_values = [
            _to_float(largest.get("basic_qk_ms")), _to_float(largest.get("basic_scale_ms")),
            _to_float(largest.get("basic_softmax_ms")), _to_float(largest.get("basic_av_ms")),
            _to_float(largest.get("tiled_qk_ms")), _to_float(largest.get("tiled_scale_ms")),
            _to_float(largest.get("tiled_softmax_ms")), _to_float(largest.get("tiled_av_ms")),
        ]
        plt.figure(figsize=(10, 5))
        plt.bar(stage_names, stage_values)
        plt.ylabel("Runtime [ms]")
        plt.title(f"Kernel Stage Breakdown - N={int(_to_float(largest.get('N', 0)))}")
        plt.xticks(rotation=35, ha="right")
        plt.grid(True, axis="y", alpha=0.25)
        save_current("kernel_breakdown.png")

        plt.figure(figsize=(8, 5))
        plt.semilogy(ns, [max(v, 1e-12) for v in rmse_basic], marker="o", label="Basic RMSE")
        plt.semilogy(ns, [max(v, 1e-12) for v in rmse_tiled], marker="o", label="Tiled RMSE")
        plt.xlabel("N")
        plt.ylabel("RMSE")
        plt.title("Correctness vs CPU Reference")
        plt.grid(True, which="both", alpha=0.25)
        plt.legend()
        save_current("correctness_rmse.png")

        plt.figure(figsize=(8, 5))
        plt.plot(ns, memory, marker="o")
        plt.xlabel("N")
        plt.ylabel("Estimated Device Memory [MB]")
        plt.title("Attention Memory Scaling")
        plt.grid(True, alpha=0.25)
        save_current("memory_scaling.png")

        return {"ok": True, "plots": [str(p) for p in outputs]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

# הסבר על Benchmark:
# 1) מקמפלים את קוד ה-CUDA.
# 2) מריצים CPU Naive, CUDA Basic ו-CUDA Tiled עבור כמה ערכי N.
# 3) שומרים זמני ריצה + שגיאות מול CPU reference.
# 4) מייצאים CSV/JSON/Plots כדי להציג Speedup וגם Correctness.
def run_cuda_benchmark() -> Dict[str, Any]:
    compiled = compile_cuda_attention()
    if not compiled.get("ok"):
        return {"ok": False, "stage": "compile", "compile": compiled}
    exe = str(CUDA_EXE_PATH) if os.name == "nt" else f"./{CUDA_EXE_PATH.name}"
    proc = subprocess.run([exe], cwd=str(CUDA_SOURCE_PATH.parent), text=True, capture_output=True)
    if proc.returncode != 0:
        return {"ok": False, "stage": "run", "stdout": proc.stdout, "stderr": proc.stderr}
    for name, dest in [
        ("benchmark_results.csv", BENCHMARK_RESULTS_CSV),
        ("risk_ranking.csv", RISK_RANKING_CSV),
        ("attention_stats.csv", ATTENTION_STATS_CSV),
    ]:
        src = CUDA_SOURCE_PATH.parent / name
        if not src.exists():
            return {"ok": False, "stage": "outputs", "error": f"missing {name}"}
        shutil.copy2(str(src), str(dest))
    rows = export_csv_to_json(BENCHMARK_RESULTS_CSV, BENCHMARK_RESULTS_JSON)
    risk_rows = export_csv_to_json(RISK_RANKING_CSV, RISK_RANKING_JSON)
    stats_rows = export_csv_to_json(ATTENTION_STATS_CSV, ATTENTION_STATS_JSON)
    summary = create_benchmark_summary(rows)
    plot_result = generate_benchmark_plots()
    validation = {
        "ok": bool(summary.get("correctness_pass")) and len(rows) >= 4,
        "required_N_512_present": any(int(_to_float(r.get("N", 0))) == 512 for r in rows),
        "d_64_present": all(int(_to_float(r.get("d", 0))) == 64 for r in rows),
        "basic_and_tiled_correct": bool(summary.get("correctness_pass")),
        "plot_generation": plot_result,
        "files": {
            "benchmark_csv": BENCHMARK_RESULTS_CSV.exists(),
            "benchmark_json": BENCHMARK_RESULTS_JSON.exists(),
            "summary_json": BENCHMARK_SUMMARY_JSON.exists(),
            "risk_json": RISK_RANKING_JSON.exists(),
            "attention_json": ATTENTION_STATS_JSON.exists(),
            "report_md": PERFORMANCE_REPORT_MD.exists(),
        },
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    safe_json_write(BENCHMARK_VALIDATION_JSON, validation)
    return {"ok": validation["ok"], "summary": summary, "validation": validation, "plots": plot_result, "rows": len(rows), "risk_rows": len(risk_rows), "attention_rows": len(stats_rows), "stdout": proc.stdout, "stderr": proc.stderr}

def create_full_artifacts_zip() -> Path:
    files = [
        BENCHMARK_RESULTS_CSV, BENCHMARK_RESULTS_JSON, BENCHMARK_SUMMARY_JSON,
        RISK_RANKING_CSV, RISK_RANKING_JSON, ATTENTION_STATS_CSV, ATTENTION_STATS_JSON,
        FUSED_JSON_PATH, BROWSER_JSON_PATH, SERVER_ACCURACY_JSON_PATH, PERFORMANCE_REPORT_MD,
        BENCHMARK_VALIDATION_JSON,
    ]
    if PLOTS_DIR.exists():
        files.extend(sorted(PLOTS_DIR.glob("*.png")))
    if LAST_IMAGE_POINTER_PATH.exists():
        try:
            files.append(Path(json.loads(LAST_IMAGE_POINTER_PATH.read_text(encoding="utf-8"))["stored_path"]))
        except Exception:
            pass
    with zipfile.ZipFile(FULL_ARTIFACTS_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            if p.exists():
                zf.write(p, arcname=p.name)
    return FULL_ARTIFACTS_ZIP

# ============================================================
# 6. Dashboard HTML
# ============================================================
HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>ResQVision Merged</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.10/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.10/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.10/dist/contrib/auto-render.min.js"></script>
  <style>
    :root {
      --bg:#0d1117;--panel:#161b22;--border:#30363d;
      --green:#3fb950;--yellow:#d29922;--red:#f85149;
      --blue:#58a6ff;--text:#c9d1d9;--muted:#8b949e;
      --bg-deep:#05070d;--panel-bg:#0b0f17;--border-glow:rgba(80,160,255,.25);
      --neon-blue:#4fa3ff;--neon-green:#35e08a;--neon-orange:#ff9d3f;
      --neon-red:#ff3b5c;--neon-yellow:#ffd23f;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: "Segoe UI", system-ui, sans-serif;
      background: radial-gradient(circle at 20% 10%, #0a1120 0%, var(--bg-deep) 60%);
      color: var(--text);
      display: flex;
      flex-direction: column;
      min-height: 100vh;
      overflow: auto;
    }
    #main {
      flex: 1;
      display: grid;
      grid-template-columns: 320px minmax(300px, 1fr) 350px;
      gap: 16px;
      padding: 16px;
      overflow: hidden;
    }
    .view-section:not(.active) { display: none !important; }
    .single-view.active { display: block; padding: 16px; overflow: visible; }
    .single-view .wide-grid { display: grid; grid-template-columns: 1.1fr .9fr; gap: 16px; }
    .pipeline-strip {
      display:flex; gap:10px; align-items:center; padding:10px 16px; border-bottom:1px solid var(--border);
      background:#0b0f15; color:var(--muted); font-size:.78rem; flex-wrap:wrap;
    }
    .pipeline-step { color:var(--text); background:#111822; border:1px solid var(--border); border-radius:6px; padding:5px 8px; }
    .col { display: flex; flex-direction: column; gap: 14px; overflow-y: auto; padding-right: 4px; }
    
    .panel {
      background: linear-gradient(180deg, rgba(11,15,23,.98), rgba(8,11,16,.98));
      border: 1px solid var(--border-glow);
      border-radius: 10px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
      box-shadow: 0 0 24px rgba(79,163,255,.06), inset 0 0 24px rgba(79,163,255,.04);
    }
    .panel.flex-fill { flex: 1; min-height: 0; }
    .panel h2 {
      font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; color: var(--muted);
      margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 8px;
    }
    
    #topbar {
      height: 56px; background: #080b10; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; padding: 0 16px; gap: 12px; flex-shrink: 0; flex-wrap: wrap;
    }
    .logo { font-size: 18px; font-weight: 800; color: #fff; }
    .logo.cinematic-title { color:var(--neon-blue); font-size:1.1rem; }
    .logo span { color: #f97316; }
    .badge { font-size: .7rem; padding: 3px 8px; border-radius: 20px; background: #1c2b3a; color: var(--blue); border: 1px solid #1f6feb; }
    .badge.warn { color: var(--yellow); border-color: #9e6a03; background: #1a1508; }
    #footer {
      height: 28px; background: #080b10; border-top: 1px solid var(--border); color: #5b6472;
      font-size: 11px; display: flex; align-items: center; gap: 20px; padding: 0 16px; flex-shrink: 0;
    }
    
    .upload-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
    .upload-btn {
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px;
      padding: 16px 10px; border-radius: 8px; border: 2px dashed var(--border);
      background: #0d1117; color: var(--text); cursor: pointer; transition: all .2s; font-size: .85rem;
    }
    .upload-btn:active { border-color: var(--blue); background: #1c2b3a; }
    .upload-btn .icon { font-size: 1.8rem; }
    .upload-btn .sub { font-size: .7rem; color: var(--muted); }
    #selected-file-name { font-size: .8rem; color: var(--muted); text-align: center; padding: 6px 0; min-height: 26px; }
    
    .btn {
      display: flex; align-items: center; justify-content: center; gap: 6px;
      padding: 12px 18px; border-radius: 8px; border: none; cursor: pointer;
      font-size: .9rem; font-weight: 600; width: 100%; margin-top: 8px; transition: opacity .2s;
    }
    .btn-primary { background: #1f6feb; color: white; }
    .btn-primary:active { background: #388bfd; }
    .btn-primary:disabled { background: #1c2b3a; color: var(--muted); cursor: not-allowed; }
    .btn-secondary { background: var(--border); color: var(--text); }
    
    #status-bar {
      padding: 10px 14px; border-radius: 6px; font-size: .85rem; margin-top: 10px; min-height: 40px;
      display: flex; align-items: center; gap: 8px; background: #161b22; border: 1px solid var(--border); color: var(--muted);
    }
    #status-bar.ok { border-color: var(--green); color: var(--green); background: #12261e; }
    #status-bar.warn { border-color: var(--yellow); color: var(--yellow); background: #26220c; }
    #status-bar.error { border-color: var(--red); color: var(--red); background: #2d1217; }
    #status-bar.loading { border-color: var(--blue); color: var(--blue); background: #1c2b3a; }
    
    .spinner {
      width: 15px; height: 15px; border: 2px solid transparent; border-top-color: currentColor;
      border-radius: 50%; animation: spin .7s linear infinite; flex-shrink: 0;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    
    #preview-wrap {
      position: relative; background: #0d1117; border: 1px solid var(--border); border-radius: 8px;
      min-height: 200px; flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden;
    }
    #result-canvas { max-width: 100%; max-height: 100%; border-radius: 6px; display: none; object-fit: contain; }
    #preview-label {
      position: absolute; top: 8px; left: 8px; background: rgba(0,0,0,.75); padding: 3px 8px;
      border-radius: 4px; font-size: .72rem; color: var(--muted); display: none; pointer-events: none;
    }
    
    .counts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
    .count-card { background: #0d1117; border: 1px solid var(--border); border-radius: 8px; padding: 10px; text-align: center; }
    .count-card .num { font-size: 1.6rem; font-weight: 700; }
    .count-card.confirmed .num { color: var(--green); }
    .count-card.candidate .num { color: var(--yellow); }
    .count-card.rejected .num { color: var(--red); }
    .count-card .label { font-size: .68rem; color: var(--muted); margin-top: 3px; }
    
    .det-row { padding: 10px 12px; border-radius: 6px; border: 1px solid var(--border); font-size: .82rem; margin-bottom: 6px; }
    .det-row.confirmed { border-color: #238636; background: #0c1a10; }
    .det-row.candidate { border-color: #9e6a03; background: #1a1508; }
    .det-top { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
    .status-pill { padding: 2px 8px; border-radius: 20px; font-size: .7rem; font-weight: 700; }
    .status-pill.confirmed { background: #238636; color: white; }
    .status-pill.candidate { background: #9e6a03; color: white; }
    
    .conf-bar-wrap { flex: 1; background: #21262d; border-radius: 4px; height: 6px; min-width: 40px; }
    .conf-bar { height: 6px; border-radius: 4px; }
    
    .slider-row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; font-size: .82rem; }
    .slider-row input[type=range] { flex: 1; accent-color: var(--blue); min-width: 80px; }
    .slider-val { font-weight: 700; color: var(--blue); min-width: 32px; text-align: right; }
    
    select {
      background: #0d1117; border: 1px solid var(--border); color: var(--text);
      padding: 7px 10px; border-radius: 6px; font-size: .82rem; width: 100%; margin-top: 6px; outline: none;
    }
    
    table { width: 100%; border-collapse: collapse; font-size: .8rem; }
    th { text-align: left; padding: 6px 4px; border-bottom: 1px solid var(--border); color: var(--muted); font-weight: normal; }
    td { padding: 8px 4px; border-bottom: 1px solid #0d1117; }
    
    .log-panel {
      background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 10px;
      font-family: monospace; font-size: .73rem; max-height: 150px; overflow-y: auto; color: #7ee787; flex: 1;
    }
    .log-line.warn { color: var(--yellow); }
    .log-line.error { color: var(--red); }
    .log-line.info { color: var(--blue); }
    
    .link-btns { display: flex; gap: 8px; justify-content: flex-end; }
    .link-btns button {
      background: #1c2b3a; border: 1px solid var(--border); color: var(--text);
      padding: 4px 10px; border-radius: 4px; font-size: .7rem; cursor: pointer;
    }
    .link-btns button:hover { background: #21262d; border-color: var(--blue); }
    
    .checkbox-wrap {
      display: flex; align-items: center; gap: 8px; font-size: .8rem; color: var(--muted); margin-top: 10px;
    }
    .checkbox-wrap input { accent-color: var(--blue); width: 14px; height: 14px; }
    .metric-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px; }
    .metric-box { background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:8px; min-width:0; }
    .metric-box .label { color:var(--muted); font-size:.68rem; margin-bottom:4px; }
    .metric-box .value { color:var(--text); font-weight:700; font-size:.86rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .bench-actions { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:8px; }
    .bench-table-wrap { max-height:130px; overflow:auto; border:1px solid var(--border); border-radius:6px; margin-top:10px; }
    .chart-box { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:12px; margin-top:10px; }
    .chart-title { color:var(--muted); font-size:.75rem; text-transform:uppercase; margin-bottom:10px; }
    .bar-row { display:grid; grid-template-columns:58px 1fr; gap:8px; align-items:center; margin:6px 0; font-size:.72rem; }
    .bar-stack { display:flex; flex-direction:column; gap:3px; }
    .bar { height:10px; border-radius:3px; min-width:2px; }
    .bar.cpu { background:#f85149; }
    .bar.basic { background:#58a6ff; }
    .bar.tiled { background:#3fb950; }
    .visual-explainer-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
    .visual-explainer {
      background:linear-gradient(180deg, rgba(8,13,22,.97), rgba(6,10,17,.95));
      border:1px solid rgba(88,166,255,.35);
      border-radius:12px;
      padding:16px;
      min-height:250px;
    }
    .visual-explainer h3 {
      margin:0 0 8px;
      color:#7fb0ff;
      font-family:"Courier New", monospace;
      font-size:.9rem;
      text-transform:uppercase;
      letter-spacing:.08em;
    }
    .visual-explainer .caption { color:#9fb3cc; font-size:.79rem; line-height:1.45; margin-top:8px; }
    .diagram-row { display:flex; align-items:center; justify-content:center; gap:9px; flex-wrap:wrap; margin:14px 0; }
    .diagram-node {
      min-width:100px; padding:10px 12px; text-align:center; border-radius:9px;
      border:1px solid rgba(88,166,255,.45); background:rgba(14,25,43,.82); color:#e6f0ff;
      font-size:.78rem; line-height:1.3;
    }
    .diagram-node.shared { border-color:rgba(53,224,138,.55); background:rgba(12,42,29,.72); }
    .diagram-node.global { border-color:rgba(255,157,63,.55); background:rgba(46,27,10,.68); }
    .diagram-node.host { border-color:rgba(157,123,255,.55); background:rgba(33,23,63,.68); }
    .diagram-arrow { color:#58a6ff; font-size:1.25rem; font-weight:900; }
    .thread-grid-wrap { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin-top:12px; }
    .thread-block { border:1px solid rgba(88,166,255,.45); border-radius:9px; padding:8px; background:rgba(10,20,36,.8); }
    .thread-block-title { color:#7fb0ff; font-size:.7rem; margin-bottom:6px; text-align:center; font-family:monospace; }
    .thread-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:4px; }
    .thread-cell { aspect-ratio:1/1; border-radius:4px; display:flex; align-items:center; justify-content:center; font-size:.6rem; color:#d9edff; background:rgba(88,166,255,.16); border:1px solid rgba(88,166,255,.28); }
    .thread-cell.hot { background:rgba(53,224,138,.22); border-color:rgba(53,224,138,.5); }
    .compare-lanes { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:12px; }
    .compare-lane { border:1px solid var(--border); border-radius:9px; padding:10px; background:#090d14; }
    .compare-lane strong { display:block; margin-bottom:7px; color:#fff; font-size:.78rem; }
    .memory-read { height:8px; border-radius:5px; margin:5px 0; background:rgba(255,157,63,.55); }
    .memory-read.shared { background:rgba(53,224,138,.55); }
    .presentation-steps { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; }
    .presentation-step { border:1px solid rgba(88,166,255,.3); border-radius:9px; padding:11px; background:rgba(9,15,25,.85); }
    .presentation-step .n { color:#58a6ff; font-family:monospace; font-weight:900; margin-bottom:6px; }
    .presentation-step .t { color:#fff; font-size:.8rem; font-weight:700; margin-bottom:4px; }
    .presentation-step .d { color:#91a4bd; font-size:.72rem; line-height:1.4; }
    .evidence-grid { display:grid; grid-template-columns:repeat(4, minmax(190px, 1fr)); gap:12px; }
    .evidence-block { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:14px; }
    .evidence-block h3 { font-size:.85rem; color:var(--blue); margin-bottom:10px; }
    .evidence-block li { margin:7px 0 7px 18px; color:var(--text); font-size:.86rem; line-height:1.45; }
    .evidence-page {
      padding:18px 28px;
      min-height:100%;
      background:
        linear-gradient(90deg, rgba(79,163,255,.05) 1px, transparent 1px),
        linear-gradient(0deg, rgba(79,163,255,.04) 1px, transparent 1px);
      background-size:32px 32px;
    }
    .evidence-hero { margin-bottom:14px; }
    .evidence-title {
      font-family:"Courier New", monospace;
      font-size:1.55rem;
      letter-spacing:2px;
      color:#fff;
      text-transform:uppercase;
      text-shadow:0 0 16px rgba(79,163,255,.35);
    }
    .evidence-subtitle { color:#8fb8ff; margin-top:6px; font-size:.92rem; }
    .evidence-panel {
      background:linear-gradient(180deg, rgba(9,14,24,.97), rgba(5,8,14,.97));
      border:1px solid rgba(79,142,255,.42);
      border-radius:8px;
      padding:12px 14px;
      margin-bottom:10px;
      box-shadow:0 0 24px rgba(32,105,255,.08), inset 0 0 28px rgba(79,163,255,.035);
    }
    .evidence-panel-title {
      color:#6ea1ff;
      font-family:"Courier New", monospace;
      font-weight:800;
      letter-spacing:1.5px;
      font-size:.9rem;
      text-transform:uppercase;
      margin-bottom:10px;
    }
    .course-core-panel { padding:16px; }
    .main-formula-card {
      position:relative;
      background:linear-gradient(180deg, rgba(8,12,24,.98), rgba(9,14,28,.94));
      border:1px solid rgba(96,140,255,.55);
      border-radius:16px;
      padding:26px 28px 22px;
      margin-top:12px;
      margin-bottom:14px;
      min-height:135px;
      display:flex;
      flex-direction:column;
      justify-content:center;
      box-shadow:
        0 0 0 1px rgba(80,120,255,.10),
        0 12px 30px rgba(0,0,0,.25),
        inset 0 0 24px rgba(80,140,255,.05);
    }
    .formula-step-grid {
      display:grid;
      grid-template-columns:repeat(4, minmax(0, 1fr));
      gap:12px;
      margin-top:12px;
    }
    .course-core-panel .formula-card {
      position:relative;
      background:linear-gradient(180deg, rgba(8,12,24,.96), rgba(9,14,28,.92));
      border:1px solid rgba(96,140,255,.45);
      border-radius:14px;
      padding:20px 18px 16px;
      min-height:125px;
      display:flex;
      flex-direction:column;
      justify-content:center;
      box-shadow:
        0 0 0 1px rgba(80,120,255,.08),
        0 8px 24px rgba(0,0,0,.22);
      font-family:"Segoe UI", system-ui, sans-serif;
      font-size:1rem;
    }
    .course-core-panel .formula-card:not(:last-child)::after { content:none; display:none; }
    .course-core-panel .formula-number {
      position:absolute;
      top:10px;
      left:10px;
      width:24px;
      height:24px;
      border-radius:50%;
      background:rgba(79,121,255,.95);
      color:white;
      font-size:.75rem;
      font-weight:700;
      display:flex;
      align-items:center;
      justify-content:center;
      box-shadow:0 0 12px rgba(79,163,255,.55);
    }
    .formula-label {
      text-align:center;
      color:#7fb0ff;
      font-size:.78rem;
      font-weight:700;
      text-transform:uppercase;
      letter-spacing:.08em;
      margin-bottom:10px;
    }
    .formula-math {
      text-align:center;
      color:#f5f8ff;
      overflow-x:auto;
    }
    .main-formula-card .katex-display { margin:0; font-size:1.65rem; }
    .formula-card .katex-display { margin:0; font-size:1.22rem; }
    .formula-caption {
      margin-top:12px;
      text-align:center;
      font-size:.86rem;
      color:#b7c6f5;
      line-height:1.45;
    }
    .formula-explain {
      margin-top:12px;
      font-size:.88rem;
      color:#b7c6f5;
      line-height:1.55;
      border-top:1px solid rgba(96,140,255,.22);
      padding-top:10px;
    }
    .formula-explain strong { color:#ffffff; }
    .math-fallback .formula-math {
      white-space:pre-wrap;
      font-family:Georgia, "Times New Roman", serif;
      line-height:1.45;
    }
    .flow-lane {
      display:grid;
      grid-template-columns:170px repeat(5, minmax(130px, 1fr));
      gap:10px;
      align-items:center;
      margin:8px 0;
    }
    .flow-label {
      font-family:"Courier New", monospace;
      font-weight:800;
      letter-spacing:1px;
      text-transform:uppercase;
      color:#72f0a0;
    }
    .flow-lane.engineering .flow-label { color:#7ca8ff; }
    .flow-chip {
      position:relative;
      min-height:42px;
      display:flex;
      align-items:center;
      justify-content:center;
      padding:8px 12px;
      border-radius:8px;
      border:1px solid rgba(67,210,124,.42);
      background:linear-gradient(180deg, rgba(13,45,29,.75), rgba(7,21,16,.86));
      color:#f4fff8;
      font-size:.82rem;
      text-align:center;
    }
    .flow-chip:not(:last-child)::after {
      content:">";
      position:absolute;
      right:-14px;
      color:#5af08e;
      font-size:1.2rem;
      font-family:"Courier New", monospace;
    }
    .flow-lane.engineering .flow-chip {
      border-color:rgba(92,146,255,.52);
      background:linear-gradient(180deg, rgba(17,43,83,.72), rgba(9,19,40,.88));
    }
    .flow-lane.engineering .flow-chip:not(:last-child)::after { color:#75a7ff; }
    .implemented-grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; }
    .evidence-card {
      border:1px solid rgba(92,146,255,.42);
      border-left:3px solid #2f8cff;
      border-radius:8px;
      background:rgba(8,13,22,.94);
      padding:14px 16px;
      min-height:138px;
      box-shadow:inset 0 0 24px rgba(79,163,255,.035);
    }
    .evidence-card h3 {
      color:#4fa3ff;
      font-size:.88rem;
      letter-spacing:1px;
      text-transform:uppercase;
      margin-bottom:8px;
      font-family:"Courier New", monospace;
    }
    .evidence-card ul { margin:0; padding-left:17px; }
    .evidence-card li { margin:5px 0; color:#e1e8f5; font-size:.82rem; line-height:1.34; }
    .evidence-card.memory h3 { color:#78a7ff; }
    .evidence-card.bottleneck { border-color:rgba(255,157,63,.42); border-left-color:#ff9d3f; background:linear-gradient(180deg, rgba(38,24,11,.56), rgba(8,13,22,.92)); }
    .evidence-card.bottleneck h3 { color:#ffb14f; }
    .evidence-card.complexity { border-color:rgba(157,123,255,.5); border-left-color:#9d7bff; background:linear-gradient(180deg, rgba(34,20,70,.58), rgba(8,13,22,.92)); }
    .evidence-card.complexity h3 { color:#b89cff; }
    .complexity-note {
      margin-top:10px;
      padding:10px;
      border:1px solid rgba(157,123,255,.45);
      border-radius:7px;
      background:rgba(76,46,142,.35);
      color:#dacdff;
      text-align:center;
      font-weight:750;
      font-size:.82rem;
    }
    .mission-details {
      border:1px solid rgba(128,166,220,.35);
      border-radius:8px;
      background:rgba(8,13,22,.85);
      padding:10px 14px;
      color:#b7c6df;
    }
    .mission-details summary {
      cursor:pointer;
      color:#b7c6df;
      font-size:.9rem;
    }
    .optional-narrative {
      margin-top:12px;
      background:rgba(8,13,22,.72);
      border-color:rgba(128,166,220,.28);
      color:#b7c6df;
    }
    .optional-narrative summary {
      cursor:pointer;
      color:#b7c6df;
      font-size:.9rem;
    }
    @media (max-width:1200px) {
      .formula-step-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width:700px) {
      .formula-step-grid { grid-template-columns:1fr; }
      .main-formula-card .katex-display { font-size:1.35rem; }
      .formula-card .katex-display { font-size:1.05rem; }
    }
    
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--muted); }
    body { display:block; overflow:hidden; }
    #app-layout { display:grid; grid-template-columns:240px minmax(0,1fr); min-height:100vh; }
    #sidebar {
      background:#080b10; border-right:1px solid var(--border); padding:18px 14px;
      display:flex; flex-direction:column; gap:22px;
    }
    .sidebar-logo { padding:6px 8px 16px; border-bottom:1px solid var(--border); }
    .sidebar-logo .logo { font-size:20px; font-weight:800; color:#fff; }
    .subtitle { color:var(--muted); font-size:.78rem; margin-top:5px; }
    .sidebar-nav { display:flex; flex-direction:column; gap:8px; }
    .nav-item {
      width:100%; text-align:left; background:transparent; color:var(--text);
      border:1px solid transparent; border-radius:8px; padding:11px 12px;
      cursor:pointer; font-weight:650; font-size:.9rem;
    }
    .nav-item:hover { background:#111822; border-color:var(--border); }
    .nav-item.active { background:#1c2b3a; border-color:#1f6feb; color:var(--blue); }
    #main { display:flex; flex-direction:column; height:100vh; overflow:auto; padding:0; }
    .view-section { padding:16px; min-height:100%; }
    #view-cv.active { padding:0; }
    #cv-workspace {
      flex:1; display:grid; grid-template-columns:320px minmax(300px,1fr) 350px;
      gap:16px; padding:16px; overflow:hidden;
    }
    .view-header { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:16px; }
    .view-title {
      font-family:"Courier New", monospace;
      letter-spacing:3px;
      font-size:1.35rem;
      font-weight:800;
      color:var(--neon-blue);
      text-shadow:0 0 12px rgba(79,163,255,.6);
      text-transform:uppercase;
    }
    .cinematic-title, .view-title.cinematic-title {
      font-family:"Courier New", monospace;
      letter-spacing:3px;
      color:var(--neon-blue);
      text-shadow:0 0 12px rgba(79,163,255,.6);
      font-size:1.4rem;
      margin-bottom:4px;
      text-transform:uppercase;
    }
    .tactical-subtitle {
      color:#7c8aa0;
      font-size:.8rem;
      margin-bottom:16px;
    }
    .view-subtitle { color:var(--muted); margin-top:4px; font-size:.9rem; max-width:850px; line-height:1.45; }
    .page-grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
    .page-grid-3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }
    .page-metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }
    .page-table-wrap { overflow:auto; border:1px solid var(--border); border-radius:6px; }
    .tactical-header { margin-bottom:4px; }
    .tactical-layout { display:grid; grid-template-columns:minmax(500px, 1fr) 320px; gap:16px; }
    .tactical-map-panel {
      background:var(--panel-bg);
      border:1px solid var(--border-glow);
      border-radius:10px;
      padding:12px;
      box-shadow:0 0 30px rgba(79,163,255,.08) inset, 0 0 24px rgba(79,163,255,.06);
      position:relative;
    }
    #reset-map-view-btn {
      position:absolute;
      top:20px;
      right:20px;
      width:auto;
      background:rgba(255,255,255,.05);
      border:1px solid var(--border-glow);
      color:var(--text);
      border-radius:4px;
      padding:5px 10px;
      cursor:pointer;
      font-size:.72rem;
      font-family:"Courier New", monospace;
      text-transform:uppercase;
      box-shadow:0 0 12px rgba(79,163,255,.08);
    }
    #reset-map-view-btn:hover { border-color:var(--neon-blue); color:var(--neon-blue); }
    #tactical-map-svg {
      width:100%;
      height:auto;
      border-radius:6px;
      background:radial-gradient(circle at 50% 40%, #0d1826 0%, #05080f 80%);
      display:block;
    }
    .tactical-legend { display:flex; gap:14px; margin-top:10px; font-size:.75rem; flex-wrap:wrap; }
    .legend-item.critical { color:var(--neon-red); }
    .legend-item.high { color:var(--neon-orange); }
    .legend-item.medium { color:var(--neon-yellow); }
    .legend-item.low { color:var(--neon-green); }
    .tactical-sidebar-panel {
      background:var(--panel-bg);
      border:1px solid var(--border-glow);
      border-radius:10px;
      padding:14px;
      box-shadow:0 0 24px rgba(79,163,255,.05);
    }
    .tactical-sidebar-panel h3 {
      font-size:.85rem;
      color:var(--neon-blue);
      text-transform:uppercase;
      letter-spacing:1px;
      margin:0 0 8px;
      font-family:"Courier New", monospace;
    }
    .soldier-nav-panel { margin-bottom:16px; }
    .soldier-nav-header { display:flex; justify-content:space-between; align-items:center; }
    .soldier-nav-controls { display:flex; align-items:center; gap:6px; font-size:.75rem; }
    .soldier-nav-controls button {
      background:rgba(255,255,255,.05);
      border:1px solid var(--border-glow);
      color:var(--text);
      border-radius:4px;
      padding:2px 8px;
      cursor:pointer;
    }
    .soldier-nav-controls button:hover { color:var(--neon-blue); border-color:var(--neon-blue); }
    #soldier-list { list-style:none; padding:0; margin:8px 0; max-height:220px; overflow-y:auto; }
    .soldier-list-item {
      display:flex;
      align-items:center;
      gap:8px;
      padding:6px 8px;
      font-size:.78rem;
      border-radius:4px;
      cursor:pointer;
    }
    .soldier-list-item:hover { background:rgba(255,255,255,.04); }
    .soldier-list-item.active { background:rgba(79,163,255,.15); border-left:3px solid var(--neon-blue); }
    .soldier-list-item .dot { width:8px; height:8px; border-radius:50%; display:inline-block; flex-shrink:0; }
    .soldier-list-item .priority-tag { margin-left:auto; font-size:.65rem; opacity:.7; text-transform:uppercase; }
    .wounded-quick-list { display:flex; flex-direction:column; gap:8px; }
    .wounded-quick-card {
      display:grid; grid-template-columns:auto 1fr auto; gap:10px; align-items:center;
      padding:10px 11px; border-radius:9px; cursor:pointer;
      background:linear-gradient(90deg, rgba(255,59,92,.10), rgba(255,255,255,.02));
      border:1px solid rgba(255,59,92,.28); transition:.16s ease;
    }
    .wounded-quick-card:hover { transform:translateY(-1px); border-color:rgba(255,93,117,.7); box-shadow:0 0 18px rgba(255,59,92,.08); }
    .wounded-quick-card.active { outline:1px solid rgba(88,166,255,.8); background:linear-gradient(90deg, rgba(255,59,92,.15), rgba(88,166,255,.08)); }
    .wounded-quick-card .wq-id { font-family:'Courier New',monospace; font-weight:900; color:#fff; font-size:.92rem; }
    .wounded-quick-card .wq-status { color:#ff7189; font-weight:900; font-size:.72rem; }
    .wounded-quick-card .wq-meta { color:#9aacbf; font-size:.68rem; line-height:1.45; margin-top:2px; }
    .wounded-quick-card .wq-priority { font-size:.66rem; font-weight:900; text-transform:uppercase; text-align:right; }
    .wounded-empty { color:var(--muted); font-size:.78rem; line-height:1.45; padding:4px 0; }
    .selected-soldier-panel.external-medical-view { border-color:rgba(88,166,255,.45); box-shadow:0 0 22px rgba(88,166,255,.07); }
    .selected-soldier-panel .map-link-row { display:flex; gap:8px; align-items:center; margin-bottom:10px; }
    .selected-soldier-panel .map-link-status { flex:1; color:#8fb8ff; font-size:.68rem; line-height:1.4; }
    .selected-soldier-panel .map-locate-btn {
      width:auto; margin:0; padding:7px 10px; border-radius:7px; cursor:pointer;
      background:rgba(88,166,255,.10); border:1px solid rgba(88,166,255,.35); color:#8fc1ff;
      font-size:.68rem; font-weight:800;
    }
    .selected-soldier-panel .map-locate-btn:hover { border-color:#58a6ff; color:#fff; }
    .selected-soldier-panel .empty-state {
      color: var(--muted);
      font-size: .84rem;
      padding: 8px 0 2px;
      line-height: 1.5;
    }
    .selected-soldier-panel .detail-header { display:flex; justify-content:space-between; gap:12px; align-items:flex-start; margin-bottom:12px; }
    .selected-soldier-panel .detail-id { font-size:1.1rem; font-weight:800; letter-spacing:.03em; }
    .selected-soldier-panel .detail-sub { color:var(--muted); font-size:.76rem; margin-top:4px; line-height:1.4; }
    .selected-soldier-panel .status-pill-lg {
      border-radius:999px; padding:7px 12px; font-size:.74rem; font-weight:800; letter-spacing:.08em;
      text-transform:uppercase; border:1px solid rgba(255,255,255,.12); white-space:nowrap;
    }
    .selected-soldier-panel .status-pill-lg.wounded { background:rgba(255,59,92,.14); color:#ff6b85; border-color:rgba(255,59,92,.35); }
    .selected-soldier-panel .status-pill-lg.healthy { background:rgba(53,224,138,.13); color:#6bf0ab; border-color:rgba(53,224,138,.35); }
    .selected-soldier-panel .status-pill-lg.unknown,
    .selected-soldier-panel .status-pill-lg.candidate { background:rgba(210,153,34,.14); color:#ffd166; border-color:rgba(210,153,34,.3); }
    .selected-soldier-panel .detail-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; margin-bottom:12px; }
    .selected-soldier-panel .mini-metric { background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.08); border-radius:8px; padding:8px 10px; min-width:0; }
    .selected-soldier-panel .mini-metric .k { font-size:.66rem; color:#8da2bc; text-transform:uppercase; letter-spacing:.05em; }
    .selected-soldier-panel .mini-metric .v { font-family:'Courier New', monospace; font-size:.95rem; margin-top:4px; font-weight:800; }
    .selected-soldier-panel .reason-wrap { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }
    .selected-soldier-panel .reason-chip { padding:5px 9px; border-radius:999px; font-size:.68rem; border:1px solid rgba(255,255,255,.08); background:rgba(255,255,255,.03); color:#c7d2e0; }
    .selected-soldier-panel .action-box { background:rgba(79,163,255,.08); border:1px solid rgba(79,163,255,.2); border-left:3px solid var(--neon-blue); border-radius:8px; padding:10px 12px; margin-bottom:12px; }
    .selected-soldier-panel .action-box .label { color:var(--muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.08em; margin-bottom:4px; }
    .selected-soldier-panel .action-box .text { font-size:.84rem; line-height:1.5; }
    .selected-soldier-panel .chart-header { display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:8px; }
    .selected-soldier-panel .chart-title { font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }
    .selected-soldier-panel .chart-toggle { background:rgba(255,255,255,.05); border:1px solid var(--border-glow); color:var(--text); border-radius:6px; padding:5px 9px; cursor:pointer; font-size:.72rem; }
    .selected-soldier-panel .chart-toggle:hover { color:var(--neon-blue); border-color:var(--neon-blue); }
    .selected-soldier-panel .detail-note { color:var(--muted); font-size:.75rem; line-height:1.45; margin-bottom:8px; }
    .selected-soldier-panel .chart-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .selected-soldier-panel .chart-card { background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.08); border-radius:8px; padding:8px; min-width:0; }
    .selected-soldier-panel .chart-card .chart-card-head { display:flex; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:6px; }
    .selected-soldier-panel .chart-card .name { font-size:.72rem; color:#9fb4cc; text-transform:uppercase; }
    .selected-soldier-panel .chart-card .val { font-family:'Courier New', monospace; font-size:.8rem; font-weight:800; }
    .selected-soldier-panel .chart-card svg { width:100%; height:68px; display:block; }
    .selected-soldier-panel .chart-card .sub { font-size:.65rem; color:#8094ab; margin-top:4px; }
    .selected-soldier-panel .chart-stats { display:grid; grid-template-columns:repeat(3,1fr); gap:5px; margin-top:6px; }
    .selected-soldier-panel .chart-stat { background:rgba(255,255,255,.025); border:1px solid rgba(255,255,255,.06); border-radius:6px; padding:5px 6px; text-align:center; }
    .selected-soldier-panel .chart-stat .sk { color:#71859c; font-size:.58rem; text-transform:uppercase; }
    .selected-soldier-panel .chart-stat .sv { color:#e7eef8; font-size:.70rem; font-weight:800; margin-top:2px; font-family:'Courier New',monospace; }
    .selected-soldier-panel .demo-telemetry-banner { margin:0 0 10px; padding:8px 10px; border-radius:8px; background:rgba(210,153,34,.09); border:1px solid rgba(210,153,34,.28); color:#e8c266; font-size:.70rem; line-height:1.45; }
    @media (max-width: 1120px) {
      .selected-soldier-panel .detail-grid,
      .selected-soldier-panel .chart-grid { grid-template-columns:1fr; }
      .selected-soldier-panel .detail-header { flex-direction:column; }
    }
    .marker-focused circle { stroke-width:4; filter:drop-shadow(0 0 6px var(--neon-blue)); }
    #recommended-actions-list {
      list-style:none;
      padding:0;
      margin:0 0 20px;
      display:flex;
      flex-direction:column;
      gap:8px;
    }
    #recommended-actions-list li {
      background:rgba(255,255,255,.03);
      border-left:3px solid var(--neon-orange);
      padding:6px 10px;
      font-size:.8rem;
      border-radius:4px;
    }
    #risk-summary-cards { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .risk-summary-card {
      background:rgba(255,255,255,.03);
      border:1px solid rgba(255,255,255,.08);
      border-radius:6px;
      padding:9px;
      min-width:0;
    }
    .risk-summary-card .label { color:#7c8aa0; font-size:.68rem; text-transform:uppercase; }
    .risk-summary-card .value { font-family:"Courier New", monospace; font-weight:800; margin-top:4px; }
    @keyframes pulse-critical {
      0% { r:9; opacity:1; }
      50% { r:14; opacity:.4; }
      100% { r:9; opacity:1; }
    }
    .map-point-critical { animation:pulse-critical 1.6s ease-in-out infinite; }
    .map-label { font-size:11px; fill:#9fb3cc; font-family:monospace; }
    #command-map { width:100%; aspect-ratio:1/1; max-height:620px; background:#080b10; border:1px solid var(--border); border-radius:8px; display:block; }
    .action-item { padding:10px; border:1px solid var(--border); border-radius:6px; background:#0d1117; margin-bottom:8px; color:var(--text); }
    .timeline-step { display:grid; grid-template-columns:90px 1fr; gap:12px; padding:10px 0; border-bottom:1px solid #0d1117; }
    .timeline-step .time { color:var(--blue); font-weight:800; }
    .architecture-flow { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:10px 0; }
    .flow-node { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:14px; text-align:center; color:var(--text); font-weight:750; }
    .muted { color:var(--muted); }
    body.presentation-mode #log-panel,
    body.presentation-mode .link-btns { display:none !important; }
    body.presentation-mode .metric-box .value,
    body.presentation-mode .count-card .num { font-size:1.15em; }
    @media (max-width:1100px) {
      body { overflow:auto; }
      #app-layout { grid-template-columns:1fr; }
      #sidebar { position:sticky; top:0; z-index:10; border-right:none; border-bottom:1px solid var(--border); }
      .sidebar-nav { flex-direction:row; overflow:auto; }
      .nav-item { white-space:nowrap; }
      #main { height:auto; overflow:visible; }
      #cv-workspace,.page-grid-2,.page-grid-3,.page-metrics,.architecture-flow,.tactical-layout,
      .implemented-grid,.evidence-grid,.flow-lane,.visual-explainer-grid,.presentation-steps { grid-template-columns:1fr; }
      .formula-card:not(:last-child)::after,.flow-chip:not(:last-child)::after { display:none; }
    }

    /* ===== Cinematic Tactical Command Map ===== */
    .tactical-map-shell {
      position: relative;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid rgba(88,166,255,0.35);
      background:
        radial-gradient(circle at 50% 50%, rgba(88,166,255,0.08), transparent 55%),
        linear-gradient(180deg, #09111f, #05070d);
      box-shadow:
        inset 0 0 50px rgba(88,166,255,0.05),
        0 0 30px rgba(0,0,0,0.35);
      margin-top: 10px;
    }
    .tactical-map-shell::before {
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      background: radial-gradient(circle at center, transparent 45%, rgba(0,0,0,0.45) 100%);
      z-index: 1;
    }
    .tactical-map-shell::after {
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 2;
      background: linear-gradient(to bottom, transparent 0%, rgba(88,166,255,0.05) 50%, transparent 100%);
      transform: translateY(-100%);
      animation: scanSweep 7s ease-in-out infinite;
    }
    @keyframes scanSweep {
      0% { transform: translateY(-100%); opacity: 0; }
      20% { opacity: 1; }
      80% { opacity: 1; }
      100% { transform: translateY(100%); opacity: 0; }
    }
    #tactical-map-svg {
      width: 100%;
      height: min(60vh, 620px);
      min-height: 400px;
      display: block;
      background: transparent;
      cursor: grab;
      position: relative;
      z-index: 0;
    }
    #tactical-map-svg:active { cursor: grabbing; }
    .tactical-hud {
      position: absolute;
      left: 18px;
      bottom: 18px;
      width: 210px;
      padding: 12px;
      border-radius: 12px;
      background: rgba(5,8,15,0.88);
      border: 1px solid rgba(88,166,255,0.35);
      box-shadow: 0 0 22px rgba(88,166,255,0.10);
      backdrop-filter: blur(6px);
      font-size: 0.76rem;
      z-index: 10;
      pointer-events: none;
    }
    .hud-title {
      color: #58a6ff;
      font-weight: 900;
      letter-spacing: 0.12em;
      font-size: 0.65rem;
      margin-bottom: 8px;
      font-family: "Courier New", monospace;
      text-transform: uppercase;
    }
    .hud-row {
      display: flex;
      justify-content: space-between;
      border-top: 1px solid rgba(255,255,255,0.06);
      padding: 4px 0;
      color: #8b949e;
      gap: 8px;
    }
    .hud-row strong { color: #ffffff; font-size: 0.73rem; text-align: right; }
    .map-soldier-card {
      position:absolute;
      right:18px;
      bottom:18px;
      width:285px;
      padding:12px;
      border-radius:12px;
      background:rgba(5,8,15,0.94);
      border:1px solid rgba(88,166,255,0.42);
      box-shadow:0 12px 32px rgba(0,0,0,.42), 0 0 22px rgba(88,166,255,.12);
      backdrop-filter:blur(7px);
      z-index:12;
      pointer-events:auto;
    }
    .map-soldier-card .msc-head { display:flex; align-items:flex-start; justify-content:space-between; gap:10px; margin-bottom:8px; }
    .map-soldier-card .msc-id { font-family:'Courier New',monospace; color:#fff; font-size:1rem; font-weight:900; }
    .map-soldier-card .msc-status { font-size:.68rem; font-weight:900; letter-spacing:.05em; border-radius:999px; padding:4px 8px; }
    .map-soldier-card .msc-status.wounded { color:#ff7189; background:rgba(255,59,92,.14); border:1px solid rgba(255,59,92,.34); }
    .map-soldier-card .msc-status.healthy { color:#69efaa; background:rgba(53,224,138,.12); border:1px solid rgba(53,224,138,.32); }
    .map-soldier-card .msc-demo { color:#e8c266; font-size:.63rem; margin-bottom:8px; line-height:1.35; }
    .map-soldier-card .msc-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-bottom:8px; }
    .map-soldier-card .msc-metric { background:rgba(255,255,255,.035); border:1px solid rgba(255,255,255,.07); border-radius:7px; padding:7px 8px; }
    .map-soldier-card .msc-k { color:#8498b1; font-size:.58rem; text-transform:uppercase; letter-spacing:.05em; }
    .map-soldier-card .msc-v { color:#fff; font-family:'Courier New',monospace; font-weight:900; font-size:.82rem; margin-top:3px; }
    .map-soldier-card .msc-trend { color:#8ea2bb; font-size:.61rem; line-height:1.45; border-top:1px solid rgba(255,255,255,.07); padding-top:7px; }
    .map-soldier-card .msc-priority { margin-top:8px; padding:7px 8px; border-radius:7px; background:rgba(79,163,255,.08); border-left:3px solid #58a6ff; font-size:.68rem; line-height:1.35; }
    .map-soldier-card .msc-close { background:transparent; border:0; color:#8094ab; cursor:pointer; font-size:1rem; padding:0 2px; }
    .map-soldier-card .msc-close:hover { color:#fff; }
    .map-controls {
      position: absolute;
      top: 14px;
      right: 14px;
      display: flex;
      gap: 7px;
      z-index: 10;
    }
    .map-controls button {
      background: rgba(8,14,26,0.88);
      border: 1px solid rgba(88,166,255,0.38);
      color: #c9d8f0;
      border-radius: 7px;
      padding: 5px 9px;
      font-size: 0.67rem;
      font-weight: 800;
      cursor: pointer;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      font-family: "Courier New", monospace;
      transition: border-color 0.15s, color 0.15s, box-shadow 0.15s;
    }
    .map-controls button:hover {
      border-color: #58a6ff;
      color: #58a6ff;
      box-shadow: 0 0 14px rgba(88,166,255,0.2);
    }
    #map-tooltip {
      position: fixed;
      z-index: 9999;
      pointer-events: none;
      min-width: 185px;
      max-width: 240px;
      padding: 10px 12px;
      border-radius: 10px;
      background: rgba(7,11,20,0.97);
      border: 1px solid rgba(88,166,255,0.45);
      box-shadow: 0 12px 30px rgba(0,0,0,0.4), 0 0 18px rgba(88,166,255,0.14);
      color: #dbeafe;
      font-size: 0.77rem;
      display: none;
    }
    #map-tooltip .tt-title {
      color: #58a6ff;
      font-weight: 800;
      margin-bottom: 6px;
      font-family: "Courier New", monospace;
      font-size: 0.79rem;
      letter-spacing: 0.04em;
    }
    #map-tooltip .tt-line {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      color: #9fb3cc;
      margin-top: 3px;
      font-size: 0.73rem;
    }
    #map-tooltip .tt-value { color: #fff; font-weight: 700; }
    #map-tooltip .tt-action {
      margin-top: 7px;
      padding-top: 6px;
      border-top: 1px solid rgba(255,255,255,0.08);
      color: #7fb8ff;
      font-size: 0.71rem;
      line-height: 1.45;
    }
    .soldier-marker { transition: opacity 0.22s ease, filter 0.22s ease; }
    .soldier-dot { stroke: rgba(255,255,255,0.8); stroke-width: 1.5; }
    .soldier-lock-ring {
      fill: none;
      stroke: #58a6ff;
      stroke-width: 2;
      opacity: 0;
      stroke-dasharray: 8 5;
      animation: lockRotate 3s linear infinite;
      transition: opacity 0.25s ease;
    }
    .soldier-marker.selected .soldier-lock-ring { opacity: 1; }
    .soldier-marker.dimmed { opacity: 0.2; filter: saturate(0.25); }
    .soldier-marker.selected { opacity: 1 !important; filter: none !important; }
    @keyframes lockRotate {
      from { stroke-dashoffset: 0; }
      to { stroke-dashoffset: -52; }
    }
    .tactical-route {
      fill: none;
      stroke: rgba(88,166,255,0.2);
      stroke-width: 1.5;
      stroke-dasharray: 10 10;
      animation: routeFlow 9s linear infinite;
    }
    @keyframes routeFlow {
      from { stroke-dashoffset: 0; }
      to { stroke-dashoffset: -160; }
    }
    .priority-row-selected {
      outline: 1px solid rgba(88,166,255,0.7) !important;
      background: rgba(88,166,255,0.09) !important;
    }
    @media (max-width: 900px) {
      .tactical-hud { position: static; width: auto; margin-top: 10px; pointer-events: auto; }
      .map-soldier-card { position:static; width:auto; margin:10px; }
      .map-controls { position: static; margin-bottom: 8px; flex-wrap: wrap; }
      #tactical-map-svg { height: 400px; min-height: 300px; }
    }
  </style>
</head>
<body>

<div id="app-layout">
  <aside id="sidebar">
    <div class="sidebar-logo">
      <div class="logo">Res<span>Q</span>Vision</div>
      <div class="subtitle">ResQBand + Vision Multimodal Triage Demo</div>
    </div>
    <nav class="sidebar-nav">
      <button class="nav-item active" data-view="cv">Live Demo</button>
      <button class="nav-item" data-view="cuda">CUDA Performance</button>
      <button class="nav-item" data-view="evidence">Engineering Evidence</button>
    </nav>
  </aside>

  <div id="main">
    <section id="view-cv" class="view-section active">

  <div id="topbar">
    <div class="logo cinematic-title">Live Demo</div>
    <span class="badge" style="color:var(--yellow); border-color:#9e6a03; background:#1a1508;">Colab Merged Demo</span>
    <span class="badge" id="device-badge">Device: unknown</span>
    <span class="badge" id="backend-badge">backend: waiting</span>
    <button class="badge" id="presentation-toggle" onclick="togglePresentationMode()" style="cursor:pointer">Presentation Mode</button>
    
    <div class="link-btns" style="margin-left: auto;">
      <button onclick="downloadBenchmark('uploaded_image')">Uploaded Image</button>
      <button onclick="downloadJson('browser')">Browser JSON</button>
      <button onclick="downloadJson('fused')">Fused JSON</button>
      <button onclick="downloadJson('risk')">Risk JSON</button>
    </div>
  </div>

  <div class="pipeline-strip">
    <span class="pipeline-step">ResQBand Telemetry</span><span>+</span>
    <span class="pipeline-step">Drone / Camera Image</span><span>→</span>
    <span class="pipeline-step">CV Detection</span><span>→</span>
    <span class="pipeline-step">Multimodal Attention Fusion</span><span>→</span>
    <span class="pipeline-step">Priority Ranking</span><span>→</span>
    <span class="pipeline-step">CUDA Benchmark Evidence</span>
  </div>

  <div class="page-metrics" style="margin:16px 16px 0;">
    <div class="metric-box">
      <div class="label">Soldiers detected</div>
      <div class="value" id="mission-count">0</div>
    </div>
    <div class="metric-box">
      <div class="label">Risk source</div>
      <div class="value" id="mission-risk-source-mini">fallback</div>
    </div>
    <div class="metric-box">
      <div class="label">CUDA status</div>
      <div class="value" id="mission-source">waiting</div>
    </div>
    <div class="metric-box">
      <div class="label">Readiness</div>
      <div class="value" id="mission-readiness">72%</div>
    </div>
  </div>

  <div id="cv-workspace">
    <!-- LEFT -->
    <div class="col">
      <div class="panel">
        <h2>⚕️ Casualty Priority</h2>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Soldier</th><th>Visual</th><th>HR</th><th>SpO₂</th><th>Priority</th><th>Risk</th></tr></thead>
            <tbody id="soldier-body">
              <tr><td colspan="5" style="color:var(--muted);text-align:center;">No data</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="panel">
        <h2>🩸 Wounded Soldiers</h2>
        <div style="font-size:.72rem;color:var(--muted);line-height:1.45;margin-bottom:8px;">
          Click a wounded soldier to open the medical snapshot. The same soldier is highlighted on the tactical map.
        </div>
        <div id="wounded-quick-list" class="wounded-quick-list">
          <div class="wounded-empty">Wounded entities will appear after detection.</div>
        </div>
      </div>

      <div class="panel tactical-sidebar-panel selected-soldier-panel external-medical-view" id="selected-soldier-panel-wrap">
        <h2>Selected Casualty Medical View</h2>
        <div id="selected-soldier-empty" class="empty-state">
          Select a wounded soldier above to open a medical snapshot and link the selection to the tactical map.
        </div>
        <div id="selected-soldier-content" style="display:none;">
          <div class="detail-header">
            <div>
              <div class="detail-id" id="detail-soldier-id">S-01</div>
              <div class="detail-sub" id="detail-soldier-sub">Real-time tactical snapshot</div>
            </div>
            <div class="status-pill-lg unknown" id="detail-status-pill">UNKNOWN</div>
          </div>
          <div class="map-link-row">
            <div class="map-link-status" id="detail-map-link-status">The selected soldier is linked to the tactical map.</div>
            <button type="button" class="map-locate-btn" onclick="locateSelectedOnMap()">Locate on map</button>
          </div>
          <div id="detail-demo-banner" class="demo-telemetry-banner" style="display:none;"></div>
          <div class="detail-grid" id="detail-summary-grid"></div>
          <div class="reason-wrap" id="detail-reason-wrap"></div>
          <div class="action-box" id="detail-action-box"></div>
          <div class="chart-header">
            <div class="chart-title" id="detail-chart-title">Medical trend view</div>
            <button type="button" class="chart-toggle" id="detail-toggle-btn" onclick="toggleSelectedMedicalView()">Show graphs</button>
          </div>
          <div class="detail-note" id="detail-chart-note"></div>
          <div id="detail-chart-grid" class="chart-grid" style="display:none;"></div>
        </div>
      </div>
      
      <div class="panel">
        <h2>🎯 Tactical Fusion Status</h2>
        <div id="fusion-box" style="padding:12px; border-radius:8px; font-size:.85rem; border:1px solid var(--border); color:var(--muted); background:#0d1117;">
          Awaiting detection results
        </div>
      </div>
      
      <div class="panel flex-fill">
        <h2>📋 Detections</h2>
        <div id="det-placeholder" style="color:var(--muted); font-size:.82rem;">No detections yet.</div>
        <div id="det-list" style="display:flex; flex-direction:column; gap:6px;"></div>
      </div>
    </div>

    <!-- CENTER -->
    <div class="col">
      <div class="panel" style="flex: 2;">
        <h2>🔍 Detection Preview</h2>
        <div style="display:flex; gap:14px; font-size:.75rem; color:var(--muted); margin-bottom:8px;">
          <div style="display:flex; align-items:center; gap:5px;"><div style="width:10px;height:10px;background:var(--green);border-radius:2px;"></div>Confirmed</div>
          <div style="display:flex; align-items:center; gap:5px;"><div style="width:10px;height:10px;background:var(--yellow);border-radius:2px;"></div>Candidate</div>
        </div>
        <div id="preview-wrap">
          <div class="placeholder">Detection Result</div>
          <span class="preview-label" id="preview-label"></span>
          <canvas id="result-canvas"></canvas>
        </div>
      </div>
      
      <details class="panel flex-fill" id="tactical-map-details">
        <summary style="cursor:pointer; font-size:.8rem; text-transform:uppercase; color:var(--muted); padding-bottom:8px;">Show Tactical Command Map</summary>
        <div class="tactical-map-shell">
          <div class="map-controls" id="map-controls">
            <button type="button" id="btn-reset-view" onclick="resetMapView()">Reset View</button>
            <button type="button" id="btn-fit-all" onclick="fitMapToEntities()">Fit All</button>
            <button type="button" id="btn-focus-highest" onclick="focusHighestRiskSoldier()">Focus Highest Risk</button>
          </div>
          <svg id="tactical-map-svg" viewBox="0 0 1000 1000" preserveAspectRatio="xMidYMid meet"></svg>
          <div id="tactical-hud" class="tactical-hud">
            <div class="hud-title">▣ Tactical HUD</div>
            <div class="hud-row"><span>Selected Entity</span><strong id="hud-selected">None</strong></div>
            <div class="hud-row"><span>Casualty Priority</span><strong id="hud-priority">—</strong></div>
            <div class="hud-row"><span>Risk Score</span><strong id="hud-risk">—</strong></div>
            <div class="hud-row"><span>Entities Tracked</span><strong id="hud-count">0</strong></div>
          </div>
        </div>
        <div class="tactical-legend" style="margin-top:8px;">
          <span class="legend-item critical">● Critical</span>
          <span class="legend-item high">● High Risk</span>
          <span class="legend-item medium">● Medium</span>
          <span class="legend-item low">● Stable</span>
        </div>
      </details>
    </div>

    <!-- RIGHT -->
    <div class="col">
      <div class="panel">
        <h2>⚙️ Detection Settings</h2>
        <div class="slider-row">
          <span style="width:70px;">Confirmed &ge;</span>
          <input type="range" id="conf-confirmed" min="15" max="70" value="30" oninput="updateThresholds()">
          <span class="slider-val" id="val-confirmed">0.30</span>
        </div>
        <div class="slider-row">
          <span style="width:70px;">Candidate &ge;</span>
          <input type="range" id="conf-candidate" min="2" max="25" value="5" oninput="updateThresholds()">
          <span class="slider-val" id="val-candidate">0.05</span>
        </div>
        
        <div style="margin-top:8px; font-size:.8rem; color:var(--muted); margin-bottom:4px;">Inference Mode:</div>
        <select id="mode-select" style="margin-top:0;">
          <option value="server_accuracy" selected>Python YOLO Backend (Local PC / Colab)</option>
          <option value="browser_local">Browser Transformers.js</option>
        </select>

        <div id="server-model-wrap">
          <div style="margin-top:8px; font-size:.8rem; color:var(--muted); margin-bottom:4px;">YOLO Model:</div>
          <select id="server-model-select" style="margin-top:0;">
            <option value="auto" selected>Auto - recommended for this runtime</option>
            <option value="yolov8n.pt">YOLOv8n - fastest / lightest</option>
            <option value="yolov8s.pt">YOLOv8s - fast</option>
            <option value="yolov8m.pt">YOLOv8m - balanced</option>
            <option value="yolov8l.pt">YOLOv8l - high accuracy</option>
            <option value="yolov8x.pt">YOLOv8x - highest accuracy / slowest</option>
          </select>
        </div>

        <div id="detection-profile-wrap">
          <div style="margin-top:8px; font-size:.8rem; color:var(--muted); margin-bottom:4px;">Detection Profile:</div>
          <select id="detection-profile-select" style="margin-top:0;">
            <option value="auto" selected>Auto - scene adaptive (recommended)</option>
            <option value="crowd">Crowd / High Recall</option>
            <option value="balanced">Balanced</option>
            <option value="fast">Fast</option>
          </select>
        </div>

        <div id="browser-model-wrap">
          <div style="margin-top:8px; font-size:.8rem; color:var(--muted); margin-bottom:4px;">Browser Model:</div>
          <select id="model-select" style="margin-top:0;">
            <option value="Xenova/yolos-tiny" selected>YOLOS-Tiny - fast</option>
            <option value="Xenova/detr-resnet-50">DETR ResNet-50 - slower / heavier</option>
          </select>
        </div>

        <div id="mode-model-help" style="margin-top:7px;font-size:.72rem;color:var(--muted);line-height:1.45;">
          Python YOLO runs on the machine hosting this app. Local launch uses the local CPU/GPU; Colab launch uses the Colab runtime.
        </div>
      </div>

      <div class="panel">
        <h2>📤 Upload Image</h2>
        <div class="upload-grid">
          <div class="upload-btn" onclick="document.getElementById('input-gallery').click()">
            <span class="icon">🖼️</span><span class="sub">Gallery</span>
          </div>
          <div class="upload-btn" onclick="openCamera()">
            <span class="icon">📷</span><span class="sub">Camera</span>
          </div>
        </div>
        <input type="file" id="input-gallery" accept="image/*" style="display:none" onchange="handleFile(event)">
        
        <div id="selected-file-name">No file selected</div>
        
        <div id="status-bar">Waiting for image...</div>
        
        <button class="btn btn-primary" id="run-btn" onclick="runDetectionFlow()" disabled>▶ Run Detection</button>
        <button class="btn btn-secondary" onclick="resetAll()">🔄 Reset</button>
        
        <div class="checkbox-wrap">
          <input type="checkbox" id="tiled-mode">
          <label for="tiled-mode">Adaptive tiled fallback (Browser only)</label>
        </div>
      </div>
      
      <div class="panel">
        <h2>📡 ResQBand Telemetry</h2>
        <div style="font-size:.76rem;color:var(--muted);line-height:1.45;margin-bottom:8px;">
          ResQBand → LoRa → Gateway → BG95/LTE → GPU unit
        </div>
        <select id="telemetry-source-select" style="margin-top:0;">
          <option value="demo" selected>Demo ResQBand telemetry</option>
          <option value="external">External gateway telemetry</option>
        </select>
        <div class="bench-table-wrap" style="max-height:145px;margin-top:8px;">
          <table>
            <thead><tr><th>ID</th><th>HR</th><th>SpO₂</th><th>HRV</th><th>PPG</th></tr></thead>
            <tbody id="telemetry-body"><tr><td colspan="5" style="color:var(--muted);text-align:center;">Telemetry appears after fusion</td></tr></tbody>
          </table>
        </div>
        <div style="font-size:.67rem;color:var(--yellow);margin-top:7px;">
          Academic prototype only - priority scores are not clinical diagnoses.
        </div>
      </div>

      <div class="panel">
        <h2>📊 Summary</h2>
        <div class="counts">
          <div class="count-card confirmed"><div class="num" id="cnt-confirmed">0</div><div class="label">Confirmed</div></div>
          <div class="count-card candidate"><div class="num" id="cnt-candidate">0</div><div class="label">Candidates</div></div>
          <div class="count-card rejected"><div class="num" id="cnt-rejected">0</div><div class="label">Rejected</div></div>
        </div>
      </div>

      <div class="panel tactical-sidebar-panel">
        <h2>Recommended Actions</h2>
        <ul id="recommended-actions-list"></ul>
        <h2>Risk Summary</h2>
        <div id="risk-summary-cards"></div>
      </div>

      <div class="panel">
        <h2>CUDA Status</h2>
        <div class="metric-grid" style="grid-template-columns:1fr 1fr 1fr;">
          <div class="metric-box"><div class="label">GPU</div><div class="value" id="live-bench-gpu">-</div></div>
          <div class="metric-box"><div class="label">Speedup tiled</div><div class="value" id="live-bench-speedup">-</div></div>
          <div class="metric-box"><div class="label">Correctness</div><div class="value" id="live-bench-correct">-</div></div>
        </div>
        <button class="btn btn-secondary" onclick="setActiveView('cuda')">Full CUDA Dashboard &rarr;</button>
      </div>

      <div class="panel flex-fill">
        <h2>💻 Console Log</h2>
        <div id="log-panel" class="log-panel">
          <div class="log-line info">[INIT] ResQVision Merged UI Loaded.</div>
        </div>
        <button class="btn btn-secondary" onclick="toggleConsoleLog()" style="margin-top:6px;">Toggle Console</button>
      </div>
    </div>
  </div>

    </section>

  <section id="view-cuda" class="view-section">
    <div class="wide-grid">
      <div class="panel">
        <div class="view-header" style="margin-bottom:10px;">
          <h2 style="margin-bottom:0;border-bottom:none;padding-bottom:0;">CUDA Performance Dashboard</h2>
          <span class="badge warn" id="benchmark-status">CUDA benchmark: not run</span>
        </div>
        <div class="metric-grid" style="grid-template-columns:repeat(4, 1fr);">
          <div class="metric-box"><div class="label">GPU</div><div class="value" id="cuda-gpu">-</div></div>
          <div class="metric-box"><div class="label">GFLOPS basic</div><div class="value" id="cuda-gflops-basic">-</div></div>
          <div class="metric-box"><div class="label">GFLOPS tiled</div><div class="value" id="cuda-gflops-tiled">-</div></div>
          <div class="metric-box"><div class="label">Total memory MB</div><div class="value" id="cuda-memory">-</div></div>
          <div class="metric-box"><div class="label">Basic correctness</div><div class="value" id="cuda-basic-ok">-</div></div>
          <div class="metric-box"><div class="label">Tiled correctness</div><div class="value" id="cuda-tiled-ok">-</div></div>
          <div class="metric-box"><div class="label">RMSE basic</div><div class="value" id="cuda-rmse-basic">-</div></div>
          <div class="metric-box"><div class="label">RMSE tiled</div><div class="value" id="cuda-rmse-tiled">-</div></div>
        </div>
        <div class="bench-actions" style="grid-template-columns:repeat(5, 1fr);">
          <button class="btn btn-primary" onclick="runCudaBenchmark()" style="margin-top:0;">Run CUDA Benchmark</button>
          <button class="btn btn-secondary" onclick="refreshBenchmarkMetrics()" style="margin-top:0;">Refresh</button>
          <button class="btn btn-secondary" onclick="downloadBenchmark('benchmark_results')" style="margin-top:0;">Benchmark CSV</button>
          <button class="btn btn-secondary" onclick="downloadBenchmark('performance_report')" style="margin-top:0;">Performance Report</button>
          <button class="btn btn-secondary" onclick="downloadBenchmark('full_artifacts_zip')" style="margin-top:0;">Full ZIP</button>
        </div>
        <div class="chart-box"><div class="chart-title">Runtime comparison</div><div id="runtime-chart"></div></div>
        <div class="chart-box"><div class="chart-title">Speedup comparison</div><div id="speedup-chart"></div></div>
        <div class="chart-box"><div class="chart-title">Stage breakdown, largest N</div><div id="stage-chart"></div></div>
      </div>
      <div class="panel">
        <h2>Benchmark Table</h2>
        <div class="bench-table-wrap" style="max-height:420px;">
          <table>
            <thead><tr><th>N</th><th>CPU</th><th>Basic</th><th>Tiled</th><th>Speedup</th><th>Basic</th><th>Tiled</th></tr></thead>
            <tbody id="benchmark-body-wide"><tr><td colspan="7" style="color:var(--muted);text-align:center;">No benchmark yet</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <section id="view-evidence" class="view-section evidence-page">
    <div class="evidence-hero">
      <div class="evidence-title">Engineering Evidence</div>
      <div class="evidence-subtitle">Scaled Dot-Product Attention implementation and CUDA design rationale</div>
    </div>

    <section class="evidence-panel course-core-panel">
      <div class="evidence-panel-title">Course Core Formula</div>

      <div class="main-formula-card">
        <div class="formula-number">1</div>
        <div class="formula-math">
$$
\mathrm{Attention}(Q, K, V) =
\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
$$
        </div>
        <div class="formula-caption">Scaled Dot-Product Attention</div>
      </div>

      <div class="formula-step-grid">
        <div class="formula-card">
          <div class="formula-number">2</div>
          <div class="formula-label">Score Matrix</div>
          <div class="formula-math">
$$
S = QK^T
$$
          </div>
        </div>
        <div class="formula-card">
          <div class="formula-number">3</div>
          <div class="formula-label">Scaling</div>
          <div class="formula-math">
$$
S_{\mathrm{scaled}} = \frac{S}{\sqrt{d}}
$$
          </div>
        </div>
        <div class="formula-card">
          <div class="formula-number">4</div>
          <div class="formula-label">Stable Softmax</div>
          <div class="formula-math">
$$
P_{ij} =
\frac{\exp\left(S_{ij} - \max(S_i)\right)}
{\sum_k \exp\left(S_{ik} - \max(S_i)\right)}
$$
          </div>
        </div>
        <div class="formula-card">
          <div class="formula-number">5</div>
          <div class="formula-label">Attention Output</div>
          <div class="formula-math">
$$
O = PV
$$
          </div>
        </div>
      </div>

      <div class="formula-explain">
        <strong>Q, K, V</strong> are input matrices.
        <strong>S</strong> is the score matrix.
        <strong>P</strong> is the row-wise normalized attention matrix.
        <strong>O</strong> is the final attention output.
      </div>
    </section>

    <div class="evidence-panel">
      <div class="evidence-panel-title">Project Flow</div>
      <div class="flow-lane operational">
        <div class="flow-label">Operational Flow</div>
        <div class="flow-chip">ResQBand<br>Telemetry</div>
        <div class="flow-chip">Drone / Camera<br>+ CV Detection</div>
        <div class="flow-chip">Entity Association</div>
        <div class="flow-chip">Multimodal Attention<br>Fusion</div>
        <div class="flow-chip">Priority Table</div>
      </div>
      <div class="flow-lane engineering">
        <div class="flow-label">Engineering Flow</div>
        <div class="flow-chip">CPU Naive</div>
        <div class="flow-chip">CUDA Basic</div>
        <div class="flow-chip">CUDA Tiled</div>
        <div class="flow-chip">Benchmark Results</div>
        <div class="flow-chip">Dashboard Metrics</div>
      </div>
    </div>

    <div class="evidence-panel">
      <div class="evidence-panel-title">Visual Explanation - CUDA Execution & Data Movement</div>
      <div class="visual-explainer-grid">
        <div class="visual-explainer">
          <h3>Thread Mapping - Grid → Blocks → Threads</h3>
          <div class="diagram-row">
            <div class="diagram-node">2D Grid<br><span style="color:#8b949e">covers output matrix</span></div>
            <div class="diagram-arrow">→</div>
            <div class="diagram-node">Block (bx, by)<br><span style="color:#8b949e">TILE=16</span></div>
            <div class="diagram-arrow">→</div>
            <div class="diagram-node shared">256 Threads<br><span style="color:#8b949e">16×16</span></div>
          </div>
          <div class="thread-grid-wrap">
            <div class="thread-block"><div class="thread-block-title">Block (0,0)</div><div class="thread-grid">
              <div class="thread-cell hot">t00</div><div class="thread-cell">t01</div><div class="thread-cell">t02</div><div class="thread-cell">…</div>
              <div class="thread-cell">t10</div><div class="thread-cell hot">t11</div><div class="thread-cell">t12</div><div class="thread-cell">…</div>
              <div class="thread-cell">t20</div><div class="thread-cell">t21</div><div class="thread-cell hot">t22</div><div class="thread-cell">…</div>
              <div class="thread-cell">…</div><div class="thread-cell">…</div><div class="thread-cell">…</div><div class="thread-cell">t15,15</div>
            </div></div>
            <div class="thread-block"><div class="thread-block-title">Each thread computes</div><div style="padding:16px 8px;text-align:center;color:#dcecff;font-family:monospace;font-size:.78rem;line-height:1.7">row = blockIdx.y×16 + threadIdx.y<br>col = blockIdx.x×16 + threadIdx.x<br><span style="color:#35e08a">S[row,col]</span></div></div>
          </div>
          <div class="caption">For QKᵀ, every CUDA thread is responsible for one score-matrix element. For Attention×V, the same 2D mapping computes one output element O[row,d]. Softmax is different: one block handles one row and cooperatively reduces max and sum.</div>
        </div>

        <div class="visual-explainer">
          <h3>Memory Data Flow - Host → GPU → Host</h3>
          <div class="diagram-row">
            <div class="diagram-node host">Host RAM<br>Q, K, V</div><div class="diagram-arrow">→</div>
            <div class="diagram-node global">Device Global<br>Q,K,V,S,O</div><div class="diagram-arrow">→</div>
            <div class="diagram-node shared">Shared Memory<br>per Block</div><div class="diagram-arrow">→</div>
            <div class="diagram-node">Registers<br>per Thread</div>
          </div>
          <div class="diagram-row">
            <div class="diagram-node">Compute<br>QKᵀ / Softmax / AV</div><div class="diagram-arrow">→</div>
            <div class="diagram-node global">Global Memory<br>Scores + Output</div><div class="diagram-arrow">→</div>
            <div class="diagram-node host">Host RAM<br>CSV / JSON / Graphs</div>
          </div>
          <div class="caption"><b>cudaMemcpy H→D</b> moves the inputs to the GPU. Basic kernels repeatedly read Global Memory. Tiled kernels first stage reusable tiles in faster Shared Memory, synchronize with <code>__syncthreads()</code>, and reuse those values before writing results back to Global Memory. Finally, <b>cudaMemcpy D→H</b> returns the output and benchmark evidence.</div>
        </div>

        <div class="visual-explainer">
          <h3>Attention Pipeline - What Each Kernel Does</h3>
          <div class="diagram-row">
            <div class="diagram-node host">Q + K</div><div class="diagram-arrow">→</div>
            <div class="diagram-node">QKᵀ<br><span style="color:#8b949e">N×N scores</span></div><div class="diagram-arrow">→</div>
            <div class="diagram-node">Scale<br>/√d</div><div class="diagram-arrow">→</div>
            <div class="diagram-node shared">Softmax<br>row-wise</div><div class="diagram-arrow">→</div>
            <div class="diagram-node">× V</div><div class="diagram-arrow">→</div>
            <div class="diagram-node host">O</div>
          </div>
          <div class="caption">The basic implementation keeps these as separate CUDA kernels, exactly matching the assignment stages. The improved version replaces the two matrix multiplications with Shared-Memory tiled kernels while keeping Scaling and Softmax explicit.</div>
        </div>

        <div class="visual-explainer">
          <h3>Why Tiling Helps</h3>
          <div class="compare-lanes">
            <div class="compare-lane"><strong>CUDA Basic - repeated Global reads</strong>
              <div class="memory-read" style="width:96%"></div><div class="memory-read" style="width:88%"></div><div class="memory-read" style="width:92%"></div><div class="memory-read" style="width:84%"></div>
              <div style="color:#8b949e;font-size:.7rem;margin-top:8px">Threads repeatedly fetch matrix elements from high-latency Global Memory.</div>
            </div>
            <div class="compare-lane"><strong>CUDA Tiled - load once, reuse</strong>
              <div class="memory-read shared" style="width:38%"></div><div class="memory-read shared" style="width:38%"></div><div class="memory-read shared" style="width:38%"></div>
              <div style="color:#8b949e;font-size:.7rem;margin-top:8px">A block cooperatively loads a tile into Shared Memory and reuses it for multiple multiply-accumulate operations.</div>
            </div>
          </div>
          <div class="caption">Tiling does not change the asymptotic complexity O(N²d). It improves locality and reduces repeated Global Memory traffic. That is the advanced optimization implemented in this project.</div>
        </div>
      </div>
    </div>

    <div class="evidence-panel">
      <div class="evidence-panel-title">ResQBand + Vision Multimodal Fusion</div>
      <div class="formula-explain">
        Each detected person is paired with a ResQBand telemetry record in the demo.
        The feature vector contains ResQBand physiological/signal-quality features and visual features:
      </div>
      <div class="main-formula-card" style="min-height:95px;">
        <div class="formula-math">
$$
x_i =
[HR_{risk}, SpO2_{risk}, HRV_{risk}, PPG_{quality},
CV_{conf}, Area, x, y]
$$
        </div>
      </div>
      <div class="formula-step-grid">
        <div class="formula-card"><div class="formula-label">8 → 64 Q/K/V Projection</div><div class="formula-math">
$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$
<div style="font-size:.72rem;color:#8b949e;margin-top:6px;">
X: N×8 &nbsp; | &nbsp; W: 8×64 &nbsp; | &nbsp; Q,K,V: N×64
</div>
        </div></div>
        <div class="formula-card"><div class="formula-label">Attention</div><div class="formula-math">
$$
A = softmax\left(\frac{QK^T}{\sqrt{64}}\right)
$$
        </div></div>
        <div class="formula-card"><div class="formula-label">Physiological Risk</div><div class="formula-math">
$$
R_{phys}=f(HR,SpO2,HRV)
$$
        </div></div>
        <div class="formula-card"><div class="formula-label">Demo Priority</div><div class="formula-math">
$$
R=0.75R_{phys}+0.25R_{attn}
$$
        </div></div>
      </div>
      <div class="formula-explain" style="margin-top:10px;">
        The previous 8-feature repetition was removed. The live pipeline now uses explicit 8→64 linear Q/K/V projections.
        The projection matrices are fixed and deterministic for this academic demo; in a trained Transformer they would be learned from data.
      </div>
      <div class="formula-explain">
        <strong>Important:</strong> this ranking is an academic demonstration and is not clinically validated.
        Current demo association is sequential (S-01 ↔ first detection). A real deployment requires secure identity association such as wearable ID plus GNSS/UWB or another tracking mechanism.
      </div>
    </div>

    <div class="evidence-panel">
      <div class="evidence-panel-title">What Was Implemented</div>
      <div class="implemented-grid">
        <div class="evidence-card">
        <h3>CPU Naive</h3>
        <ul>
          <li>Computes QK<sup>T</sup></li>
            <li>Scales by sqrt(d)</li>
            <li>Performs stable softmax per row</li>
            <li>Computes P x V</li>
            <li>Correctness and timing baseline</li>
          </ul>
        </div>
        <div class="evidence-card">
          <h3>CUDA Basic</h3>
          <ul>
            <li>Separate kernels: QK<sup>T</sup>, scaling, softmax, attention x V</li>
            <li>Primarily uses global memory</li>
            <li>First GPU acceleration baseline</li>
          </ul>
        </div>
        <div class="evidence-card">
          <h3>CUDA Tiled</h3>
          <ul>
            <li>Tiled QK<sup>T</sup> using shared memory</li>
            <li>Tiled attention x V using shared memory</li>
            <li>Per-row softmax reduction</li>
            <li>Reduced global memory access</li>
            <li>Better performance at larger N</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="evidence-grid">
      <div class="evidence-card">
        <h3>Thread Mapping</h3>
        <ul>
          <li>QK<sup>T</sup>: each CUDA thread computes one score element S[row, col]</li>
          <li>Scaling: each thread scales one score element</li>
          <li>Softmax: one CUDA block per row, reduction for max and sum</li>
          <li>Attention x V: each CUDA thread computes one output element O[row, d]</li>
        </ul>
      </div>
      <div class="evidence-card memory">
        <h3>Memory Design</h3>
        <ul>
          <li>Q, K, V, scores, softmax, output in global memory</li>
          <li>Tiled QK<sup>T</sup> loads Q and K tiles into shared memory</li>
          <li>Tiled attention x V loads P and V tiles into shared memory</li>
          <li>Boundary checks protect partial tiles</li>
          <li>Shared Memory reduces repeated global memory reads</li>
        </ul>
      </div>
      <div class="evidence-card bottleneck">
        <h3>Bottlenecks</h3>
        <ul>
          <li>Score matrix grows as N<sup>2</sup></li>
          <li>Softmax per row requires reduction and synchronization</li>
          <li>Global memory traffic dominates large N</li>
          <li>Kernel launch overhead affects small N</li>
          <li>Shared-memory tiling adds synchronization cost</li>
        </ul>
      </div>
      <div class="evidence-card complexity">
        <h3>Complexity & Memory Footprint</h3>
        <div class="formula-math">
$$
QK^T: O(N^2d)
$$
        </div>
        <div class="formula-math">
$$
PV: O(N^2d)
$$
        </div>
        <div class="formula-math">
$$
\mathrm{Score/Softmax\ storage}: O(N^2)
$$
        </div>
        <ul>
          <li>Memory grows quickly with N</li>
        </ul>
        <div class="complexity-note">Shared memory improves locality, not asymptotic complexity.</div>
      </div>
    </div>

    <div class="evidence-panel">
      <div class="evidence-panel-title">Data Movement and CUDA Execution</div>
      <div style="display:grid;grid-template-columns:repeat(7,minmax(120px,1fr));gap:8px;align-items:stretch;overflow-x:auto;">
        <div class="evidence-card"><h3>1. Host Inputs</h3><p>CPU creates Q, K and V in system RAM.</p></div>
        <div class="evidence-card"><h3>2. Allocate</h3><p><code>cudaMalloc</code> reserves Device Global Memory.</p></div>
        <div class="evidence-card"><h3>3. H2D Copy</h3><p><code>cudaMemcpy</code> transfers Q, K and V to the GPU.</p></div>
        <div class="evidence-card"><h3>4. Grid / Blocks</h3><p>The grid schedules 16x16 thread blocks across SMs.</p></div>
        <div class="evidence-card memory"><h3>5. Shared Tiles</h3><p>Threads cooperatively load tiles, synchronize and reuse them.</p></div>
        <div class="evidence-card"><h3>6. Global Output</h3><p>Scores and O are written to Device Global Memory.</p></div>
        <div class="evidence-card"><h3>7. D2H + Evidence</h3><p>Results return to Host and become CSV, JSON and charts.</p></div>
      </div>
      <div style="margin-top:14px;display:grid;grid-template-columns:repeat(4,1fr);gap:10px;">
        <div class="evidence-card"><h3>QK Thread</h3><p><code>S[row,col]</code><br>one thread per score element.</p></div>
        <div class="evidence-card"><h3>Scale Thread</h3><p>one thread divides one score by <code>sqrt(d)</code>.</p></div>
        <div class="evidence-card"><h3>Softmax Block</h3><p>one block per row, 256 threads, max and sum reductions.</p></div>
        <div class="evidence-card"><h3>AV Thread</h3><p><code>O[row,d]</code><br>one thread per output element.</p></div>
      </div>
    </div>

    <div class="evidence-panel">
      <div class="evidence-panel-title">Presentation Walkthrough - 5 Things to Explain</div>
      <div class="presentation-steps">
        <div class="presentation-step"><div class="n">01</div><div class="t">The Formula</div><div class="d">QKᵀ builds pairwise scores, scaling stabilizes magnitude, softmax normalizes each row, then P×V produces the output.</div></div>
        <div class="presentation-step"><div class="n">02</div><div class="t">Thread Mapping</div><div class="d">Matrix kernels use a 2D grid. One thread computes one output element. Softmax uses one block per row.</div></div>
        <div class="presentation-step"><div class="n">03</div><div class="t">Memory</div><div class="d">Inputs move Host→Device. Basic reads Global Memory. Tiled kernels stage data in Shared Memory for reuse.</div></div>
        <div class="presentation-step"><div class="n">04</div><div class="t">Performance</div><div class="d">Show CPU vs CUDA Basic vs CUDA Tiled, then the speedup and stage-breakdown graphs from the real benchmark.</div></div>
        <div class="presentation-step"><div class="n">05</div><div class="t">Bottlenecks</div><div class="d">N² score storage, Global Memory bandwidth, Softmax reduction, kernel launch overhead and synchronization.</div></div>
      </div>
    </div>

    <details class="panel optional-narrative">
      <summary>Optional Mission Narrative</summary>
      <div id="mission-timeline" style="margin-top:10px;"></div>
    </details>
  </section>
  </div>
</div>

  <!-- Camera Modal -->
  <div id="cam-modal" style="display:none; position:fixed; inset:0; background:rgba(0,0,0,0.95); z-index:999; flex-direction:column; align-items:center; justify-content:center; gap:12px;">
    <div style="position:relative; display:inline-block; max-width:94vw; max-height:68vh;">
      <video id="cam-video" autoplay playsinline muted
             style="display:block; max-width:94vw; max-height:68vh; border-radius:10px; background:#000;"></video>
      <canvas id="cam-live-overlay"
              style="position:absolute; inset:0; width:100%; height:100%; pointer-events:none; border-radius:10px;"></canvas>
      <div id="cam-live-badge"
           style="position:absolute; top:10px; left:10px; padding:6px 10px; border-radius:6px; background:rgba(0,0,0,.72); color:#8b949e; font:700 12px Consolas,monospace;">
        CAMERA READY
      </div>
    </div>

    <div id="cam-live-status" style="color:#9fb3cc; font-size:.82rem; min-height:20px;">
      Live detection is stopped.
    </div>

    <div style="display:flex; gap:10px; flex-wrap:wrap; justify-content:center;">
      <button id="cam-start-live-btn" onclick="startLiveDetection()"
              style="padding:12px 20px; background:#238636; color:white; border:none; border-radius:8px; font-size:.92rem; font-weight:700; cursor:pointer;">
        ▶ Start Live Detection
      </button>
      <button id="cam-stop-live-btn" onclick="stopLiveDetection()" disabled
              style="padding:12px 20px; background:#9e6a03; color:white; border:none; border-radius:8px; font-size:.92rem; font-weight:700; cursor:pointer;">
        ■ Stop Live
      </button>
      <button onclick="capturePhoto()"
              style="padding:12px 20px; background:#1f6feb; color:white; border:none; border-radius:8px; font-size:.92rem; font-weight:700; cursor:pointer;">
        📸 Capture Frame
      </button>
      <button onclick="closeCamera()"
              style="padding:12px 20px; background:#444; color:white; border:none; border-radius:8px; font-size:.92rem; cursor:pointer;">
        Close
      </button>
    </div>

    <div style="font-size:.72rem; color:#7c8aa0; max-width:760px; text-align:center; line-height:1.45;">
      Live mode sends one camera frame at a time to the Python YOLO backend. In Colab the frame travels from the browser to the Colab runtime; locally it stays on the local machine. For lower latency, Auto uses a lightweight YOLO model during live inference.
    </div>
    <canvas id="cam-canvas" style="display:none;"></canvas>
  </div>

<script type="module">
  import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/transformers.min.js";
  env.allowLocalModels = false;
  window.transformersPipeline = pipeline;
</script>

<script>
document.addEventListener("DOMContentLoaded", function () {
  if (window.renderMathInElement) {
    renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false }
      ],
      throwOnError: false
    });
  } else {
    console.warn("KaTeX not loaded. Falling back to plain formula text.");
    document.body.classList.add("math-fallback");
  }
});
</script>

<script>
  const apiPath = "";
  function apiUrl(path) {
    const cleanPath = String(path).replace(/^\/+/, "");
    const base = new URL(window.location.href);
    if (!base.pathname.endsWith("/")) base.pathname += "/";
    base.search = "";
    base.hash = "";
    return new URL(cleanPath, base).toString();
  }
  
  let CONFIRMED_MIN = 0.30;
  let CANDIDATE_MIN = 0.05;
  
  let selectedFile = null;
  let imgElement = null;
  let detector = null;
  let activeUploadToken = 0;
  
  window.BROWSER_MODEL_ID = null;


  function updateModeControls() {
    const modeSelect = document.getElementById("mode-select");
    const browserModelSelect = document.getElementById("model-select");
    const serverModelSelect = document.getElementById("server-model-select");
    const browserModelWrap = document.getElementById("browser-model-wrap");
    const serverModelWrap = document.getElementById("server-model-wrap");
    const tiledMode = document.getElementById("tiled-mode");
    const help = document.getElementById("mode-model-help");
    if (!modeSelect || !browserModelSelect || !serverModelSelect || !tiledMode) return;

    const serverMode = modeSelect.value === "server_accuracy";
    browserModelSelect.disabled = serverMode;
    serverModelSelect.disabled = !serverMode;
    tiledMode.disabled = serverMode;

    if (browserModelWrap) browserModelWrap.style.display = serverMode ? "none" : "block";
    if (serverModelWrap) serverModelWrap.style.display = serverMode ? "block" : "none";

    if (help) {
      help.textContent = serverMode
        ? "Auto first runs a full-frame YOLO pass, analyzes person size/count, and only enables overlapping tiles when they are useful. Close single-person scenes skip tiling to avoid duplicate boxes."
        : "Browser mode runs Transformers.js inside the browser. YOLOS-Tiny is the fast default; adaptive browser tiles are optional.";
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    const modeSelect = document.getElementById("mode-select");
    if (modeSelect) modeSelect.addEventListener("change", updateModeControls);
    updateModeControls();
  });

  const loadedViews = new Set();
  const SVG_NS = "http://www.w3.org/2000/svg";
  let tacticalPoints = [];
  let focusedSoldierIndex = -1;
  let tacticalLoaded = false;
  let presentationMode = false;
  let latestFusedItems = [];
  let selectedSoldierId = null;
  let mapViewBox = { x: 0, y: 0, w: 1000, h: 1000 };
  let isPanning = false;
  let panStart = null;
  let mapAnimFrame = null;
  let telemetryHistoryById = {};
  let medicalViewExpandedById = {};
  const TELEMETRY_HISTORY_LIMIT = 40;
  const TELEMETRY_HISTORY_WINDOW_MS = 90 * 1000;

  function metricValue(row, ...names) {
    for (const name of names) {
      if (row && row[name] !== undefined && row[name] !== null) return Number(row[name]);
    }
    return 0;
  }

  function clampNum(v, lo, hi) {
    return Math.max(lo, Math.min(hi, Number(v)));
  }

  function simpleHash(str) {
    let h = 2166136261 >>> 0;
    const s = String(str || '');
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function seededUnit(seed, step) {
    const h = simpleHash(`${seed}|${step}`);
    return (h % 1000) / 1000;
  }

  function telemetryFieldConfig(field) {
    const cfg = {
      hr:   { label: 'Heart Rate', short: 'HR', unit: 'bpm', min: 40, max: 190, amp: 6, color: '#58a6ff' },
      spo2: { label: 'SpO₂', short: 'SpO₂', unit: '%', min: 70, max: 100, amp: 1.2, color: '#35e08a' },
      hrv:  { label: 'HRV', short: 'HRV', unit: 'ms', min: 5, max: 120, amp: 4.5, color: '#ffd23f' },
      ppg:  { label: 'PPG Quality', short: 'PPG', unit: '%', min: 0, max: 1, amp: 0.05, color: '#9d7bff' },
      risk: { label: 'Risk Score', short: 'Risk', unit: '', min: 0, max: 1, amp: 0.06, color: '#ff9d3f' }
    };
    return cfg[field] || cfg.hr;
  }

  function formatFieldValue(field, value) {
    const cfg = telemetryFieldConfig(field);
    const num = Number(value || 0);
    if (field === 'ppg') return `${Math.round(num * 100)}%`;
    if (field === 'risk') return num.toFixed(3);
    if (cfg.unit === '%') return `${num.toFixed(0)}%`;
    return `${num.toFixed(0)}${cfg.unit ? ' ' + cfg.unit : ''}`;
  }

  function recommendedActionText(p) {
    const pr = priorityForItem(p);
    if (pr === 'critical') return 'Immediate triage review - highest demo priority.';
    if (pr === 'high' || pr === 'urgent') return 'Expedited triage - assess severity and prepare evacuation.';
    if (String(p.injury_status || '').toLowerCase() === 'wounded') return 'Monitor closely and route medical team to the casualty.';
    if (String(p.detection_status || p.status || '').toLowerCase() === 'candidate') return 'Candidate entity - verify on map and keep telemetry under watch.';
    return 'Stable entity - maintain situational awareness and continue monitoring.';
  }

  function pushTelemetryHistory(items) {
    const now = Date.now();
    (items || []).forEach((item, idx) => {
      const id = itemId(item, idx);
      const history = telemetryHistoryById[id] || [];
      const sample = {
        ts: now,
        hr: metricValue(item.telemetry || {}, 'heart_rate', 'hr'),
        spo2: metricValue(item.telemetry || {}, 'spo2'),
        hrv: metricValue(item.telemetry || {}, 'hrv_ms', 'hrv'),
        ppg: metricValue(item.telemetry || {}, 'ppg_quality', 'ppg'),
        risk: itemScore(item)
      };
      const last = history.length ? history[history.length - 1] : null;
      const changed = !last || ['hr','spo2','hrv','ppg','risk'].some(k => Math.abs(Number(last[k] || 0) - Number(sample[k] || 0)) > 0.0001);
      if (!last || changed || (now - Number(last.ts || 0)) > 2000) {
        history.push(sample);
      }
      const pruned = history.filter(s => (now - Number(s.ts || 0)) <= TELEMETRY_HISTORY_WINDOW_MS).slice(-TELEMETRY_HISTORY_LIMIT);
      telemetryHistoryById[id] = pruned;
    });
  }

  function backfilledSeries(id, field, currentValue, count) {
    const cfg = telemetryFieldConfig(field);
    const values = [];
    for (let i = count - 1; i >= 0; i--) {
      const wobble = (seededUnit(`${id}:${field}`, i) - 0.5) * 2;
      const wave = Math.sin((i + 1) * 0.72 + seededUnit(`${field}:${id}`, 0) * Math.PI * 2);
      const trend = (i / Math.max(1, count - 1) - 0.5) * cfg.amp * 0.28;
      values.push(clampNum(Number(currentValue || 0) + wobble * cfg.amp * 0.45 + wave * cfg.amp * 0.35 + trend, cfg.min, cfg.max));
    }
    values[count - 1] = clampNum(Number(currentValue || 0), cfg.min, cfg.max);
    return values;
  }

  function getDisplaySeries(id, field, currentValue, telemetryObj) {
    const serverHistory = Array.isArray((telemetryObj || {}).history_30s) ? telemetryObj.history_30s : [];
    if (serverHistory.length) {
      const mapKey = field === 'hr' ? 'heart_rate' : field === 'hrv' ? 'hrv_ms' : field === 'ppg' ? 'ppg_quality' : field;
      const vals = serverHistory.map(row => Number(row[mapKey] ?? 0)).filter(Number.isFinite);
      if (vals.length) return vals;
    }
    const hist = telemetryHistoryById[id] || [];
    const actual = hist.map(s => Number(s[field] || 0));
    const targetCount = 18;
    if (actual.length >= targetCount) return actual.slice(-targetCount);
    if (!actual.length) return backfilledSeries(id, field, currentValue, targetCount);
    const prefix = backfilledSeries(id, field, actual[0], targetCount - actual.length);
    return [...prefix, ...actual].slice(-targetCount);
  }

  function seriesStats(field, values) {
    const arr = (values || []).map(Number).filter(Number.isFinite);
    if (!arr.length) return { current: 0, avg: 0, extreme: 0, extremeLabel: 'Max' };
    const avg = arr.reduce((a,b) => a+b, 0) / arr.length;
    const useMin = field === 'spo2' || field === 'hrv' || field === 'ppg';
    return {
      current: arr[arr.length - 1],
      avg,
      extreme: useMin ? Math.min(...arr) : Math.max(...arr),
      extremeLabel: useMin ? 'Min' : 'Max'
    };
  }

  function sparklineSvg(values, field) {
    const cfg = telemetryFieldConfig(field);
    const width = 220, height = 68, pad = 8;
    const arr = (values || []).map(v => Number(v || 0));
    const minV = Math.min(...arr);
    const maxV = Math.max(...arr);
    const span = Math.max(0.0001, maxV - minV);
    const lo = minV - span * 0.18;
    const hi = maxV + span * 0.18;
    const dx = (width - pad * 2) / Math.max(1, arr.length - 1);
    const xy = arr.map((v, i) => {
      const x = pad + i * dx;
      const y = height - pad - ((v - lo) / Math.max(0.0001, hi - lo)) * (height - pad * 2);
      return [x, y];
    });
    const linePath = xy.map((pt, i) => `${i ? 'L' : 'M'} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(' ');
    const areaPath = `${linePath} L ${(pad + (arr.length - 1) * dx).toFixed(1)} ${(height - pad).toFixed(1)} L ${pad.toFixed(1)} ${(height - pad).toFixed(1)} Z`;
    const last = xy[xy.length - 1] || [pad, height / 2];
    return `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
      <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}" stroke="rgba(255,255,255,.08)" stroke-width="1" />
      <line x1="${pad}" y1="${height/2}" x2="${width - pad}" y2="${height/2}" stroke="rgba(255,255,255,.05)" stroke-width="1" stroke-dasharray="3 3" />
      <path d="${areaPath}" fill="${cfg.color}" opacity="0.12"></path>
      <path d="${linePath}" fill="none" stroke="${cfg.color}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"></path>
      <circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="3.5" fill="${cfg.color}"></circle>
    </svg>`;
  }

  function shouldAutoExpandMedicalView(item) {
    const injury = String(item.injury_status || '').toLowerCase();
    const det = String(item.detection_status || item.status || '').toLowerCase();
    const pr = priorityForItem(item);
    return injury === 'wounded' || det === 'candidate' || pr === 'critical' || pr === 'high' || pr === 'urgent';
  }

  function getSelectedSoldierRecord() {
    if (!selectedSoldierId) return null;
    const target = String(selectedSoldierId);
    let idx = latestFusedItems.findIndex((p, i) => itemId(p, i) === target);
    if (idx >= 0) return { item: latestFusedItems[idx], index: idx };
    idx = tacticalPoints.findIndex((p, i) => itemId(p, i) === target);
    if (idx >= 0) return { item: tacticalPoints[idx], index: idx };
    return null;
  }

  function renderSelectedSoldierPanel() {
    const emptyEl = document.getElementById('selected-soldier-empty');
    const contentEl = document.getElementById('selected-soldier-content');
    if (!emptyEl || !contentEl) return;
    const selected = getSelectedSoldierRecord();
    if (!selected) {
      emptyEl.style.display = '';
      contentEl.style.display = 'none';
      return;
    }

    const p = selected.item;
    const id = itemId(p, selected.index);
    const injury = String(p.injury_status || 'unknown').toLowerCase();
    const pr = priorityForItem(p);
    const statusClass = injury === 'wounded' ? 'wounded' : injury === 'healthy' ? 'healthy' : (String(p.detection_status || p.status || '').toLowerCase() === 'candidate' ? 'candidate' : 'unknown');
    const history = telemetryHistoryById[id] || [];
    const lastTs = history.length ? Number(history[history.length - 1].ts || 0) : Date.now();
    const autoExpand = shouldAutoExpandMedicalView(p);
    const manualExpand = medicalViewExpandedById[id];
    const showCharts = manualExpand == null ? autoExpand : !!manualExpand;

    emptyEl.style.display = 'none';
    contentEl.style.display = '';
    const detStatus = String(p.detection_status || p.status || 'unknown').toUpperCase();
    const statusLabel = injury === 'wounded' ? `WOUNDED • ${Math.round(Number(p.injury_confidence || 0) * 100)}%` : injury === 'healthy' ? 'OK / HEALTHY' : detStatus;
    const subtitle = `Priority ${pr.toUpperCase()} • Risk ${itemScore(p).toFixed(3)} • ${new Date(lastTs).toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'})}`;
    document.getElementById('detail-soldier-id').textContent = id;
    document.getElementById('detail-soldier-sub').textContent = subtitle;
    const statusPill = document.getElementById('detail-status-pill');
    statusPill.className = `status-pill-lg ${statusClass}`;
    statusPill.textContent = statusLabel;

    const t = p.telemetry || {};
    const summaryGrid = document.getElementById('detail-summary-grid');
    const cards = [
      ['Detection', detStatus],
      ['Visual Injury', `${String(p.injury_status || 'unknown').toUpperCase()} ${p.injury_score_local != null ? '• local ' + Math.round(Number(p.injury_score_local) * 100) + '%' : ''}`],
      ['Heart Rate', formatFieldValue('hr', metricValue(t, 'heart_rate', 'hr'))],
      ['SpO₂', formatFieldValue('spo2', metricValue(t, 'spo2'))],
      ['HRV', formatFieldValue('hrv', metricValue(t, 'hrv_ms', 'hrv'))],
      ['PPG Quality', formatFieldValue('ppg', metricValue(t, 'ppg_quality', 'ppg'))],
      ['Telemetry Source', t.simulated ? 'SIMULATED / DEMO' : String(t.source || 'external')],
      ['Profile', String(t.demo_profile || (t.simulated ? 'demo' : 'external')).replaceAll('_', ' ')],
      ['CUDA Attention', `${itemScore(p).toFixed(3)} • ${pr.toUpperCase()}`],
    ];
    summaryGrid.innerHTML = cards.map(([k,v]) => `<div class="mini-metric"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    const demoBanner = document.getElementById('detail-demo-banner');
    if (demoBanner) {
      if (t.simulated) {
        demoBanner.style.display = '';
        demoBanner.innerHTML = `<strong>SIMULATED / DEMO TELEMETRY</strong> • ${String(t.demo_profile || 'demo').replaceAll('_',' ')}<br>Deterministic presentation values for this prototype - not clinically validated.`;
      } else {
        demoBanner.style.display = 'none';
        demoBanner.textContent = '';
      }
    }

    const reasons = [];
    if (p.injury_score_local != null) reasons.push(`Localized wound ${Math.round(Number(p.injury_score_local) * 100)}%`);
    if (Number((p.pose_metrics || {}).lying || 0) > 0.35) reasons.push(`Pose lying ${Math.round(Number((p.pose_metrics || {}).lying || 0) * 100)}%`);
    if (Number((p.injury_adjustments || {}).self_boost || 0) > 0.01) reasons.push(`Self injury boost +${Math.round(Number((p.injury_adjustments || {}).self_boost || 0) * 100)}%`);
    if (Number((p.injury_adjustments || {}).active_veto || 0) > 0.01) reasons.push(`Active soldier veto -${Math.round(Number((p.injury_adjustments || {}).active_veto || 0) * 100)}%`);
    if (Number((p.injury_adjustments || {}).relation_helper_veto || 0) > 0.01) reasons.push(`Helper relation veto -${Math.round(Number((p.injury_adjustments || {}).relation_helper_veto || 0) * 100)}%`);
    if (Number(p.injury_local_region_count || 0) > 0) reasons.push(`${Number(p.injury_local_region_count || 0)} body regions analyzed`);
    if (!reasons.length) reasons.push('Snapshot available - no extra reasoning flags fired.');
    document.getElementById('detail-reason-wrap').innerHTML = reasons.map(txt => `<span class="reason-chip">${txt}</span>`).join('');

    document.getElementById('detail-action-box').innerHTML = `<div class="label">Recommended operator action</div><div class="text">${recommendedActionText(p)}</div>`;

    const toggleBtn = document.getElementById('detail-toggle-btn');
    const chartTitle = document.getElementById('detail-chart-title');
    const chartNote = document.getElementById('detail-chart-note');
    const chartGrid = document.getElementById('detail-chart-grid');
    chartTitle.textContent = autoExpand ? 'Medical trend view - auto opened' : 'Medical trend view - optional';
    chartNote.textContent = autoExpand
      ? (t.simulated
          ? 'Wounded/high-priority entity: graphs open automatically. Current, average and Min/Max values are deterministic simulated telemetry for the academic demo.'
          : 'This entity is wounded, high-priority, or a candidate, so the trend graphs open automatically to support quick triage.')
      : (t.simulated
          ? 'Stable entity: compact snapshot is shown first. The optional graphs use deterministic simulated demo telemetry.'
          : 'Compact snapshot is always shown. Trend graphs can be opened manually for deeper inspection, even for healthy entities.');
    toggleBtn.textContent = showCharts ? 'Hide graphs' : 'Show graphs';
    chartGrid.style.display = showCharts ? '' : 'none';

    if (showCharts) {
      const chartFields = ['hr', 'spo2', 'hrv', 'ppg'];
      chartGrid.innerHTML = chartFields.map(field => {
        const current = field === 'hr' ? metricValue(t, 'heart_rate', 'hr')
          : field === 'spo2' ? metricValue(t, 'spo2')
          : field === 'hrv' ? metricValue(t, 'hrv_ms', 'hrv')
          : metricValue(t, 'ppg_quality', 'ppg');
        const series = getDisplaySeries(id, field, current, t);
        const cfg = telemetryFieldConfig(field);
        const st = seriesStats(field, series);
        return `<div class="chart-card">
          <div class="chart-card-head"><span class="name">${cfg.label}</span><span class="val" style="color:${cfg.color}">${formatFieldValue(field, st.current)}</span></div>
          ${sparklineSvg(series, field)}
          <div class="chart-stats">
            <div class="chart-stat"><div class="sk">Current</div><div class="sv">${formatFieldValue(field, st.current)}</div></div>
            <div class="chart-stat"><div class="sk">Avg 30s</div><div class="sv">${formatFieldValue(field, st.avg)}</div></div>
            <div class="chart-stat"><div class="sk">${st.extremeLabel} 30s</div><div class="sv">${formatFieldValue(field, st.extreme)}</div></div>
          </div>
          <div class="sub">Deterministic 30-second ${t.simulated ? 'simulated demo' : 'telemetry'} trend</div>
        </div>`;
      }).join('');
    }
  }

  function renderMapSoldierCard() {
    const card = document.getElementById('map-soldier-card');
    if (!card) return;
    if (focusedSoldierIndex < 0 || !tacticalPoints[focusedSoldierIndex]) {
      card.style.display = 'none';
      return;
    }
    const p = tacticalPoints[focusedSoldierIndex];
    const id = itemId(p, focusedSoldierIndex);
    const t = p.telemetry || {};
    const injury = String(p.injury_status || 'unknown').toLowerCase();
    const wounded = injury === 'wounded';
    const pr = priorityForItem(p);
    const hr = metricValue(t, 'heart_rate', 'hr');
    const spo2 = metricValue(t, 'spo2');
    const hrv = metricValue(t, 'hrv_ms', 'hrv');
    const ppg = metricValue(t, 'ppg_quality', 'ppg');
    const hrStats = seriesStats('hr', getDisplaySeries(id, 'hr', hr, t));
    const spo2Stats = seriesStats('spo2', getDisplaySeries(id, 'spo2', spo2, t));
    const hrvStats = seriesStats('hrv', getDisplaySeries(id, 'hrv', hrv, t));

    document.getElementById('msc-id').textContent = id;
    const st = document.getElementById('msc-status');
    st.className = `msc-status ${wounded ? 'wounded' : 'healthy'}`;
    st.textContent = wounded ? `WOUNDED ${Math.round(Number(p.injury_confidence || 0) * 100)}%` : 'OK';
    const demo = document.getElementById('msc-demo');
    demo.textContent = t.simulated
      ? `SIMULATED / DEMO TELEMETRY • ${String(t.demo_profile || 'demo').replaceAll('_',' ')}`
      : `TELEMETRY SOURCE • ${String(t.source || 'external')}`;
    document.getElementById('msc-grid').innerHTML = `
      <div class="msc-metric"><div class="msc-k">Heart Rate</div><div class="msc-v">${formatFieldValue('hr', hr)}</div></div>
      <div class="msc-metric"><div class="msc-k">SpO₂</div><div class="msc-v">${formatFieldValue('spo2', spo2)}</div></div>
      <div class="msc-metric"><div class="msc-k">HRV</div><div class="msc-v">${formatFieldValue('hrv', hrv)}</div></div>
      <div class="msc-metric"><div class="msc-k">PPG Quality</div><div class="msc-v">${formatFieldValue('ppg', ppg)}</div></div>
      <div class="msc-metric"><div class="msc-k">Visual Injury</div><div class="msc-v">${Math.round(Number(p.injury_score || p.visual_injury_score || 0) * 100)}%</div></div>
      <div class="msc-metric"><div class="msc-k">Risk Score</div><div class="msc-v">${itemScore(p).toFixed(3)}</div></div>`;
    document.getElementById('msc-trend').innerHTML = `
      <strong>30s trend:</strong><br>
      HR avg ${formatFieldValue('hr', hrStats.avg)} • max ${formatFieldValue('hr', hrStats.extreme)}<br>
      SpO₂ avg ${formatFieldValue('spo2', spo2Stats.avg)} • min ${formatFieldValue('spo2', spo2Stats.extreme)}<br>
      HRV avg ${formatFieldValue('hrv', hrvStats.avg)} • min ${formatFieldValue('hrv', hrvStats.extreme)}`;
    document.getElementById('msc-priority').innerHTML = `<strong style="color:${priorityColor(pr)}">${pr.toUpperCase()} PRIORITY</strong><br>${recommendedActionText(p)}`;
    card.style.display = 'block';
  }

  function closeMapSoldierCard() {
    const card = document.getElementById('map-soldier-card');
    if (card) card.style.display = 'none';
  }
  window.closeMapSoldierCard = closeMapSoldierCard;

  function toggleSelectedMedicalView() {
    const selected = getSelectedSoldierRecord();
    if (!selected) return;
    const id = itemId(selected.item, selected.index);
    const current = medicalViewExpandedById[id];
    medicalViewExpandedById[id] = !(current == null ? shouldAutoExpandMedicalView(selected.item) : current);
    renderSelectedSoldierPanel();
  }
  window.toggleSelectedMedicalView = toggleSelectedMedicalView;

  function itemScore(item) {
    return Number(item.cuda_risk_score ?? item.risk_score ?? item.score ?? 0);
  }

  function itemId(item, idx) {
    return item.id || item.soldier_id || `S-${String(idx + 1).padStart(2, "0")}`;
  }

  function normalizeFusedPayload(data) {
    if (Array.isArray(data)) return data;
    if (data && Array.isArray(data.detections)) return data.detections;
    return [];
  }

  function priorityForItem(item) {
    const p = String(item.priority || "").toLowerCase();
    if (p) return p;
    const score = itemScore(item);
    if (score >= 0.75) return "critical";
    if (score >= 0.55) return "high";
    if (score >= 0.35) return "medium";
    return "low";
  }

  async function fetchJson(path, fallback) {
    try {
      const res = await fetch(apiUrl(path));
      if (!res.ok) return fallback;
      return await res.json();
    } catch (_) {
      return fallback;
    }
  }

  function setActiveView(name) {
    document.querySelectorAll("#main > .view-section").forEach(sec => {
      sec.classList.toggle("active", sec.id === "view-" + name);
    });
    document.querySelectorAll(".nav-item").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.view === name);
    });
    if (!loadedViews.has(name)) {
      loadedViews.add(name);
      if (name === "cv" || name === "evidence") loadMission();
    }
    if (name === "cv" && !tacticalLoaded) {
      tacticalLoaded = true;
      loadTactical();
    }
    if (name === "cv" || name === "cuda") refreshBenchmarkMetrics();
  }

  function orderMainViews() {
    const main = document.getElementById("main");
    if (!main) return;
    ["cv", "cuda", "evidence"].forEach(name => {
      const section = document.getElementById("view-" + name);
      if (section) main.appendChild(section);
    });
  }

  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.addEventListener("click", () => setActiveView(btn.dataset.view));
  });
  window.setActiveView = setActiveView;

  async function loadMission() {
    const summary = await fetchJson("api/benchmark_summary", {});
    const fusedPayload = await fetchJson("api/fused", []);
    let items = normalizeFusedPayload(fusedPayload);
    let source = "fused_output.json";
    let riskSource = fusedPayload && fusedPayload.metadata && fusedPayload.metadata.risk_source
      ? fusedPayload.metadata.risk_source
      : "fallback";
    if (!items.length) {
      items = await fetchJson("api/risk_ranking", []);
      source = "risk_ranking.json";
      riskSource = items.length ? "cuda_benchmark_risk_ranking" : riskSource;
    }
    const setText = (id, value) => {
      const el = document.getElementById(id);
      if (el) el.textContent = value;
    };
    setText("mission-source", `${source}: ${items.length}`);
    setText("mission-count", items.length);
    setText("mission-risk-source-mini", riskSource);
    setText("mission-readiness", (summary.correctness_pass || (summary.basic_correctness && summary.tiled_correctness)) ? "94%" : "72%");

    const timeline = [
      ["T+00", "Image intake and computer vision detection"],
      ["T+03", "CUDA attention benchmark and risk ranking available"],
      ["T+05", "Prioritize critical and high-risk soldiers"],
      ["T+08", "Dispatch tactical review and monitor candidates"],
      ["T+12", "Export artifacts for mission report"]
    ];
    const timelineEl = document.getElementById("mission-timeline");
    if (timelineEl) {
      timelineEl.innerHTML = timeline.map(([timeText, text]) => `
        <div class="timeline-step"><div class="time">${timeText}</div><div>${text}</div></div>
      `).join("");
    }
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    return el;
  }

  function drawCinematicBackground(svg, layers) {
    const defs = svgEl('defs');
    const grad = svgEl('radialGradient', { id: 'mapGradCin', cx: '50%', cy: '40%', r: '75%' });
    grad.appendChild(svgEl('stop', { offset: '0%', 'stop-color': '#0c1a30' }));
    grad.appendChild(svgEl('stop', { offset: '100%', 'stop-color': '#030508' }));
    defs.appendChild(grad);
    const vigGrad = svgEl('radialGradient', { id: 'mapVig', cx: '50%', cy: '50%', r: '70%' });
    vigGrad.appendChild(svgEl('stop', { offset: '55%', 'stop-color': 'transparent' }));
    vigGrad.appendChild(svgEl('stop', { offset: '100%', 'stop-color': 'rgba(0,0,0,0.5)' }));
    defs.appendChild(vigGrad);
    svg.insertBefore(defs, svg.firstChild);

    layers.background.appendChild(svgEl('rect', { x: 0, y: 0, width: 1000, height: 1000, fill: 'url(#mapGradCin)' }));
    for (let i = 0; i <= 1000; i += 100) {
      layers.background.appendChild(svgEl('line', { x1: i, y1: 0, x2: i, y2: 1000, stroke: 'rgba(88,166,255,0.09)', 'stroke-width': 1 }));
      layers.background.appendChild(svgEl('line', { x1: 0, y1: i, x2: 1000, y2: i, stroke: 'rgba(88,166,255,0.09)', 'stroke-width': 1 }));
    }
    for (let i = 50; i < 1000; i += 100) {
      layers.background.appendChild(svgEl('line', { x1: i, y1: 0, x2: i, y2: 1000, stroke: 'rgba(88,166,255,0.035)', 'stroke-width': 0.5 }));
      layers.background.appendChild(svgEl('line', { x1: 0, y1: i, x2: 1000, y2: i, stroke: 'rgba(88,166,255,0.035)', 'stroke-width': 0.5 }));
    }
    [[220,320,160],[720,580,200],[460,820,130],[840,190,105]].forEach(([bx, by, br]) => {
      layers.background.appendChild(svgEl('circle', { cx: bx, cy: by, r: br, fill: 'rgba(79,163,255,0.025)', stroke: 'rgba(79,163,255,0.06)', 'stroke-width': 1 }));
    });
    ['M 100 900 Q 380 700 490 500 T 890 140',
     'M 160 510 Q 360 410 610 355 T 910 410',
     'M 210 810 Q 510 610 810 760'].forEach(d => {
      layers.routes.appendChild(svgEl('path', { d, class: 'tactical-route' }));
    });
    layers.effects.appendChild(svgEl('rect', { x: 0, y: 0, width: 1000, height: 1000, fill: 'url(#mapVig)' }));
  }

  function hexPoints(cx, cy, r) {
    return Array.from({ length: 6 }, (_, i) => {
      const a = Math.PI / 3 * i;
      return `${cx + r * Math.cos(a)},${cy + r * Math.sin(a)}`;
    }).join(" ");
  }

  function drawStaticPoint(layer, x, y, label, kind) {
    const g = svgEl('g', { class: `map-asset-${kind}` });
    if (kind === 'uav') {
      const dia = svgEl('polygon', { points: `${x},${y-16} ${x-11},${y} ${x},${y+8} ${x+11},${y}`, fill: 'rgba(79,163,255,0.9)', stroke: '#58a6ff', 'stroke-width': 1.5 });
      dia.appendChild(svgEl('animate', { attributeName: 'opacity', values: '0.65;1;0.65', dur: '2.8s', repeatCount: 'indefinite' }));
      g.appendChild(dia);
      const ring = svgEl('circle', { cx: x, cy: y, r: 22, fill: 'none', stroke: '#58a6ff', 'stroke-width': 1 });
      ring.appendChild(svgEl('animate', { attributeName: 'opacity', values: '0.22;0.55;0.22', dur: '2.8s', repeatCount: 'indefinite' }));
      g.appendChild(ring);
    } else if (kind === 'evac') {
      g.appendChild(svgEl('rect', { x: x-14, y: y-14, width: 28, height: 28, rx: 6, fill: 'rgba(53,224,138,0.12)', stroke: 'var(--neon-green)', 'stroke-width': 2 }));
      g.appendChild(svgEl('line', { x1: x, y1: y-7, x2: x, y2: y+7, stroke: 'var(--neon-green)', 'stroke-width': 3 }));
      g.appendChild(svgEl('line', { x1: x-7, y1: y, x2: x+7, y2: y, stroke: 'var(--neon-green)', 'stroke-width': 3 }));
      const ep = svgEl('circle', { cx: x, cy: y, r: 8, fill: 'none', stroke: 'var(--neon-green)', 'stroke-width': 1.5 });
      ep.appendChild(svgEl('animate', { attributeName: 'r', values: '12;28;28', dur: '3s', repeatCount: 'indefinite' }));
      ep.appendChild(svgEl('animate', { attributeName: 'opacity', values: '0.5;0;0', dur: '3s', repeatCount: 'indefinite' }));
      g.appendChild(ep);
    } else if (kind === 'relay') {
      g.appendChild(svgEl('polygon', { points: hexPoints(x, y, 13), fill: 'rgba(157,123,255,0.12)', stroke: '#9d7bff', 'stroke-width': 2 }));
      const inner = svgEl('circle', { cx: x, cy: y, r: 4, fill: '#9d7bff' });
      inner.appendChild(svgEl('animate', { attributeName: 'opacity', values: '0.4;0.9;0.4', dur: '2.2s', repeatCount: 'indefinite' }));
      g.appendChild(inner);
    } else if (kind === 'squad') {
      g.appendChild(svgEl('path', { d: `M ${x-10} ${y-6} L ${x} ${y+7} L ${x+10} ${y-6}`, stroke: 'var(--neon-yellow)', 'stroke-width': 2, fill: 'rgba(255,210,63,0.12)' }));
      g.appendChild(svgEl('circle', { cx: x, cy: y, r: 2.5, fill: 'var(--neon-yellow)' }));
    }
    const lbl = svgEl('text', { x: x+16, y: y+4, class: 'map-label' });
    lbl.textContent = label;
    g.appendChild(lbl);
    layer.appendChild(g);
  }

  function drawRiskZone(layer, x, y, radius, level) {
    const colorMap = { critical: '#ff3b5c', urgent: '#ff9d3f', high: '#ff9d3f', medium: '#ffd23f' };
    const color = colorMap[String(level).toLowerCase()] || '#ff9d3f';
    layer.appendChild(svgEl('circle', { cx: x, cy: y, r: radius, fill: color, opacity: 0.07, stroke: color, 'stroke-width': 1.5, 'stroke-dasharray': '5 5' }));
    const pulse = svgEl('circle', { cx: x, cy: y, r: radius * 0.5, fill: 'none', stroke: color, 'stroke-width': 1 });
    pulse.appendChild(svgEl('animate', { attributeName: 'r', values: `${radius*0.3};${radius};${radius}`, dur: '3.8s', repeatCount: 'indefinite' }));
    pulse.appendChild(svgEl('animate', { attributeName: 'opacity', values: '0.28;0;0', dur: '3.8s', repeatCount: 'indefinite' }));
    layer.appendChild(pulse);
    const lbl = svgEl('text', { x, y: y - radius - 5, 'text-anchor': 'middle', style: `font-size:10px;fill:${color};opacity:0.65;font-family:monospace;` });
    lbl.textContent = String(level).toUpperCase();
    layer.appendChild(lbl);
  }

  function drawDetectionPoint(layer, x, y, label, priority, soldierIndex) {
    const color = priorityColor(priority);
    const pri = String(priority).toLowerCase();
    const isCritical = pri === 'critical';
    const isHigh = pri === 'high' || pri === 'urgent';
    const pulseDur = isCritical ? '1.4s' : isHigh ? '2s' : '2.8s';
    const dotR = isCritical ? 7 : 5;

    const g = svgEl('g', {
      class: `soldier-marker priority-${pri}`,
      'data-soldier-index': soldierIndex,
      style: 'cursor:pointer'
    });

    const pulse = svgEl('circle', { cx: x, cy: y, r: 8, fill: 'none', stroke: color, 'stroke-width': 2 });
    pulse.appendChild(svgEl('animate', { attributeName: 'r', values: `${dotR};28;28`, dur: pulseDur, repeatCount: 'indefinite' }));
    pulse.appendChild(svgEl('animate', { attributeName: 'opacity', values: '0.55;0;0', dur: pulseDur, repeatCount: 'indefinite' }));
    g.appendChild(pulse);

    const dot = svgEl('circle', {
      class: 'soldier-dot',
      cx: x, cy: y, r: dotR,
      fill: color,
      style: `filter:drop-shadow(0 0 ${isCritical ? 7 : 4}px ${color})`
    });
    g.appendChild(dot);

    g.appendChild(svgEl('circle', { class: 'soldier-lock-ring', cx: x, cy: y, r: 22 }));

    if (label) {
      const lbl = svgEl('text', { x: Number(x)+12, y: Number(y)-10, class: 'map-label' });
      lbl.textContent = label;
      g.appendChild(lbl);
    }

    g.addEventListener('pointerdown', (e) => {
      // Do not let the map's pan handler capture marker clicks.
      e.stopPropagation();
    });
    g.addEventListener('click', (e) => {
      e.stopPropagation();
      selectSoldier(soldierIndex, { focus: true });
    });
    g.addEventListener('mouseenter', (e) => {
      const p = tacticalPoints[soldierIndex];
      if (p) showMapTooltip(e, p, soldierIndex);
      dot.setAttribute('r', dotR + 2);
    });
    g.addEventListener('mousemove', (e) => positionTooltip(e));
    g.addEventListener('mouseleave', () => {
      hideMapTooltip();
      dot.setAttribute('r', dotR);
    });

    layer.appendChild(g);
  }

  function renderSoldierList() {
    const list = document.getElementById("soldier-list");
    if (!list) return;
    list.innerHTML = "";
    tacticalPoints.forEach((p, i) => {
      const li = document.createElement("li");
      const priority = priorityForItem(p);
      li.className = "soldier-list-item";
      li.dataset.index = i;
      li.innerHTML = `<span class="dot" style="background:${priorityColor(priority)}"></span>
        ${itemId(p, i)}
        <span class="priority-tag">${priority}</span>`;
      li.addEventListener("click", () => focusSoldier(i));
      list.appendChild(li);
    });
    updateSoldierNavIndex();
  }

  // ===== MAP VIEWBOX & CAMERA =====
  function setMapViewBox(x, y, w, h) {
    mapViewBox = { x, y, w, h };
    const svg = document.getElementById('tactical-map-svg');
    if (svg) svg.setAttribute('viewBox', `${x} ${y} ${w} ${h}`);
  }

  function animateMapViewBox(target, duration) {
    duration = duration || 450;
    if (mapAnimFrame) { cancelAnimationFrame(mapAnimFrame); mapAnimFrame = null; }
    const svg = document.getElementById('tactical-map-svg');
    if (!svg) return;
    const s = { x: mapViewBox.x, y: mapViewBox.y, w: mapViewBox.w, h: mapViewBox.h };
    const t0 = performance.now();
    function step(now) {
      const t = Math.min(1, (now - t0) / duration);
      const e = t < 0.5 ? 2*t*t : -1+(4-2*t)*t;
      const cx = s.x + (target.x - s.x) * e;
      const cy = s.y + (target.y - s.y) * e;
      const cw = s.w + (target.w - s.w) * e;
      const ch = s.h + (target.h - s.h) * e;
      mapViewBox = { x: cx, y: cy, w: cw, h: ch };
      svg.setAttribute('viewBox', `${cx} ${cy} ${cw} ${ch}`);
      if (t < 1) { mapAnimFrame = requestAnimationFrame(step); } else { mapAnimFrame = null; }
    }
    mapAnimFrame = requestAnimationFrame(step);
  }

  function resetMapView() {
    focusedSoldierIndex = -1;
    updateSelectedSoldierVisuals();
    animateMapViewBox({ x: 0, y: 0, w: 1000, h: 1000 });
    updateTacticalHud();
    renderSelectedSoldierPanel();
    document.querySelectorAll('.priority-row-selected').forEach(el => el.classList.remove('priority-row-selected'));
    document.querySelectorAll('.soldier-list-item').forEach(el => el.classList.remove('active'));
    updateSoldierNavIndex();
    hideMapTooltip();
    closeMapSoldierCard();
  }
  window.resetMapView = resetMapView;

  function focusMapOnPoint(x, y, zoomSize) {
    zoomSize = zoomSize || 280;
    const half = zoomSize / 2;
    const tx = Math.max(0, Math.min(1000 - zoomSize, x - half));
    const ty = Math.max(0, Math.min(1000 - zoomSize, y - half));
    animateMapViewBox({ x: tx, y: ty, w: zoomSize, h: zoomSize });
  }

  function fitMapToEntities() {
    if (!tacticalPoints.length) { animateMapViewBox({ x: 0, y: 0, w: 1000, h: 1000 }); return; }
    let minX = 999, minY = 999, maxX = 1, maxY = 1;
    tacticalPoints.forEach(p => {
      const px = Number(p.x_map), py = Number(p.y_map);
      if (px < minX) minX = px; if (py < minY) minY = py;
      if (px > maxX) maxX = px; if (py > maxY) maxY = py;
    });
    const pad = 90;
    const nx = Math.max(0, minX - pad);
    const ny = Math.max(0, minY - pad);
    animateMapViewBox({ x: nx, y: ny, w: Math.min(1000, maxX + pad) - nx, h: Math.min(1000, maxY + pad) - ny });
  }
  window.fitMapToEntities = fitMapToEntities;

  function focusHighestRiskSoldier() {
    if (!tacticalPoints.length) return;
    let best = 0, bestScore = -1;
    tacticalPoints.forEach((p, i) => { const s = itemScore(p); if (s > bestScore) { bestScore = s; best = i; } });
    selectSoldier(best, { focus: true });
  }
  window.focusHighestRiskSoldier = focusHighestRiskSoldier;

  // ===== SELECTION =====
  function selectSoldier(index, opts) {
    opts = opts || { focus: true };
    if (!tacticalPoints.length || index < 0 || index >= tacticalPoints.length) return;
    focusedSoldierIndex = index;
    selectedSoldierId = itemId(tacticalPoints[index], index);
    updateSelectedSoldierVisuals();
    updateTacticalHud();
    renderWoundedQuickList(latestFusedItems);
    renderSelectedSoldierPanel();
    highlightPriorityRow(index);
    updateSoldierNavIndex();
    document.querySelectorAll('.soldier-list-item').forEach(el => {
      el.classList.toggle('active', Number(el.dataset.index) === index);
    });
    if (opts.focus !== false) {
      const p = tacticalPoints[index];
      if (p && p.x_map != null && p.y_map != null) {
        focusMapOnPoint(Number(p.x_map), Number(p.y_map), 260);
      }
    }
  }
  window.selectSoldier = selectSoldier;

  function focusSoldier(index) { selectSoldier(index, { focus: true }); }

  function updateSelectedSoldierVisuals() {
    document.querySelectorAll('.soldier-marker').forEach(el => {
      const idx = Number(el.dataset.soldierIndex);
      if (focusedSoldierIndex === -1) {
        el.classList.remove('selected', 'dimmed');
      } else if (idx === focusedSoldierIndex) {
        el.classList.add('selected');
        el.classList.remove('dimmed');
      } else {
        el.classList.remove('selected');
        el.classList.add('dimmed');
      }
    });
  }

  function updateTacticalHud() {
    const ge = (id) => document.getElementById(id);
    const hudCount = ge('hud-count');
    if (hudCount) hudCount.textContent = tacticalPoints.length;
    if (focusedSoldierIndex >= 0 && tacticalPoints[focusedSoldierIndex]) {
      const p = tacticalPoints[focusedSoldierIndex];
      const pr = priorityForItem(p);
      if (ge('hud-selected')) ge('hud-selected').textContent = itemId(p, focusedSoldierIndex);
      if (ge('hud-priority')) { ge('hud-priority').textContent = pr.toUpperCase(); ge('hud-priority').style.color = priorityColor(pr); }
      if (ge('hud-risk')) ge('hud-risk').textContent = itemScore(p).toFixed(3);
    } else {
      if (ge('hud-selected')) ge('hud-selected').textContent = 'None';
      if (ge('hud-priority')) { ge('hud-priority').textContent = '\u2014'; ge('hud-priority').style.color = ''; }
      if (ge('hud-risk')) ge('hud-risk').textContent = '\u2014';
    }
  }

  function highlightPriorityRow(index) {
    document.querySelectorAll('#soldier-body tr').forEach(tr => {
      tr.classList.remove('priority-row-selected');
      if (Number(tr.dataset.soldierIndex) === index) {
        tr.classList.add('priority-row-selected');
        tr.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    });
  }

  function updateSoldierNavIndex() {
    const el = document.getElementById('soldier-nav-index');
    if (el) el.textContent = `${focusedSoldierIndex + 1} / ${tacticalPoints.length}`;
  }

  // ===== TOOLTIP =====
  function showMapTooltip(evt, p, soldierIndex) {
    const tt = document.getElementById('map-tooltip');
    if (!tt) return;
    const pr = priorityForItem(p);
    const score = itemScore(p);
    const conf = Number(p.confidence || 0);
    const status = p.detection_status || p.status || 'unknown';
    const action = pr === 'critical' ? 'Immediate triage review - highest demo priority'
      : pr === 'high' ? 'Expedited triage \u2014 assess injury severity'
      : pr === 'medium' ? 'Monitor closely \u2014 check for changes'
      : 'Stable \u2014 low evacuation priority';
    tt.innerHTML =
      `<div class='tt-title'>${itemId(p, soldierIndex)}</div>` +
      `<div class='tt-line'><span>Casualty Priority</span><span class='tt-value' style='color:${priorityColor(pr)}'>${pr.toUpperCase()}</span></div>` +
      `<div class='tt-line'><span>Risk Score</span><span class='tt-value'>${score.toFixed(3)}</span></div>` +
      `<div class='tt-line'><span>CV Confidence</span><span class='tt-value'>${(conf*100).toFixed(1)}%</span></div>` +
      `<div class='tt-line'><span>Visual Injury</span><span class='tt-value' style='color:${String(p.injury_status||'unknown').toLowerCase()==='wounded'?'#ff3b5c':String(p.injury_status||'unknown').toLowerCase()==='healthy'?'#35e08a':'#d29922'}'>${String(p.injury_status||'unknown').toUpperCase()} (${Math.round(Number(p.injury_confidence||0)*100)}%)</span></div>` +
      (p.injury_score_local!=null ? `<div class='tt-line'><span>Localized Wound</span><span class='tt-value'>${(Number(p.injury_score_local)*100).toFixed(0)}%</span></div>` : ``) +
      ((p.pose_metrics||{}).lying!=null ? `<div class='tt-line'><span>Pose Lying</span><span class='tt-value'>${(Number((p.pose_metrics||{}).lying)*100).toFixed(0)}%</span></div>` : ``) +
      ((p.injury_adjustments||{}).relation_helper_veto>0 ? `<div class='tt-line'><span>Helper Relation Veto</span><span class='tt-value'>-${(Number((p.injury_adjustments||{}).relation_helper_veto)*100).toFixed(0)}%</span></div>` : ``) +
      `<div class='tt-line'><span>Heart Rate</span><span class='tt-value'>${Number((p.telemetry||{}).heart_rate || 0).toFixed(0)} bpm</span></div>` +
      `<div class='tt-line'><span>SpO₂</span><span class='tt-value'>${Number((p.telemetry||{}).spo2 || 0).toFixed(0)}%</span></div>` +
      `<div class='tt-line'><span>HRV</span><span class='tt-value'>${Number((p.telemetry||{}).hrv_ms || 0).toFixed(0)} ms</span></div>` +
      `<div class='tt-line'><span>PPG Quality</span><span class='tt-value'>${Math.round(Number((p.telemetry||{}).ppg_quality || 0) * 100)}%</span></div>` +
      `<div class='tt-line'><span>Detection</span><span class='tt-value'>${status}</span></div>` +
      `<div class='tt-action'>Recommended Action:<br>${action}</div>`;
    tt.style.display = 'block';
    positionTooltip(evt);
  }

  function positionTooltip(evt) {
    const tt = document.getElementById('map-tooltip');
    if (!tt || tt.style.display === 'none') return;
    const m = 14;
    let left = evt.clientX + m;
    let top = evt.clientY + m;
    const w = tt.offsetWidth || 200;
    const h = tt.offsetHeight || 130;
    if (left + w > window.innerWidth - 8) left = evt.clientX - w - m;
    if (top + h > window.innerHeight - 8) top = evt.clientY - h - m;
    tt.style.left = left + 'px';
    tt.style.top = top + 'px';
  }

  function hideMapTooltip() {
    const tt = document.getElementById('map-tooltip');
    if (tt) tt.style.display = 'none';
  }

  // ===== ZOOM / PAN =====
  function handleWheelZoom(evt) {
    evt.preventDefault();
    const svg = document.getElementById('tactical-map-svg');
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const mx = ((evt.clientX - rect.left) / rect.width) * mapViewBox.w + mapViewBox.x;
    const my = ((evt.clientY - rect.top) / rect.height) * mapViewBox.h + mapViewBox.y;
    const factor = evt.deltaY > 0 ? 1.14 : 0.88;
    const nw = Math.max(100, Math.min(1000, mapViewBox.w * factor));
    const nh = Math.max(100, Math.min(1000, mapViewBox.h * factor));
    const nx = Math.max(0, Math.min(1000 - nw, mx - (mx - mapViewBox.x) * (nw / mapViewBox.w)));
    const ny = Math.max(0, Math.min(1000 - nh, my - (my - mapViewBox.y) * (nh / mapViewBox.h)));
    setMapViewBox(nx, ny, nw, nh);
  }

  function handlePanStart(evt) {
    if (evt.target && evt.target.closest && (
      evt.target.closest('#map-controls') ||
      evt.target.closest('#tactical-hud') ||
      evt.target.closest('#map-soldier-card') ||
      evt.target.closest('.soldier-marker')
    )) return;
    if (evt.button !== undefined && evt.button !== 0 && evt.pointerType !== 'touch') return;
    isPanning = true;
    panStart = { x: evt.clientX, y: evt.clientY, vb: { x: mapViewBox.x, y: mapViewBox.y, w: mapViewBox.w, h: mapViewBox.h } };
    try { evt.currentTarget.setPointerCapture(evt.pointerId); } catch(ex) {}
  }

  function handlePanMove(evt) {
    if (!isPanning || !panStart) return;
    const svg = document.getElementById('tactical-map-svg');
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const sx = panStart.vb.w / rect.width;
    const sy = panStart.vb.h / rect.height;
    const dx = (evt.clientX - panStart.x) * sx;
    const dy = (evt.clientY - panStart.y) * sy;
    setMapViewBox(
      Math.max(0, Math.min(1000 - panStart.vb.w, panStart.vb.x - dx)),
      Math.max(0, Math.min(1000 - panStart.vb.h, panStart.vb.y - dy)),
      panStart.vb.w, panStart.vb.h
    );
  }

  function handlePanEnd() { isPanning = false; panStart = null; }

  function tacticalFallbackPoint(index, mapObjects) {
    const uav = mapObjects.uav || { x: 500, y: 150 };
    const squads = Array.isArray(mapObjects.squads) ? mapObjects.squads : [];
    const anchors = squads.length ? [uav, ...squads] : [uav];
    const anchor = anchors[index % anchors.length];
    const jitterX = Math.sin((index + 1) * 12.9898) * 70;
    const jitterY = Math.cos((index + 1) * 78.233) * 75;
    return {
      x: Math.max(20, Math.min(980, Number(anchor.x) + jitterX)),
      y: Math.max(20, Math.min(980, Number(anchor.y) + jitterY))
    };
  }

  // ===== LOAD TACTICAL MAP =====
  async function loadTactical() {
    const svg = document.getElementById('tactical-map-svg');
    if (!svg) return;
    svg.innerHTML = '';
    svg.setAttribute('viewBox', '0 0 1000 1000');
    mapViewBox = { x: 0, y: 0, w: 1000, h: 1000 };
    focusedSoldierIndex = -1;
    hideMapTooltip();

    // Ensure tooltip div exists in body
    if (!document.getElementById('map-tooltip')) {
      const tt = document.createElement('div');
      tt.id = 'map-tooltip';
      document.body.appendChild(tt);
    }

    const layers = {
      background: svgEl('g', { id: 'map-layer-background' }),
      zones:      svgEl('g', { id: 'map-layer-zones' }),
      routes:     svgEl('g', { id: 'map-layer-routes' }),
      assets:     svgEl('g', { id: 'map-layer-assets' }),
      soldiers:   svgEl('g', { id: 'map-layer-soldiers' }),
      labels:     svgEl('g', { id: 'map-layer-labels' }),
      effects:    svgEl('g', { id: 'map-layer-effects' })
    };
    Object.values(layers).forEach(l => svg.appendChild(l));

    drawCinematicBackground(svg, layers);

    // Wire up zoom/pan (remove first to avoid duplicates on reload)
    svg.removeEventListener('wheel', handleWheelZoom);
    svg.removeEventListener('pointerdown', handlePanStart);
    svg.removeEventListener('pointermove', handlePanMove);
    svg.removeEventListener('pointerup', handlePanEnd);
    svg.removeEventListener('pointerleave', handlePanEnd);
    svg.addEventListener('wheel', handleWheelZoom, { passive: false });
    svg.addEventListener('pointerdown', handlePanStart);
    svg.addEventListener('pointermove', handlePanMove);
    svg.addEventListener('pointerup', handlePanEnd);
    svg.addEventListener('pointerleave', handlePanEnd);

    // Load map objects from server (single source of truth)
    const mapObjects = await fetchJson('api/map_objects', {});
    (mapObjects.risk_zones || []).forEach(z => drawRiskZone(layers.zones, z.x, z.y, z.radius, z.level));
    if (mapObjects.uav) drawStaticPoint(layers.assets, mapObjects.uav.x, mapObjects.uav.y, mapObjects.uav.label, 'uav');
    (mapObjects.evac_zones || []).forEach(e => drawStaticPoint(layers.assets, e.x, e.y, e.label, 'evac'));
    (mapObjects.relays || []).forEach(r => drawStaticPoint(layers.assets, r.x, r.y, r.label, 'relay'));
    (mapObjects.squads || []).forEach(s => drawStaticPoint(layers.assets, s.x, s.y, s.label, 'squad'));

    let points = normalizeFusedPayload(await fetchJson('api/fused', []));
    if (!points.length) points = await fetchJson('api/risk_ranking', []);
    tacticalPoints = points.map((p, i) => {
      if (p.x_map != null && p.y_map != null) return p;
      const fb = tacticalFallbackPoint(i, mapObjects);
      return { ...p, x_map: Number(fb.x.toFixed(1)), y_map: Number(fb.y.toFixed(1)) };
    });

    tacticalPoints.forEach((p, i) => {
      drawDetectionPoint(layers.soldiers, Number(p.x_map), Number(p.y_map), itemId(p, i), priorityForItem(p), i);
    });

    if (selectedSoldierId) {
      focusedSoldierIndex = tacticalPoints.findIndex((p, i) => itemId(p, i) === String(selectedSoldierId));
    }
    renderSoldierList();
    updateSelectedSoldierVisuals();
    updateTacticalHud();
    renderSelectedSoldierPanel();

    const actionsList = document.getElementById('recommended-actions-list');
    const sorted = [...tacticalPoints].sort((a, b) => itemScore(b) - itemScore(a));
    if (actionsList) {
      actionsList.innerHTML = sorted.slice(0, 4).map((p, i) => {
        const pr = priorityForItem(p);
        const action = pr === 'critical' ? 'Immediate triage review - highest demo priority'
          : pr === 'high' ? 'Expedited triage \u2014 assess injury severity'
          : pr === 'medium' ? 'Monitor closely \u2014 check for changes'
          : 'Stable \u2014 low evacuation priority';
        return `<li><strong>${itemId(p, i)}</strong> \u2014 ${action} (risk ${itemScore(p).toFixed(2)})</li>`;
      }).join('') || '<li>No fused or risk ranking data yet.</li>';
    }

    const counts = { critical: 0, high: 0, medium: 0, low: 0 };
    tacticalPoints.forEach(p => {
      const pr = priorityForItem(p);
      const key = (pr === 'urgent' || pr === 'high') ? 'high' : (counts[pr] !== undefined ? pr : 'low');
      counts[key] += 1;
    });
    const riskCards = document.getElementById('risk-summary-cards');
    if (riskCards) {
      riskCards.innerHTML = ['critical', 'high', 'medium', 'low'].map(key =>
        `<div class='risk-summary-card'><div class='label'>${key}</div><div class='value' style='color:${priorityColor(key)}'>${counts[key]}</div></div>`
      ).join('');
    }
  }

  document.getElementById('prev-soldier-btn')?.addEventListener('click', () => {
    if (!tacticalPoints.length) return;
    focusSoldier(focusedSoldierIndex <= 0 ? tacticalPoints.length - 1 : focusedSoldierIndex - 1);
  });

  document.getElementById('next-soldier-btn')?.addEventListener('click', () => {
    if (!tacticalPoints.length) return;
    focusSoldier((focusedSoldierIndex + 1) % tacticalPoints.length);
  });

  document.getElementById('tactical-map-details')?.addEventListener('toggle', function () {
    if (this.open && !tacticalLoaded) {
      tacticalLoaded = true;
      loadTactical();
    }
  });

  function togglePresentationMode() {
    presentationMode = !presentationMode;
    document.body.classList.toggle("presentation-mode", presentationMode);
    const btn = document.getElementById("presentation-toggle");
    if (btn) btn.textContent = presentationMode ? "Exit Presentation" : "Presentation Mode";
    setActiveView("cv");
  }

  function toggleConsoleLog() {
    const logPanel = document.getElementById("log-panel");
    if (!logPanel) return;
    logPanel.style.display = logPanel.style.display === "none" ? "" : "none";
  }

  window.togglePresentationMode = togglePresentationMode;
  window.toggleConsoleLog = toggleConsoleLog;

  function updateThresholds() {
    CONFIRMED_MIN = parseInt(document.getElementById("conf-confirmed").value) / 100;
    CANDIDATE_MIN = parseInt(document.getElementById("conf-candidate").value) / 100;
    document.getElementById("val-confirmed").textContent = CONFIRMED_MIN.toFixed(2);
    document.getElementById("val-candidate").textContent = CANDIDATE_MIN.toFixed(2);
  }

  function log(msg, type="") {
    const p = document.getElementById("log-panel");
    const d = document.createElement("div");
    d.className = "log-line " + type;
    d.textContent = `[${new Date().toTimeString().slice(0,8)}] ${msg}`;
    p.appendChild(d);
    p.scrollTop = p.scrollHeight;
  }

  function setStatus(msg, type="") {
    const b = document.getElementById("status-bar");
    b.className = type;
    b.innerHTML = type === "loading" ? `<div class="spinner"></div>${msg}` : msg;
  }

  function setBenchmarkStatus(text, type="warn") {
    const badge = document.getElementById("benchmark-status");
    badge.textContent = "CUDA benchmark: " + text;
    badge.className = "badge " + (type === "ok" ? "" : "warn");
  }

  async function saveSelectedImage(file) {
    if (!file) {
      throw new Error("No file selected");
    }

    const formData = new FormData();
    formData.append("image", file, file.name || "uploaded_image.jpg");

    const response = await fetch(apiUrl("upload_image_only"), {
      method: "POST",
      body: formData
    });

    let data = null;
    const text = await response.text();

    try {
      data = text ? JSON.parse(text) : {};
    } catch (err) {
      throw new Error(`Upload returned non-JSON response: ${text.slice(0, 200)}`);
    }

    if (!response.ok || !data.ok) {
      throw new Error(data.error || `Upload failed with HTTP ${response.status}`);
    }

    if (!data.stored_path) {
      throw new Error("Upload succeeded but stored_path is missing");
    }

    return data;
  }

  window.handleFile = function(e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;

    const uploadToken = ++activeUploadToken;
    selectedFile = file;
    imgElement = null;

    const runBtn = document.getElementById("run-btn");
    if (runBtn) runBtn.disabled = true;

    const fileNameEl = document.getElementById("selected-file-name");
    if (fileNameEl) {
      fileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    }

    setStatus("Image selected. Loading preview...", "loading");
    log(`Image selected: ${file.name}`, "info");

    const url = URL.createObjectURL(file);
    const img = new Image();

    img.onload = async () => {
      try {
        if (uploadToken !== activeUploadToken) return;

        imgElement = img;

        const canvas = document.getElementById("result-canvas");
        const previewWrap = document.getElementById("preview-wrap");

        if (canvas) {
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;

          const ctx = canvas.getContext("2d");
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0);

          canvas.style.display = "block";
        }

        const placeholder = document.querySelector("#preview-wrap .placeholder");
        if (placeholder) placeholder.style.display = "none";

        setStatus("Saving image to backend...", "loading");
        log("Uploading image to backend...", "info");

        const saved = await saveSelectedImage(file);

        if (uploadToken !== activeUploadToken) return;

        log(`Image saved: ${saved.stored_path}`, "info");
        log(`Image dimensions: ${saved.width}x${saved.height}`, "info");

        // Optional verification round-trip.
        try {
          const verifyRes = await fetch(apiUrl("api/last_uploaded_image"));
          const verify = await verifyRes.json();

          if (!verifyRes.ok || !verify.exists || !verify.size_bytes_current) {
            throw new Error(verify.error || "Saved image verification failed");
          }

          log(`Verified saved image: ${verify.size_bytes_current} bytes`, "info");
        } catch (verifyErr) {
          log(`Upload verification warning: ${verifyErr.message}`, "warn");
        }

        if (runBtn) runBtn.disabled = false;

        setStatus("Image saved. Ready for detection.", "ok");

        // Do not auto-run. The user can verify the selected mode and then click Run Detection.
        log("Image ready. Select a mode and click Run Detection.", "info");

      } catch (err) {
        if (uploadToken !== activeUploadToken) return;

        selectedFile = null;
        imgElement = null;

        if (runBtn) runBtn.disabled = true;

        setStatus("Could not save image: " + err.message, "error");
        log("Upload failed: " + err.message, "error");
      } finally {
        URL.revokeObjectURL(url);
      }
    };

    img.onerror = () => {
      if (uploadToken !== activeUploadToken) return;

      selectedFile = null;
      imgElement = null;

      if (runBtn) runBtn.disabled = true;

      setStatus("Could not read selected image.", "error");
      log("Image preview load failed.", "error");

      URL.revokeObjectURL(url);
    };

    img.src = url;
  };

  function priorityColor(p) {
    const key = String(p || "").toLowerCase();
    return {
      critical: "#ff3b5c",
      high: "#ff9d3f",
      urgent: "#ff9d3f",
      medium: "#ffd23f",
      low: "#35e08a",
      stable: "#35e08a"
    }[key] || "#9fb3cc";
  }

  // --- Browser Logic ---
  const SUPPORTED_BROWSER_MODELS = new Set([
    "Xenova/yolos-tiny",
    "Xenova/detr-resnet-50"
  ]);

  function isPersonLabel(label) {
    const value = String(label || "").toLowerCase();
    return value === "person" || value.includes("person") || value === "human";
  }

  async function runBrowserTiledDetection(imgEl, det, isTiled, modelId) {
    const started = performance.now();
    const raw = [];
    const originalWidth = imgEl.naturalWidth;
    const originalHeight = imgEl.naturalHeight;

    const runCanvas = async (canvas, transform, sourceName) => {
      const result = await det(canvas.toDataURL("image/jpeg", 0.88), { threshold: 0.03 });
      result.forEach(item => {
        const box = item.box || {};
        raw.push({
          classname: String(item.label || "unknown").toLowerCase(),
          confidence: Number(item.score || 0),
          bbox: [
            Number(box.xmin || 0) * transform.scaleX + transform.offsetX,
            Number(box.ymin || 0) * transform.scaleY + transform.offsetY,
            Number(box.xmax || 0) * transform.scaleX + transform.offsetX,
            Number(box.ymax || 0) * transform.scaleY + transform.offsetY
          ],
          source: sourceName
        });
      });
    };

    // First pass on a resized copy. The browser model already resizes internally,
    // but limiting the source greatly reduces image encoding and preprocessing time.
    const maxFullDimension = modelId.includes("yolos") ? 1152 : 1280;
    const fullScale = Math.min(1, maxFullDimension / Math.max(originalWidth, originalHeight));
    const fullCanvas = document.createElement("canvas");
    fullCanvas.width = Math.max(1, Math.round(originalWidth * fullScale));
    fullCanvas.height = Math.max(1, Math.round(originalHeight * fullScale));
    fullCanvas.getContext("2d").drawImage(imgEl, 0, 0, fullCanvas.width, fullCanvas.height);
    await runCanvas(fullCanvas, {
      scaleX: originalWidth / fullCanvas.width,
      scaleY: originalHeight / fullCanvas.height,
      offsetX: 0,
      offsetY: 0
    }, "browser_full_resized");

    const fullPersonCount = raw.filter(item =>
      isPersonLabel(item.classname) && item.confidence >= CANDIDATE_MIN
    ).length;

    // Adaptive fallback only when the full-frame pass appears weak.
    if (isTiled && fullPersonCount < 3 && originalWidth >= 640 && originalHeight >= 640) {
      const aspect = originalWidth / originalHeight;
      const columns = aspect > 1.35 ? 3 : 2;
      const rows = aspect < 0.74 ? 3 : 2;
      const overlap = 0.14;
      const tileWidth = Math.min(
        originalWidth,
        Math.ceil(originalWidth / Math.max(1, columns - overlap * (columns - 1)))
      );
      const tileHeight = Math.min(
        originalHeight,
        Math.ceil(originalHeight / Math.max(1, rows - overlap * (rows - 1)))
      );
      const xPositions = columns === 1
        ? [0]
        : Array.from({ length: columns }, (_, i) => Math.round(i * (originalWidth - tileWidth) / (columns - 1)));
      const yPositions = rows === 1
        ? [0]
        : Array.from({ length: rows }, (_, i) => Math.round(i * (originalHeight - tileHeight) / (rows - 1)));
      const tiles = [];
      yPositions.forEach(y => xPositions.forEach(x => tiles.push({ x, y })));

      for (let index = 0; index < Math.min(6, tiles.length); index += 1) {
        const { x, y } = tiles[index];
        const tw = Math.min(tileWidth, originalWidth - x);
        const th = Math.min(tileHeight, originalHeight - y);
        const tileScale = Math.min(1, 960 / Math.max(tw, th));
        const tileCanvas = document.createElement("canvas");
        tileCanvas.width = Math.max(1, Math.round(tw * tileScale));
        tileCanvas.height = Math.max(1, Math.round(th * tileScale));
        tileCanvas.getContext("2d").drawImage(
          imgEl,
          x, y, tw, th,
          0, 0, tileCanvas.width, tileCanvas.height
        );
        setStatus(`Adaptive browser tile ${index + 1}/${Math.min(6, tiles.length)}...`, "loading");
        await runCanvas(tileCanvas, {
          scaleX: tw / tileCanvas.width,
          scaleY: th / tileCanvas.height,
          offsetX: x,
          offsetY: y
        }, "browser_adaptive_tile");
      }
    }

    log(`Browser inference completed in ${Math.round(performance.now() - started)} ms`, "info");
    return raw;
  }

  function applyPolicy(raw) {
    const fw = imgElement.naturalWidth || 1920;
    const fh = imgElement.naturalHeight || 1080;
    
    const dets = raw.map((r, i) => {
      const [x1, y1, x2, y2] = r.bbox;
      const rx1 = Math.max(0, Math.round(x1));
      const ry1 = Math.max(0, Math.round(y1));
      const rx2 = Math.min(fw, Math.round(x2));
      const ry2 = Math.min(fh, Math.round(y2));
      
      const w = rx2 - rx1;
      const h = ry2 - ry1;
      const aspect = w / Math.max(h, 1);
      const relArea = (w * h) / (fw * fh);
      const conf = r.confidence;
      
      let status, reason, reviewRequired = false;
      
      if (conf >= CONFIRMED_MIN) {
        status = "confirmed";
        reason = "high_conf_valid_geometry";
      } else if (conf >= CANDIDATE_MIN) {
        if (false) /* Disabled aspect ratio filter */ {
          status = "rejected_shadow_candidate";
          reason = "extreme_aspect_ratio";
        } else {
          status = "candidate";
          reason = "low_conf_valid_geometry";
          reviewRequired = true;
        }
      } else {
        status = "rejected_low_confidence";
        reason = "below_candidate_threshold";
      }
      
      return {
        id: "det_" + String(i + 1).padStart(3, '0'),
        classname: r.classname || r.class,
        confidence: conf,
        bbox: [rx1, ry1, rx2, ry2],
        status: status,
        reason: reason,
        review_required: reviewRequired,
        aspect_width_over_height: aspect.toFixed(3),
        relative_area: relArea.toFixed(6),
        source: r.source || "unknown"
      };
    });

    dets.sort((a,b) => b.confidence - a.confidence);
    
    const kept = [];
    dets.forEach(d => {
      let dup = false;
      for (const kd of kept) {
        const [ax1,ay1,ax2,ay2] = d.bbox;
        const [bx1,by1,bx2,by2] = kd.bbox;
        const ix1=Math.max(ax1,bx1), iy1=Math.max(ay1,by1);
        const ix2=Math.min(ax2,bx2), iy2=Math.min(ay2,by2);
        const inter = Math.max(0, ix2-ix1) * Math.max(0, iy2-iy1);
        const iou = inter / Math.max(1, (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter);
        if (iou > 0.65) {
          dup = true;
          break;
        }
      }
      if (!dup) kept.push(d);
    });
    
    return kept;
  }

  function hideAlerts() {}
  function showAlert() {}

  function renderDetectionsUI(dets) {
    const confirmed = dets.filter(d => d.status === "confirmed" || d.detection_status === "confirmed");
    const candidates = dets.filter(d => d.status === "candidate" || d.detection_status === "candidate");
    const rejected = dets.filter(d => d.status && d.status.startsWith("rejected"));
    
    document.getElementById("cnt-confirmed").textContent = confirmed.length;
    document.getElementById("cnt-candidate").textContent = candidates.length;
    document.getElementById("cnt-rejected").textContent = rejected.length;
    
    const box = document.getElementById("fusion-box");
    if (confirmed.length > 0) {
      box.style.cssText = "padding:12px;border-radius:8px;font-size:.85rem;border:1px solid #238636;color:#3fb950;background:#0c1a10;";
      box.textContent = `${confirmed.length} confirmed targets - Tactical Fusion active`;
    } else if (candidates.length > 0) {
      box.style.cssText = "padding:12px;border-radius:8px;font-size:.85rem;border:1px solid #9e6a03;color:#d29922;background:#1a1508;";
      box.textContent = `CANDIDATES REQUIRE REVIEW - CUDA risk ranking fallback active`;
    } else {
      box.style.cssText = "padding:12px;border-radius:8px;font-size:.85rem;border:1px solid var(--border);color:var(--muted);background:#0d1117;";
      box.textContent = `No valid targets - CUDA risk ranking active`;
    }
    
    drawBoxes(dets);
    renderList(dets);
  }

  function drawBoxes(dets) {
    const canvas = document.getElementById("result-canvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    if (imgElement) {
      ctx.drawImage(imgElement, 0, 0);
    }
    
    const lw = Math.max(2, canvas.width * 0.003);
    const fs = Math.max(13, canvas.width * 0.015);
    
    dets.forEach(det => {
      const injury = String(det.injury_status || "unknown").toLowerCase();
      if (injury === "wounded") {
        ctx.strokeStyle = "#ff3b5c";
      } else if (injury === "healthy") {
        ctx.strokeStyle = "#35e08a";
      } else if (det.status === "candidate" || det.detection_status === "candidate") {
        ctx.strokeStyle = "#d29922";
      } else if (det.status === "confirmed" || det.detection_status === "confirmed") {
        ctx.strokeStyle = "#58a6ff";
      } else {
        return;
      }
      
      const [x1, y1, x2, y2] = det.bbox;
      ctx.lineWidth = lw;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      
      const injuryPct = Math.round(Number(det.injury_confidence || 0) * 100);
      const injuryText = injury === "wounded" ? `WOUNDED ${injuryPct}%` : injury === "healthy" ? `OK ${injuryPct}%` : "UNKNOWN";
      const baseId = det.id ? det.id : `${Math.round(det.confidence * 100)}%`;
      const label = `${baseId}  ${injuryText}`;
      ctx.font = `bold ${fs}px Consolas,monospace`;
      const tw = ctx.measureText(label).width;
      
      ctx.fillStyle = ctx.strokeStyle;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x1, Math.max(0, y1 - fs - 6), tw + 10, fs + 6);
      
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#000";
      ctx.fillText(label, x1 + 5, Math.max(fs, y1 - 3));
    });
    
    document.getElementById("preview-label").textContent = "Detection Result";
  }

  function renderList(dets) {
    const list = document.getElementById("det-list");
    list.innerHTML = "";
    document.getElementById("det-placeholder").style.display = "none";
    
    const visible = dets.filter(d => 
      d.status === "confirmed" || d.status === "candidate" || 
      d.detection_status === "confirmed" || d.detection_status === "candidate"
    );
    
    if (!visible.length) {
      list.innerHTML = `<div style="color:var(--muted);font-size:.8rem;padding:6px 0;">No visible detections.</div>`;
      return;
    }
    
    visible.forEach(det => {
      const status = det.status || det.detection_status;
      const injury = String(det.injury_status || "unknown").toLowerCase();
      const color = injury === "wounded" ? "#ff3b5c" : injury === "healthy" ? "#35e08a" : (status === "confirmed" ? "#58a6ff" : "#d29922");
      const pct = Math.min(100, Math.round(det.confidence * 100));
      const injuryPct = Math.round(Number(det.injury_confidence || 0) * 100);
      const injuryLabel = injury === "wounded" ? `WOUNDED ${injuryPct}%` : injury === "healthy" ? `OK ${injuryPct}%` : "UNKNOWN";
      
      const row = document.createElement("div");
      row.className = `det-row ${status}`;
      
      row.innerHTML = `
        <div class="det-top">
          <span class="status-pill ${status}">${status}</span>
          <span style="font-weight:700;color:${color}">${pct}%</span>
          <div class="conf-bar-wrap"><div class="conf-bar" style="width:${pct}%; background:${color}"></div></div>
          <span style="font-size:.78rem;color:${color};font-weight:800">${injuryLabel}</span>
          <span style="font-size:.78rem;color:var(--muted)">${det.classname || det.class || "person"}</span>
        </div>
        <div class="det-meta">
          ${det.reason || "Server Inference"}
          ${det.review_required ? " \u2022 Review required" : ""}
        </div>
      `;
      list.appendChild(row);
    });
  }

  function renderTelemetryTable(fused) {
    const body = document.getElementById("telemetry-body");
    if (!body) return;
    body.innerHTML = "";
    if (!fused || !fused.length) {
      body.innerHTML = `<tr><td colspan="5" style="color:var(--muted);text-align:center;">No telemetry</td></tr>`;
      return;
    }
    fused.forEach((f) => {
      const t = f.telemetry || {};
      const tr = document.createElement("tr");
      const ppgPct = Math.round(Number(t.ppg_quality || 0) * 100);
      tr.innerHTML =
        `<td>${f.id || "-"}</td>` +
        `<td>${Number(t.heart_rate || 0).toFixed(0)}</td>` +
        `<td>${Number(t.spo2 || 0).toFixed(0)}%</td>` +
        `<td>${Number(t.hrv_ms || 0).toFixed(0)} ms</td>` +
        `<td>${ppgPct}% Q</td>`;
      body.appendChild(tr);
    });
  }

  function renderWoundedQuickList(items) {
    const list = document.getElementById('wounded-quick-list');
    if (!list) return;
    const wounded = (items || []).filter(p => String(p.injury_status || '').toLowerCase() === 'wounded');
    if (!wounded.length) {
      list.innerHTML = `<div class="wounded-empty">No wounded entities detected in the current frame.</div>`;
      return;
    }
    list.innerHTML = wounded.map((p, idx) => {
      const sourceIndex = (items || []).indexOf(p);
      const id = itemId(p, sourceIndex >= 0 ? sourceIndex : idx);
      const t = p.telemetry || {};
      const pr = priorityForItem(p);
      const injuryPct = Math.round(Number(p.injury_confidence || 0) * 100);
      const active = selectedSoldierId === id ? ' active' : '';
      return `<div class="wounded-quick-card${active}" data-soldier-id="${id}" onclick="openSoldierDetailsById('${id}')">
        <div><div class="wq-id">${id}</div><div class="wq-status">WOUNDED ${injuryPct}%</div></div>
        <div class="wq-meta">HR ${Number(t.heart_rate || 0).toFixed(0)} bpm • SpO₂ ${Number(t.spo2 || 0).toFixed(0)}%<br>Risk ${itemScore(p).toFixed(3)}</div>
        <div class="wq-priority" style="color:${priorityColor(pr)}">${pr}</div>
      </div>`;
    }).join('');
  }

  async function ensureMapSelectionById(id, focus) {
    const details = document.getElementById('tactical-map-details');
    if (!tacticalLoaded) {
      tacticalLoaded = true;
      await loadTactical();
    }
    if (details && !details.open) details.open = true;
    const target = String(id || '');
    const idx = tacticalPoints.findIndex((p, i) => itemId(p, i) === target);
    if (idx < 0) return false;
    focusedSoldierIndex = idx;
    updateSelectedSoldierVisuals();
    updateTacticalHud();
    highlightPriorityRow(idx);
    updateSoldierNavIndex();
    document.querySelectorAll('.soldier-list-item').forEach(el => {
      el.classList.toggle('active', Number(el.dataset.index) === idx);
    });
    if (focus !== false) {
      const p = tacticalPoints[idx];
      if (p && p.x_map != null && p.y_map != null) focusMapOnPoint(Number(p.x_map), Number(p.y_map), 260);
    }
    const mapStatus = document.getElementById('detail-map-link-status');
    if (mapStatus) mapStatus.textContent = `${target} is highlighted on the tactical map.`;
    return true;
  }

  async function openSoldierDetailsById(id) {
    selectedSoldierId = String(id || '');
    renderWoundedQuickList(latestFusedItems);
    renderSelectedSoldierPanel();
    const panel = document.getElementById('selected-soldier-panel-wrap');
    if (panel) panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    await ensureMapSelectionById(selectedSoldierId, false);
  }
  window.openSoldierDetailsById = openSoldierDetailsById;

  async function locateSelectedOnMap() {
    if (!selectedSoldierId) return;
    await ensureMapSelectionById(selectedSoldierId, true);
    const details = document.getElementById('tactical-map-details');
    if (details) details.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
  window.locateSelectedOnMap = locateSelectedOnMap;

  function selectSoldierById(id, opts) {
    selectedSoldierId = String(id || '');
    renderWoundedQuickList(latestFusedItems);
    renderSelectedSoldierPanel();
    const target = String(id || '');
    const idx = tacticalPoints.findIndex((p, i) => itemId(p, i) === target);
    if (idx >= 0) selectSoldier(idx, opts || { focus: true });
  }
  window.selectSoldierById = selectSoldierById;

  function updateCasualtyTable(fused) {
    const tbody = document.getElementById('soldier-body');
    tbody.innerHTML = '';
    if (!fused || !fused.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);text-align:center;">No data</td></tr>`;
      latestFusedItems = [];
      const ql = document.getElementById('wounded-quick-list');
      if (ql) ql.innerHTML = `<div class="wounded-empty">Wounded entities will appear after detection.</div>`;
      renderTelemetryTable([]);
      renderSelectedSoldierPanel();
      return;
    }
    latestFusedItems = fused.map(x => ({ ...x }));
    pushTelemetryHistory(fused);
    renderWoundedQuickList(fused);
    fused.forEach((f, idx) => {
      const t = f.telemetry || {};
      const tr = document.createElement('tr');
      tr.dataset.soldierIndex = idx;
      tr.style.cursor = 'pointer';
      tr.title = 'Click to open soldier medical details';
      tr.onclick = function() { openSoldierDetailsById(f.id); };
      const injury = String(f.injury_status || "unknown").toLowerCase();
      const injuryColor = injury === "wounded" ? "#ff3b5c" : injury === "healthy" ? "#35e08a" : "#d29922";
      const injuryText = injury === "wounded" ? "WOUNDED" : injury === "healthy" ? "OK" : "UNKNOWN";
      tr.innerHTML =
        `<td><strong>${f.id}</strong></td>` +
        `<td><strong style='color:${injuryColor}'>${injuryText}</strong></td>` +
        `<td>${Number(t.heart_rate || 0).toFixed(0)}</td>` +
        `<td>${Number(t.spo2 || 0).toFixed(0)}%</td>` +
        `<td><span style='color:${priorityColor(f.priority)};'>${f.priority}</span></td>` +
        `<td>${Number(f.cuda_risk_score || 0).toFixed(3)}</td>`;
      tbody.appendChild(tr);
    });
    renderTelemetryTable(fused);
    renderSelectedSoldierPanel();
  }

  window.runDetectionFlow = function() {
    const mode = document.getElementById("mode-select").value;
    if (mode === "browser_local") {
      runBrowserAndFuse();
    } else {
      runServerAccuracyAndFuse();
    }
  };

  async function runBrowserAndFuse() {
    if (!selectedFile || !imgElement) return;
    updateThresholds();
    const isTiled = document.getElementById("tiled-mode").checked;
    const modelSelect = document.getElementById("model-select");
    let modelId = modelSelect.value;
    if (!SUPPORTED_BROWSER_MODELS.has(modelId)) {
      modelId = "Xenova/yolos-tiny";
      modelSelect.value = modelId;
      log("Unsupported browser model was replaced with YOLOS-Tiny.", "warn");
    }
    
    document.getElementById("run-btn").disabled = true;
    setStatus("Running Browser Local Detection...", "loading");
    log(`Browser CV: ${modelId} | tiled=${isTiled}`, "info");
    
    try {
      if (!window.transformersPipeline) throw new Error("Transformers.js not loaded.");
      if (!detector || window.BROWSER_MODEL_ID !== modelId) {
        setStatus("Loading browser model: " + modelId + "...", "loading");
        try {
          detector = await window.transformersPipeline("object-detection", modelId);
          window.BROWSER_MODEL_ID = modelId;
        } catch (modelError) {
          if (modelId !== "Xenova/yolos-tiny") {
            log(`Model load failed (${modelError.message}). Falling back to YOLOS-Tiny.`, "warn");
            modelId = "Xenova/yolos-tiny";
            modelSelect.value = modelId;
            detector = await window.transformersPipeline("object-detection", modelId);
            window.BROWSER_MODEL_ID = modelId;
          } else {
            throw modelError;
          }
        }
      }
      
      setStatus("Running resized full-frame inference...", "loading");
      const raw = await runBrowserTiledDetection(imgElement, detector, isTiled, modelId);
      log(`Raw boxes: ${raw.length}`, "info");
      
      const dets = applyPolicy(raw);
      const toSend = dets.filter(d => d.status === "confirmed" || d.status === "candidate");
      
      renderDetectionsUI(dets);
      
      if (toSend.length < 4) {
        log("Browser missed detections. Try Server Accuracy.", "warn");
      }
      
      setStatus("Fusing with CUDA...", "loading");
      const payload = {
        detections: toSend,
        image: { filename: selectedFile.name, width: imgElement.naturalWidth, height: imgElement.naturalHeight },
        browser_model: window.BROWSER_MODEL_ID,
        confirmed_min: CONFIRMED_MIN,
        candidate_min: CANDIDATE_MIN,
        expected_count: 5,
        telemetry_source: document.getElementById("telemetry-source-select").value
      };
      
      const formData = new FormData();
      formData.append("image", selectedFile, selectedFile.name);
      formData.append("payload", JSON.stringify(payload));
      
      const res = await fetch(apiUrl("fuse_browser_detections"), { method: "POST", body: formData });
      const data = await res.json();
      
      if (!res.ok) throw new Error(data.error || "Fusion server error");
      
      updateCasualtyTable(data.detections);
      
      const serverDets = data.detections.map(d => ({
         ...d, status: d.detection_status, bbox: d.bbox, reason: "Fused Browser Detection"
      }));
      renderDetectionsUI(serverDets);
      await loadMission();
      tacticalLoaded = true;
      await loadTactical();
      
      setStatus("Browser Detection & CUDA Fusion complete.", "ok");
      log(`Fusion complete: ${data.detections.length} targets`, "info");
      
    } catch(err) {
      setStatus("Browser Error: " + err.message, "error");
      log("ERROR: " + err.message, "error");
    } finally {
      document.getElementById("run-btn").disabled = false;
    }
  }

  async function runServerAccuracyAndFuse() {
    if (!selectedFile || !imgElement) return;
    updateThresholds();
    document.getElementById("run-btn").disabled = true;
    const selectedServerModel = document.getElementById("server-model-select").value;
    const selectedDetectionProfile = document.getElementById("detection-profile-select").value;
    setStatus(`Running Python YOLO (${selectedServerModel}, ${selectedDetectionProfile})...`, "loading");
    log(`Python YOLO backend started | model=${selectedServerModel} | profile=${selectedDetectionProfile}`, "info");
    
    try {
      const serverModel = document.getElementById("server-model-select").value;
      const payload = {
        image: { filename: selectedFile.name, width: imgElement.naturalWidth, height: imgElement.naturalHeight },
        confirmed_min: CONFIRMED_MIN,
        candidate_min: CANDIDATE_MIN,
        expected_count: document.getElementById("detection-profile-select").value === "auto" ? null : 5,
        server_model: serverModel,
        detection_profile: document.getElementById("detection-profile-select").value,
        telemetry_source: document.getElementById("telemetry-source-select").value
      };
      
      const formData = new FormData();
      formData.append("image", selectedFile, selectedFile.name);
      formData.append("payload", JSON.stringify(payload));
      
      const res = await fetch(apiUrl("detect_server_accuracy"), { method: "POST", body: formData });
      const data = await res.json();
      
      if (!res.ok) throw new Error(data.error || "Server error");
      
      const dets = data.detections.map(d => ({
        ...d, status: d.detection_status, bbox: d.bbox, reason: "Server YOLO Inference"
      }));
      
      renderDetectionsUI(dets);
      updateCasualtyTable(data.detections);
      await loadMission();
      tacticalLoaded = true;
      await loadTactical();
      
      const yoloMeta = data.metadata && data.metadata.server_yolo ? data.metadata.server_yolo : {};
      const modelName = yoloMeta.model_name || "Ultralytics YOLO";
      const elapsed = yoloMeta.elapsed_ms ? ` in ${Math.round(yoloMeta.elapsed_ms)} ms` : "";
      const tileNote = yoloMeta.adaptive_tiles_used ? " with adaptive tiles" : " full-frame only";
      const sceneNote = yoloMeta.scene_type ? ` | scene=${yoloMeta.scene_type}` : "";
      setStatus(`${modelName} & CUDA Fusion complete.`, "ok");
      log(`${modelName} complete${elapsed}${tileNote}${sceneNote}: ${data.detections.length} targets`, "info");
      
    } catch(err) {
      setStatus("Server Error: " + err.message, "error");
      log("ERROR: " + err.message, "error");
    } finally {
      document.getElementById("run-btn").disabled = false;
    }
  }

  // --- Camera UI ---
  let camStream = null;
  let liveDetectionRunning = false;
  let liveDetectionBusy = false;
  let liveDetectionTimer = null;
  let liveFrameCounter = 0;

  function setLiveCameraStatus(message, ok=false) {
    const el = document.getElementById("cam-live-status");
    if (el) {
      el.textContent = message;
      el.style.color = ok ? "#3fb950" : "#9fb3cc";
    }
  }

  function clearLiveOverlay() {
    const overlay = document.getElementById("cam-live-overlay");
    if (!overlay) return;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function drawLiveDetections(detections, sourceWidth, sourceHeight, meta={}) {
    const video = document.getElementById("cam-video");
    const overlay = document.getElementById("cam-live-overlay");
    const badge = document.getElementById("cam-live-badge");
    if (!video || !overlay) return;

    // Match the actual displayed video rectangle.
    const displayWidth = Math.max(1, Math.round(video.clientWidth));
    const displayHeight = Math.max(1, Math.round(video.clientHeight));
    overlay.width = displayWidth;
    overlay.height = displayHeight;

    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, displayWidth, displayHeight);

    const sx = displayWidth / Math.max(1, sourceWidth);
    const sy = displayHeight / Math.max(1, sourceHeight);

    let visibleCount = 0;

    detections.forEach((det, idx) => {
      const conf = Number(det.confidence || 0);
      if (conf < CANDIDATE_MIN) return;

      const bbox = det.bbox || [];
      if (bbox.length < 4) return;

      visibleCount += 1;
      const [x1, y1, x2, y2] = bbox;
      const X = x1 * sx;
      const Y = y1 * sy;
      const W = (x2 - x1) * sx;
      const H = (y2 - y1) * sy;

      const confirmed = conf >= CONFIRMED_MIN;
      const color = confirmed ? "#3fb950" : "#d29922";
      const label = `PERSON ${Math.round(conf * 100)}%`;

      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, displayWidth * 0.0025);
      ctx.strokeRect(X, Y, W, H);

      ctx.font = `bold ${Math.max(12, displayWidth * 0.013)}px Consolas,monospace`;
      const tw = ctx.measureText(label).width;
      const fontSize = Math.max(12, displayWidth * 0.013);
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.9;
      ctx.fillRect(X, Math.max(0, Y - fontSize - 7), tw + 10, fontSize + 7);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#05070d";
      ctx.fillText(label, X + 5, Math.max(fontSize, Y - 4));
    });

    if (badge) {
      const modelName = meta.model_name || "YOLO";
      const elapsed = Number(meta.elapsed_ms || 0);
      badge.textContent = `LIVE • ${modelName} • ${visibleCount} person${visibleCount === 1 ? "" : "s"}${elapsed ? ` • ${Math.round(elapsed)} ms` : ""}`;
      badge.style.color = "#3fb950";
    }
  }

  async function captureLiveFrameBlob() {
    const video = document.getElementById("cam-video");
    const canvas = document.getElementById("cam-canvas");

    if (!video || !video.videoWidth || !video.videoHeight) {
      throw new Error("Camera frame is not ready yet");
    }

    // Resize before upload to keep Colab/local live latency reasonable.
    const maxDim = 960;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        b => b ? resolve(b) : reject(new Error("Could not encode camera frame")),
        "image/jpeg",
        0.78
      );
    });

    return { blob, width: canvas.width, height: canvas.height };
  }

  async function runOneLiveDetection() {
    if (!liveDetectionRunning || liveDetectionBusy) return;
    liveDetectionBusy = true;

    try {
      updateThresholds();
      const frame = await captureLiveFrameBlob();
      const selected = document.getElementById("server-model-select")?.value || "auto";
      const telemetrySource = document.getElementById("telemetry-source-select")?.value || "demo";

      const payload = {
        server_model: selected,
        confirmed_min: CONFIRMED_MIN,
        candidate_min: CANDIDATE_MIN,
        telemetry_source: telemetrySource,
        expected_count: 1
      };

      const form = new FormData();
      form.append(
        "image",
        new File([frame.blob], `live_frame_${liveFrameCounter++}.jpg`, { type: "image/jpeg" })
      );
      form.append("payload", JSON.stringify(payload));

      const started = performance.now();
      const response = await fetch(apiUrl("detect_live_frame"), {
        method: "POST",
        body: form
      });

      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Live inference failed");

      drawLiveDetections(
        data.detections || [],
        data.frame_width || frame.width,
        data.frame_height || frame.height,
        data.metadata || {}
      );

      const roundTrip = Math.round(performance.now() - started);
      const kept = (data.detections || []).filter(d => Number(d.confidence || 0) >= CANDIDATE_MIN).length;
      setLiveCameraStatus(
        `Live backend: ${kept} visible detection${kept === 1 ? "" : "s"} • round trip ${roundTrip} ms`,
        true
      );
    } catch (err) {
      setLiveCameraStatus("Live detection error: " + err.message);
      log("Live camera error: " + err.message, "error");
    } finally {
      liveDetectionBusy = false;
      if (liveDetectionRunning) {
        // Do not overlap requests. The next frame starts only after the
        // previous inference returns.
        liveDetectionTimer = setTimeout(runOneLiveDetection, 120);
      }
    }
  }

  window.startLiveDetection = function() {
    if (!camStream) {
      setLiveCameraStatus("Open the camera first.");
      return;
    }
    if (liveDetectionRunning) return;

    liveDetectionRunning = true;
    liveDetectionBusy = false;
    const startBtn = document.getElementById("cam-start-live-btn");
    const stopBtn = document.getElementById("cam-stop-live-btn");
    if (startBtn) startBtn.disabled = true;
    if (stopBtn) stopBtn.disabled = false;

    setLiveCameraStatus("Starting live YOLO inference...");
    runOneLiveDetection();
  };

  window.stopLiveDetection = function() {
    liveDetectionRunning = false;
    liveDetectionBusy = false;
    if (liveDetectionTimer) {
      clearTimeout(liveDetectionTimer);
      liveDetectionTimer = null;
    }
    const startBtn = document.getElementById("cam-start-live-btn");
    const stopBtn = document.getElementById("cam-stop-live-btn");
    if (startBtn) startBtn.disabled = false;
    if (stopBtn) stopBtn.disabled = true;
    setLiveCameraStatus("Live detection is stopped.");
  };

  window.openCamera = async function() {
    const modal = document.getElementById("cam-modal");
    const video = document.getElementById("cam-video");
    modal.style.display = "flex";
    clearLiveOverlay();

    const badge = document.getElementById("cam-live-badge");
    if (badge) {
      badge.textContent = "CAMERA READY";
      badge.style.color = "#8b949e";
    }

    try {
      camStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "environment",
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      });
      video.srcObject = camStream;
      await video.play();
      setLiveCameraStatus("Camera ready. Start Live Detection or capture one frame.", true);
    } catch(e) {
      log("Camera error: " + e.message, "error");
      setLiveCameraStatus("Camera error: " + e.message);
      modal.style.display = "none";
    }
  };

  window.closeCamera = function() {
    window.stopLiveDetection();
    if(camStream) {
      camStream.getTracks().forEach(t => t.stop());
      camStream = null;
    }
    clearLiveOverlay();
    document.getElementById("cam-modal").style.display = "none";
  };

  window.capturePhoto = function() {
    const video = document.getElementById("cam-video");
    const canvas = document.getElementById("cam-canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      const file = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
      handleFile({ target: { files: [file] } });
      closeCamera();
    }, "image/jpeg", 0.9);
  };

  window.resetAll = function() {
    activeUploadToken++;
    selectedFile = null; imgElement = null;
    document.getElementById("input-gallery").value = "";
    document.getElementById("selected-file-name").textContent = "No file selected";
    document.getElementById("run-btn").disabled = true;
    
    const canvas = document.getElementById("result-canvas");
    canvas.getContext("2d").clearRect(0,0,canvas.width, canvas.height);
    canvas.style.display = "none";
    document.querySelector("#preview-wrap .placeholder").style.display = "block";
    document.getElementById("preview-label").style.display = "none";
    
    document.getElementById("cnt-confirmed").textContent = "0";
    document.getElementById("cnt-candidate").textContent = "0";
    document.getElementById("cnt-rejected").textContent = "0";
    document.getElementById("det-list").innerHTML = "";
    document.getElementById("det-placeholder").style.display = "block";
    document.getElementById("soldier-body").innerHTML = `<tr><td colspan="6" style="color:var(--muted);text-align:center;">No data</td></tr>`;
    document.getElementById("fusion-box").textContent = "Awaiting detection results";
    document.getElementById("fusion-box").style.cssText = "padding:12px; border-radius:8px; font-size:.85rem; border:1px solid var(--border); color:var(--muted); background:#0d1117;";
    
    setStatus("Waiting for image...", "");
    log("Dashboard reset.", "info");
  };

  async function checkHealth() {
    try {
      const res = await fetch(apiUrl("health"));
      const data = await res.json();
      document.getElementById("backend-badge").textContent = "backend: ok";
      document.getElementById("backend-badge").className = "badge ok";
      document.getElementById("device-badge").textContent = "Device: " + data.device;
    } catch(e) {
      document.getElementById("backend-badge").textContent = "backend: offline";
      document.getElementById("backend-badge").className = "badge warn";
    }
  }

  function fmtMs(v) {
    const n = Number(v);
    return Number.isFinite(n) ? `${n.toFixed(3)} ms` : "-";
  }

  function renderBenchmarkSummary(summary) {
    const setText = (id, value) => {
      const el = document.getElementById(id);
      if (el) el.textContent = value;
    };
    setText("live-bench-gpu", summary.gpu_device || "-");
    setText("cuda-gpu", summary.gpu_device || "-");
    setText("live-bench-speedup", Number(summary.speedup_tiled || 0).toFixed(2) + "x");
    setText("live-bench-correct", summary.basic_correctness && summary.tiled_correctness ? "pass" : "check");
    setText("cuda-gflops-basic", Number(summary.gflops_basic || 0).toFixed(2));
    setText("cuda-gflops-tiled", Number(summary.gflops_tiled || 0).toFixed(2));
    setText("cuda-memory", Number(summary.total_memory_mb || 0).toFixed(2));
    setText("cuda-basic-ok", summary.basic_correctness ? "PASS" : "FAIL");
    setText("cuda-tiled-ok", summary.tiled_correctness ? "PASS" : "FAIL");
    setText("cuda-rmse-basic", Number(summary.rmse_basic || 0).toExponential(2));
    setText("cuda-rmse-tiled", Number(summary.rmse_tiled || 0).toExponential(2));
  }

  function metric(row, ...names) {
    for (const name of names) {
      if (row[name] !== undefined && row[name] !== null) return Number(row[name]);
    }
    return 0;
  }

  function bar(width, cls, title) {
    return `<div class="bar ${cls}" title="${title}" style="width:${Math.max(2, width)}%"></div>`;
  }

  function renderBenchmarkCharts(rows) {
    if (!rows || !rows.length) return;
    const maxRuntime = Math.max(...rows.flatMap(r => [
      metric(r, "cpu_total_ms", "cpu_time_ms"),
      metric(r, "cuda_basic_total_ms", "cuda_basic_time_ms"),
      metric(r, "cuda_tiled_total_ms", "cuda_tiled_time_ms")
    ]));
    document.getElementById("runtime-chart").innerHTML = rows.map(r => {
      const cpu = metric(r, "cpu_total_ms", "cpu_time_ms");
      const basic = metric(r, "cuda_basic_total_ms", "cuda_basic_time_ms");
      const tiled = metric(r, "cuda_tiled_total_ms", "cuda_tiled_time_ms");
      return `<div class="bar-row"><div>N=${r.N}</div><div class="bar-stack">${bar(cpu/maxRuntime*100,"cpu",`CPU ${cpu.toFixed(3)} ms`)}${bar(basic/maxRuntime*100,"basic",`Basic ${basic.toFixed(3)} ms`)}${bar(tiled/maxRuntime*100,"tiled",`Tiled ${tiled.toFixed(3)} ms`)}</div></div>`;
    }).join("");

    const maxSpeedup = Math.max(...rows.flatMap(r => [metric(r, "speedup_basic"), metric(r, "speedup_tiled")]), 1);
    document.getElementById("speedup-chart").innerHTML = rows.map(r => {
      const basic = metric(r, "speedup_basic");
      const tiled = metric(r, "speedup_tiled");
      return `<div class="bar-row"><div>N=${r.N}</div><div class="bar-stack">${bar(basic/maxSpeedup*100,"basic",`Basic ${basic.toFixed(2)}x`)}${bar(tiled/maxSpeedup*100,"tiled",`Tiled ${tiled.toFixed(2)}x`)}</div></div>`;
    }).join("");

    const last = rows[rows.length - 1];
    const stages = [
      ["QK basic", metric(last, "basic_qk_ms"), "basic"],
      ["Softmax basic", metric(last, "basic_softmax_ms"), "basic"],
      ["AV basic", metric(last, "basic_av_ms"), "basic"],
      ["QK tiled", metric(last, "tiled_qk_ms"), "tiled"],
      ["Softmax tiled", metric(last, "tiled_softmax_ms"), "tiled"],
      ["AV tiled", metric(last, "tiled_av_ms"), "tiled"],
    ];
    const maxStage = Math.max(...stages.map(s => s[1]), 1);
    document.getElementById("stage-chart").innerHTML = stages.map(([name, value, cls]) =>
      `<div class="bar-row"><div>${name}</div><div>${bar(value/maxStage*100,cls,`${name} ${value.toFixed(3)} ms`)}</div></div>`
    ).join("");
  }

  async function refreshBenchmarkMetrics() {
    try {
      const summaryRes = await fetch(apiUrl("api/benchmark_summary"));
      if (summaryRes.ok) renderBenchmarkSummary(await summaryRes.json());

      const rowsRes = await fetch(apiUrl("api/benchmark_results"));
      if (rowsRes.ok) {
        const rows = await rowsRes.json();
        const body = document.getElementById("benchmark-body");
        if (body) {
          body.innerHTML = "";
          rows.forEach(r => {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td>${r.N}</td><td>${metric(r, "cpu_total_ms", "cpu_time_ms").toFixed(2)}</td><td>${metric(r, "cuda_basic_total_ms", "cuda_basic_time_ms").toFixed(2)}</td><td>${metric(r, "cuda_tiled_total_ms", "cuda_tiled_time_ms").toFixed(2)}</td><td>${Number(r.speedup_tiled || 0).toFixed(2)}x</td>`;
            body.appendChild(tr);
          });
        }
        const wide = document.getElementById("benchmark-body-wide");
        if (wide) {
          wide.innerHTML = "";
          rows.forEach(r => {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td>${r.N}</td><td>${metric(r, "cpu_total_ms", "cpu_time_ms").toFixed(2)}</td><td>${metric(r, "cuda_basic_total_ms", "cuda_basic_time_ms").toFixed(2)}</td><td>${metric(r, "cuda_tiled_total_ms", "cuda_tiled_time_ms").toFixed(2)}</td><td>${Number(r.speedup_tiled || 0).toFixed(2)}x</td><td>${r.correctness_basic ?? r.correctness_pass}</td><td>${r.correctness_tiled ?? r.tiled_correctness}</td>`;
            wide.appendChild(tr);
          });
        }
        renderBenchmarkCharts(rows);
      }
    } catch (err) {
      log("Benchmark refresh failed: " + err.message, "warn");
    }
  }

  async function runCudaBenchmark() {
    log("CUDA benchmark started...", "info");
    setBenchmarkStatus("compiling/running");
    setStatus("Running CUDA Attention benchmark...", "loading");
    try {
      const res = await fetch(apiUrl("run_cuda_benchmark"), { method: "POST" });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        const compileErr = data.compile && data.compile.attempts ? data.compile.attempts.map(a => a.stderr).filter(Boolean).join(" | ") : "";
        const runErr = data.stderr || "";
        throw new Error(compileErr || runErr || data.error || data.stage || "CUDA benchmark failed");
      }
      renderBenchmarkSummary(data.summary);
      await refreshBenchmarkMetrics();
      setBenchmarkStatus("ready", "ok");
      setStatus("CUDA benchmark complete.", "ok");
      log(`CUDA benchmark complete: N=${data.summary.largest_N}, speedup=${Number(data.summary.speedup_tiled || 0).toFixed(2)}x`, "info");
    } catch (err) {
      setStatus("CUDA benchmark error: " + err.message, "error");
      setBenchmarkStatus("failed");
      log("CUDA ERROR: " + err.message, "error");
    }
  }

  function downloadBenchmark(type) {
    const paths = {
      benchmark_results: "download/benchmark_results",
      benchmark_summary: "download/benchmark_summary",
      risk_ranking: "download/risk_ranking",
      full_artifacts_zip: "download/full_artifacts_zip",
      performance_report: "download/performance_report",
      uploaded_image: "download/uploaded_image"
    };
    if (!paths[type]) return;
    const a = document.createElement("a");
    a.href = apiUrl(paths[type]);
    a.target = "_blank";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function downloadJson(type) {
    let path = "";
    if(type === "browser") path = "/download/browser_detections";
    else if(type === "fused") path = "/download/fused";
    else if(type === "risk") path = "/download/risk";
    
    if(!path) return;
    const a = document.createElement("a");
    a.href = apiUrl(path);
    a.target = "_blank";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  window.downloadJson = downloadJson;
  window.runCudaBenchmark = runCudaBenchmark;
  window.refreshBenchmarkMetrics = refreshBenchmarkMetrics;
  window.downloadBenchmark = downloadBenchmark;
  orderMainViews();
  checkHealth();
  setActiveView("cv");
</script>
</body>
</html>
"""

# ============================================================
# 7. Flask App & Routes
# ============================================================
# Flask הוא שרת ה-Backend של הדמו.
# הדפדפן מתקשר איתו דרך HTTP API ולא קורא ישירות את מודלי ה-Python.
app = Flask(__name__)
CORS(app)

@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


def save_last_uploaded_image_pointer(
    stored_image_path: Path,
    original_filename: str,
    width: int,
    height: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "ok": True,
        "stored_path": str(stored_image_path),
        "original_filename": original_filename,
        "width": width,
        "height": height,
        "size_bytes": stored_image_path.stat().st_size if stored_image_path.exists() else 0,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "download_url": "/download/uploaded_image",
    }
    if extra:
        payload.update(extra)

    safe_json_write(LAST_IMAGE_POINTER_PATH, payload)
    return payload

# API: העלאת תמונה בלבד.
# שומר את הקובץ ומעדכן pointer לתמונה האחרונה כדי ששאר שלבי ה-pipeline יוכלו להשתמש בה.
@app.route("/upload_image_only", methods=["POST"])
def upload_image_only():
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)

        if "image" not in request.files:
            return jsonify({"ok": False, "error": "Missing image field"}), 400

        image_file = request.files["image"]

        if not image_file or not image_file.filename:
            return jsonify({"ok": False, "error": "Empty image filename"}), 400

        original_name = image_file.filename
        safe_name = secure_filename(Path(original_name).name) or "uploaded_image"
        suffix = Path(safe_name).suffix.lower()

        allowed_suffixes = {".jpg", ".jpeg", ".png", ".webp"}
        if suffix not in allowed_suffixes:
            suffix = ".jpg"

        timestamp = int(time.time() * 1000)
        unique_id = uuid.uuid4().hex[:8]
        stored_image_path = UPLOAD_DIR / f"uploaded_{timestamp}_{unique_id}{suffix}"

        image_file.save(str(stored_image_path))

        if not stored_image_path.exists() or stored_image_path.stat().st_size == 0:
            return jsonify({
                "ok": False,
                "error": "Image save failed: file missing or empty",
                "path": str(stored_image_path),
            }), 500

        # Validate image and read dimensions.
        try:
            with Image.open(stored_image_path) as img:
                img.verify()

            with Image.open(stored_image_path) as img:
                image_width, image_height = img.size
                image_format = img.format
        except Exception as img_exc:
            try:
                stored_image_path.unlink(missing_ok=True)
            except Exception:
                pass
            return jsonify({
                "ok": False,
                "error": f"Saved file is not a valid image: {img_exc}",
            }), 400

        pointer = save_last_uploaded_image_pointer(
            stored_image_path,
            original_name,
            image_width,
            image_height,
            {"format": image_format, "safe_filename": safe_name}
        )

        print(f"[UPLOAD] Saved image: {stored_image_path}")
        print(f"[UPLOAD] Size: {image_width}x{image_height}, bytes={pointer['size_bytes']}")

        return jsonify(pointer)

    except Exception as exc:
        return jsonify({
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }), 500

@app.route("/api/last_uploaded_image")
def api_last_uploaded_image():
    if not LAST_IMAGE_POINTER_PATH.exists():
        return jsonify({
            "ok": False,
            "error": "No uploaded image pointer found",
        }), 404

    try:
        info = json.loads(LAST_IMAGE_POINTER_PATH.read_text(encoding="utf-8"))
        stored_path = Path(info.get("stored_path", ""))

        info["exists"] = stored_path.exists()
        info["size_bytes_current"] = stored_path.stat().st_size if stored_path.exists() else 0

        return jsonify(info)
    except Exception as exc:
        return jsonify({
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }), 500

@app.route("/health")
def health():
    return jsonify({
        "app": "ResQVision", "status": "ok", "device": DEVICE,
        "runtime_location": "colab" if IN_COLAB else "local_pc",
        "default_yolo_model": default_yolo_model_name(),
        "available_yolo_models": sorted(YOLO_ALLOWED_MODELS),
        "resqband_telemetry_endpoint": "/api/resqband/telemetry",
        "browser_detections_json": str(BROWSER_JSON_PATH),
        "risk_json": str(RISK_JSON_PATH),
        "fused_json": str(FUSED_JSON_PATH),
        "benchmark_summary_json": str(BENCHMARK_SUMMARY_JSON),
        "benchmark_ready": BENCHMARK_SUMMARY_JSON.exists(),
    })

@app.route("/api/benchmark_results")
def api_benchmark_results():
    if not BENCHMARK_RESULTS_JSON.exists():
        return jsonify([])
    return jsonify(json.loads(BENCHMARK_RESULTS_JSON.read_text(encoding="utf-8")))

@app.route("/api/risk_ranking")
def api_risk_ranking():
    if not RISK_RANKING_JSON.exists():
        return jsonify([])
    return jsonify(json.loads(RISK_RANKING_JSON.read_text(encoding="utf-8")))

@app.route("/api/map_objects")
def api_map_objects():
    return jsonify(MAP_OBJECTS)

@app.route("/api/benchmark_summary")
def api_benchmark_summary():
    if not BENCHMARK_SUMMARY_JSON.exists():
        return jsonify({})
    return jsonify(json.loads(BENCHMARK_SUMMARY_JSON.read_text(encoding="utf-8")))

@app.route("/api/attention_stats")
def api_attention_stats():
    if not ATTENTION_STATS_JSON.exists():
        return jsonify([])
    return jsonify(json.loads(ATTENTION_STATS_JSON.read_text(encoding="utf-8")))

@app.route("/api/fused")
def api_fused():
    if not FUSED_JSON_PATH.exists():
        return jsonify([])
    return jsonify(json.loads(FUSED_JSON_PATH.read_text(encoding="utf-8")))


@app.route("/api/resqband/telemetry", methods=["GET", "POST"])
def api_resqband_telemetry():
    """Read or update the external ResQBand telemetry buffer."""
    if request.method == "POST":
        try:
            payload = request.get_json(force=True, silent=False)
            rows = save_external_resqband_telemetry(payload)
            return jsonify({
                "ok": True,
                "mode": "external",
                "count": len(rows),
                "telemetry": rows,
                "warning": "Academic prototype telemetry interface; not for clinical use.",
            })
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    rows = []
    if RESQBAND_TELEMETRY_JSON_PATH.exists():
        try:
            rows = _normalize_external_telemetry(
                json.loads(RESQBAND_TELEMETRY_JSON_PATH.read_text(encoding="utf-8"))
            )
        except Exception:
            rows = []
    return jsonify({
        "ok": True,
        "mode": "external" if rows else "demo",
        "count": len(rows),
        "telemetry": rows,
        "endpoint_example": {
            "soldier_id": "S-01",
            "heart_rate": 128,
            "spo2": 90,
            "motion": 0.15,
            "temperature_c": 37.2,
        },
    })


@app.route("/api/resqband/demo")
def api_resqband_demo():
    count = max(1, min(64, int(request.args.get("count", DEFAULT_EXPECTED_COUNT))))
    rows = generate_demo_resqband_telemetry(count)
    return jsonify({
        "ok": True,
        "mode": "demo",
        "count": len(rows),
        "telemetry": rows,
        "transport": "ResQBand -> LoRa -> Gateway -> BG95/LTE -> GPU unit",
    })


@app.route("/compile_cuda", methods=["POST"])
def compile_cuda_route():
    try:
        result = compile_cuda_attention()
        return jsonify(result), (200 if result.get("ok") else 500)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}), 500

@app.route("/run_cuda_benchmark", methods=["POST"])
def run_cuda_benchmark_route():
    try:
        result = run_cuda_benchmark()
        return jsonify(result), (200 if result.get("ok") else 500)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}), 500

# API: מקבל detections שהגיעו מהדפדפן, מחבר אותם לטלמטריה ול-Attention,
# ומחזיר JSON מאוחד של כל החיילים עם Risk/Priority.
@app.route("/fuse_browser_detections", methods=["POST"])
def fuse_browser_detections():
    try:
        if "payload" not in request.form: return jsonify({"error": "Missing payload field"}), 400
        data = json.loads(request.form["payload"])
        if "image" not in request.files: return jsonify({"error": "Missing image file"}), 400
        
        image_file = request.files["image"]
        timestamp = int(time.time() * 1000)
        safe_name = Path(image_file.filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}: suffix = ".jpg"
        
        stored_image_path = UPLOAD_DIR / f"browser_upload_{timestamp}{suffix}"
        image_file.save(str(stored_image_path))
        
        with Image.open(stored_image_path) as img:
            server_width, server_height = img.size

        detections = data.get("detections", [])
        detections, injury_meta = classify_visual_injury(str(stored_image_path), detections)
        confirmed_min = float(data.get("confirmed_min", CONFIRMED_MIN_DEFAULT))
        candidate_min = float(data.get("candidate_min", CANDIDATE_MIN_DEFAULT))
        raw_count = int(data.get("raw_count", len(detections)))

        save_last_uploaded_image_pointer(stored_image_path, image_file.filename, server_width, server_height)
        safe_json_write(BROWSER_JSON_PATH, {
            "image": {
                "original_filename": image_file.filename,
                "stored_path": str(stored_image_path),
                "width": server_width,
                "height": server_height,
            },
            "selected_mode": "browser_local",
            "browser_model": data.get("browser_model", "unknown"),
            "thresholds": {
                "confirmed_min": confirmed_min,
                "candidate_min": candidate_min,
            },
            "counts": {
                "raw_count": raw_count,
                "kept_count": len(detections),
            },
            "detections": detections,
            "metadata": {
                "source": "browser_transformers",
                "injury_classifier": injury_meta,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        })
        safe_json_write(LAST_IMAGE_POINTER_PATH, {
            "stored_path": str(stored_image_path),
            "original_filename": image_file.filename,
            "width": server_width,
            "height": server_height,
        })

        fused_response = fuse_detections_with_cuda_scores(
            detections=detections,
            confirmed_min=confirmed_min,
            candidate_min=candidate_min,
            telemetry_source=str(data.get("telemetry_source", DEFAULT_TELEMETRY_SOURCE)),
        )
        fused_response.setdefault("metadata", {})["visual_injury_classifier"] = injury_meta
        return jsonify(fused_response)
    except Exception as exc:
        return jsonify({"error": str(exc), "traceback": traceback.format_exc()}), 500


# API: זיהוי Frame מהמצלמה. התמונה נכנסת ל-YOLO/visual injury ולאחר מכן ל-Fusion.
@app.route("/detect_live_frame", methods=["POST"])
def detect_live_frame():
    """Low-latency camera-frame inference.

    This endpoint performs person detection only. It intentionally does not
    write benchmark/fusion artifacts on every camera frame.
    """
    temp_path = None
    try:
        if "image" not in request.files:
            return jsonify({"error": "Missing image"}), 400

        data = json.loads(request.form.get("payload", "{}"))
        image_file = request.files["image"]

        requested_model = str(data.get("server_model", "auto"))
        # Static Auto is accuracy-oriented. Live Auto is deliberately lightweight.
        live_model = "yolov8n.pt" if requested_model.lower() == "auto" else requested_model

        confirmed_min = float(data.get("confirmed_min", CONFIRMED_MIN_DEFAULT))
        candidate_min = float(data.get("candidate_min", CANDIDATE_MIN_DEFAULT))

        temp_path = DEBUG_DIR / f"live_{uuid.uuid4().hex}.jpg"
        image_file.save(str(temp_path))

        with Image.open(temp_path) as frame:
            frame_width, frame_height = frame.size

        detections, yolo_meta = run_server_tiled_yolo(
            str(temp_path),
            expected_count=int(data.get("expected_count", 1)),
            model_name=live_model,
            detection_profile="fast",
        )

        visible = []
        for idx, det in enumerate(detections):
            conf = float(det.get("confidence", 0.0))
            if conf < candidate_min:
                continue
            item = dict(det)
            item["id"] = f"L-{idx + 1:02d}"
            item["detection_status"] = "confirmed" if conf >= confirmed_min else "candidate"
            visible.append(item)

        return jsonify({
            "ok": True,
            "detections": visible,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "metadata": {
                **yolo_meta,
                "live_mode": True,
                "requested_model": requested_model,
                "resolved_live_model": live_model,
                "confirmed_min": confirmed_min,
                "candidate_min": candidate_min,
            },
        })
    except Exception as exc:
        return jsonify({"error": str(exc), "traceback": traceback.format_exc()}), 500
    finally:
        if temp_path is not None:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except Exception:
                pass


# API מרכזי של Server Accuracy Mode:
# תמונה -> YOLO -> visual injury (Pose+CLIP+Relation) -> ResQBand -> Attention -> JSON לדשבורד.
@app.route("/detect_server_accuracy", methods=["POST"])
def detect_server_accuracy():
    try:
        if "payload" not in request.form: return jsonify({"error": "Missing payload"}), 400
        data = json.loads(request.form["payload"])
        if "image" not in request.files: return jsonify({"error": "Missing image"}), 400
        
        image_file = request.files["image"]
        timestamp = int(time.time() * 1000)
        safe_name = Path(image_file.filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}: suffix = ".jpg"
        
        stored_image_path = UPLOAD_DIR / f"server_upload_{timestamp}{suffix}"
        image_file.save(str(stored_image_path))

        with Image.open(stored_image_path) as img:
            server_width, server_height = img.size
        
        confirmed_min = float(data.get("confirmed_min", CONFIRMED_MIN_DEFAULT))
        candidate_min = float(data.get("candidate_min", CANDIDATE_MIN_DEFAULT))
        
        expected_raw = data.get("expected_count", None)
        expected_count = None if expected_raw in (None, "", "null") else int(expected_raw)
        requested_model = str(data.get("server_model", "auto"))
        detection_profile = str(data.get("detection_profile", "auto"))
        detections, yolo_meta = run_server_tiled_yolo(
            str(stored_image_path),
            expected_count=expected_count,
            model_name=requested_model,
            detection_profile=detection_profile,
        )
        detections, injury_meta = classify_visual_injury(str(stored_image_path), detections)
        save_last_uploaded_image_pointer(stored_image_path, image_file.filename, server_width, server_height)
        safe_json_write(SERVER_ACCURACY_JSON_PATH, {
            "image": {
                "original_filename": image_file.filename,
                "stored_path": str(stored_image_path),
                "width": server_width,
                "height": server_height,
            },
            "selected_mode": "server_accuracy",
            "thresholds": {
                "confirmed_min": confirmed_min,
                "candidate_min": candidate_min,
            },
            "counts": {
                "raw_count": yolo_meta.get("raw_count", len(detections)),
                "kept_count": yolo_meta.get("kept_count", len(detections)),
            },
            "detections": detections,
            "metadata": {
                "source": "server_yolo_tiled",
                "yolo_meta": yolo_meta,
                "injury_classifier": injury_meta,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        })
        safe_json_write(LAST_IMAGE_POINTER_PATH, {
            "stored_path": str(stored_image_path),
            "original_filename": image_file.filename,
            "width": server_width,
            "height": server_height,
        })
        detections_for_fusion = [
            d for d in detections
            if float(d.get("confidence", 0.0)) >= candidate_min
        ]
        rejected_below_candidate = len(detections) - len(detections_for_fusion)

        fused_response = fuse_detections_with_cuda_scores(
            detections_for_fusion,
            confirmed_min,
            candidate_min,
            telemetry_source=str(data.get("telemetry_source", DEFAULT_TELEMETRY_SOURCE)),
        )
        fused_response.setdefault("metadata", {})["rejected_below_candidate"] = rejected_below_candidate
        fused_response.setdefault("metadata", {})["server_yolo"] = yolo_meta
        fused_response.setdefault("metadata", {})["visual_injury_classifier"] = injury_meta
        return jsonify(fused_response)
        
    except Exception as exc:
        return jsonify({"error": str(exc), "traceback": traceback.format_exc()}), 500

@app.route("/download/browser_detections")
def download_browser_detections():
    if not BROWSER_JSON_PATH.exists(): return jsonify({"error": "No browser detections found"}), 404
    return send_file(str(BROWSER_JSON_PATH), as_attachment=True, download_name="browser_detections.json")

@app.route("/download/fused")
def download_fused():
    if not FUSED_JSON_PATH.exists(): return jsonify({"error": "No fused output found"}), 404
    return send_file(str(FUSED_JSON_PATH), as_attachment=True, download_name="fused_output.json")

@app.route("/download/risk")
def download_risk():
    if not RISK_JSON_PATH.exists(): return jsonify({"error": "No risk scores found"}), 404
    return send_file(str(RISK_JSON_PATH), as_attachment=True, download_name="risk_scores.json")

@app.route("/download/benchmark_results")
def download_benchmark_results():
    if not BENCHMARK_RESULTS_CSV.exists(): return jsonify({"error": "No benchmark results found"}), 404
    return send_file(str(BENCHMARK_RESULTS_CSV), as_attachment=True, download_name="benchmark_results.csv")

@app.route("/download/benchmark_summary")
def download_benchmark_summary():
    if not BENCHMARK_SUMMARY_JSON.exists(): return jsonify({"error": "No benchmark summary found"}), 404
    return send_file(str(BENCHMARK_SUMMARY_JSON), as_attachment=True, download_name="benchmark_summary.json")

@app.route("/download/risk_ranking")
def download_risk_ranking():
    if not RISK_RANKING_JSON.exists(): return jsonify({"error": "No risk ranking found"}), 404
    return send_file(str(RISK_RANKING_JSON), as_attachment=True, download_name="risk_ranking.json")

@app.route("/download/performance_report")
def download_performance_report():
    if not PERFORMANCE_REPORT_MD.exists(): return jsonify({"error": "No performance report found"}), 404
    return send_file(str(PERFORMANCE_REPORT_MD), as_attachment=True, download_name="performance_report.md")

@app.route("/download/uploaded_image")
def download_uploaded_image():
    if not LAST_IMAGE_POINTER_PATH.exists(): return jsonify({"error": "No uploaded image saved yet"}), 404
    info = json.loads(LAST_IMAGE_POINTER_PATH.read_text(encoding="utf-8"))
    path = Path(info["stored_path"])
    if not path.exists(): return jsonify({"error": "Uploaded image file not found"}), 404
    return send_file(str(path), as_attachment=True, download_name=path.name)

@app.route("/download/full_artifacts_zip")
def download_full_artifacts_zip():
    path = create_full_artifacts_zip()
    return send_file(str(path), as_attachment=True, download_name="resqvision_full_artifacts.zip")

def run_startup_cuda_benchmark():
    if not RUN_CUDA_ON_STARTUP:
        return
    try:
        print("[CUDA] Startup benchmark requested")
        result = run_cuda_benchmark()
        if result.get("ok"):
            summary = result.get("summary", {})
            print(f"[CUDA] Startup benchmark complete: N={summary.get('largest_N')} speedup={summary.get('speedup_tiled')}")
        else:
            print(f"[CUDA] Startup benchmark skipped/failed: {result.get('stage', result.get('validation'))}")
    except Exception as exc:
        print(f"[CUDA] Startup benchmark failed: {exc}")


_SERVER_STATE: Dict[str, Any] = {"thread": None, "port": None, "url": None}


# הסבר על הרצת הדשבורד:
# Flask עולה ב-Background Thread כדי שה-Notebook לא ייחסם.
# ב-Colab נוצר URL דרך proxyPort; מקומית אפשר לפתוח localhost בדפדפן.
def start_dashboard(port: Optional[int] = None, show_link: bool = True, open_browser: Optional[bool] = None) -> Dict[str, Any]:
    """Start the Flask dashboard explicitly. Safe to call more than once."""
    thread = _SERVER_STATE.get("thread")
    if thread is not None and thread.is_alive():
        return dict(_SERVER_STATE)

    selected_port = int(port or find_free_port(5000))

    def _run_server() -> None:
        app.run(host="0.0.0.0", port=selected_port, debug=False, use_reloader=False)

    server_thread = threading.Thread(target=_run_server, daemon=True, name="resqvision-flask")
    server_thread.start()
    time.sleep(1.2)

    try:
        from google.colab import output
        public_url = output.eval_js(f"google.colab.kernel.proxyPort({selected_port})")
    except Exception:
        public_url = f"http://127.0.0.1:{selected_port}"

    _SERVER_STATE.update({"thread": server_thread, "port": selected_port, "url": public_url})
    print("\n" + "=" * 62)
    print("[READY] ResQVision dashboard is running")
    print(f"[READY] Device : {DEVICE}")
    print(f"[READY] URL    : {public_url}")
    print("=" * 62 + "\n")

    if open_browser is None:
        open_browser = not IN_COLAB

    if show_link and IN_COLAB and display is not None and HTML is not None:
        display(HTML(f"""
        <div style="font-family:Arial;padding:14px;border:1px solid #ddd;border-radius:10px">
          <h3 style="margin-top:0">ResQVision Dashboard Ready</h3>
          <p>Device: <b>{DEVICE}</b></p>
          <p><a href="{public_url}" target="_blank"
             style="display:inline-block;padding:10px 14px;background:#f97316;color:white;
                    text-decoration:none;border-radius:7px;font-weight:bold">
             Open ResQVision Dashboard</a></p>
        </div>
        """))
    elif show_link:
        print(f"[READY] Open this URL in your browser: {public_url}")

    if open_browser and not IN_COLAB:
        try:
            webbrowser.open(public_url, new=2)
        except Exception as exc:
            print(f"[WARN] Could not open the browser automatically: {exc}")

    return dict(_SERVER_STATE)


def project_status() -> Dict[str, Any]:
    """Return a compact status object for notebook validation."""
    required = {
        "benchmark_results_csv": BENCHMARK_RESULTS_CSV,
        "benchmark_results_json": BENCHMARK_RESULTS_JSON,
        "benchmark_summary_json": BENCHMARK_SUMMARY_JSON,
        "risk_ranking_json": RISK_RANKING_JSON,
        "attention_stats_json": ATTENTION_STATS_JSON,
        "performance_report_md": PERFORMANCE_REPORT_MD,
        "benchmark_validation_json": BENCHMARK_VALIDATION_JSON,
    }
    return {
        "device": DEVICE,
        "cuda_gpu_available": bool(torch.cuda.is_available()),
        "nvcc_available": bool(shutil.which("nvcc")),
        "cuda_benchmark_available": bool(torch.cuda.is_available() and shutil.which("nvcc")),
        "runtime_dir": str(RUNTIME_DIR),
        "files": {name: path.exists() for name, path in required.items()},
        "dashboard": {k: (v.is_alive() if k == "thread" and v else v) for k, v in _SERVER_STATE.items()},
    }


if __name__ == "__main__":
    if RUN_CUDA_ON_STARTUP:
        run_startup_cuda_benchmark()
    start_dashboard(show_link=True, open_browser=not IN_COLAB)
    if not IN_COLAB:
        print("[READY] Press Ctrl+C in this terminal to stop ResQVision.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[STOP] ResQVision stopped.")

