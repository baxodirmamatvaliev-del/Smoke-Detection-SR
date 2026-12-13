# Ishonchli lokal model bilan faqat tutunni aniqlaydi va ko'k annotatsiya saqlaydi.
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
TRUSTED_MODELS = {
    'models/original/industrial_fire_smoke.pt': ('e9bbc813759db4f55543aa218c4b4e1dfd12ca64aaf2b7818802ad5e279eab05', {0: 'smoke', 1: 'fire'}),
    'models/v1/best.pt': ('53c3b96cb08f6bedd097c0ac7536cbf9cf0b42571e60a6e1d9ae126cf7a0995c', {0: 'smoke'}),
    'models/v2/best.pt': ('2907d9a80e9d16b9b557eb1737a54a42cced0c2e0c88178da8fec1ca9e109bcb', {0: 'smoke'}),
    'models/v3/best.pt': ('5d34c61050a8fb835da9ffa4d62f1a6dc948e7da16bf9faa4a34869032fc487b', {0: 'smoke'}),
}
SMOKE_BLUE_BGR = (255, 191, 0)  # OpenCV BGR tartibida #00BFFF.
LABEL_MARGIN = 48


# TCP natijasi va annotatsiya bir xil confidence qoidasidan foydalanadi.
def select_smoke_detections(detections, confidence):
    return [box for box in detections if box['class_name'] == 'smoke' and box['confidence'] >= confidence]


@dataclass(frozen=True)
class DetectionSettings:
    weights: str = 'models/v3/best.pt'
    imgsz: int = 960
    confidence: float = 0.15
    iou: float = 0.45
    device: str = 'auto'
    save_annotations: bool = True
    annotation_directory: str = 'output/server_annotations'

    def __post_init__(self):
        if type(self.imgsz) is not int or self.imgsz not in (640, 960, 1280):
            raise ValueError('imgsz must be 640, 960 or 1280')
        for value in (self.confidence, self.iou):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError('Confidence and IoU must be finite numbers between 0 and 1')
        if self.device not in ('auto', 'cuda', 'mps', 'cpu'):
            raise ValueError('device must be auto, cuda, mps or cpu')
        if type(self.save_annotations) is not bool:
            raise ValueError('save_annotations must be boolean')
        annotation_path = (ROOT / self.annotation_directory).resolve()
        if not annotation_path.is_relative_to((ROOT / 'output').resolve()):
            raise ValueError('Annotations must be saved under output/')

    @classmethod
    def from_file(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))


class SmokeDetector:
    @property
    def model_name(self):
        return self.weights.name

    def __init__(self, settings):
        self.settings = settings
        self.weights = (ROOT / settings.weights).resolve(strict=True)
        self._verify_checkpoint()
        # Barcha kutubxona keshlarini loyihaning output papkasida saqlaydi; yuklab olish taqiqlangan.
        os.environ['YOLO_OFFLINE'] = 'true'
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'output/inference_runtime/ultralytics')
        os.environ['MPLCONFIGDIR'] = str(ROOT / 'output/inference_runtime/matplotlib')
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO
        self.cv2, self.np, self.torch, self.yolo = cv2, np, torch, YOLO
        self.device, self.fallback_reason = self._select_device()
        if self.fallback_reason:
            logging.warning('%s; using CPU', self.fallback_reason)
        self.model = self._load_model()
        self.lock = threading.Lock()

    # CUDA ustuvor, keyin Apple MPS; mos tezlatkich bo'lmasa CPU ishlatiladi.
    def _select_device(self):
        requested = self.settings.device
        if requested == 'cpu':
            return 'cpu', None
        if requested in ('auto', 'cuda') and self.torch.cuda.is_available():
            return 'cuda:0', None
        mps = getattr(self.torch.backends, 'mps', None)
        if requested in ('auto', 'mps') and mps is not None and mps.is_available():
            return 'mps', None
        reason = 'No CUDA or MPS available' if requested == 'auto' else f'{requested.upper()} unavailable'
        return 'cpu', reason

    def _verify_checkpoint(self):
        # Bir xil best.pt nomli versiyalar o'z yo'li va xeshi bilan tekshiriladi.
        relative = self.weights.relative_to(ROOT).as_posix() if self.weights.is_relative_to(ROOT) else None
        expected = TRUSTED_MODELS.get(relative)
        if expected is None:
            raise ValueError('Checkpoint does not match trusted Model C SHA-256')
        with self.weights.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected[0]:
                raise ValueError('Checkpoint does not match trusted Model C SHA-256')
        return expected[1]

    # SHA-256 tekshiruvi deserializatsiyadan oldin bajarilishi shart.
    def _load_model(self):
        expected_names = self._verify_checkpoint()
        model = self.yolo(str(self.weights), task='detect')
        if model.names != expected_names:
            raise ValueError('Unexpected Model C class mapping')
        return model

    def synchronize(self):
        if self.device.startswith('cuda'):
            self.torch.cuda.synchronize(self.device)
        elif self.device == 'mps':
            self.torch.mps.synchronize()

    def _predict(self, image):
        return self.model.predict(
            image, imgsz=self.settings.imgsz, conf=self.settings.confidence,
            iou=self.settings.iou, device=self.device, classes=[0], rect=False,
            quantize=32, batch=1, augment=False, max_det=300,
            save=False, save_txt=False, save_crop=False, verbose=False,
        )[0]

    # Model so'rovlari ketma-ket ishlaydi; CUDA/MPS xatosida haqiqiy CPU inference qayta bajariladi.
    def predict(self, image):
        with self.lock:
            started = time.perf_counter()
            try:
                self.synchronize()
                result = self._predict(image)
                self.synchronize()
            except RuntimeError as error:
                if self.device == 'cpu':
                    raise
                self.fallback_reason = f'{self.device.upper()} inference failed: {type(error).__name__}'
                logging.warning('%s; retrying on CPU', self.fallback_reason)
                self.device = 'cpu'
                self.model = self._load_model()
                result = self._predict(image)
            elapsed = (time.perf_counter() - started) * 1000
            height, width = image.shape[:2]
            detections = []
            for x1, y1, x2, y2, confidence, class_id in result.boxes.data.detach().cpu().tolist():
                if int(class_id) != 0 or not all(math.isfinite(v) for v in (x1, y1, x2, y2, confidence)):
                    continue
                box = [max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                detections.append(dict(class_id=0, class_name='smoke', confidence=confidence, xyxy=box))
            return dict(detections=select_smoke_detections(detections, self.settings.confidence), latency_ms=elapsed, device=self.device,
                        cpu_fallback=self.fallback_reason is not None)

    # Model qutisini sun'iy kengaytirmaydi; yuqoridagi label uchun zarur bo'lsa bo'sh chegara qo'shadi.
    def save_annotation(self, image, detections):
        cv2 = self.cv2
        detections = select_smoke_detections(detections, self.settings.confidence)
        padding = LABEL_MARGIN if any(box['xyxy'][1] < LABEL_MARGIN for box in detections) else 0
        canvas = cv2.copyMakeBorder(image, padding, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for detection in detections:
            x1, y1, x2, y2 = [round(value) for value in detection['xyxy']]
            y1, y2 = y1 + padding, y2 + padding
            cv2.rectangle(canvas, (x1, y1), (x2, y2), SMOKE_BLUE_BGR, 4)
            label = f'SMOKE {detection["confidence"]:.0%}'
            text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0][0]
            text_x = max(0, min(x1, canvas.shape[1] - text_width - 2))
            cv2.putText(canvas, label, (text_x, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, SMOKE_BLUE_BGR, 3, cv2.LINE_AA)
        directory = (ROOT / self.settings.annotation_directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f'{uuid4().hex}.png'
        if not cv2.imwrite(str(destination), canvas):
            raise OSError('Could not save annotation')
        return str(destination.relative_to(ROOT)), padding

    def detect(self, content):
        image = self.cv2.imdecode(self.np.frombuffer(content, dtype=self.np.uint8), self.cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Image pixel decoding failed')
        if image.shape[0] * image.shape[1] > 40_000_000:
            raise ValueError('Excessive decoded image dimensions')
        result = self.predict(image)
        result.update(width=image.shape[1], height=image.shape[0])
        if self.settings.save_annotations:
            path, padding = self.save_annotation(image, result['detections'])
            result.update(annotated_image=path, annotation_padding_top=padding)
        return result
