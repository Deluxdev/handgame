"""
HandGame - Captura de câmera e extração de landmarks com MediaPipe Tasks API.
"""
import cv2
import mediapipe as mp
import numpy as np
import logging
import urllib.request
import os
from dataclasses import dataclass, field
from typing import Optional, List

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config.settings import CAM_INDEX, CAM_WIDTH, CAM_HEIGHT

log = logging.getLogger(__name__)

MODEL_PATH   = "assets/models/hand_landmarker.task"
MODEL_URL    = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass
class HandData:
    """Dados de uma mão detectada."""
    detected:   bool        = False
    landmarks:  List[float] = field(default_factory=list)  # 63 floats (x,y,z × 21)
    handedness: str         = ""
    confidence: float       = 0.0
    frame_rgb:  Optional[np.ndarray] = None


class VisionCapture:
    """
    Gerencia câmera e MediaPipe Hand Landmarker (Tasks API).
    Entrega landmarks normalizados prontos para o classificador.
    """

    def __init__(self):
        self._ensure_model()

        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options   = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

        self.last = HandData()
        log.info("Câmera + HandLandmarker inicializados")

    # ─── Leitura principal ────────────────────────────────────────────────────

    def read(self) -> HandData:
        ret, frame = self.cap.read()
        if not ret:
            self.last = HandData()
            return self.last

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)

        data = HandData(frame_rgb=rgb.copy())

        if result.hand_landmarks:
            lm_list = result.hand_landmarks[0]

            # Desenha landmarks manualmente (sem mp.solutions)
            self._draw_landmarks(frame, lm_list)

            # Handedness
            if result.handedness:
                h = result.handedness[0][0]
                data.handedness = h.display_name
                data.confidence = h.score

            data.detected  = True
            data.landmarks = self._extract(lm_list)
            data.frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        self.last = data
        return data

    # ─── Desenho de landmarks ─────────────────────────────────────────────────

    @staticmethod
    def _draw_landmarks(frame: np.ndarray, landmarks: list):
        h, w = frame.shape[:2]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        # Conexões da mão (MediaPipe HAND_CONNECTIONS)
        connections = [
            (0,1),(1,2),(2,3),(3,4),          # polegar
            (0,5),(5,6),(6,7),(7,8),           # indicador
            (0,9),(9,10),(10,11),(11,12),      # médio
            (0,13),(13,14),(14,15),(15,16),    # anelar
            (0,17),(17,18),(18,19),(19,20),    # mínimo
            (5,9),(9,13),(13,17),              # palma
        ]
        for a, b in connections:
            cv2.line(frame, pts[a], pts[b], (0, 200, 255), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (255, 255, 255), -1)

    # ─── Extração e normalização ──────────────────────────────────────────────

    @staticmethod
    def _extract(landmarks: list) -> List[float]:
        """
        Extrai 21 pontos e normaliza relativo ao pulso (ponto 0).
        Retorna 63 floats.
        """
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
        coords -= coords[0]
        scale   = np.max(np.abs(coords)) or 1.0
        coords /= scale
        return coords.flatten().tolist()

    # ─── Modelo ───────────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_model():
        if os.path.exists(MODEL_PATH):
            return
        log.info("Baixando hand_landmarker.task...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        log.info("Modelo baixado em %s", MODEL_PATH)

    def get_frame(self) -> Optional[np.ndarray]:
        return self.last.frame_rgb

    def release(self):
        self.cap.release()
        self._landmarker.close()
        log.info("Câmera liberada")
