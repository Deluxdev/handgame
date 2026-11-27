"""
HandGame - Captura de câmera e extração de landmarks com MediaPipe Tasks API.
"""
import cv2
import mediapipe as mp
import numpy as np
import logging
import threading
import time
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
    # Dados crus, usados só pela coleta do dataset novo (recognition/recorder.py)
    raw_landmarks: List[float] = field(default_factory=list)  # 63 floats sem normalizar (x,y em 0-1 da imagem)
    bbox:          List[float] = field(default_factory=list)  # caixa da mão [x_centro, y_centro, largura, altura] em 0-1
    fresh:         bool = True                                # False = quadro repetido (não chegou imagem nova)
    frame_clean:   Optional[np.ndarray] = None                # quadro RGB sem o esqueleto desenhado


class VisionCapture:
    """
    Gerencia câmera e MediaPipe Hand Landmarker (Tasks API).
    Entrega landmarks normalizados prontos para o classificador.
    """

    def __init__(self, source=CAM_INDEX, rotate: int = 0):
        self._ensure_model()

        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        # Modo VÍDEO: o MediaPipe segue a mão de um quadro para o outro e só procura a mão
        # na imagem inteira quando a perde. Medido em 24/11/2026: 9,7 ms por quadro, contra
        # 22,5 ms procurando a mão do zero em todo quadro (modo IMAGEM).
        options   = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

        # source = número da câmera (0, 1...) ou endereço de vídeo pela rede,
        # como o do app IP Webcam do celular: http://192.168.0.10:8080/video
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self._source = source
        # rotate = giro da imagem em graus (0, 90, 180, 270), para celular em pé ou de ponta-cabeça
        self._rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                        270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(rotate) % 360)
        self.cap = self._open()
        if not self.cap.isOpened():
            log.error("Não consegui abrir a câmera: %s", source)

        # A câmera pode mandar quadros mais rápido do que o jogo consegue processar
        # (vídeo pela rede, celular em 4K). Eles ficariam na fila e virariam atraso.
        # Uma thread fica lendo sem parar e guarda só o quadro mais novo.
        self._threaded = True
        self._latest   = None
        self._running  = True
        self._ts_ms    = 0         # instante do último quadro entregue ao MediaPipe (tem que sempre crescer)

        # Medidas mostradas no jogo, para saber se a lentidão vem da câmera ou do computador
        self.fps_camera    = 0.0   # quadros por segundo que a câmera entrega
        self.medido        = False # já passou 1 s de medida?
        self.ms_mao        = 0.0   # tempo do MediaPipe por quadro (média)
        self.imagem_parada = False # a câmera manda sempre a mesma imagem (ex.: Iriun esperando o celular)
        self._lidos        = 0     # quadros que chegaram (contados pela thread de leitura)
        self._conta_t, self._conta_n = time.monotonic(), 0
        self._amostra, self._iguais  = None, 0
        self._thread   = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        self.last = HandData()
        log.info("Câmera + HandLandmarker inicializados")

    def _open(self):
        src = self._source
        if isinstance(src, int):
            # No Windows, câmeras virtuais (Iriun, OBS) só entregam imagem pelo DirectShow
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        else:
            cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    # ─── Leitura principal ────────────────────────────────────────────────────

    def read(self) -> HandData:
        agora = time.monotonic()
        if agora - self._conta_t >= 1.0:              # quadros por segundo da câmera, a cada 1 s
            self.fps_camera = (self._lidos - self._conta_n) / (agora - self._conta_t)
            self._conta_t, self._conta_n = agora, self._lidos
            self.medido = True
        if self._threaded:
            frame, self._latest = self._latest, None
            if frame is None:            # ainda não chegou quadro novo: mantém o último
                self.last.fresh = False
                return self.last
        else:
            ret, frame = self.cap.read()
            if not ret:
                self.last = HandData()
                return self.last

        # Imagem idêntica à anterior (nem o ruído do sensor muda): é uma tela de espera, não a câmera
        amostra = frame[::16, ::16].copy()
        self._iguais = self._iguais + 1 if self._amostra is not None and np.array_equal(amostra, self._amostra) else 0
        self._amostra = amostra
        self.imagem_parada = self._iguais >= 15

        # Câmera de celular costuma mandar imagem grande (ex.: 1920x1080).
        # Reduz para a largura padrão, mantendo a proporção.
        h, w = frame.shape[:2]
        k = CAM_WIDTH / max(h, w)
        if k < 1:
            frame = cv2.resize(frame, (round(w * k), round(h * k)),
                               interpolation=cv2.INTER_AREA)
        if self._rotate is not None:
            frame = cv2.rotate(frame, self._rotate)

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms = max(self._ts_ms + 1, int(time.monotonic() * 1000))
        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(mp_img, self._ts_ms)
        self.ms_mao = 0.9 * self.ms_mao + 0.1 * (time.perf_counter() - t0) * 1000

        data = HandData(frame_rgb=rgb.copy(), frame_clean=rgb)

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
            data.raw_landmarks = [v for lm in lm_list for v in (lm.x, lm.y, lm.z)]
            data.bbox          = self._bbox(lm_list)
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

    @staticmethod
    def _bbox(landmarks: list, margin: float = 0.15) -> List[float]:
        """
        Caixa em volta da mão no formato do YOLO:
        [x_centro, y_centro, largura, altura], tudo entre 0 e 1.
        A margem evita cortar a ponta dos dedos.
        """
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        x0 = max(0.0, min(xs) - margin * w)
        x1 = min(1.0, max(xs) + margin * w)
        y0 = max(0.0, min(ys) - margin * h)
        y1 = min(1.0, max(ys) + margin * h)
        return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]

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

    def _reader(self):
        while self._running:
            try:
                ret, frame = self.cap.read() if self.cap.isOpened() else (False, None)
            except cv2.error:
                ret, frame = False, None
            if ret:
                self._latest = frame
                self._lidos += 1
                continue
            # Sem vídeo (celular com o servidor parado, Wi-Fi caiu...): espera e tenta de novo
            self.last = HandData()
            time.sleep(2)
            if self._running:
                log.warning("Sem vídeo em %s. Tentando conectar de novo...", self._source)
                self.cap.release()
                self.cap = self._open()
                if self.cap.isOpened():
                    log.info("Câmera conectada")

    def release(self):
        self._running = False
        if self._threaded:
            self._thread.join(timeout=2)   # espera a leitura parar antes de soltar a câmera
        self.cap.release()
        self._landmarker.close()
        log.info("Câmera liberada")
