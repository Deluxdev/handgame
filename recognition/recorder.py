"""
HandGame - Gravador do dataset novo.

Cada gravação (os 4 segundos da tecla ESPAÇO no modo de coleta) vira uma pasta:

    <DATASET_DIR>/<pessoa>/<sinal>/<gravacao>/
        rec.json    pontos crus da mão em todos os quadros, caixa da mão e metadados
        000.jpg ... algumas imagens limpas do quadro (sem o esqueleto desenhado)

O mesmo material serve para todas as técnicas:
  - LSTM / MLP: sequência de pontos (rec.json)
  - CNN:        recorte da mão (imagem + caixa)
  - YOLO:       imagem inteira + caixa no formato [x_centro, y_centro, largura, altura]

Guardar pessoa e gravação separadas permite dividir treino/validação/teste
sem misturar quadros da mesma gravação.
"""
import os
import re
import json
import shutil
import time
import logging
import unicodedata
import cv2

from config.settings import DATASET_DIR, RECORD_IMG_EVERY

log = logging.getLogger(__name__)

MIN_FRAMES = 10   # gravação com menos quadros que isso é descartada


class SequenceRecorder:

    def __init__(self, person: str = "anonimo", root: str = DATASET_DIR):
        # Nome sem acento, espaço ou símbolo, para servir de nome de pasta
        person = unicodedata.normalize("NFKD", person).encode("ascii", "ignore").decode()
        self.person = re.sub(r"[^a-z0-9_-]", "", person.lower()) or "anonimo"
        self.root   = root
        self._sign: str    = ""
        self._frames: list = []
        self._images: list = []     # (nome do arquivo, quadro RGB)
        self._last_img     = -1.0
        self._counts: dict = {}     # cache de gravações por sinal

    # ─── Gravação ─────────────────────────────────────────────────────────────

    def start(self, sign: str):
        self._sign     = sign
        self._frames   = []
        self._images   = []
        self._last_img = -1.0

    def add(self, hand, elapsed: float):
        """Guarda um quadro com mão detectada. `elapsed` = segundos desde o início."""
        if not self._sign or not hand.raw_landmarks or not getattr(hand, "fresh", True):
            return

        img_name = None
        if hand.frame_clean is not None and elapsed - self._last_img >= RECORD_IMG_EVERY:
            img_name = f"{len(self._images):03d}.jpg"
            self._images.append((img_name, hand.frame_clean))
            self._last_img = elapsed

        self._frames.append({
            "t":    round(elapsed, 4),
            "lm":   [round(v, 5) for v in hand.raw_landmarks],
            "bbox": [round(v, 5) for v in hand.bbox],
            "hand": hand.handedness,
            "img":  img_name,
        })

    def cancel(self):
        self.start("")

    def finish(self) -> int:
        """Salva a gravação em disco. Retorna o número de quadros salvos (0 = descartada)."""
        sign, frames, images = self._sign, self._frames, self._images
        self.cancel()

        if not sign or len(frames) < MIN_FRAMES:
            log.warning("Gravação descartada: só %d quadros com mão", len(frames))
            return 0

        rec_id  = time.strftime("rec_%Y%m%d_%H%M%S")
        rec_dir = os.path.join(self._sign_dir(sign), rec_id)
        os.makedirs(rec_dir, exist_ok=True)

        for name, rgb in images:
            cv2.imwrite(os.path.join(rec_dir, name),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])

        h, w = images[0][1].shape[:2] if images else (0, 0)
        meta = {
            "sign":     sign,
            "person":   self.person,
            "rec_id":   rec_id,
            "mirrored": True,          # a câmera é espelhada em vision/capture.py
            "img_w":    w,
            "img_h":    h,
            "n_frames": len(frames),
            "duration": frames[-1]["t"],
            "frames":   frames,
        }
        with open(os.path.join(rec_dir, "rec.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)

        self._counts[sign] = self.count(sign) + 1
        log.info("Gravação salva: %s (%d quadros, %d imagens)",
                 rec_dir, len(frames), len(images))
        return len(frames)

    @property
    def n_frames(self) -> int:
        """Quadros já guardados na gravação em andamento."""
        return len(self._frames)

    def discard_last(self, sign: str) -> str:
        """
        Tira da coleta a gravação mais recente desta pessoa para este sinal.
        Não apaga: move para <pasta de dados>/descartadas/<pessoa>/<sinal>/.
        Retorna o nome da gravação ("" se não havia nenhuma).
        """
        d = self._sign_dir(sign)
        recs = sorted(r for r in (os.listdir(d) if os.path.isdir(d) else [])
                      if os.path.exists(os.path.join(d, r, "rec.json")))
        if not recs:
            return ""
        ultima = recs[-1]
        destino = os.path.join(os.path.dirname(os.path.normpath(self.root)),
                               "descartadas", self.person, sign)
        os.makedirs(destino, exist_ok=True)
        shutil.move(os.path.join(d, ultima), os.path.join(destino, ultima))
        self._counts.pop(sign, None)        # recontar na próxima vez
        log.info("Gravação descartada: %s/%s/%s", self.person, sign, ultima)
        return ultima

    # ─── Contagem ─────────────────────────────────────────────────────────────

    def _sign_dir(self, sign: str) -> str:
        return os.path.join(self.root, self.person, sign)

    def count(self, sign: str) -> int:
        """Quantas gravações esta pessoa já tem deste sinal."""
        if sign not in self._counts:
            d = self._sign_dir(sign)
            self._counts[sign] = sum(
                os.path.exists(os.path.join(d, r, "rec.json"))
                for r in (os.listdir(d) if os.path.isdir(d) else [])
            )
        return self._counts[sign]
