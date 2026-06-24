"""
HandGame - Classificador de gestos de Libras.
Usa landmarks do MediaPipe para classificar sinais via Random Forest / MLP.
"""
import os
import csv
import logging
import numpy as np
from collections import deque
from typing import Optional, Tuple

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from config.settings import (
    MODEL_PATH, DATA_PATH, CONFIDENCE_MIN,
    HISTORY_SIZE, HOLD_FRAMES, ALL_LABELS
)

log = logging.getLogger(__name__)


class GestureClassifier:
    """
    Classifica gestos de Libras a partir de landmarks normalizados.
    Suaviza predições com histórico de frames e confirma sinal após
    HOLD_FRAMES frames consecutivos com o mesmo resultado.
    """

    def __init__(self):
        self.model:   Optional[object]       = None
        self.encoder: Optional[LabelEncoder] = None
        self._history: deque = deque(maxlen=HISTORY_SIZE)
        self._hold_label: str = ""
        self._hold_count: int = 0
        self._confirmed:  str = ""

        self._load()

    # ─── Carregamento ─────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(MODEL_PATH):
            bundle = joblib.load(MODEL_PATH)
            self.model   = bundle["model"]
            self.encoder = bundle["encoder"]
            log.info("Modelo carregado: %s (%d classes)",
                     MODEL_PATH, len(self.encoder.classes_))
        else:
            log.warning("Modelo não encontrado em %s — colete dados e treine.", MODEL_PATH)

    @property
    def ready(self) -> bool:
        return self.model is not None

    # ─── Predição ─────────────────────────────────────────────────────────────

    def predict(self, landmarks: list) -> Tuple[str, float]:
        """
        Recebe lista de 63 floats (landmarks normalizados).
        Retorna (label, confiança) suavizado pelo histórico.
        Retorna ("", 0.0) se confiança insuficiente ou modelo indisponível.
        """
        if not self.ready or not landmarks:
            return "", 0.0

        x     = np.array(landmarks).reshape(1, -1)
        proba = self.model.predict_proba(x)[0]
        idx   = int(np.argmax(proba))
        conf  = float(proba[idx])
        label = self.encoder.inverse_transform([idx])[0]

        if conf < CONFIDENCE_MIN:
            self._history.clear()
            return "", conf

        self._history.append(label)

        # Voto majoritário no histórico
        if len(self._history) == HISTORY_SIZE:
            from collections import Counter
            majority, count = Counter(self._history).most_common(1)[0]
            if count >= HISTORY_SIZE * 0.6:
                label = majority
            else:
                return "", conf

        # Confirmação por hold
        if label == self._hold_label:
            self._hold_count += 1
        else:
            self._hold_label = label
            self._hold_count = 1

        if self._hold_count >= HOLD_FRAMES:
            self._confirmed  = label
            self._hold_count = 0

        return label, conf

    @property
    def confirmed(self) -> str:
        """Retorna e limpa o último sinal confirmado (hold completo)."""
        val = self._confirmed
        self._confirmed = ""
        return val

    def reset(self):
        """Limpa histórico e estado de hold."""
        self._history.clear()
        self._hold_label = ""
        self._hold_count = 0
        self._confirmed  = ""

    # ─── Progresso do hold (para barra de progresso na UI) ────────────────────

    @property
    def hold_progress(self) -> float:
        return min(1.0, self._hold_count / HOLD_FRAMES)

    # ─── Treinamento ──────────────────────────────────────────────────────────

    @classmethod
    def train(cls, data_path: str = DATA_PATH, model_path: str = MODEL_PATH) -> dict:
        """
        Treina o classificador a partir do CSV de landmarks coletados.
        Retorna métricas de avaliação.
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset não encontrado: {data_path}")

        X, y = [], []
        with open(data_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 64:
                    continue
                label = row[0]
                feats = [float(v) for v in row[1:64]]
                X.append(feats)
                y.append(label)

        if not X:
            raise ValueError("Dataset vazio — colete amostras primeiro.")

        X = np.array(X)
        y = np.array(y)

        encoder = LabelEncoder()
        y_enc   = encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
        )

        log.info("Treinando com %d amostras, %d classes...", len(X_train), len(encoder.classes_))

        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=500,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred  = model.predict(X_test)
        report  = classification_report(y_test, y_pred,
                                        target_names=encoder.classes_, output_dict=True)
        acc     = report["accuracy"]
        log.info("Acurácia no teste: %.1f%%", acc * 100)

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump({"model": model, "encoder": encoder}, model_path)
        log.info("Modelo salvo em %s", model_path)

        return {"accuracy": acc, "classes": list(encoder.classes_), "samples": len(X)}
