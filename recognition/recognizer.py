"""
HandGame - Reconhecedor com suporte a sinais estáticos E dinâmicos.
Usa janela temporal de frames para capturar movimento.
"""
import os, json, logging
import numpy as np
from collections import deque, Counter
from typing import List, Tuple

from recognition.features import (
    extract_full, MOTION_WINDOW, N_TOTAL
)

log = logging.getLogger(__name__)

DATA_PATH    = "assets/data/samples.json"
MODEL_PATH   = "assets/models/libras_model.pkl"
SAMPLES_NEED = 40
CONF_CORRECT = 0.60
CONF_NEAR    = 0.40
SMOOTH_N     = 12

# Sinais que exigem movimento (aviso na UI)
DYNAMIC_SIGNS = {"H", "J", "Z"}


class Recognizer:

    def __init__(self):
        self._data: dict[str, List[List[float]]] = {}
        self._model  = None
        self._scaler = None
        # Buffer temporal compartilhado — mantém os últimos MOTION_WINDOW frames
        self._buf: deque = deque(maxlen=MOTION_WINDOW)
        self._smooth: deque = deque(maxlen=SMOOTH_N)

        self._load_data()
        self._load_model()

    # ─── Persistência ─────────────────────────────────────────────────────────

    def _load_data(self):
        if os.path.exists(DATA_PATH):
            with open(DATA_PATH, encoding="utf-8") as f:
                self._data = json.load(f)
            log.info("Dataset: %d sinais, %d amostras total",
                     len(self._data), sum(len(v) for v in self._data.values()))

    def _save_data(self):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(self._data, f)

    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            return
        try:
            import joblib
            b = joblib.load(MODEL_PATH)
            self._model, self._scaler = b["model"], b["scaler"]
            log.info("Modelo carregado: %d classes", len(self._model.classes_))
        except Exception as e:
            log.warning("Erro ao carregar modelo: %s", e)

    # ─── Coleta ───────────────────────────────────────────────────────────────

    def add_sample(self, sign: str, landmarks: List[float]) -> int:
        """Extrai features completas (estáticas + movimento do buffer atual) e salva."""
        feats = extract_full(landmarks, self._buf).tolist()
        self._data.setdefault(sign, []).append(feats)
        self._save_data()
        return len(self._data[sign])

    def sample_count(self, sign: str) -> int:
        return len(self._data.get(sign, []))

    def has_enough(self, sign: str) -> bool:
        return self.sample_count(sign) >= SAMPLES_NEED

    def can_train(self) -> bool:
        return any(len(v) >= 10 for v in self._data.values())

    def delete_samples(self, sign: str):
        self._data.pop(sign, None)
        self._save_data()

    # ─── Buffer temporal ──────────────────────────────────────────────────────

    def push_frame(self, landmarks: List[float]):
        """Deve ser chamado a cada frame com a mão detectada."""
        self._buf.append(list(landmarks))

    def clear_buffer(self):
        self._buf.clear()

    # ─── Treinamento ──────────────────────────────────────────────────────────

    def train(self) -> dict:
        from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.neural_network  import MLPClassifier
        from sklearn.pipeline        import Pipeline
        from sklearn.preprocessing   import StandardScaler
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        import joblib

        X, y = [], []
        for sign, samples in self._data.items():
            if len(samples) < 10:
                continue
            for s in samples:
                if len(s) == N_TOTAL:
                    X.append(s)
                    y.append(sign)

        if len(set(y)) < 2:
            raise ValueError("Precisa de pelo menos 2 sinais com amostras suficientes.")

        X = np.array(X, dtype=np.float32)
        y = np.array(y)

        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X)

        # Ensemble de 3 modelos
        rf = RandomForestClassifier(
            n_estimators=400, max_depth=None,
            min_samples_leaf=1, random_state=42, n_jobs=-1
        )
        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu", max_iter=1000,
            random_state=42, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=20
        )
        gb = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1,
            max_depth=4, random_state=42
        )

        from sklearn.ensemble import VotingClassifier
        ensemble = VotingClassifier(
            estimators=[("rf", rf), ("mlp", mlp), ("gb", gb)],
            voting="soft"
        )
        ensemble.fit(X_sc, y)

        # Avaliação com cross-validation estratificado
        n_splits = min(5, min(Counter(y).values()))
        if n_splits >= 2:
            cv     = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            scores = cross_val_score(ensemble, X_sc, y, cv=cv, scoring="accuracy")
            acc    = float(scores.mean())
        else:
            acc = float((ensemble.predict(X_sc) == y).mean())

        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump({"model": ensemble, "scaler": scaler}, MODEL_PATH)
        self._model, self._scaler = ensemble, scaler
        self.reset_history()

        log.info("Treinamento: %.1f%% acurácia, %d classes, %d amostras",
                 acc*100, len(set(y)), len(X))
        return {"accuracy": acc, "labels": list(set(y)), "n_samples": len(X)}

    # ─── Predição ─────────────────────────────────────────────────────────────

    def predict(self, landmarks: List[float]) -> Tuple[str, float]:
        if self._model is None or not landmarks:
            return "", 0.0

        feats = extract_full(landmarks, self._buf).reshape(1, -1).astype(np.float32)
        feats = self._scaler.transform(feats)

        proba = self._model.predict_proba(feats)[0]
        idx   = int(np.argmax(proba))
        conf  = float(proba[idx])
        label = self._model.classes_[idx]

        # Suavização por voto majoritário
        self._smooth.append((label, conf))
        if len(self._smooth) >= SMOOTH_N // 2:
            votes = Counter(l for l, _ in self._smooth)
            label = votes.most_common(1)[0][0]
            conf  = float(np.mean([c for l, c in self._smooth if l == label]))

        return label, conf

    def reset_history(self):
        self._smooth.clear()
        self._buf.clear()

    @property
    def model_ready(self) -> bool:
        return self._model is not None

    @staticmethod
    def feedback(target: str, predicted: str, conf: float) -> str:
        if predicted == target and conf >= CONF_CORRECT:
            return "correct"
        if predicted == target and conf >= CONF_NEAR:
            return "near"
        return "wrong"

    @staticmethod
    def is_dynamic(sign: str) -> bool:
        return sign in DYNAMIC_SIGNS
