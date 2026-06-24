"""
HandGame - Coletor de dados de treinamento.
Salva landmarks + label num CSV para treinar o classificador.
"""
import os
import csv
import logging
from typing import List

from config.settings import DATA_PATH, ALL_LABELS

log = logging.getLogger(__name__)


class DataCollector:
    """
    Gerencia a coleta de amostras de landmarks para treinamento.
    Cada amostra = label + 63 floats (landmarks normalizados).
    """

    def __init__(self, path: str = DATA_PATH):
        self.path     = path
        self._counts  = self._load_counts()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log.info("DataCollector pronto. Amostras por classe: %s", self._counts)

    def _load_counts(self) -> dict:
        counts = {lbl: 0 for lbl in ALL_LABELS}
        if not os.path.exists(self.path):
            return counts
        with open(self.path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and row[0] in counts:
                    counts[row[0]] += 1
        return counts

    def save(self, label: str, landmarks: List[float]) -> bool:
        """Salva uma amostra no CSV. Retorna True se salvo com sucesso."""
        if label not in ALL_LABELS:
            log.warning("Label desconhecido: %s", label)
            return False
        if len(landmarks) != 63:
            return False

        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([label] + [f"{v:.6f}" for v in landmarks])

        self._counts[label] = self._counts.get(label, 0) + 1
        return True

    def count(self, label: str) -> int:
        return self._counts.get(label, 0)

    def total(self) -> int:
        return sum(self._counts.values())

    def least_sampled(self, n: int = 5) -> List[str]:
        """Retorna as N classes com menos amostras (para guiar a coleta)."""
        return sorted(ALL_LABELS, key=lambda l: self._counts.get(l, 0))[:n]

    def clear(self, label: str | None = None):
        """Remove amostras de uma label específica ou todas."""
        if label is None:
            if os.path.exists(self.path):
                os.remove(self.path)
            self._counts = {lbl: 0 for lbl in ALL_LABELS}
        else:
            # Reescreve o CSV sem as linhas da label
            rows = []
            if os.path.exists(self.path):
                with open(self.path, newline="", encoding="utf-8") as f:
                    rows = [r for r in csv.reader(f) if r and r[0] != label]
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            self._counts[label] = 0
