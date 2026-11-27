"""
HandGame - Reconhecimento com a rede LSTM treinada no Colab (notebook 1).

O jogo não usa Keras. O notebook exporta os pesos da rede para
assets/models/libras_lstm_pesos.npz e aqui as contas da LSTM são feitas com
NumPy, do mesmo jeito que as camadas do Keras fazem. O próprio notebook
confere que as duas contas dão o mesmo resultado antes de salvar.

A rede olha 24 quadros de uma vez (1,6 s a 15 quadros por segundo). Cada
quadro tem 65 valores: 63 da pose da mão e 2 do deslocamento do pulso.
"""
import os
import json
import time
import logging
from collections import deque

import numpy as np

log = logging.getLogger(__name__)

PASTA_MODELO = "assets/models"
ARQ_PESOS    = "libras_lstm_pesos.npz"
ARQ_INFO     = "libras_lstm_info.json"
ARQ_FORMAS   = "libras_lstm_formas.npz"   # quadros guardados para conferir a forma da mão (sinais com movimento)

PAUSA_MAX  = 0.5   # segundos sem mão que zeram a sequência
# Caminho mínimo do pulso numa janela de 1,6 s (em tamanhos de mão) para contar como "com movimento".
# Medido nas gravações do Erick em 24/11/2026: sinais parados até 0,42; K e J a partir de 0,89.
# O notebook salva o valor usado no treino em libras_lstm_info.json ("movimento_min").
MOVIMENTO_MIN_PADRAO = 0.6
SUAVIZAR_N = 5     # média das últimas previsões, para o resultado não ficar pulando


# ─── Mesmas contas do notebook 1 ──────────────────────────────────────────────

def features_novas(pontos, aspecto):
    """(T, 63) pontos crus -> (T, 65): pose normalizada + deslocamento do pulso."""
    p = np.asarray(pontos, dtype=np.float32).reshape(-1, 21, 3).copy()
    p[:, :, 0] *= aspecto                      # x e y na mesma unidade (a imagem é mais larga que alta)
    p[:, :, 2] *= aspecto
    pulso   = p[:, 0, :2].copy()
    rel     = p - p[:, 0:1, :]
    tamanho = np.abs(rel).max(axis=(1, 2))
    tamanho[tamanho == 0] = 1.0
    pose = (rel / tamanho[:, None, None]).reshape(-1, 63)
    mov  = np.diff(pulso, axis=0, prepend=pulso[:1]) / tamanho[:, None]
    return np.concatenate([pose, mov], axis=1).astype(np.float32)


def reamostrar_ate(t, pontos, t_fim, n, fps):
    """Interpola n quadros espaçados de 1/fps segundo, o último no instante t_fim."""
    grade  = t_fim - np.arange(n - 1, -1, -1) / fps
    pontos = np.asarray(pontos, dtype=np.float32)
    return np.stack([np.interp(grade, t, pontos[:, k]) for k in range(pontos.shape[1])],
                    axis=1).astype(np.float32)


def assinatura_forma(poses, pares):
    """(quadros, 63) -> distâncias entre pontos da mão divididas pelo tamanho da palma.
    Não muda quando a mão gira; é a mesma conta da seção 4.1 do notebook."""
    p = np.asarray(poses, dtype=np.float32).reshape(-1, 21, 3)
    palma = np.maximum(np.linalg.norm(p[:, 9] - p[:, 0], axis=1), 1e-6)[:, None]
    return np.stack([np.linalg.norm(p[:, a] - p[:, b], axis=1) for a, b in pares], axis=1) / palma


def nota_forma(poses, prototipos, pares):
    """Mediana, nos quadros, da distância até o quadro gravado mais parecido (0 = mesma forma de mão)."""
    q = assinatura_forma(poses, pares)
    return float(np.median(np.linalg.norm(q[:, None, :] - prototipos[None], axis=2).min(axis=1)))


def sigmoide(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def lstm_probabilidades(pesos, X):
    """
    X: (lote, quadros, 65) -> probabilidade de cada sinal, (lote, classes).
    Camadas: Normalization -> LSTM(64) -> Dropout (não age na previsão)
             -> Dense ReLU -> Dense softmax.
    """
    X = (X - pesos["norm_media"]) / np.maximum(np.sqrt(pesos["norm_var"]), pesos["epsilon"])
    W, U, b = pesos["lstm_W"], pesos["lstm_U"], pesos["lstm_b"]
    n = U.shape[0]                              # número de unidades da LSTM
    h = np.zeros((X.shape[0], n), dtype=np.float32)
    c = np.zeros_like(h)
    for passo in range(X.shape[1]):
        z = X[:, passo] @ W + h @ U + b         # as 4 portas de uma vez, na ordem do Keras: i, f, c, o
        i = sigmoide(z[:, :n])                  # porta de entrada
        f = sigmoide(z[:, n:2 * n])             # porta de esquecimento
        g = np.tanh(z[:, 2 * n:3 * n])          # candidata a entrar na memória
        o = sigmoide(z[:, 3 * n:])              # porta de saída
        c = f * c + i * g                       # memória da célula
        h = o * np.tanh(c)                      # saída da LSTM neste quadro
    d = np.maximum(0.0, h @ pesos["densa_W"] + pesos["densa_b"])
    z = d @ pesos["saida_W"] + pesos["saida_b"]
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ─── Reconhecedor usado pelo jogo ─────────────────────────────────────────────

class LSTMRecognizer:
    """Guarda os últimos quadros com mão e pergunta à LSTM qual é o sinal."""

    def __init__(self, pasta: str = PASTA_MODELO):
        self.pesos   = None
        self.classes = []
        self.fps     = 15
        self.janela  = 24
        self._t      = deque()     # instante de cada quadro (s)
        self._pontos = deque()     # 63 valores crus de cada quadro
        self._aspecto = 4 / 3
        self._ultimo  = None       # última vez que a mão apareceu
        self._novo    = False      # chegou quadro novo desde a última previsão?
        self._probs   = deque(maxlen=SUAVIZAR_N)
        self._resposta = ("", 0.0)
        self.movimento_min = MOVIMENTO_MIN_PADRAO
        self.movimento = 0.0       # caminho do pulso na última janela (tamanhos de mão)
        self.parado    = True      # a última janela ficou abaixo do mínimo de movimento?
        # Conferência da forma da mão nos sinais com movimento (seção 12.2 do notebook)
        self.formas, self.limite_forma, self.pares_forma = {}, {}, []
        self.nota_forma = 0.0      # nota da última janela para o sinal respondido (0 = igual às gravações)
        self.forma_ok   = True     # a forma da mão bate com as gravações do sinal respondido?
        self._carregar(pasta)

    def _carregar(self, pasta: str):
        arq_pesos = os.path.join(pasta, ARQ_PESOS)
        arq_info  = os.path.join(pasta, ARQ_INFO)
        if not (os.path.exists(arq_pesos) and os.path.exists(arq_info)):
            log.warning("LSTM não encontrada em %s: rode o notebook 1 para treinar e copiar o modelo", pasta)
            return
        try:
            with open(arq_info, encoding="utf-8") as f:
                info = json.load(f)
            with np.load(arq_pesos) as z:
                pesos = {k: z[k] for k in z.files}
            classes = list(info["classes"])
            if pesos["saida_W"].shape[1] != len(classes) or pesos["lstm_W"].shape[0] != int(info["n_features"]):
                raise ValueError("os pesos não batem com libras_lstm_info.json")
            self.pesos, self.classes = pesos, classes
            self.fps, self.janela = int(info["fps_alvo"]), int(info["janela"])
            self.movimento_min = float(info.get("movimento_min", MOVIMENTO_MIN_PADRAO))
            arq_formas = os.path.join(pasta, info.get("arquivo_formas", ARQ_FORMAS))
            if info.get("pares_forma") and os.path.exists(arq_formas):
                with np.load(arq_formas) as z:
                    self.formas = {k: z[k] for k in z.files}
                self.limite_forma = {k: float(v) for k, v in info.get("limite_forma", {}).items() if v}
                self.pares_forma = [tuple(par) for par in info["pares_forma"]]
            log.info("LSTM carregada: %d sinais, janela de %d quadros a %d por segundo",
                     len(classes), self.janela, self.fps)
        except Exception as e:
            log.warning("Erro ao carregar a LSTM: %s", e)
            self.pesos = None

    @property
    def model_ready(self) -> bool:
        return self.pesos is not None

    @property
    def duracao(self) -> float:
        """Segundos de vídeo que a rede olha de uma vez."""
        return self.janela / self.fps

    def update(self, hand, agora: float = None):
        """Chamar a cada volta do jogo. Guarda só os quadros novos em que a mão aparece."""
        agora = time.monotonic() if agora is None else agora
        if self._ultimo is not None and agora - self._ultimo > PAUSA_MAX:
            self.clear()                        # a mão sumiu: a sequência recomeça
        if not hand.detected or not hand.raw_landmarks or not getattr(hand, "fresh", True):
            return
        if hand.frame_rgb is not None:
            h, w = hand.frame_rgb.shape[:2]
            self._aspecto = w / h
        self._ultimo = agora
        self._novo   = True
        self._t.append(agora)
        self._pontos.append(hand.raw_landmarks)
        while agora - self._t[0] > self.duracao + 0.5:   # guarda só a janela e uma folga
            self._t.popleft()
            self._pontos.popleft()

    def clear(self):
        self._t.clear()
        self._pontos.clear()
        self._probs.clear()
        self._ultimo, self._novo, self._resposta = None, False, ("", 0.0)
        self.movimento, self.parado = 0.0, True
        self.nota_forma, self.forma_ok = 0.0, True

    def reset_history(self):
        """Troca de sinal no jogo: zera só a média das previsões."""
        self._probs.clear()
        self._resposta = ("", 0.0)

    def predict(self, landmarks=None):
        """
        Retorna (sinal, confiança). O sinal fica vazio enquanto a mão não
        aparecer por 1,6 s seguidos, porque a rede olha a sequência inteira.
        O parâmetro existe só para ter a mesma cara do reconhecedor antigo.
        """
        if self.pesos is None or not self._novo:
            return self._resposta
        self._novo = False
        t = np.array(self._t, dtype=np.float64)
        if len(t) < 2 or t[-1] - t[0] < self.duracao:
            return self._resposta
        t -= t[0]
        # um quadro a mais no começo, só para calcular o deslocamento do primeiro
        pontos = reamostrar_ate(t, np.array(self._pontos), t[-1], self.janela + 1, self.fps)
        x = features_novas(pontos, self._aspecto)[1:]
        # mesmo cálculo do notebook: soma do deslocamento do pulso nos 24 quadros
        self.movimento = float(np.abs(x[:, 63:]).sum())
        self.parado = self.movimento < self.movimento_min
        self._probs.append(lstm_probabilidades(self.pesos, x[None])[0])
        media = np.mean(self._probs, axis=0)
        k = int(np.argmax(media))
        self._resposta = (self.classes[k], float(media[k]))
        # Sinal com movimento: a forma da mão nesta janela parece com a das gravações dele?
        self.nota_forma, self.forma_ok = 0.0, True
        lab = self.classes[k]
        if lab in self.formas and lab in self.limite_forma:
            self.nota_forma = nota_forma(x[:, :63], self.formas[lab], self.pares_forma)
            self.forma_ok = self.nota_forma <= self.limite_forma[lab]
        return self._resposta
