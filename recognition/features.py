"""
HandGame - Extração de features estáticas + temporais (movimento).
Features estáticas: pose da mão num frame.
Features de movimento: trajetória ao longo de uma janela de frames.
"""
import numpy as np
from collections import deque
from typing import List, Deque

# ── Índices MediaPipe ─────────────────────────────────────────────────────────
TIPS  = [4, 8, 12, 16, 20]
MCPS  = [1, 5,  9, 13, 17]
PIPS  = [2, 6, 10, 14, 18]
DIPS  = [3, 7, 11, 15, 19]

# Pontos-chave usados para features de movimento
KEY_PTS = [0, 4, 8, 12, 16, 20]   # pulso + 5 pontas

JOINT_TRIPLES = [
    (0,1,2),(1,2,3),(2,3,4),
    (0,5,6),(5,6,7),(6,7,8),
    (0,9,10),(9,10,11),(10,11,12),
    (0,13,14),(13,14,15),(14,15,16),
    (0,17,18),(17,18,19),(18,19,20),
]

DIST_PAIRS = [
    (4,8),(4,12),(4,16),(4,20),
    (8,12),(8,16),(8,20),
    (12,16),(12,20),(16,20),
    (4,0),(8,0),(12,0),(16,0),(20,0),
]

# Tamanho da janela temporal
MOTION_WINDOW = 20   # frames (~0.66s a 30fps)

# Número de features
N_STATIC = 103
N_MOTION = 40        # detalhado abaixo
N_TOTAL  = N_STATIC + N_MOTION   # 143


# ── Features estáticas (103) ──────────────────────────────────────────────────

def extract_static(raw: List[float]) -> np.ndarray:
    """
    103 features de um único frame:
      63 coords normalizadas + 15 ângulos + 15 distâncias + 5 extensões + 5 alturas
    """
    pts = np.array(raw, dtype=np.float32).reshape(21, 3)

    coords = pts.flatten()                                          # 63

    angles = []                                                     # 15
    for a, b, c in JOINT_TRIPLES:
        v1, v2 = pts[a]-pts[b], pts[c]-pts[b]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-8 and n2 > 1e-8:
            angles.append(float(np.clip(np.dot(v1,v2)/(n1*n2), -1., 1.)))
        else:
            angles.append(0.)

    dists = [float(np.linalg.norm(pts[i]-pts[j])) for i,j in DIST_PAIRS]  # 15

    extensions = [float(np.linalg.norm(pts[t])/(np.linalg.norm(pts[m])+1e-8))
                  for t, m in zip(TIPS, MCPS)]                     # 5

    tip_y = [float(pts[t][1]) for t in TIPS]                       # 5

    return np.concatenate([coords, angles, dists, extensions, tip_y])


# ── Features de movimento (40) ───────────────────────────────────────────────

def extract_motion(buf: Deque) -> np.ndarray:
    """
    40 features temporais de uma janela de frames:
      Para os 6 pontos-chave (pulso + 5 pontas):
        - Deslocamento total início→fim  (6×3 = 18)
        - Velocidade média (magnitude)   (6×1 =  6)
        - Aceleração média (magnitude)   (6×1 =  6)
      + Direção dominante do movimento   (3)
      + Curvatura da trajetória          (1)
      + Flag de movimento significativo  (1)  [0/1]
      + Assimetria X vs Y do movimento   (2)
      Maior (padded com zeros se buf vazio) → sempre 40 valores
    """
    if len(buf) < 3:
        return np.zeros(N_MOTION, dtype=np.float32)

    frames = np.array(list(buf), dtype=np.float32)  # (T, 63)
    pts    = frames.reshape(len(frames), 21, 3)      # (T, 21, 3)
    key    = pts[:, KEY_PTS, :]                      # (T, 6, 3)

    # Deslocamento total (início → fim)  18 valores
    disp = (key[-1] - key[0]).flatten()

    # Velocidade frame-a-frame → magnitude média  6 valores
    vel  = np.diff(key, axis=0)                       # (T-1, 6, 3)
    speed = np.linalg.norm(vel, axis=2)               # (T-1, 6)
    mean_speed = speed.mean(axis=0)                   # (6,)

    # Aceleração = diff de velocidade → magnitude média  6 valores
    if len(vel) >= 2:
        acc       = np.diff(vel, axis=0)              # (T-2, 6, 3)
        mean_acc  = np.linalg.norm(acc, axis=2).mean(axis=0)   # (6,)
    else:
        mean_acc  = np.zeros(6, dtype=np.float32)

    # Direção dominante do pulso (PCA simplificada)  3 valores
    wrist_path = key[:, 0, :]                         # (T, 3)
    wrist_disp = wrist_path - wrist_path[0]
    cov        = np.cov(wrist_disp.T) if wrist_disp.std() > 1e-8 else np.eye(3)
    eigvals, eigvecs = np.linalg.eigh(cov)
    dominant_dir = eigvecs[:, -1]                     # (3,)

    # Curvatura: quanto a trajetória desvia da linha reta  1 valor
    total_path  = float(speed[:, 0].sum()) + 1e-8     # comprimento total pulso
    straight    = float(np.linalg.norm(wrist_path[-1] - wrist_path[0]))
    curvature   = float(1.0 - straight / (total_path + 1e-8))

    # Flag de movimento significativo  1 valor
    moving = float(mean_speed[0] > 0.01)

    # Assimetria X vs Y do deslocamento do pulso  2 valores
    dx = float(abs(wrist_path[-1, 0] - wrist_path[0, 0]))
    dy = float(abs(wrist_path[-1, 1] - wrist_path[0, 1]))
    asym = np.array([dx, dy], dtype=np.float32)

    return np.concatenate([
        disp,           # 18
        mean_speed,     #  6
        mean_acc,       #  6
        dominant_dir,   #  3
        [curvature],    #  1
        [moving],       #  1
        asym,           #  2
        np.zeros(3),    #  3  (padding para chegar em 40)
    ]).astype(np.float32)


# ── Feature vector completo ───────────────────────────────────────────────────

def extract_full(raw: List[float], buf: Deque) -> np.ndarray:
    """
    143 features = 103 estáticas + 40 de movimento.
    Usar sempre este para treino e predição.
    """
    return np.concatenate([extract_static(raw), extract_motion(buf)])
