"""
HandGame - Configurações globais
"""

# ── Câmera ────────────────────────────────────────────────────────────────────
CAM_INDEX  = 0
CAM_WIDTH  = 640
CAM_HEIGHT = 480

# ── Sinais disponíveis ────────────────────────────────────────────────────────
ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUMBERS  = [str(i) for i in range(10)]

# ── Coleta do dataset novo (sequências + imagens) ────────────────────────────
DATASET_DIR      = "../dados/coleta"   # fica em Projeto final/dados, fora do repositório do jogo
RECORD_IMG_EVERY = 0.4                 # segundos entre as imagens salvas em cada gravação
RECORDINGS_GOAL  = 10                  # gravações por sinal, por pessoa

# ── Reconhecimento ───────────────────────────────────────────────────────────
DYNAMIC_SIGNS = {"H", "J", "K", "X", "Z"}   # sinais com movimento: os que têm setas nas imagens de
                                            # referência (conferido em 24/11/2026; o notebook usa a mesma lista)
NENHUM        = "NENHUM"          # classe "não é sinal" (gestos à toa): gravada na coleta, nunca é alvo no jogo
CONF_CORRECT  = 0.80              # confiança mínima para contar como acerto (era 0.60 até 23/11/2026)
CONF_NEAR     = 0.60              # acima disso, mas abaixo de CONF_CORRECT: "quase" (era 0.40)

# ── Treino da LSTM pelo jogo (tecla T, roda o notebook 1) ─────────────────────
MIN_GRAVACOES_TREINO = 3          # pelo menos um sinal com 3 capturas, para sobrar validação e teste
MIN_SINAIS_TREINO    = 2          # a rede precisa de pelo menos 2 sinais diferentes

# ── Cores ─────────────────────────────────────────────────────────────────────
class Colors:
    BG        = (10,  12,  30)
    BG_PANEL  = (18,  20,  45)
    ACCENT    = (0,   200, 255)
    ACCENT2   = (180,  60, 255)
    WHITE     = (255, 255, 255)
    GRAY      = (120, 120, 140)
    DARK_GRAY = (35,  35,  55)
