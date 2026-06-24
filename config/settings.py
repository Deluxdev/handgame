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

# ── Cores ─────────────────────────────────────────────────────────────────────
class Colors:
    BG        = (10,  12,  30)
    BG_PANEL  = (18,  20,  45)
    ACCENT    = (0,   200, 255)
    ACCENT2   = (180,  60, 255)
    WHITE     = (255, 255, 255)
    GRAY      = (120, 120, 140)
    DARK_GRAY = (35,  35,  55)
