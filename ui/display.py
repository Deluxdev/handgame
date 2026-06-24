"""
HandGame - Interface gráfica principal (pygame).
Gerencia todos os modos: menu, tradução, aprendizado, coleta e treino.
"""
import pygame
import cv2
import numpy as np
import logging
import time
from typing import Optional

from config.settings import (
    SCREEN_WIDTH, SCREEN_HEIGHT, FPS_TARGET, TITLE,
    Colors, AppMode, ALL_LABELS, ALPHABET, NUMBERS, COMMON_WORDS
)

log = logging.getLogger(__name__)


class Display:
    """Renderiza a interface do HandGame."""

    CAM_W = 480
    CAM_H = 360

    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.clock  = pygame.time.Clock()
        self._fonts: dict = {}

    # ─── Fontes ───────────────────────────────────────────────────────────────

    def _font(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont("Arial", size, bold=bold)
        return self._fonts[key]

    # ─── Menu principal ───────────────────────────────────────────────────────

    def draw_menu(self, model_ready: bool):
        self.screen.fill(Colors.BG)
        self._title("HandGame", 72, y=80)
        self._subtitle("Libras em Tempo Real", 24, y=165)

        options = [
            (AppMode.TRANSLATE, "Traduzir em Tempo Real",
             "Camera detecta sinais e monta texto"),
            (AppMode.LEARN,     "Modo Aprendizado",
             "Veja o sinal e tente reproduzir"),
            (AppMode.COLLECT,   "Coletar Dados",
             "Grave amostras para treinar o modelo"),
            (AppMode.TRAIN,     "Treinar Modelo",
             "Treina o classificador com os dados coletados"),
        ]

        cy = 260
        for mode, label, desc in options:
            locked = (mode in (AppMode.TRANSLATE, AppMode.LEARN)) and not model_ready
            self._menu_button(label, desc, cy, locked=locked)
            cy += 80

        status = "Modelo: OK" if model_ready else "Modelo: nao treinado — colete dados"
        color  = Colors.SUCCESS if model_ready else Colors.WARNING
        self._text(status, 16, Colors.GRAY if model_ready else color,
                   cx=SCREEN_WIDTH // 2, y=SCREEN_HEIGHT - 40)

        pygame.display.flip()
        self.clock.tick(FPS_TARGET)

    def _menu_button(self, label: str, desc: str, y: int, locked: bool = False):
        w, h = 560, 64
        x    = (SCREEN_WIDTH - w) // 2
        rect = pygame.Rect(x, y, w, h)
        color = Colors.DARK_GRAY if locked else Colors.BG_PANEL
        pygame.draw.rect(self.screen, color, rect, border_radius=10)
        border = Colors.GRAY if locked else Colors.ACCENT
        pygame.draw.rect(self.screen, border, rect, width=2, border_radius=10)

        lbl_surf = self._font(20, bold=True).render(
            label + (" (bloqueado)" if locked else ""), True,
            Colors.GRAY if locked else Colors.WHITE
        )
        desc_surf = self._font(14).render(desc, True, Colors.GRAY)
        self.screen.blit(lbl_surf,  (x + 20, y + 10))
        self.screen.blit(desc_surf, (x + 20, y + 36))

    # ─── Modo Tradução ────────────────────────────────────────────────────────

    def draw_translate(self, frame_rgb: Optional[np.ndarray],
                       label: str, confidence: float,
                       hold_progress: float,
                       sentence: str, current_word: str,
                       history: list, tts_ready: bool):
        self.screen.fill(Colors.BG)

        # Câmera
        self._draw_camera(frame_rgb, x=20, y=20)

        # Painel direito
        px = self.CAM_W + 40
        pw = SCREEN_WIDTH - px - 10

        # Sinal atual
        self._text("Sinal Detectado", 16, Colors.GRAY, x=px, y=20)
        lbl_color = Colors.ACCENT if label else Colors.DARK_GRAY
        lbl_text  = label if label else "---"
        self._text(lbl_text, 72, lbl_color, bold=True, cx=px + pw // 2, y=45)

        # Confiança
        if label:
            conf_text = f"{confidence:.0%}"
            self._text(conf_text, 20, Colors.SUCCESS, cx=px + pw // 2, y=128)
            self._progress_bar(px + 20, 155, pw - 40, 12, confidence, Colors.SUCCESS)

        # Barra de hold (confirmação)
        self._text("Confirmar sinal", 13, Colors.GRAY, x=px, y=175)
        self._progress_bar(px + 20, 195, pw - 40, 14, hold_progress, Colors.ACCENT2)

        # Palavra em construção
        self._text("Palavra:", 14, Colors.GRAY, x=px, y=220)
        self._text(current_word or "_", 32, Colors.WHITE, bold=True, x=px + 10, y=240)

        # Frase montada
        self._text("Frase:", 14, Colors.GRAY, x=px, y=290)
        self._text_wrap(sentence or "...", 22, Colors.ACCENT,
                        px + 10, 315, pw - 20, line_height=28)

        # Histórico
        self._text("Historico:", 13, Colors.GRAY, x=px, y=420)
        for i, h in enumerate(history[-4:]):
            self._text(h, 14, Colors.GRAY, x=px + 10, y=445 + i * 22)

        # Atalhos
        hints = [
            "ESPACO — fechar palavra",
            "BACKSPACE — apagar",
            "T — falar frase (TTS)",
            "C — limpar tudo",
            "ESC — menu",
        ]
        hy = SCREEN_HEIGHT - len(hints) * 20 - 10
        for hint in hints:
            self._text(hint, 12, Colors.DARK_GRAY, x=px, y=hy)
            hy += 20

        # Status TTS
        if tts_ready:
            self._text("TTS: ON", 12, Colors.SUCCESS,
                       x=SCREEN_WIDTH - 70, y=SCREEN_HEIGHT - 20)

        pygame.display.flip()
        self.clock.tick(FPS_TARGET)

    # ─── Modo Aprendizado ─────────────────────────────────────────────────────

    def draw_learn(self, frame_rgb: Optional[np.ndarray],
                   target: str, predicted: str,
                   confidence: float, hold_progress: float,
                   score: int, total: int):
        self.screen.fill(Colors.BG)
        self._draw_camera(frame_rgb, x=20, y=20)

        px = self.CAM_W + 40
        pw = SCREEN_WIDTH - px - 10

        self._text("Modo Aprendizado", 18, Colors.ACCENT2, cx=px + pw // 2, y=20)
        self._text(f"Pontos: {score}/{total}", 20, Colors.WHITE,
                   cx=px + pw // 2, y=50)

        # Sinal alvo
        self._text("Faca este sinal:", 15, Colors.GRAY, cx=px + pw // 2, y=90)
        self._text(target, 96, Colors.ACCENT, bold=True, cx=px + pw // 2, y=110)

        # Feedback
        match = (predicted == target)
        fb_color = Colors.SUCCESS if match else Colors.WARNING
        fb_text  = "CORRETO!" if match and predicted else (predicted or "Aguardando...")
        self._text(fb_text, 36, fb_color, bold=True, cx=px + pw // 2, y=230)

        if predicted:
            conf_text = f"Confianca: {confidence:.0%}"
            self._text(conf_text, 16, Colors.GRAY, cx=px + pw // 2, y=275)

        self._text("Progresso:", 13, Colors.GRAY, x=px, y=305)
        self._progress_bar(px + 20, 325, pw - 40, 14, hold_progress, Colors.ACCENT2)

        hints = ["ENTER — proximo sinal", "ESC — menu"]
        for i, h in enumerate(hints):
            self._text(h, 12, Colors.DARK_GRAY,
                       cx=px + pw // 2, y=SCREEN_HEIGHT - 50 + i * 20)

        pygame.display.flip()
        self.clock.tick(FPS_TARGET)

    # ─── Modo Coleta ──────────────────────────────────────────────────────────

    def draw_collect(self, frame_rgb: Optional[np.ndarray],
                     current_label: str, count: int,
                     total: int, is_recording: bool,
                     label_index: int):
        self.screen.fill(Colors.BG)
        self._draw_camera(frame_rgb, x=20, y=20)

        px = self.CAM_W + 40
        pw = SCREEN_WIDTH - px - 10

        self._text("Coleta de Dados", 18, Colors.ACCENT2, cx=px + pw // 2, y=20)
        self._text(f"Total coletado: {total}", 16, Colors.GRAY,
                   cx=px + pw // 2, y=50)

        # Label atual
        self._text("Sinal a gravar:", 15, Colors.GRAY, cx=px + pw // 2, y=90)
        self._text(current_label, 80, Colors.ACCENT, bold=True,
                   cx=px + pw // 2, y=108)
        self._text(f"{count} amostras", 18, Colors.GRAY,
                   cx=px + pw // 2, y=200)

        # Status de gravação
        if is_recording:
            blink = int(time.time() * 3) % 2 == 0
            if blink:
                rec = self._font(20, bold=True).render("● GRAVANDO", True, Colors.ERROR)
                self.screen.blit(rec, rec.get_rect(centerx=px + pw // 2, y=230))
        else:
            self._text("Pressione ESPACO para gravar", 16, Colors.GRAY,
                       cx=px + pw // 2, y=230)

        # Navegação entre labels
        labels_visible = ALL_LABELS[max(0, label_index - 2): label_index + 5]
        ly = 270
        for i, lbl in enumerate(labels_visible):
            is_cur = (lbl == current_label)
            color  = Colors.ACCENT if is_cur else Colors.GRAY
            size   = 20 if is_cur else 14
            self._text(lbl, size, color, cx=px + pw // 2, y=ly)
            ly += 25 if is_cur else 20

        hints = [
            "ESPACO — gravar frame",
            "A/D ou seta — trocar sinal",
            "DEL — apagar amostras deste sinal",
            "ESC — menu",
        ]
        hy = SCREEN_HEIGHT - len(hints) * 20 - 10
        for hint in hints:
            self._text(hint, 12, Colors.DARK_GRAY, cx=px + pw // 2, y=hy)
            hy += 20

        pygame.display.flip()
        self.clock.tick(FPS_TARGET)

    # ─── Modo Treino ──────────────────────────────────────────────────────────

    def draw_train(self, status: str, accuracy: Optional[float] = None,
                   done: bool = False):
        self.screen.fill(Colors.BG)
        self._title("Treinando Modelo", 48, y=120)

        color = Colors.SUCCESS if done else Colors.WARNING
        self._text(status, 22, color, cx=SCREEN_WIDTH // 2, y=230)

        if accuracy is not None:
            self._text(f"Acuracia: {accuracy:.1%}", 28, Colors.ACCENT,
                       bold=True, cx=SCREEN_WIDTH // 2, y=290)

        if not done:
            dots = "." * (int(time.time() * 2) % 4)
            self._text(f"Aguarde{dots}", 18, Colors.GRAY,
                       cx=SCREEN_WIDTH // 2, y=340)
        else:
            self._text("ENTER — continuar", 16, Colors.GRAY,
                       cx=SCREEN_WIDTH // 2, y=360)

        pygame.display.flip()
        self.clock.tick(10)

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _draw_camera(self, frame_rgb: Optional[np.ndarray], x: int, y: int):
        if frame_rgb is not None:
            small  = cv2.resize(frame_rgb, (self.CAM_W, self.CAM_H))
            surf   = pygame.surfarray.make_surface(
                np.ascontiguousarray(small.transpose(1, 0, 2))
            )
            self.screen.blit(surf, (x, y))
        else:
            rect = pygame.Rect(x, y, self.CAM_W, self.CAM_H)
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, rect)
            self._text("Sem camera", 20, Colors.GRAY,
                       cx=x + self.CAM_W // 2, y=y + self.CAM_H // 2)
        pygame.draw.rect(self.screen, Colors.ACCENT,
                         (x - 1, y - 1, self.CAM_W + 2, self.CAM_H + 2), 2)

    def _progress_bar(self, x: int, y: int, w: int, h: int,
                      value: float, color):
        pygame.draw.rect(self.screen, Colors.DARK_GRAY, (x, y, w, h), border_radius=4)
        fw = int(w * max(0.0, min(1.0, value)))
        if fw > 0:
            pygame.draw.rect(self.screen, color, (x, y, fw, h), border_radius=4)

    def _title(self, text: str, size: int, y: int):
        surf = self._font(size, bold=True).render(text, True, Colors.ACCENT)
        self.screen.blit(surf, surf.get_rect(centerx=SCREEN_WIDTH // 2, y=y))

    def _subtitle(self, text: str, size: int, y: int):
        surf = self._font(size).render(text, True, Colors.GRAY)
        self.screen.blit(surf, surf.get_rect(centerx=SCREEN_WIDTH // 2, y=y))

    def _text(self, text: str, size: int, color,
              bold: bool = False,
              x: int = 0, y: int = 0,
              cx: Optional[int] = None):
        surf = self._font(size, bold).render(text, True, color)
        if cx is not None:
            self.screen.blit(surf, surf.get_rect(centerx=cx, y=y))
        else:
            self.screen.blit(surf, (x, y))

    def _text_wrap(self, text: str, size: int, color,
                   x: int, y: int, max_w: int, line_height: int = 24):
        font  = self._font(size)
        words = text.split()
        line  = ""
        for word in words:
            test = line + word + " "
            if font.size(test)[0] > max_w and line:
                self.screen.blit(font.render(line.strip(), True, color), (x, y))
                y   += line_height
                line = word + " "
            else:
                line = test
        if line:
            self.screen.blit(font.render(line.strip(), True, color), (x, y))
