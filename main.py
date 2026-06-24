"""
HandGame — Aprenda Libras
Reconhecimento preciso via ML (RandomForest + MLP ensemble).
"""
import sys, logging, os, time, threading
import cv2, numpy as np, pygame

from vision.capture          import VisionCapture
from recognition.recognizer  import Recognizer, SAMPLES_NEED, DYNAMIC_SIGNS
from services.ai_coach       import AICoach, CoachStatus
from config.settings         import ALPHABET, NUMBERS, Colors

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("handgame")

WIN_W, WIN_H = 1100, 640
CAM_W, CAM_H = 620,  480
PANEL_X      = CAM_W + 30
PANEL_W      = WIN_W - PANEL_X - 10
SIGNS_DIR    = "assets/signs"
ALL_SIGNS    = ALPHABET + NUMBERS

# Cores de feedback
Colors.SUCCESS   = (50,  220, 100)
Colors.WARNING   = (255, 180,   0)
Colors.ERROR     = (255,  70,  70)
Colors.BG_OK     = (15,  50,  25)
Colors.BG_NEAR   = (55,  44,  10)
Colors.BG_WRONG  = (55,  15,  15)

# Estados do app
PLAY     = "play"
COLLECT  = "collect"
TRAINING = "training"


class HandGame:
    def __init__(self):
        pygame.init()
        self._fullscreen = False
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("HandGame — Aprenda Libras")
        self.clock  = pygame.time.Clock()

        self.vision     = VisionCapture()
        self.recognizer = Recognizer()
        self.coach      = AICoach()

        self._idx        = 0
        self._state      = PLAY
        self._ref_cache  = {}

        # Controle de trigger do coach
        self._wrong_since: float = 0.0   # momento em que começou a errar
        self._WRONG_TIMEOUT = 6.0        # segundos errando para pedir dica

        # Coleta automática
        self._collecting    = False
        self._collect_buf   : list = []   # frames capturados
        self._collect_start = 0.0
        self._collect_last  = 0.0        # último frame gravado
        self._COLLECT_DUR   = 4.0        # segundos de gravação
        self._COLLECT_RATE  = 0.12       # intervalo entre capturas (s)

        # Treino em background
        self._train_result  = None
        self._train_err     = ""

        # Fontes
        self._fh  = pygame.font.SysFont("Arial", 150, bold=True)
        self._fb  = pygame.font.SysFont("Arial",  44, bold=True)
        self._fm  = pygame.font.SysFont("Arial",  24, bold=True)
        self._fs  = pygame.font.SysFont("Arial",  17)
        self._fxs = pygame.font.SysFont("Arial",  13)

    # ─── Loop ────────────────────────────────────────────────────────────────

    def run(self):
        while True:
            self.clock.tick(30)
            hand = self.vision.read()

            # Alimenta o buffer temporal a cada frame com mão detectada
            if hand.detected:
                self.recognizer.push_frame(hand.landmarks)
            else:
                self.recognizer.clear_buffer()

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT: self._quit()
                elif ev.type == pygame.KEYDOWN: self._key(ev.key, hand)

            self.screen.fill(Colors.BG)

            if self._state == PLAY:
                self._do_play(hand)
            elif self._state == COLLECT:
                self._do_collect(hand)
            elif self._state == TRAINING:
                self._do_training()

            pygame.display.flip()

    # ─── Estado: PLAY ────────────────────────────────────────────────────────

    def _do_play(self, hand):
        sign = ALL_SIGNS[self._idx]
        fb, label, conf = "none", "", 0.0

        if hand.detected and self.recognizer.model_ready:
            label, conf = self.recognizer.predict(hand.landmarks)
            fb = self.recognizer.feedback(sign, label, conf)

        # ── Triggers do Coach IA ──────────────────────────────────────────
        now = time.time()
        if fb == "correct":
            # Acertou → pede elogio + dica de aperfeiçoamento
            self.coach.request(sign, label, conf, correct=True)
            self._wrong_since = 0.0
        elif fb in ("wrong", "near") and hand.detected:
            # Errando por muitos segundos → pede dica corretiva
            if self._wrong_since == 0.0:
                self._wrong_since = now
            elif now - self._wrong_since >= self._WRONG_TIMEOUT:
                self.coach.request(sign, label, conf, correct=False)
                self._wrong_since = now   # reseta timer
        else:
            self._wrong_since = 0.0

        self._draw_camera(hand.frame_rgb, fb)
        self._draw_panel_play(sign, label, conf, fb, hand.detected)
        self._draw_footer(sign)

    # ─── Estado: COLLECT ─────────────────────────────────────────────────────

    def _do_collect(self, hand):
        sign = ALL_SIGNS[self._idx]
        now  = time.time()

        # Captura automática a cada COLLECT_RATE segundos
        if self._collecting and hand.detected:
            elapsed = now - self._collect_start
            if elapsed < self._COLLECT_DUR:
                if now - self._collect_last >= self._COLLECT_RATE:
                    self._collect_buf.append(list(hand.landmarks))
                    self._collect_last = now
            else:
                # Terminou — salva todas as amostras de uma vez
                for lm in self._collect_buf:
                    self.recognizer.add_sample(sign, lm)
                n = self.recognizer.sample_count(sign)
                log.info("Coleta finalizada: %s — %d amostras totais", sign, n)
                self._collecting = False
                self._collect_buf = []
                # Se já tem amostras suficientes, volta para PLAY
                if self.recognizer.has_enough(sign):
                    self._state = PLAY

        progress = 0.0
        if self._collecting:
            progress = min(1.0, (now - self._collect_start) / self._COLLECT_DUR)

        self._draw_camera(hand.frame_rgb, "none")
        self._draw_panel_collect(sign, hand.detected, progress)
        self._draw_footer(sign)

    # ─── Estado: TRAINING ────────────────────────────────────────────────────

    def _do_training(self):
        self.screen.fill(Colors.BG)
        self._text("Treinando modelo...", self._fb, Colors.WARNING,
                   cx=WIN_W // 2, y=WIN_H // 2 - 60)
        dots = "." * (int(time.time() * 3) % 4)
        self._text(f"Aguarde{dots}", self._fm, Colors.GRAY,
                   cx=WIN_W // 2, y=WIN_H // 2)
        self._text("RandomForest + MLP ensemble", self._fxs, Colors.DARK_GRAY,
                   cx=WIN_W // 2, y=WIN_H // 2 + 40)

        if self._train_result is not None:
            acc = self._train_result.get("accuracy", 0)
            n   = self._train_result.get("n_samples", 0)
            self._text(f"Pronto!  Acurácia: {acc:.1%}   Amostras: {n}",
                       self._fm, Colors.SUCCESS, cx=WIN_W // 2, y=WIN_H // 2 + 80)
            self._text("Pressione qualquer tecla para jogar", self._fs, Colors.GRAY,
                       cx=WIN_W // 2, y=WIN_H // 2 + 120)

        if self._train_err:
            self._text(f"Erro: {self._train_err}", self._fs, Colors.ERROR,
                       cx=WIN_W // 2, y=WIN_H // 2 + 80)

    # ─── Câmera ───────────────────────────────────────────────────────────────

    def _draw_camera(self, frame_rgb, fb: str):
        cx, cy = 10, (WIN_H - CAM_H) // 2

        if frame_rgb is not None:
            small = cv2.resize(frame_rgb, (CAM_W, CAM_H))
            surf  = pygame.surfarray.make_surface(
                np.ascontiguousarray(small.transpose(1, 0, 2)))
            self.screen.blit(surf, (cx, cy))
        else:
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, (cx, cy, CAM_W, CAM_H))
            self._text("Sem câmera", self._fs, Colors.GRAY, cx=cx+CAM_W//2, y=cy+CAM_H//2)

        border = {
            "correct": Colors.SUCCESS,
            "near":    Colors.WARNING,
            "wrong":   Colors.ERROR,
            "none":    Colors.ACCENT,
        }.get(fb, Colors.ACCENT)
        pygame.draw.rect(self.screen, border, (cx-2, cy-2, CAM_W+4, CAM_H+4), 3)

        # Overlay CORRETO
        if fb == "correct":
            ov = pygame.Surface((CAM_W, CAM_H), pygame.SRCALPHA)
            ov.fill((50, 220, 100, 45))
            self.screen.blit(ov, (cx, cy))
            t = self._fb.render("CORRETO!", True, Colors.SUCCESS)
            self.screen.blit(t, t.get_rect(centerx=cx+CAM_W//2, centery=cy+CAM_H//2))

        self._text("SUA MÃO", self._fxs, Colors.ACCENT, cx=cx+CAM_W//2, y=cy-20)

    # ─── Painel PLAY ──────────────────────────────────────────────────────────

    def _draw_panel_play(self, sign, label, conf, fb, hand_ok):
        px, pw = PANEL_X, PANEL_W
        self._panel_bg(px, pw)

        # Badge de sinal dinâmico
        is_dyn = sign in DYNAMIC_SIGNS
        if is_dyn:
            blink = int(time.time() * 2) % 2 == 0
            badge_col = Colors.WARNING if blink else (100, 70, 0)
            badge = self._fm.render("↔ MOVA A MÃO", True, badge_col)
            self.screen.blit(badge, badge.get_rect(centerx=px+pw//2, y=40))

        # Imagem ou letra de referência
        img = self._load_ref(sign)
        ref_top = 70 if is_dyn else 50
        if img:
            iy = ref_top + (WIN_H - 180 - img.get_height()) // 2
            self.screen.blit(img, (px + pw//2 - img.get_width()//2, iy))
        else:
            big = self._fh.render(sign, True, Colors.ACCENT)
            self.screen.blit(big, big.get_rect(centerx=px+pw//2, centery=WIN_H//2 - 40))
            self._text(f"assets/signs/{sign}.png", self._fxs, Colors.DARK_GRAY,
                       cx=px+pw//2, y=WIN_H//2 + 90)

        # Área de feedback (fundo colorido)
        fy, fh = WIN_H - 225, 100
        if not self.recognizer.model_ready:
            self._box(px+8, fy, pw-16, fh, Colors.DARK_GRAY, Colors.WARNING)
            self._text("Modelo não treinado", self._fm, Colors.WARNING, cx=px+pw//2, y=fy+10)
            n = self.recognizer.sample_count(sign)
            self._text(f"Pressione C para coletar amostras  ({n}/{SAMPLES_NEED})",
                       self._fs, Colors.GRAY, cx=px+pw//2, y=fy+46)
            if self.recognizer.can_train():
                self._text("Pressione T para treinar o modelo", self._fs,
                           Colors.ACCENT, cx=px+pw//2, y=fy+72)

        elif not hand_ok:
            self._box(px+8, fy, pw-16, fh, Colors.DARK_GRAY, Colors.GRAY)
            self._text("Coloque a mão na câmera", self._fm, Colors.GRAY,
                       cx=px+pw//2, y=fy+38)

        else:
            bg = {"correct": Colors.BG_OK, "near": Colors.BG_NEAR,
                  "wrong": Colors.BG_WRONG, "none": Colors.DARK_GRAY}[fb]
            bc = {"correct": Colors.SUCCESS, "near": Colors.WARNING,
                  "wrong": Colors.ERROR, "none": Colors.GRAY}[fb]
            msg = {"correct": "CORRETO!",
                   "near":    f"Quase! Ajuste ({label}  {conf:.0%})",
                   "wrong":   f"Detectado: {label or '?'}  ({conf:.0%})",
                   "none":    "Aguardando..."}[fb]
            self._box(px+8, fy, pw-16, fh, bg, bc)
            self._text(msg, self._fm, bc, cx=px+pw//2, y=fy+10)

            # Barra de confiança
            bx, by, bw = px+20, fy+48, pw-40
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, (bx,by,bw,14), border_radius=7)
            if conf > 0:
                pygame.draw.rect(self.screen, bc, (bx,by,int(bw*conf),14), border_radius=7)
            self._text(f"{conf:.0%}", self._fxs, bc, x=bx+bw+6, y=by+1)

            # Linha de threshold
            tx = bx + int(bw * 0.60)
            pygame.draw.line(self.screen, Colors.SUCCESS, (tx, by-4), (tx, by+18), 2)
            self._text("60%", self._fxs, Colors.SUCCESS, x=tx-8, y=by-14)

        n = self.recognizer.sample_count(sign)
        self._text(f"Amostras: {n}/{SAMPLES_NEED}   C=coletar  T=treinar  F=pedir dica",
                   self._fxs, Colors.GRAY, cx=px+pw//2, y=fy+80)

        # ── Painel do Coach IA ────────────────────────────────────────────
        self._draw_coach_panel(px, pw)

    # ─── Painel COLLECT ───────────────────────────────────────────────────────

    def _draw_panel_collect(self, sign, hand_ok, progress):
        px, pw = PANEL_X, PANEL_W
        self._panel_bg(px, pw)

        img = self._load_ref(sign)
        if img:
            iy = 50 + (WIN_H - 220 - img.get_height()) // 2
            self.screen.blit(img, (px + pw//2 - img.get_width()//2, iy))
        else:
            big = self._fh.render(sign, True, Colors.ACCENT)
            self.screen.blit(big, big.get_rect(centerx=px+pw//2, centery=WIN_H//2 - 60))

        fy, fh = WIN_H - 220, 130
        if not hand_ok:
            self._box(px+8, fy, pw-16, fh, Colors.DARK_GRAY, Colors.WARNING)
            self._text("Coloque a mão na câmera", self._fm, Colors.WARNING,
                       cx=px+pw//2, y=fy+20)
            self._text("Depois pressione ESPAÇO para gravar", self._fs,
                       Colors.GRAY, cx=px+pw//2, y=fy+55)

        elif not self._collecting:
            n = self.recognizer.sample_count(sign)
            self._box(px+8, fy, pw-16, fh, Colors.BG_NEAR, Colors.WARNING)
            if sign in DYNAMIC_SIGNS:
                self._text(f"↔ Faça o MOVIMENTO do sinal '{sign}' e pressione ESPAÇO",
                           self._fm, Colors.WARNING, cx=px+pw//2, y=fy+10)
                self._text("O app gravará o movimento completo por 4 segundos",
                           self._fxs, Colors.GRAY, cx=px+pw//2, y=fy+40)
            else:
                self._text(f"Faça o sinal  '{sign}'  e pressione ESPAÇO",
                           self._fm, Colors.WARNING, cx=px+pw//2, y=fy+14)
                self._text("Mantenha a mão parada durante a gravação",
                           self._fxs, Colors.GRAY, cx=px+pw//2, y=fy+40)
            self._text(f"Amostras já gravadas: {n}/{SAMPLES_NEED}",
                       self._fs, Colors.GRAY, cx=px+pw//2, y=fy+60)
            if n >= SAMPLES_NEED:
                self._text("OK! Pressione ESC para voltar", self._fs,
                           Colors.SUCCESS, cx=px+pw//2, y=fy+90)
        else:
            # Gravando
            self._box(px+8, fy, pw-16, fh, Colors.BG_OK, Colors.SUCCESS)
            blink = int(time.time() * 4) % 2 == 0
            if blink:
                self._text("● GRAVANDO — mantenha o sinal", self._fm,
                           Colors.SUCCESS, cx=px+pw//2, y=fy+14)
            n_buf = len(self._collect_buf)
            self._text(f"Frames capturados: {n_buf}", self._fs,
                       Colors.GRAY, cx=px+pw//2, y=fy+48)
            # Barra de progresso
            bx, by, bw = px+20, fy+80, pw-40
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, (bx,by,bw,14), border_radius=7)
            pygame.draw.rect(self.screen, Colors.SUCCESS,
                             (bx,by,int(bw*progress),14), border_radius=7)

        self._text("ESC = voltar ao jogo   DEL = apagar amostras deste sinal",
                   self._fxs, Colors.GRAY, cx=px+pw//2, y=WIN_H - 90)

    # ─── Painel Coach IA ──────────────────────────────────────────────────────

    def _draw_coach_panel(self, px: int, pw: int):
        """Exibe o feedback do Coach IA na parte inferior do painel."""
        cy  = WIN_H - 118
        h   = 92
        bx  = px + 8
        bw  = pw - 16

        status = self.coach.status

        if status == CoachStatus.IDLE:
            return

        if status == CoachStatus.LOADING:
            # Animação de "pensando"
            dots  = "." * (int(time.time() * 3) % 4)
            self._box(bx, cy, bw, h, (15, 15, 35), Colors.ACCENT)
            icon  = self._fxs.render("🤖  IA processando" + dots, True, Colors.ACCENT)
            prov  = self._fxs.render(self.coach.provider_name, True, Colors.DARK_GRAY)
            self.screen.blit(icon, icon.get_rect(centerx=px+pw//2, y=cy+10))
            self.screen.blit(prov, prov.get_rect(centerx=px+pw//2, y=cy+30))
            return

        # Exibe feedback (com ou sem erro)
        if status == CoachStatus.ERROR:
            # Borda laranja para erro + feedback estático abaixo
            self._box(bx, cy, bw, h, (40, 20, 10), Colors.WARNING)
            err = self._fxs.render(self.coach.error_msg, True, Colors.WARNING)
            self.screen.blit(err, err.get_rect(centerx=px+pw//2, y=cy+6))
            # Linha divisória
            pygame.draw.line(self.screen, Colors.DARK_GRAY,
                             (bx+8, cy+26), (bx+bw-8, cy+26), 1)
            tip_color = Colors.GRAY
            tip_y     = cy + 32
        else:
            # OK ou fallback estático
            bg = (10, 30, 45) if status == CoachStatus.OK else (25, 25, 25)
            bc = Colors.ACCENT if status == CoachStatus.OK else Colors.GRAY
            self._box(bx, cy, bw, h, bg, bc)
            icon_txt = "🤖 " + self.coach.provider_name
            icon_s = self._fxs.render(icon_txt, True, bc)
            self.screen.blit(icon_s, (bx+8, cy+6))
            tip_color = Colors.WHITE if status == CoachStatus.OK else Colors.GRAY
            tip_y     = cy + 24

        # Texto do feedback (quebra de linha automática)
        self._text_wrap(self.coach.feedback, 13, tip_color,
                        bx+8, tip_y, bw-16, line_h=17)

    def _text_wrap(self, text: str, size: int, color,
                   x: int, y: int, max_w: int, line_h: int = 18):
        font  = pygame.font.SysFont("Arial", size)
        words = text.split()
        line  = ""
        for word in words:
            test = line + word + " "
            if font.size(test)[0] > max_w and line:
                self.screen.blit(font.render(line.strip(), True, color), (x, y))
                y   += line_h
                line = word + " "
            else:
                line = test
        if line:
            self.screen.blit(font.render(line.strip(), True, color), (x, y))

    # ─── Rodapé ───────────────────────────────────────────────────────────────

    def _draw_footer(self, sign):
        prev = ALL_SIGNS[(self._idx - 1) % len(ALL_SIGNS)]
        nxt  = ALL_SIGNS[(self._idx + 1) % len(ALL_SIGNS)]

        cur = self._fs.render(f"{sign}  ({self._idx+1}/{len(ALL_SIGNS)})", True, Colors.WHITE)
        self.screen.blit(cur, cur.get_rect(centerx=PANEL_X+PANEL_W//2, y=WIN_H-20))

        pt = self._fxs.render(f"< {prev}", True, Colors.GRAY)
        nt = self._fxs.render(f"{nxt} >", True, Colors.GRAY)
        self.screen.blit(pt, (PANEL_X+12, WIN_H-20))
        self.screen.blit(nt, (WIN_W-nt.get_width()-12, WIN_H-20))

        hint = self._fxs.render("← → trocar   C coletar   T treinar   F11 tela cheia   ESC sair",
                                 True, Colors.DARK_GRAY)
        self.screen.blit(hint, hint.get_rect(centerx=CAM_W//2+10, y=WIN_H-18))

    # ─── Teclado ─────────────────────────────────────────────────────────────

    def _key(self, key, hand):
        if self._state == TRAINING:
            if self._train_result or self._train_err:
                self._state = PLAY
            return

        if key == pygame.K_ESCAPE:
            if self._state == COLLECT:
                self._collecting  = False
                self._collect_buf = []
                self._state = PLAY
            else:
                self._quit()

        elif key in (pygame.K_RIGHT, pygame.K_d):
            self._idx = (self._idx + 1) % len(ALL_SIGNS)
            self.recognizer.reset_history()
            self.coach.clear()
            self._wrong_since = 0.0

        elif key in (pygame.K_LEFT, pygame.K_a):
            self._idx = (self._idx - 1) % len(ALL_SIGNS)
            self.recognizer.reset_history()
            self.coach.clear()
            self._wrong_since = 0.0

        elif key == pygame.K_F11:
            self._fullscreen = not self._fullscreen
            flags = pygame.FULLSCREEN if self._fullscreen else 0
            self.screen = pygame.display.set_mode((WIN_W, WIN_H), flags)

        elif key == pygame.K_f and self._state == PLAY:
            # Pede dica manualmente
            sign = ALL_SIGNS[self._idx]
            self.coach.request(sign, "", 0.0, correct=False)

        elif key == pygame.K_c:
            self._state      = COLLECT
            self._collecting = False

        elif key == pygame.K_SPACE and self._state == COLLECT:
            if hand.detected and not self._collecting:
                self._collecting    = True
                self._collect_buf   = []
                self._collect_start = time.time()
                self._collect_last  = time.time()

        elif key == pygame.K_t:
            if self.recognizer.can_train():
                self._state       = TRAINING
                self._train_result = None
                self._train_err   = ""
                threading.Thread(target=self._do_train, daemon=True).start()

        elif key == pygame.K_DELETE and self._state == COLLECT:
            self.recognizer.delete_samples(ALL_SIGNS[self._idx])

    def _do_train(self):
        try:
            self._train_result = self.recognizer.train()
        except Exception as e:
            self._train_err = str(e)

    # ─── Helpers visuais ─────────────────────────────────────────────────────

    def _panel_bg(self, px, pw):
        pygame.draw.rect(self.screen, Colors.BG_PANEL,
                         (px, 10, pw, WIN_H-20), border_radius=14)
        pygame.draw.rect(self.screen, Colors.ACCENT2,
                         (px, 10, pw, WIN_H-20), width=2, border_radius=14)
        t = self._fxs.render("REFERÊNCIA — LIBRAS", True, Colors.ACCENT2)
        self.screen.blit(t, (px+pw//2-t.get_width()//2, 20))

    def _box(self, x, y, w, h, fill, border):
        pygame.draw.rect(self.screen, fill,   (x,y,w,h), border_radius=10)
        pygame.draw.rect(self.screen, border, (x,y,w,h), width=2, border_radius=10)

    def _text(self, txt, font, color, x=0, y=0, cx=None):
        s = font.render(str(txt), True, color)
        if cx is not None:
            self.screen.blit(s, s.get_rect(centerx=cx, y=y))
        else:
            self.screen.blit(s, (x, y))

    def _load_ref(self, sign):
        if sign in self._ref_cache:
            return self._ref_cache[sign]
        path = os.path.join(SIGNS_DIR, f"{sign}.png")
        surf = None
        if os.path.exists(path):
            try:
                img   = pygame.image.load(path).convert_alpha()
                mw, mh = PANEL_W-24, WIN_H-220
                sc    = min(mw/img.get_width(), mh/img.get_height())
                surf  = pygame.transform.smoothscale(
                    img, (int(img.get_width()*sc), int(img.get_height()*sc)))
            except Exception as e:
                log.warning("Imagem %s: %s", path, e)
        self._ref_cache[sign] = surf
        return surf

    def _quit(self):
        self.vision.release()
        pygame.quit()
        sys.exit(0)


if __name__ == "__main__":
    HandGame().run()
