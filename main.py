"""
HandGame — Aprenda Libras
Reconhecimento com a rede LSTM treinada pelo notebook 1 (recognition/lstm_numpy.py).
A tecla T roda o notebook 1 em segundo plano para treinar a rede (recognition/treino_lstm.py).
O modelo do 4º Workshop (ensemble do scikit-learn) não é mais usado pelo jogo:
ele só aparece no notebook, como comparação.
"""
import sys, logging, os, time, argparse
import cv2, numpy as np, pygame

from vision.capture          import VisionCapture
from recognition.recorder    import SequenceRecorder
from recognition.lstm_numpy  import LSTMRecognizer
from recognition.treino_lstm import TreinoLSTM, contar_gravacoes, falta_para_treinar
from services.ai_coach       import AICoach, CoachStatus
from config.settings         import (ALPHABET, NUMBERS, Colors, RECORDINGS_GOAL, CAM_INDEX,
                                     DYNAMIC_SIGNS, CONF_CORRECT, CONF_NEAR, NENHUM)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("handgame")

WIN_W, WIN_H = 1100, 640
CAM_W, CAM_H = 620,  480
PANEL_X      = CAM_W + 30
PANEL_W      = WIN_W - PANEL_X - 10
SIGNS_DIR    = "assets/signs"
ALL_SIGNS    = ALPHABET + NUMBERS          # alvos do jogo
SINAIS_COLETA = ALL_SIGNS + [NENHUM]      # na coleta também dá para gravar "Nenhum"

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
TREINO   = "treino"     # treino da LSTM rodando (tecla T)


def nome_sinal(sinal: str) -> str:
    return "Nenhum" if sinal == NENHUM else sinal


def avaliar(alvo: str, previsto: str, conf: float) -> str:
    """correct (acertou com confiança), near (acertou com pouca confiança), wrong ou unknown."""
    if previsto == NENHUM:
        return "unknown"                      # a rede achou que não é sinal nenhum
    if previsto == alvo and conf >= CONF_CORRECT:
        return "correct"
    if previsto == alvo and conf >= CONF_NEAR:
        return "near"
    return "wrong"


class HandGame:
    def __init__(self, person: str = "anonimo", camera=CAM_INDEX, rotate: int = 0,
                 sem_internet: bool = False, tela_cheia: bool = False):
        pygame.init()
        # SCALED: a imagem do jogo (1100 x 640) aumenta para caber na janela ou na tela
        # inteira, sem distorcer. RESIZABLE: dá para maximizar a janela.
        try:
            self.screen = pygame.display.set_mode((WIN_W, WIN_H), pygame.SCALED | pygame.RESIZABLE)
        except pygame.error:
            self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("HandGame — Aprenda Libras")
        self._fullscreen = False
        if tela_cheia:
            self._alternar_tela_cheia()
        self.clock  = pygame.time.Clock()

        self.vision     = VisionCapture(camera, rotate)
        self.lstm       = LSTMRecognizer()            # rede LSTM treinada pelo notebook 1
        self.coach      = AICoach(sem_internet)      # sem internet: dicas guardadas e fixas
        self.recorder   = SequenceRecorder(person)   # dataset novo (sequências + imagens)
        self.treino     = TreinoLSTM()               # tecla T: roda o notebook 1 em segundo plano

        self._idx        = 0
        self._state      = PLAY
        self._ref_cache  = {}

        # Controle de trigger do coach
        self._wrong_since: float = 0.0   # momento em que começou a errar
        self._WRONG_TIMEOUT = 6.0        # segundos errando para pedir dica

        # Coleta (gravações de 4 segundos)
        self._collecting    = False
        self._collect_start = 0.0
        self._COLLECT_DUR   = 4.0        # segundos de gravação

        # Fontes
        self._fh  = pygame.font.SysFont("Arial", 150, bold=True)
        self._fb  = pygame.font.SysFont("Arial",  44, bold=True)
        self._fm  = pygame.font.SysFont("Arial",  24, bold=True)
        self._fs  = pygame.font.SysFont("Arial",  17)
        self._fxs = pygame.font.SysFont("Arial",  13)
        self._fsb  = pygame.font.SysFont("Arial", 17, bold=True)
        self._fkey = pygame.font.SysFont("Arial", 15, bold=True)   # letra da tecla, na legenda
        self._flab = pygame.font.SysFont("Arial", 15)              # o que a tecla faz
        self._aviso = ("", 0.0)                                    # mensagem curta e até quando mostrar
        self._contagem    = {}     # capturas por sinal (recontadas a cada 2 s)
        self._contagem_em = 0.0
        self._t_pedido    = 0.0    # primeiro T quando já existe modelo (pede confirmação)
        self._t_log_fps   = time.time()   # de 10 em 10 s o log diz a velocidade da câmera e do jogo

    # ─── Loop ────────────────────────────────────────────────────────────────

    def run(self):
        while True:
            self.clock.tick(30)
            if self._state == TREINO:
                hand = self.vision.last            # durante o treino a câmera fica parada (sobra CPU)
            else:
                hand = self.vision.read()
                # A LSTM guarda os últimos quadros com mão (ela olha 1,6 s de uma vez)
                self.lstm.update(hand)

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT: self._quit()
                elif ev.type == pygame.KEYDOWN: self._key(ev.key, hand)

            self.screen.fill(Colors.BG)

            if self._state == PLAY:
                self._do_play(hand)
            elif self._state == COLLECT:
                self._do_collect(hand)
            elif self._state == TREINO:
                self._do_treino()

            pygame.display.flip()

            if time.time() - self._t_log_fps >= 10:
                self._t_log_fps = time.time()
                log.info("Câmera: %.0f FPS | jogo: %.0f FPS | MediaPipe: %.0f ms por quadro%s",
                         self.vision.fps_camera, self.clock.get_fps(), self.vision.ms_mao,
                         " | imagem parada (tela de espera?)" if self.vision.imagem_parada else "")

    # ─── Estado: PLAY ────────────────────────────────────────────────────────

    def _do_play(self, hand):
        sign = ALL_SIGNS[self._idx]
        fb, label, conf = "none", "", 0.0

        # Sinal que a rede ainda não aprendeu: não dá para avaliar (o painel avisa)
        treinado = self.lstm.model_ready and sign in self.lstm.classes
        if hand.detected and treinado:
            label, conf = self.lstm.predict()
            if label in DYNAMIC_SIGNS and self.lstm.parado:
                # a rede achou a forma de um sinal com movimento, mas a mão não se mexeu
                fb = "parado" if label == sign else "unknown"
            elif label in DYNAMIC_SIGNS and not self.lstm.forma_ok:
                # a rede achou o movimento de um sinal, mas a forma da mão não bate com as gravações dele
                fb = "forma" if label == sign else "unknown"
            else:
                # Sem resposta ainda (a LSTM espera 1,6 s de mão): mostra "Aguardando..."
                fb = avaliar(sign, label, conf) if label else "none"

        # ── Triggers do Coach IA ──────────────────────────────────────────
        now = time.time()
        if fb == "correct":
            # Acertou → pede elogio + dica de aperfeiçoamento
            self.coach.request(sign, label, conf, correct=True)
            self._wrong_since = 0.0
        elif fb in ("wrong", "near", "unknown", "parado", "forma") and hand.detected:
            # Errando por muitos segundos → pede dica corretiva
            if self._wrong_since == 0.0:
                self._wrong_since = now
            elif now - self._wrong_since >= self._WRONG_TIMEOUT:
                self.coach.request(sign, "" if fb in ("unknown", "parado", "forma") else label, conf, correct=False)
                self._wrong_since = now   # reseta timer
        else:
            self._wrong_since = 0.0

        self._draw_camera(hand.frame_rgb, fb)
        self._draw_aviso()
        self._draw_modelo()
        self._draw_panel_play(sign, label, conf, fb, hand.detected)
        self._draw_footer(sign)

    # ─── Modelo em uso ───────────────────────────────────────────────────────

    def _draw_modelo(self):
        """Linha em cima da câmera dizendo se a LSTM está reconhecendo."""
        cx, cy = 10, (WIN_H - CAM_H) // 2
        if self.lstm.model_ready:
            n = sum(1 for c in self.lstm.classes if c != NENHUM)
            texto, cor = f"Reconhecimento: rede neural LSTM ({n} sinais)", Colors.ACCENT2
        else:
            texto, cor = "Reconhecimento: modelo ainda não treinado", Colors.WARNING
        self._text(texto, self._fxs, cor, cx=cx + CAM_W // 2, y=cy - 44)

    # ─── Estado: COLLECT ─────────────────────────────────────────────────────

    def _do_collect(self, hand):
        sign = SINAIS_COLETA[self._idx]
        now  = time.time()

        if self._collecting:
            elapsed = now - self._collect_start
            if elapsed < self._COLLECT_DUR:
                if hand.detected:
                    # Todos os quadros com mão: pontos crus, caixa e algumas imagens
                    self.recorder.add(hand, elapsed)
            else:
                self.recorder.finish()
                log.info("Coleta: %s com %d gravações de %s", sign,
                         self.recorder.count(sign), self.recorder.person)
                self._collecting = False
                # Continua no modo de coleta: são várias gravações por sinal (ESC volta)

        progress = 0.0
        if self._collecting:
            progress = min(1.0, (now - self._collect_start) / self._COLLECT_DUR)

        self._draw_camera(hand.frame_rgb, "none")
        self._draw_aviso()
        self._draw_panel_collect(sign, hand.detected, progress)
        self._draw_footer(sign)

    # ─── Estado: TREINO (tecla T) ────────────────────────────────────────────

    def _iniciar_treino(self):
        contagem = self._contar(forcar=True)
        agora = time.time()
        if not contagem:
            self._aviso = ("Nenhuma captura ainda: aperte C para gravar", agora + 4)
            return
        if falta_para_treinar(contagem):
            self._aviso = ("Para treinar: " + falta_para_treinar(contagem).lower(), agora + 4)
            return
        if self.lstm.model_ready and agora - self._t_pedido > 4:
            # já existe um modelo: pede confirmação para ninguém treinar por engano
            self._t_pedido = agora
            self._aviso = ("Aperte T de novo para treinar com todas as capturas", agora + 4)
            return
        self._t_pedido = 0.0
        self.coach.clear()
        self.treino.iniciar()
        self._state = TREINO

    def _do_treino(self):
        if self.treino.atualizar() and self.treino.ok:
            self.lstm = LSTMRecognizer()           # carrega a rede que acabou de ser treinada
        cx, cy = WIN_W // 2, WIN_H // 2
        if self.treino.rodando:
            m, s = divmod(int(time.time() - self.treino.inicio), 60)
            pontos = "." * (int(time.time() * 2) % 4)
            self._text("Treinando a rede LSTM" + pontos, self._fb, Colors.WARNING, cx=cx, y=cy - 130)
            self._text(f"{m:02d}:{s:02d}", self._fb, Colors.WHITE, cx=cx, y=cy - 60)
            total = sum(self._contagem.values())
            self._text(f"A rede está aprendendo com {total} capturas de {len(self._contagem)} sinais.",
                       self._fs, Colors.GRAY, cx=cx, y=cy + 10)
            self._text("É uma rede só para todos os sinais, por isso ela treina com tudo junto.",
                       self._fs, Colors.GRAY, cx=cx, y=cy + 36)
            self._text("Pode levar alguns minutos. A câmera volta quando terminar.",
                       self._fs, Colors.GRAY, cx=cx, y=cy + 62)
        elif self.treino.ok:
            r = self.treino.resultado
            self._text("Pronto! A rede foi treinada.", self._fb, Colors.SUCCESS, cx=cx, y=cy - 130)
            nota = r.get("teste", {}).get("lstm", {})
            if nota:
                por_pessoa = len(r.get("pessoas", [])) >= 3
                quem = (f"com {', '.join(r.get('pessoas_teste', []))}, que não entrou no treino"
                        if por_pessoa else "com gravações que ficaram fora do treino")
                classes = r.get("classes", self.lstm.classes)
                extra = " e a classe Nenhum" if NENHUM in classes else ""
                self._text(f"Ela aprendeu {sum(1 for c in classes if c != NENHUM)} sinais{extra}.",
                           self._fm, Colors.WHITE, cx=cx, y=cy - 50)
                self._text(f"No teste {quem}:", self._fs, Colors.GRAY, cx=cx, y=cy - 4)
                self._text(f"acertou {nota.get('acuracia', 0):.0%} das janelas "
                           f"(Macro F1 {nota.get('macro_f1', 0):.2f})",
                           self._fm, Colors.ACCENT, cx=cx, y=cy + 24)
                # teste do notebook: sinal com movimento feito com a mão ou o movimento errado (seção 12.1)
                me = r.get("movimento_errado", {})                   # decisão do jogo: rede + movimento + forma
                errado = (me.get("jogo") or me.get("lstm") or {}).get("correto_no_movimento_errado")
                if errado is not None:
                    self._text(f"J ou K com a mão ou o movimento errado: o jogo deu CORRETO em {errado:.0%} (o ideal é 0%)",
                               self._fs, Colors.GRAY, cx=cx, y=cy + 58)
                n = sum(1 for c in classes if c != NENHUM)
                testados = [s for s in r.get("sinais_no_teste", []) if s != NENHUM]
                if testados and len(testados) < n:
                    self._text(f"Entraram no teste {len(testados)} de {n} sinais "
                               "(os outros têm menos de 3 capturas)", self._fs, Colors.GRAY, cx=cx, y=cy + 84)
                if self._contagem and min(self._contagem.values()) < RECORDINGS_GOAL:
                    self._text(f"Com poucas capturas o número ainda não vale: o ideal são "
                               f"{RECORDINGS_GOAL} de cada sinal.", self._fs, Colors.WARNING, cx=cx, y=cy + 110)
            self._text("Aperte qualquer tecla para jogar", self._fs, Colors.GRAY, cx=cx, y=cy + 146)
        else:
            self._text("O treino não terminou", self._fb, Colors.ERROR, cx=cx, y=cy - 130)
            self._text(self.treino.erro, self._fm, Colors.WHITE, cx=cx, y=cy - 50)
            self._text("Aperte qualquer tecla para voltar", self._fs, Colors.GRAY, cx=cx, y=cy + 10)
        self._draw_teclas()

    def _contar(self, forcar: bool = False) -> dict:
        """Capturas por sinal na coleta (recontadas no máximo a cada 2 s)."""
        agora = time.time()
        if forcar or agora - self._contagem_em > 2.0:
            self._contagem, self._contagem_em = contar_gravacoes(), agora
        return self._contagem

    # ─── Câmera ───────────────────────────────────────────────────────────────

    def _draw_camera(self, frame_rgb, fb: str):
        cx, cy = 10, (WIN_H - CAM_H) // 2

        if frame_rgb is not None:
            # Mantém a proporção da câmera (16:9 ou 4:3) e completa com preto
            h, w = frame_rgb.shape[:2]
            k = min(CAM_W / w, CAM_H / h)
            nw, nh = int(w * k), int(h * k)
            small = cv2.resize(frame_rgb, (nw, nh))
            surf  = pygame.surfarray.make_surface(
                np.ascontiguousarray(small.transpose(1, 0, 2)))
            pygame.draw.rect(self.screen, (0, 0, 0), (cx, cy, CAM_W, CAM_H))
            self.screen.blit(surf, (cx + (CAM_W - nw) // 2, cy + (CAM_H - nh) // 2))
        else:
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, (cx, cy, CAM_W, CAM_H))
            self._text("Sem câmera", self._fs, Colors.GRAY, cx=cx+CAM_W//2, y=cy+CAM_H//2)

        border = {
            "correct": Colors.SUCCESS,
            "near":    Colors.WARNING,
            "wrong":   Colors.ERROR,
            "none":    Colors.ACCENT,
            "unknown": Colors.GRAY,
            "parado":  Colors.WARNING,
            "forma":   Colors.WARNING,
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
        self._draw_velocidade(cx, cy)

    def _draw_velocidade(self, cx, cy):
        """Quadros por segundo da câmera e do jogo, em cima da imagem. Avisa quando a câmera é o gargalo."""
        v = self.vision
        if not v.medido:
            return                                   # primeiro segundo: ainda medindo
        texto = f"Câmera {v.fps_camera:.0f} FPS · jogo {self.clock.get_fps():.0f} FPS"
        lenta = v.imagem_parada or v.fps_camera < 15
        s = self._fxs.render(texto, True, Colors.WARNING if lenta else Colors.GRAY)
        self.screen.blit(s, (cx + CAM_W - s.get_width(), cy - 20))
        if v.imagem_parada:
            aviso = "A câmera manda sempre a mesma imagem: abra o app da câmera no celular"
        elif v.fps_camera < 1:
            aviso = "A câmera parou de mandar imagem: confira o app no celular"
        elif lenta:
            aviso = f"Câmera lenta ({v.fps_camera:.0f} FPS; o normal é 25 a 30): confira o app no celular"
        else:
            return
        self._text(aviso, self._fxs, Colors.WARNING, cx=cx + CAM_W // 2, y=cy - 66)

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
        if not self.lstm.model_ready:
            contagem = self._contar()
            self._box(px+8, fy, pw-16, fh, Colors.DARK_GRAY, Colors.WARNING)
            if not contagem:
                self._text("Nenhuma captura ainda", self._fm, Colors.WARNING, cx=px+pw//2, y=fy+10)
                self._text("Aperte C para gravar os sinais", self._fs, Colors.GRAY,
                           cx=px+pw//2, y=fy+46)
                self._text("e depois T para treinar a rede", self._fs, Colors.GRAY,
                           cx=px+pw//2, y=fy+70)
            else:
                falta = falta_para_treinar(contagem)
                self._text("Modelo ainda não treinado", self._fm, Colors.WARNING, cx=px+pw//2, y=fy+10)
                if len(contagem) <= 6:      # poucos sinais: mostra quantas capturas cada um tem
                    lista = " · ".join(f"{nome_sinal(s)} {n}" for s, n in sorted(contagem.items()))
                    resumo = f"Capturas: {lista}"
                else:
                    resumo = f"Capturas: {sum(contagem.values())} de {len(contagem)} sinais"
                self._text(resumo, self._fs, Colors.GRAY, cx=px+pw//2, y=fy+46)
                self._text(falta or "Aperte T para treinar a rede", self._fs,
                           Colors.GRAY if falta else Colors.ACCENT, cx=px+pw//2, y=fy+70)

        elif sign not in self.lstm.classes:
            n = self._contar().get(sign, 0)
            self._box(px+8, fy, pw-16, fh, Colors.DARK_GRAY, Colors.WARNING)
            self._text(f"O '{sign}' ainda não foi treinado", self._fm, Colors.WARNING,
                       cx=px+pw//2, y=fy+14)
            if n == 0:
                dica = f"Grave o '{sign}' (C) e aperte T para incluir na rede"
            else:
                dica = f"Já tem {n} captura{'s' if n > 1 else ''}: aperte T para incluir na rede"
            self._text(dica, self._fs, Colors.GRAY, cx=px+pw//2, y=fy+54)

        elif not hand_ok:
            self._box(px+8, fy, pw-16, fh, Colors.DARK_GRAY, Colors.GRAY)
            self._text("Coloque a mão na câmera", self._fm, Colors.GRAY,
                       cx=px+pw//2, y=fy+38)

        else:
            bg = {"correct": Colors.BG_OK, "near": Colors.BG_NEAR, "wrong": Colors.BG_WRONG,
                  "none": Colors.DARK_GRAY, "unknown": Colors.DARK_GRAY, "parado": Colors.BG_NEAR,
                  "forma": Colors.BG_NEAR}[fb]
            bc = {"correct": Colors.SUCCESS, "near": Colors.WARNING, "wrong": Colors.ERROR,
                  "none": Colors.GRAY, "unknown": Colors.GRAY, "parado": Colors.WARNING,
                  "forma": Colors.WARNING}[fb]
            msg = {"correct": "CORRETO!",
                   "near":    f"Quase! Ajuste ({label}  {conf:.0%})",
                   "wrong":   f"Detectado: {label or '?'}  ({conf:.0%})",
                   "none":    "Aguardando...",
                   "unknown": "Não reconheci o sinal",
                   "parado":  f"Faça o movimento do '{sign}'",
                   "forma":   f"Confira a forma da mão do '{sign}'"}[fb]
            self._box(px+8, fy, pw-16, fh, bg, bc)
            self._text(msg, self._fm, bc, cx=px+pw//2, y=fy+10)
            if fb in ("unknown", "parado", "forma"):
                if fb == "parado":
                    dica = "Sinal com movimento: só a forma da mão não basta"
                elif fb == "forma":
                    dica = f"O movimento lembra o '{sign}', mas a mão não: veja a imagem"
                elif sign in DYNAMIC_SIGNS:
                    dica = f"Confira a forma da mão e o movimento do '{sign}'"
                else:
                    dica = f"Faça o sinal '{sign}' como na imagem"
                self._text(dica, self._fs, Colors.GRAY, cx=px+pw//2, y=fy+50)
                self._draw_coach_panel(px, pw)
                return

            # Barra de confiança
            bx, by, bw = px+20, fy+48, pw-40
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, (bx,by,bw,14), border_radius=7)
            if conf > 0:
                pygame.draw.rect(self.screen, bc, (bx,by,int(bw*conf),14), border_radius=7)
            self._text(f"{conf:.0%}", self._fxs, bc, x=bx+bw+6, y=by+1)

            # Linha de threshold
            tx = bx + int(bw * CONF_CORRECT)
            pygame.draw.line(self.screen, Colors.SUCCESS, (tx, by-4), (tx, by+18), 2)
            self._text(f"{CONF_CORRECT:.0%}", self._fxs, Colors.SUCCESS, x=tx-8, y=by-14)

        # ── Painel do Coach IA ────────────────────────────────────────────
        self._draw_coach_panel(px, pw)

    # ─── Painel COLLECT ───────────────────────────────────────────────────────

    def _draw_panel_collect(self, sign, hand_ok, progress):
        px, pw = PANEL_X, PANEL_W
        self._panel_bg(px, pw)

        img = None if sign == NENHUM else self._load_ref(sign)
        if img:
            iy = 50 + (WIN_H - 220 - img.get_height()) // 2
            self.screen.blit(img, (px + pw//2 - img.get_width()//2, iy))
        elif sign == NENHUM:
            # "Nenhum" não tem imagem: explica o que gravar
            self._text("Nenhum", self._fb, Colors.ACCENT, cx=px+pw//2, y=110)
            for i, linha in enumerate(["Grave gestos que NÃO são sinais:",
                                       "mão parada à toa, mão mexendo,",
                                       "trocando de um sinal para outro,",
                                       "sinal feito pela metade,",
                                       "J ou K com a mão ou o movimento errado."]):
                self._text(linha, self._fs, Colors.WHITE if i == 0 else Colors.GRAY,
                           cx=px+pw//2, y=190 + i * 28)
            self._text("Assim a rede aprende a dizer \"não reconheci\".", self._fs, Colors.ACCENT,
                       cx=px+pw//2, y=344)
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
            self._box(px+8, fy, pw-16, fh, Colors.BG_NEAR, Colors.WARNING)
            if sign == NENHUM:
                self._text("Gestos à toa (não é sinal)", self._fm, Colors.WARNING,
                           cx=px+pw//2, y=fy+12)
                self._text("Aperte ESPAÇO e mexa a mão à toa por 4 s", self._fs,
                           Colors.GRAY, cx=px+pw//2, y=fy+46)
            elif sign in DYNAMIC_SIGNS:
                self._text(f"Repita o MOVIMENTO do '{sign}'", self._fm, Colors.WARNING,
                           cx=px+pw//2, y=fy+12)
                self._text("Aperte ESPAÇO e repita sem parar por 4 s", self._fs,
                           Colors.GRAY, cx=px+pw//2, y=fy+46)
            else:
                self._text(f"Faça o sinal '{sign}'", self._fm, Colors.WARNING,
                           cx=px+pw//2, y=fy+12)
                self._text("Aperte ESPAÇO e segure parado por 4 s", self._fs,
                           Colors.GRAY, cx=px+pw//2, y=fy+46)
            r = self.recorder.count(sign)
            done = r >= RECORDINGS_GOAL
            self._text(f"Gravações de {self.recorder.person}: {r}/{RECORDINGS_GOAL}", self._fsb,
                       Colors.SUCCESS if done else Colors.ACCENT, cx=px+pw//2, y=fy+80)
            if done:
                self._text("Pronto! Aperte → para o próximo sinal", self._fs, Colors.SUCCESS,
                           cx=px+pw//2, y=fy+104)
        else:
            # Gravando
            self._box(px+8, fy, pw-16, fh, Colors.BG_OK, Colors.SUCCESS)
            if int(time.time() * 4) % 2 == 0:
                self._text("GRAVANDO... mantenha o sinal", self._fm,
                           Colors.SUCCESS, cx=px+pw//2, y=fy+14)
            self._text(f"Quadros gravados: {self.recorder.n_frames}", self._fs,
                       Colors.GRAY, cx=px+pw//2, y=fy+48)
            # Barra de progresso
            bx, by, bw = px+20, fy+80, pw-40
            pygame.draw.rect(self.screen, Colors.DARK_GRAY, (bx,by,bw,14), border_radius=7)
            pygame.draw.rect(self.screen, Colors.SUCCESS,
                             (bx,by,int(bw*progress),14), border_radius=7)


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
            self._text("IA pensando" + dots, self._fxs, Colors.ACCENT, cx=px+pw//2, y=cy+10)
            self._text(self.coach.provider_name, self._fxs, Colors.DARK_GRAY, cx=px+pw//2, y=cy+30)
            return

        # Dica da IA (nova ou guardada) em azul; dica fixa em cinza.
        # No canto, de onde veio a dica (o motivo de um erro vai só para o log).
        da_ia = status in (CoachStatus.OK, CoachStatus.CACHE)
        bg = (10, 30, 45) if da_ia else (25, 25, 25)
        bc = Colors.ACCENT if da_ia else Colors.GRAY
        self._box(bx, cy, bw, h, bg, bc)
        self._text(self.coach.origem, self._fxs, bc, x=bx+8, y=cy+6)
        self._text_wrap(self.coach.feedback, 13, Colors.WHITE if da_ia else Colors.GRAY,
                        bx+8, cy+24, bw-16, line_h=17)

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

    def _lista(self):
        """Sinais que as setas percorrem: na coleta inclui o "Nenhum"."""
        return SINAIS_COLETA if self._state == COLLECT else ALL_SIGNS

    def _draw_footer(self, sign):
        lista = self._lista()
        prev = nome_sinal(lista[(self._idx - 1) % len(lista)])
        nxt  = nome_sinal(lista[(self._idx + 1) % len(lista)])

        cur = self._fs.render(f"{nome_sinal(sign)}  ({self._idx+1}/{len(lista)})", True, Colors.WHITE)
        self.screen.blit(cur, cur.get_rect(centerx=PANEL_X+PANEL_W//2, y=WIN_H-20))

        pt = self._fxs.render(f"< {prev}", True, Colors.GRAY)
        nt = self._fxs.render(f"{nxt} >", True, Colors.GRAY)
        self.screen.blit(pt, (PANEL_X+12, WIN_H-20))
        self.screen.blit(nt, (WIN_W-nt.get_width()-12, WIN_H-20))

        self._draw_teclas()

    def _draw_teclas(self):
        """Legenda embaixo da câmera: cada tecla num quadrinho colorido e o que ela faz ao lado."""
        if self._state == TREINO:
            itens = ([("ESC", "Cancelar o treino", Colors.ERROR)] if self.treino.rodando
                     else [("Qualquer tecla", "Voltar ao jogo", Colors.ACCENT)])
        elif self._state == COLLECT and self._collecting:
            itens = [("ESC", "Cancelar e voltar ao jogo", Colors.ERROR)]
        elif self._state == COLLECT:
            itens = [("ESPAÇO", "Gravar 4 segundos", Colors.SUCCESS),
                     ("← →", "Trocar sinal", Colors.ACCENT),
                     ("BACKSPACE", "Descartar a última gravação", Colors.WARNING),
                     ("ESC", "Voltar ao jogo", Colors.ACCENT)]
        else:
            itens = [("← →", "Trocar sinal", Colors.ACCENT),
                     ("C", "Gravar dados", Colors.SUCCESS)]
            if self.treino.disponivel:
                itens.append(("T", "Treinar a rede", Colors.WARNING))
            itens += [("F", "Dica do coach", Colors.ACCENT),
                     ("F11", "Tela cheia", Colors.ACCENT),
                     ("ESC", "Sair", Colors.ACCENT)]

        x0 = 10
        x, y = x0, (WIN_H - CAM_H) // 2 + CAM_H + 10
        for tecla, acao, cor in itens:
            ts = self._fkey.render(tecla, True, Colors.WHITE)
            ls = self._flab.render(acao, True, (215, 215, 230))
            w = ts.get_width() + 16
            if x > x0 and x + w + 6 + ls.get_width() > x0 + CAM_W:   # não cabe: próxima linha
                x, y = x0, y + 32
            pygame.draw.rect(self.screen, (35, 40, 65), (x, y, w, 26), border_radius=6)
            pygame.draw.rect(self.screen, cor, (x, y, w, 26), width=2, border_radius=6)
            self.screen.blit(ts, ts.get_rect(center=(x + w // 2, y + 13)))
            self.screen.blit(ls, (x + w + 6, y + 13 - ls.get_height() // 2))
            x += w + 6 + ls.get_width() + 22

    # ─── Teclado ─────────────────────────────────────────────────────────────

    def _key(self, key, hand):
        # Tela de treino: ESC cancela; depois que termina, qualquer tecla volta ao jogo
        if self._state == TREINO:
            if self.treino.rodando:
                if key == pygame.K_ESCAPE:
                    self.treino.cancelar()
            else:
                self._state = PLAY
            return

        # Durante uma gravação, só ESC funciona (evita trocar de sinal no meio)
        if self._collecting and key != pygame.K_ESCAPE:
            return

        if key == pygame.K_ESCAPE:
            if self._state == COLLECT:
                self._collecting  = False
                self.recorder.cancel()
                self._state = PLAY
                self._idx %= len(ALL_SIGNS)          # se estava no "Nenhum", volta para o A
            else:
                self._quit()

        elif key in (pygame.K_RIGHT, pygame.K_d):
            self._idx = (self._idx + 1) % len(self._lista())
            self.lstm.reset_history()
            self.coach.clear()
            self._wrong_since = 0.0

        elif key in (pygame.K_LEFT, pygame.K_a):
            self._idx = (self._idx - 1) % len(self._lista())
            self.lstm.reset_history()
            self.coach.clear()
            self._wrong_since = 0.0

        elif key == pygame.K_F11:
            self._alternar_tela_cheia()

        elif key == pygame.K_t and self._state == PLAY and self.treino.disponivel:
            self._iniciar_treino()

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
                self.recorder.start(SINAIS_COLETA[self._idx])
                self._collect_start = time.time()

        elif key == pygame.K_BACKSPACE and self._state == COLLECT:
            # Tira da coleta a gravação mais recente deste sinal (vai para dados/descartadas)
            sinal = SINAIS_COLETA[self._idx]
            if self.recorder.discard_last(sinal):
                self._aviso = (f"Última gravação do '{nome_sinal(sinal)}' descartada", time.time() + 3)
            else:
                self._aviso = (f"Não há gravação do '{nome_sinal(sinal)}' para descartar", time.time() + 3)

    # ─── Helpers visuais ─────────────────────────────────────────────────────

    def _alternar_tela_cheia(self):
        try:
            pygame.display.toggle_fullscreen()
            self._fullscreen = not self._fullscreen
        except pygame.error as e:
            log.warning("Tela cheia indisponível: %s", e)

    def _draw_aviso(self):
        """Mensagem curta embaixo da imagem da câmera; some sozinha depois de alguns segundos."""
        texto, ate = self._aviso
        if not texto or time.time() >= ate:
            return
        s = self._fs.render(texto, True, Colors.WARNING)
        cx, cy = 10, (WIN_H - CAM_H) // 2
        caixa = pygame.Rect(0, 0, min(CAM_W - 20, s.get_width() + 24), 32)
        caixa.midbottom = (cx + CAM_W // 2, cy + CAM_H - 12)
        pygame.draw.rect(self.screen, (20, 20, 30), caixa, border_radius=8)
        pygame.draw.rect(self.screen, Colors.WARNING, caixa, width=2, border_radius=8)
        self.screen.blit(s, s.get_rect(center=caixa.center))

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
        self.treino.cancelar()          # não deixa o notebook rodando sozinho
        self.vision.release()
        pygame.quit()
        sys.exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="HandGame — Aprenda Libras")
    ap.add_argument("--pessoa", default="anonimo",
                    help="nome de quem está gravando (separa as gravações por pessoa)")
    ap.add_argument("--camera", default=str(CAM_INDEX),
                    help="número da câmera (0, 1...) ou endereço do IP Webcam, ex.: http://192.168.0.10:8080/video")
    ap.add_argument("--girar", type=int, default=0, choices=[0, 90, 180, 270],
                    help="gira a imagem da câmera, em graus (para celular em pé ou de ponta-cabeça)")
    ap.add_argument("--sem-internet", action="store_true",
                    help="o coach não tenta a internet: usa as dicas guardadas e as fixas")
    ap.add_argument("--tela-cheia", action="store_true",
                    help="abre o jogo em tela cheia (F11 liga e desliga)")
    args = ap.parse_args()
    HandGame(args.pessoa, args.camera, args.girar, args.sem_internet, args.tela_cheia).run()
