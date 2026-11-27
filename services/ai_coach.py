"""
HandGame — AI Coach
Professor virtual de Libras usando LLM (Gemini ou OpenAI).
Roda em thread separada para não travar o jogo.

Funciona com e sem internet:
  1. Com internet, pede a dica à IA e guarda a resposta em assets/data/dicas_ia.json,
     por situação (sinal + acerto, erro ou sinal confundido), até 3 variações.
     Com as 3 variações guardadas, reaproveita sem gastar a chave.
  2. Sem internet (ou com a opção --sem-internet do jogo), usa as dicas guardadas.
  3. Sem nenhuma dica guardada, usa a dica fixa do sinal (STATIC_TIPS).
A tela sempre mostra de onde veio a dica.

As dicas podem ser geradas antes do evento com: python -m services.gerar_dicas
"""
import os
import json
import random
import socket
import threading
import time
import logging
from typing import Optional
from dotenv import load_dotenv

from config.settings import DYNAMIC_SIGNS

load_dotenv()
log = logging.getLogger(__name__)

DICAS_PATH     = "assets/data/dicas_ia.json"
MAX_VARIACOES  = 3       # respostas guardadas por situação
PRAZO_IA       = 8.0     # segundos esperando a IA antes de usar uma dica guardada
PAUSA_SEM_REDE = 60.0    # depois de uma falha de rede, fica esse tempo sem tentar a internet
HOST_IA = {"gemini": "generativelanguage.googleapis.com", "openai": "api.openai.com"}

# ── Dicas estáticas de fallback (usadas quando IA está offline) ───────────────
STATIC_TIPS: dict[str, str] = {
    "A": "Feche todos os dedos formando um punho firme, com o polegar posicionado ao lado do indicador, não sobre os dedos.",
    "B": "Estenda todos os quatro dedos juntos apontando para cima e dobre o polegar sobre a palma da mão.",
    "C": "Curve todos os dedos juntos formando a letra C, como se fosse segurar um copo.",
    "D": "Estenda o indicador para cima e curve os outros dedos tocando a ponta do polegar.",
    "E": "Dobre todos os dedos para baixo tocando as pontas na palma, com o polegar dobrado abaixo.",
    "F": "Una a ponta do polegar com a ponta do indicador formando um círculo; os outros três dedos ficam estendidos.",
    "G": "Estenda o indicador e o polegar paralelamente, apontando para o lado.",
    "H": "Estenda o indicador e o médio juntos horizontalmente e mova a mão para o lado.",
    "I": "Levante apenas o mindinho com os outros dedos fechados em punho.",
    "J": "Faça o sinal do I e trace um J no ar com o mindinho.",
    "K": "Estenda o indicador para cima e o médio levemente para o lado, com o polegar entre eles, e mova a mão para cima.",
    "L": "Estenda o indicador para cima e o polegar para o lado, formando a letra L.",
    "M": "Dobre três dedos (indicador, médio e anelar) sobre o polegar dobrado.",
    "N": "Dobre dois dedos (indicador e médio) sobre o polegar dobrado.",
    "O": "Una todas as pontas dos dedos com o polegar formando um círculo (O).",
    "P": "Aponte o indicador para baixo com o polegar estendido para o lado.",
    "Q": "Aponte o indicador e o polegar para baixo, paralelos.",
    "R": "Cruze o indicador sobre o médio, ambos estendidos.",
    "S": "Feche a mão em punho com o polegar sobre os outros dedos.",
    "T": "Feche a mão com o polegar encaixado entre o indicador e o médio.",
    "U": "Estenda o indicador e o médio juntos, apontando para cima.",
    "V": "Estenda o indicador e o médio separados formando um V.",
    "W": "Estenda o indicador, médio e anelar separados formando um W.",
    "X": "Dobre levemente o indicador estendido, formando um gancho, e mova a mão para baixo.",
    "Y": "Estenda o polegar e o mindinho, mantendo os outros dobrados.",
    "Z": "Estenda o indicador e trace a letra Z no ar.",
    "0": "Una todas as pontas dos dedos com o polegar, igual ao sinal O.",
    "1": "Estenda apenas o indicador para cima.",
    "2": "Estenda o indicador e o médio separados (igual ao V).",
    "3": "Estenda o polegar, o indicador e o médio.",
    "4": "Estenda os quatro dedos (sem o polegar), separados.",
    "5": "Abra toda a mão com todos os dedos estendidos e separados.",
    "6": "Toque a ponta do mindinho com o polegar, outros dedos estendidos.",
    "7": "Toque a ponta do anelar com o polegar, outros dedos estendidos.",
    "8": "Toque a ponta do médio com o polegar, outros dedos estendidos.",
    "9": "Toque a ponta do indicador com o polegar, outros dedos estendidos.",
}


# ── Estados do Coach ──────────────────────────────────────────────────────────
class CoachStatus:
    IDLE     = "idle"
    LOADING  = "loading"
    OK       = "ok"         # dica nova da IA
    CACHE    = "cache"      # dica da IA guardada antes
    ERROR    = "error"      # (não é mais usado na tela; o motivo vai para o log)
    FALLBACK = "fallback"   # dica fixa


class AICoach:
    """
    Professor virtual de Libras.
    Tenta usar LLM (Gemini → OpenAI); sem internet usa as dicas guardadas e,
    por último, a dica fixa. Erros vão para o log, nunca travam o jogo.
    """

    # Intervalo mínimo entre pedidos (evita spam)
    MIN_INTERVAL = 10.0

    def __init__(self, sem_internet: bool = False):
        self._provider: Optional[str] = None   # "gemini" | "openai" | "static"
        self._feedback: str = ""
        self._status:   str = CoachStatus.IDLE
        self._error_msg: str = ""
        self._last_req:  float = 0.0
        self._lock = threading.Lock()
        self._lock_arquivo = threading.Lock()

        self._sem_internet = sem_internet     # opção do jogo: nunca tenta a internet
        self._sem_rede_ate = 0.0              # depois de uma falha, espera para tentar de novo
        self._pedido   = 0                    # número do pedido em andamento
        self._inicio   = 0.0                  # quando o pedido em andamento começou
        self._situacao = ("", "erro")         # (sinal, situação) do pedido em andamento
        self._dicas    = self._carregar_dicas()

        self._init_provider()
        if sem_internet:
            log.info("AI Coach: modo sem internet (dicas guardadas e fixas)")

    # ─── Inicialização ────────────────────────────────────────────────────────

    def _init_provider(self):
        """Detecta qual provedor de IA está disponível."""
        # Tenta Gemini
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key and key != "sua_chave_aqui":
            try:
                import google.generativeai as genai
                genai.configure(api_key=key)
                self._provider = "gemini"
                log.info("AI Coach: Gemini pronto")
                return
            except ImportError:
                log.warning("google-generativeai não instalado")
            except Exception as e:
                log.warning("Gemini init falhou: %s", e)

        # Tenta OpenAI
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if key and key != "sua_chave_aqui":
            try:
                import openai  # noqa
                self._provider = "openai"
                log.info("AI Coach: OpenAI pronto")
                return
            except ImportError:
                log.warning("openai não instalado")
            except Exception as e:
                log.warning("OpenAI init falhou: %s", e)

        # Fallback estático
        self._provider = "static"
        log.warning("AI Coach: sem chave de API — usando dicas guardadas e fixas")

    # ─── Propriedades públicas ────────────────────────────────────────────────

    @property
    def feedback(self) -> str:
        return self._feedback

    @property
    def status(self) -> str:
        with self._lock:
            # A IA está demorando (rede ruim): responde com o que tem no computador
            if self._status == CoachStatus.LOADING and time.time() - self._inicio > PRAZO_IA:
                self._sem_rede_ate = time.time() + PAUSA_SEM_REDE
                self._error_msg = "a IA demorou demais para responder"
                log.warning("AI Coach: %s", self._error_msg)
                self._responder_local(*self._situacao)
            return self._status

    @property
    def error_msg(self) -> str:
        return self._error_msg

    @property
    def using_llm(self) -> bool:
        return self._provider in ("gemini", "openai")

    @property
    def provider_name(self) -> str:
        return {"gemini": "Google Gemini", "openai": "OpenAI GPT",
                "static": "Dicas locais"}.get(self._provider or "static", "?")

    @property
    def origem(self) -> str:
        """Texto curto para a tela dizendo de onde veio a dica."""
        sem_rede = self._offline(time.time())
        if self._status == CoachStatus.OK:
            return f"Dica da IA ({self.provider_name})"
        if self._status == CoachStatus.CACHE:
            return "Dica da IA, guardada antes" + (" (sem internet)" if sem_rede else "")
        if sem_rede:
            return "Dica fixa (sem internet)"
        return "Dica fixa (IA indisponível)" if self.using_llm else "Dica fixa (sem chave da IA)"

    # ─── Solicitar dica ───────────────────────────────────────────────────────

    def request(self, target: str, detected: str, conf: float, correct: bool):
        """
        Solicita uma dica. Respeita o intervalo mínimo entre pedidos.
        Responde na hora com o que está guardado quando não há IA, não há
        internet ou a situação já tem as 3 variações guardadas.
        """
        now = time.time()
        with self._lock:
            if self._status == CoachStatus.LOADING and now - self._inicio <= PRAZO_IA:
                return
            if (now - self._last_req) < self.MIN_INTERVAL:
                return
            self._last_req  = now
            self._error_msg = ""
            self._pedido   += 1
            pedido = self._pedido
            self._situacao = (target, self._chave(target, detected, correct))
            if (not self.using_llm or self._offline(now)
                    or len(self._guardadas(*self._situacao)) >= MAX_VARIACOES):
                self._responder_local(*self._situacao)
                return
            self._status = CoachStatus.LOADING
            self._inicio = now

        threading.Thread(
            target=self._run,
            args=(pedido, target, detected, conf, correct),
            daemon=True,
        ).start()

    def clear(self):
        with self._lock:
            self._pedido   += 1          # resposta atrasada de um pedido antigo é ignorada
            self._feedback  = ""
            self._status    = CoachStatus.IDLE
            self._error_msg = ""

    def gerar_e_guardar(self, target: str, detected: str = "", correct: bool = False) -> str:
        """Pede uma dica à IA agora (sem thread) e guarda. Usado por services/gerar_dicas.py."""
        chamar = self._call_gemini if self._provider == "gemini" else self._call_openai
        texto = chamar(target, detected, 0.0, correct)
        self._guardar(target, self._chave(target, detected, correct), texto)
        return texto

    # ─── Execução em background ───────────────────────────────────────────────

    def _run(self, pedido: int, target: str, detected: str, conf: float, correct: bool):
        chave = self._chave(target, detected, correct)
        try:
            if not self._tem_rede():
                raise ConnectionError("sem conexão com a internet")
            if self._provider == "gemini":
                text = self._call_gemini(target, detected, conf, correct)
            else:
                text = self._call_openai(target, detected, conf, correct)
            self._guardar(target, chave, text)
            with self._lock:
                if pedido == self._pedido and self._status == CoachStatus.LOADING:
                    self._feedback = text
                    self._status   = CoachStatus.OK

        except Exception as exc:
            motivo = self._classify_error(exc)
            log.warning("AI Coach erro (%s): %s", self._provider, exc)
            with self._lock:
                if isinstance(exc, OSError) or "conexão" in motivo:
                    self._sem_rede_ate = time.time() + PAUSA_SEM_REDE
                self._error_msg = motivo
                if pedido == self._pedido and self._status == CoachStatus.LOADING:
                    self._responder_local(target, chave)

    def _responder_local(self, target: str, chave: str):
        """Dica sem internet: guardada da IA, senão a fixa. Chamar com self._lock em mãos."""
        guardadas = self._guardadas(target, chave)
        if not guardadas and chave.startswith("erro:"):
            guardadas = self._guardadas(target, "erro")     # dica geral de erro do sinal
        if guardadas:
            self._feedback = random.choice(guardadas)
            self._status   = CoachStatus.CACHE
        else:
            dica = STATIC_TIPS.get(target, f"Pratique o sinal '{target}' devagar.")
            self._feedback = ("Isso mesmo! " + dica) if chave == "acerto" else dica
            self._status   = CoachStatus.FALLBACK

    # ─── Rede e dicas guardadas ───────────────────────────────────────────────

    def _offline(self, now: float) -> bool:
        return self._sem_internet or now < self._sem_rede_ate

    def _tem_rede(self) -> bool:
        """Teste rápido: consegue abrir conexão com o servidor da IA?"""
        host = HOST_IA.get(self._provider or "")
        if not host:
            return False
        try:
            socket.create_connection((host, 443), timeout=1.5).close()
            return True
        except OSError:
            return False

    @staticmethod
    def _chave(target: str, detected: str, correct: bool) -> str:
        if correct:
            return "acerto"
        return f"erro:{detected}" if detected and detected != target else "erro"

    def _carregar_dicas(self) -> dict:
        try:
            with open(DICAS_PATH, encoding="utf-8") as f:
                dicas = json.load(f)
            n = sum(len(v) for sit in dicas.values() for v in sit.values())
            log.info("AI Coach: %d dicas da IA guardadas", n)
            return dicas
        except FileNotFoundError:
            return {}
        except Exception as e:
            log.warning("Não consegui ler %s: %s", DICAS_PATH, e)
            return {}

    def _guardadas(self, target: str, chave: str) -> list:
        return self._dicas.get(target, {}).get(chave, [])

    def _guardar(self, target: str, chave: str, texto: str):
        texto = (texto or "").strip()
        if not texto:
            return
        with self._lock_arquivo:
            lista = self._dicas.setdefault(target, {}).setdefault(chave, [])
            if texto in lista or len(lista) >= MAX_VARIACOES:
                return
            lista.append(texto)
            try:
                os.makedirs(os.path.dirname(DICAS_PATH), exist_ok=True)
                tmp = DICAS_PATH + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self._dicas, f, ensure_ascii=False, indent=1)
                os.replace(tmp, DICAS_PATH)
            except Exception as e:
                log.warning("Não consegui guardar a dica: %s", e)

    # ─── Chamadas de API ──────────────────────────────────────────────────────

    def _build_prompt(self, target: str, detected: str,
                      conf: float, correct: bool) -> str:
        # Sem a porcentagem de confiança: a dica fica guardada e pode ser reaproveitada depois
        sinal = f"do número '{target}'" if target.isdigit() else f"da letra '{target}'"
        movimento = (f"Lembre que o sinal {sinal} em Libras tem movimento.\n"
                     if target in DYNAMIC_SIGNS else "")
        if correct:
            situation = f"O aluno acabou de acertar o sinal {sinal} em Libras."
            pedido = (
                f"Parabenize em uma frase curta e dê UMA dica para aperfeiçoar "
                f"ainda mais o sinal {sinal}."
            )
        else:
            if detected and detected != target:
                situation = (f"O aluno tentou fazer o sinal {sinal} em Libras, "
                             f"mas o sistema reconheceu como '{detected}'. Ele errou.")
            else:
                situation = f"O aluno tentou fazer o sinal {sinal} em Libras, mas errou."
            pedido = (
                f"Explique em NO MÁXIMO 2 frases como fazer corretamente o sinal "
                f"{sinal} em Libras, descrevendo a posição exata dos dedos e da mão."
            )

        return (
            "Você é um professor especialista em Libras (Língua Brasileira de Sinais).\n"
            f"{situation}\n"
            f"{movimento}"
            f"{pedido}\n"
            "IMPORTANTE: responda SOMENTE com a dica, sem saudação nem introdução. "
            "Em português brasileiro. Máximo 2 frases."
        )

    def _call_gemini(self, target: str, detected: str,
                     conf: float, correct: bool) -> str:
        import google.generativeai as genai
        prompt = self._build_prompt(target, detected, conf, correct)

        keys = [os.getenv("GEMINI_API_KEY", "").strip()]
        key2 = os.getenv("GEMINI_API_KEY_2", "").strip()
        if key2 and key2 != "sua_chave_aqui":
            keys.append(key2)

        last_exc = None
        for key in keys:
            try:
                genai.configure(api_key=key)
                model = genai.GenerativeModel("gemini-3.1-flash-lite")
                resp  = model.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(
                        max_output_tokens=300,
                        temperature=0.7,
                    ),
                    request_options={"timeout": PRAZO_IA},
                )
                return resp.text.strip()
            except Exception as exc:
                msg = str(exc).lower()
                if any(k in msg for k in ("quota", "rate limit", "resource_exhausted",
                                           "too many requests", "429")):
                    last_exc = exc
                    continue
                raise

        raise last_exc

    def _call_openai(self, target: str, detected: str,
                     conf: float, correct: bool) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=PRAZO_IA)
        prompt = self._build_prompt(target, detected, conf, correct)
        resp   = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()

    # ─── Classificação de erros (vai para o log) ──────────────────────────────

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        msg = str(exc).lower()

        if any(k in msg for k in ("quota", "rate limit", "resource_exhausted",
                                   "too many requests", "429")):
            return "limite de requisições da IA atingido"

        if any(k in msg for k in ("token", "billing", "insufficient_quota",
                                   "payment", "credit")):
            return "sem créditos na API da IA"

        if any(k in msg for k in ("api key", "api_key", "invalid key",
                                   "authentication", "401", "403", "permission")):
            return "chave de API inválida (corrija o .env e reinicie)"

        if any(k in msg for k in ("connect", "conexão", "network", "timeout", "deadline",
                                   "unreachable", "name resolution", "socket", "ssl",
                                   "unavailable")):
            return "sem conexão com a IA"

        if any(k in msg for k in ("model", "not found", "404", "deprecated")):
            return "modelo de IA indisponível"

        if any(k in msg for k in ("content", "safety", "blocked", "policy")):
            return "resposta bloqueada pelo filtro de segurança da IA"

        return "IA indisponível no momento"
