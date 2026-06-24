"""
HandGame — AI Coach
Professor virtual de Libras usando LLM (Gemini ou OpenAI).
Roda em thread separada para não travar o jogo.
Tratativa completa de todos os erros possíveis.
"""
import os
import threading
import time
import logging
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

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
    "K": "Estenda o indicador para cima e o médio levemente para o lado, com o polegar entre eles.",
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
    "X": "Dobre levemente o indicador estendido, formando um gancho.",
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
    OK       = "ok"
    ERROR    = "error"
    FALLBACK = "fallback"   # respondeu com dica estática


class AICoach:
    """
    Professor virtual de Libras.
    Tenta usar LLM (Gemini → OpenAI) e cai no fallback estático se falhar.
    Todos os erros são capturados e exibidos de forma amigável.
    """

    # Intervalo mínimo entre requests (evita spam)
    MIN_INTERVAL = 10.0

    def __init__(self):
        self._provider: Optional[str] = None   # "gemini" | "openai" | "static"
        self._feedback: str = ""
        self._status:   str = CoachStatus.IDLE
        self._error_msg: str = ""
        self._last_req:  float = 0.0
        self._lock = threading.Lock()

        self._init_provider()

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
        log.warning("AI Coach: sem chave de API — usando dicas estáticas")

    # ─── Propriedades públicas ────────────────────────────────────────────────

    @property
    def feedback(self) -> str:
        return self._feedback

    @property
    def status(self) -> str:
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

    # ─── Solicitar dica ───────────────────────────────────────────────────────

    def request(self, target: str, detected: str, conf: float, correct: bool):
        """
        Solicita uma dica da IA em background.
        Respeita o intervalo mínimo entre chamadas.
        """
        now = time.time()
        with self._lock:
            if self._status == CoachStatus.LOADING:
                return
            if (now - self._last_req) < self.MIN_INTERVAL:
                return
            self._last_req  = now
            self._status    = CoachStatus.LOADING
            self._error_msg = ""

        threading.Thread(
            target=self._run,
            args=(target, detected, conf, correct),
            daemon=True,
        ).start()

    def clear(self):
        with self._lock:
            self._feedback  = ""
            self._status    = CoachStatus.IDLE
            self._error_msg = ""

    # ─── Execução em background ───────────────────────────────────────────────

    def _run(self, target: str, detected: str, conf: float, correct: bool):
        try:
            if self._provider == "gemini":
                text = self._call_gemini(target, detected, conf, correct)
                self._feedback = text
                self._status   = CoachStatus.OK
            elif self._provider == "openai":
                text = self._call_openai(target, detected, conf, correct)
                self._feedback = text
                self._status   = CoachStatus.OK
            else:
                self._feedback = STATIC_TIPS.get(
                    target, f"Pratique o sinal '{target}' devagar."
                )
                self._status = CoachStatus.FALLBACK

        except Exception as exc:
            self._feedback  = STATIC_TIPS.get(
                target, f"Pratique o sinal '{target}' devagar."
            )
            self._error_msg = self._classify_error(exc)
            self._status    = CoachStatus.ERROR
            log.warning("AI Coach erro (%s): %s", self._provider, exc)

    # ─── Chamadas de API ──────────────────────────────────────────────────────

    def _build_prompt(self, target: str, detected: str,
                      conf: float, correct: bool) -> str:
        if correct:
            situation = (
                f"O aluno acabou de acertar o sinal da letra '{target}' em Libras "
                f"com {conf:.0%} de confiança."
            )
            pedido = (
                f"Parabenize em uma frase curta e dê UMA dica para aperfeiçoar "
                f"ainda mais o sinal '{target}'."
            )
        else:
            situation = (
                f"O aluno tentou fazer o sinal da letra '{target}' em Libras, "
                f"mas o sistema reconheceu como '{detected or '?'}' "
                f"({conf:.0%} de confiança). Ele errou."
            )
            pedido = (
                f"Explique em NO MÁXIMO 2 frases como fazer corretamente o sinal "
                f"'{target}' em Libras, descrevendo a posição exata dos dedos e da mão."
            )

        return (
            "Você é um professor especialista em Libras (Língua Brasileira de Sinais).\n"
            f"{situation}\n"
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
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        prompt = self._build_prompt(target, detected, conf, correct)
        resp   = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()

    # ─── Classificação de erros ───────────────────────────────────────────────

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        msg = str(exc).lower()

        if any(k in msg for k in ("quota", "rate limit", "resource_exhausted",
                                   "too many requests", "429")):
            return "⚠️ Limite de requisições da IA atingido — aguarde alguns minutos"

        if any(k in msg for k in ("token", "billing", "insufficient_quota",
                                   "payment", "credit")):
            return "⚠️ Sem tokens disponíveis — verifique seu plano na API"

        if any(k in msg for k in ("api key", "api_key", "invalid key",
                                   "authentication", "401", "403", "permission")):
            return "⚠️ Chave de API inválida — corrija o .env e reinicie"

        if any(k in msg for k in ("connect", "network", "timeout", "unreachable",
                                   "name resolution", "socket", "ssl")):
            return "⚠️ Sem conexão com a IA — verifique sua internet"

        if any(k in msg for k in ("model", "not found", "404", "deprecated")):
            return "⚠️ Modelo de IA indisponível — tente novamente mais tarde"

        if any(k in msg for k in ("content", "safety", "blocked", "policy")):
            return "⚠️ Resposta bloqueada pelo filtro de segurança da IA"

        return f"⚠️ IA indisponível no momento — usando dicas locais"
