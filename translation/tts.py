"""
HandGame - Texto para voz (TTS) usando pyttsx3.
Roda em thread separada para não bloquear o loop principal.
"""
import threading
import logging

log = logging.getLogger(__name__)


class TTS:
    """Fala o texto em thread separada, sem bloquear o jogo."""

    def __init__(self):
        self._engine = None
        self._lock   = threading.Lock()
        self._init()

    def _init(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", 150)
            # Tenta selecionar voz em português
            voices = self._engine.getProperty("voices")
            for v in voices:
                if "brazil" in v.name.lower() or "portuguese" in v.name.lower():
                    self._engine.setProperty("voice", v.id)
                    break
            log.info("TTS inicializado")
        except Exception as e:
            log.warning("TTS não disponível: %s", e)
            self._engine = None

    def speak(self, text: str):
        """Fala o texto em background."""
        if not self._engine or not text.strip():
            return
        def _run():
            with self._lock:
                try:
                    self._engine.say(text)
                    self._engine.runAndWait()
                except Exception as e:
                    log.warning("Erro TTS: %s", e)
        threading.Thread(target=_run, daemon=True).start()

    @property
    def ready(self) -> bool:
        return self._engine is not None
