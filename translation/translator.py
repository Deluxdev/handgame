"""
HandGame - Construtor de frases a partir de sinais confirmados.
Acumula letras em palavras e palavras em frases.
"""
import time
import logging
from typing import List

log = logging.getLogger(__name__)

WORD_GAP_SEC  = 2.0   # silêncio (s) para fechar palavra
CLEAR_GAP_SEC = 5.0   # silêncio (s) para limpar tudo


class Translator:
    """
    Recebe sinais confirmados um a um e monta texto legível.

    Lógica:
    - Letras (A-Z) são concatenadas em palavras.
    - Números (0-9) são adicionados como tokens separados.
    - Palavras comuns (OI, etc.) são adicionadas diretamente.
    - Após WORD_GAP_SEC sem sinal, a palavra atual é fechada.
    - Após CLEAR_GAP_SEC sem sinal, a frase é arquivada e começa nova.
    """

    def __init__(self):
        self._current_word: str       = ""
        self._sentence:     List[str] = []
        self._history:      List[str] = []
        self._last_sign_t:  float     = 0.0

    # ─── Alimentar sinais ─────────────────────────────────────────────────────

    def push(self, label: str):
        """Recebe um sinal confirmado e atualiza o texto."""
        now = time.time()
        gap = now - self._last_sign_t if self._last_sign_t else 0

        # Fechar palavra por silêncio
        if gap > WORD_GAP_SEC and self._current_word:
            self._flush_word()

        self._last_sign_t = now

        if label in ("DEL", "BACKSPACE"):
            self._delete_last()
        elif label == "SPACE":
            self._flush_word()
        elif label == "CLEAR":
            self.clear()
        elif len(label) == 1 and label.isalpha():
            # Letra → concatena na palavra atual
            self._current_word += label
        else:
            # Número ou palavra comum → token separado
            self._flush_word()
            self._sentence.append(label)

        log.debug("Sinal: %s | Palavra: %s | Frase: %s",
                  label, self._current_word, self.sentence)

    def tick(self):
        """Deve ser chamado a cada frame para processar silêncio automaticamente."""
        if not self._last_sign_t:
            return
        now = time.time()
        gap = now - self._last_sign_t

        if gap > CLEAR_GAP_SEC and (self._current_word or self._sentence):
            self._flush_word()
            if self._sentence:
                self._history.append(self.sentence)
                self._sentence = []

        elif gap > WORD_GAP_SEC and self._current_word:
            self._flush_word()

    # ─── Estado atual ─────────────────────────────────────────────────────────

    @property
    def current_word(self) -> str:
        return self._current_word

    @property
    def sentence(self) -> str:
        parts = list(self._sentence)
        if self._current_word:
            parts.append(self._current_word)
        return " ".join(parts)

    @property
    def history(self) -> List[str]:
        return list(self._history)

    # ─── Controle ─────────────────────────────────────────────────────────────

    def clear(self):
        if self.sentence.strip():
            self._history.append(self.sentence)
        self._current_word = ""
        self._sentence     = []

    def _flush_word(self):
        if self._current_word:
            self._sentence.append(self._current_word)
            self._current_word = ""

    def _delete_last(self):
        if self._current_word:
            self._current_word = self._current_word[:-1]
        elif self._sentence:
            last = self._sentence.pop()
            if len(last) == 1:
                self._current_word = ""
            # palavras compostas não são editadas letra a letra
