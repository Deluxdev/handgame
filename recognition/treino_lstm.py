"""
HandGame - Treino da LSTM a partir do jogo (tecla T).

O treino continua sendo o notebook 1. O jogo só manda executar o notebook inteiro em
segundo plano, em modo rápido (HANDGAME_RAPIDO=1: só a LSTM, sem a comparação do banner),
com o ambiente de treino do projeto (.venv_treino), como no comando:
    .venv_treino\\Scripts\\jupyter nbconvert --to notebook --execute --inplace experimentos\\01_lstm_pontos_da_mao.ipynb
O notebook guarda os gráficos dentro dele, salva os resultados em modelos/ e copia o
modelo para HandGame/assets/models, de onde o jogo carrega a LSTM de novo.
"""
import json
import logging
import os
import signal
import subprocess
import time

from config.settings import DATASET_DIR, MIN_GRAVACOES_TREINO, MIN_SINAIS_TREINO

log = logging.getLogger(__name__)

PROJETO  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENV     = os.path.join(PROJETO, ".venv_treino")
JUPYTER  = (os.path.join(VENV, "Scripts", "jupyter.exe") if os.name == "nt"
            else os.path.join(VENV, "bin", "jupyter"))
# As variáveis HANDGAME_* servem para testar sem mexer no notebook e nos dados de verdade
NOTEBOOK = os.environ.get("HANDGAME_NOTEBOOK",
                          os.path.join(PROJETO, "experimentos", "01_lstm_pontos_da_mao.ipynb"))
SAIDA    = os.environ.get("HANDGAME_SAIDA", os.path.join(PROJETO, "modelos"))


def contar_gravacoes(pasta: str = DATASET_DIR) -> dict:
    """Gravações por sinal, somando todas as pessoas: {sinal: quantidade}."""
    contagem = {}
    if not os.path.isdir(pasta):
        return contagem
    for pessoa in os.listdir(pasta):
        dp = os.path.join(pasta, pessoa)
        if not os.path.isdir(dp):
            continue
        for sinal in os.listdir(dp):
            ds = os.path.join(dp, sinal)
            if not os.path.isdir(ds):
                continue
            n = sum(os.path.exists(os.path.join(ds, r, "rec.json")) for r in os.listdir(ds))
            if n:
                contagem[sinal] = contagem.get(sinal, 0) + n
    return contagem


def falta_para_treinar(contagem: dict) -> str:
    """O que ainda falta gravar, em uma frase ("" quando já dá para treinar)."""
    # O notebook separa validação e teste só dos sinais com 3 capturas ou mais;
    # os outros entram só no treino. Então basta um sinal com 3 e pelo menos 2 sinais.
    if not contagem:
        return "Nenhuma captura ainda: aperte C para gravar"
    if len(contagem) < MIN_SINAIS_TREINO:
        return f"Grave pelo menos {MIN_SINAIS_TREINO} sinais diferentes"
    if max(contagem.values()) < MIN_GRAVACOES_TREINO:
        return f"Grave {MIN_GRAVACOES_TREINO} capturas de pelo menos um sinal"
    return ""


class TreinoLSTM:
    """Roda o notebook 1 em segundo plano e conta quando terminou."""

    def __init__(self):
        self.proc = None
        self.inicio = 0.0
        self.terminou = False
        self.ok = False
        self.erro = ""
        self.resultado = {}
        self._arq_log = None
        self._log_path = os.path.join(SAIDA, "treino_log.txt")

    @property
    def disponivel(self) -> bool:
        """O computador tem o ambiente de treino e o notebook?"""
        return os.path.exists(JUPYTER) and os.path.exists(NOTEBOOK)

    @property
    def rodando(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def iniciar(self):
        self.terminou, self.ok, self.erro, self.resultado = False, False, "", {}
        os.makedirs(SAIDA, exist_ok=True)
        self._arq_log = open(self._log_path, "w", encoding="utf-8")
        cmd = [JUPYTER, "nbconvert", "--to", "notebook", "--execute", "--inplace", NOTEBOOK]
        extra = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
                 else {"start_new_session": True})
        # Treino rápido: só a LSTM. A comparação com a MLP e o modelo antigo (para o banner)
        # fica para quando o notebook roda completo, fora do jogo.
        env = dict(os.environ, HANDGAME_RAPIDO="1")
        self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(NOTEBOOK), stdout=self._arq_log,
                                     stderr=subprocess.STDOUT, env=env, **extra)
        self.inicio = time.time()
        log.info("Treino da LSTM iniciado (notebook 1)")

    def atualizar(self) -> bool:
        """Chamar a cada volta do jogo. Devolve True só no momento em que o treino termina."""
        if self.proc is None or self.terminou or self.proc.poll() is None:
            return False
        self.terminou = True
        self._fechar_log()
        if self.proc.returncode == 0:
            self.ok = True
            try:
                with open(os.path.join(SAIDA, "resultados_nb1.json"), encoding="utf-8") as f:
                    self.resultado = json.load(f)
            except Exception as e:
                log.warning("Treino terminou, mas não li os resultados: %s", e)
            log.info("Treino da LSTM terminou em %.0f s", time.time() - self.inicio)
        else:
            self.erro = self._motivo()
            log.warning("Treino da LSTM falhou: %s", self.erro)
        return True

    def cancelar(self):
        if not self.rodando:
            return
        if os.name == "nt":                       # derruba o nbconvert e o kernel que ele abriu
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.terminou, self.ok, self.erro = True, False, "Treino cancelado"
        self._fechar_log()
        log.info("Treino da LSTM cancelado")

    def _fechar_log(self):
        if self._arq_log and not self._arq_log.closed:
            self._arq_log.close()

    def _motivo(self) -> str:
        """Erro do notebook traduzido para uma frase simples."""
        try:
            with open(self._log_path, encoding="utf-8", errors="replace") as f:
                texto = f.read()
        except OSError:
            texto = ""
        if "Nenhuma gravação encontrada" in texto:
            return "Nenhuma captura encontrada: aperte C para gravar"
        if "Validação ou teste vazio" in texto:
            return (f"Poucas capturas: grave pelo menos {MIN_GRAVACOES_TREINO} de cada sinal "
                    "(o ideal são 10)")
        return "O treino deu erro (os detalhes ficam no arquivo treino_log.txt)"
