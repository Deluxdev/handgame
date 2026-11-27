"""
HandGame — gera e guarda as dicas do coach antes do evento.

Precisa de internet e da chave do Gemini no .env. As respostas vão para
assets/data/dicas_ia.json (até 3 variações por situação). No evento, sem
internet, o coach usa essas dicas guardadas e avisa na tela.

Uso, de dentro da pasta HandGame:
    python -m services.gerar_dicas            # acerto e erro dos 36 sinais
    python -m services.gerar_dicas --pares    # também os pares que a LSTM mais confunde
Pode parar e rodar de novo: só pede o que ainda falta.
"""
import argparse
import json
import logging
import os
import sys
import time

from config.settings import ALPHABET, NUMBERS
from services.ai_coach import AICoach, MAX_VARIACOES, DICAS_PATH

INFO_LSTM = "assets/models/libras_lstm_info.json"


def situacoes(com_pares: bool):
    lista = [(s, "", True) for s in ALPHABET + NUMBERS] + [(s, "", False) for s in ALPHABET + NUMBERS]
    if com_pares:
        if os.path.exists(INFO_LSTM):
            with open(INFO_LSTM, encoding="utf-8") as f:
                pares = json.load(f).get("pares_confundidos", [])
            lista += [(certo, previsto, False) for certo, previsto, _ in pares]
        else:
            print("Sem", INFO_LSTM, "- os pares confundidos ficam para depois do treino.")
    return lista


def main():
    ap = argparse.ArgumentParser(description="Gera as dicas do coach para usar sem internet")
    ap.add_argument("--pares", action="store_true",
                    help="inclui os pares de sinais que a LSTM mais confunde (depois do treino)")
    ap.add_argument("--pausa", type=float, default=4.5,
                    help="segundos entre pedidos, para não passar do limite da conta gratuita")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    coach = AICoach()
    if not coach.using_llm:
        sys.exit("Sem chave da IA no .env: não há o que gerar.")

    feitas, falhas = 0, 0
    for alvo, detectado, acerto in situacoes(args.pares):
        chave = coach._chave(alvo, detectado, acerto)
        tentativas = 0
        while len(coach._guardadas(alvo, chave)) < MAX_VARIACOES and tentativas < MAX_VARIACOES + 2:
            tentativas += 1
            try:
                texto = coach.gerar_e_guardar(alvo, detectado, acerto)
                feitas += 1
                print(f"[{alvo} | {chave}] {texto}")
            except Exception as exc:
                falhas += 1
                motivo = coach._classify_error(exc)
                print(f"[{alvo} | {chave}] falhou: {motivo}")
                if "conexão" in motivo or "chave" in motivo or "modelo" in motivo:
                    sys.exit(f"Parando: {motivo}. Dicas novas: {feitas}.")
                time.sleep(30)                   # limite de pedidos: espera e tenta de novo
            time.sleep(args.pausa)

    total = sum(len(v) for sit in coach._dicas.values() for v in sit.values())
    print(f"Pronto. Dicas novas: {feitas}, falhas: {falhas}, total guardado em {DICAS_PATH}: {total}")


if __name__ == "__main__":
    main()
