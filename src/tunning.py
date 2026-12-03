import sys
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

# Seleção negativa
from aisp.nsa import RNSA

# ====================================================
# Configuração (edite aqui)
# ====================================================
CSV = "../csv/creditcard_40000.csv"
SEED = 42

# True: remove "Time" e aplica log1p em "Amount" (se existirem).
# Deixe False para manter o mesmo pré-processamento dos resultados anteriores.
PREPROCESSAR = False

# Quantas features usar: as k mais discriminativas (escolhidas só no conjunto "fit").
K_FEATURES = [5, 8, 10]

# --- default-NSA ---
N_DEFAULT = [2000, 4000, 8000]
# r = fator x p99 da distância legítimo->legítimo mais próximo.
# Fator 1 repete a escala já testada; 3 e 6 verificam se r maior muda algo.
FATORES_R_DEFAULT = [1, 3, 6]

# --- V-detector (detectores de raio variável) ---
N_VDETECTOR = [500, 1000, 2000, 4000]
# r_s (raio das amostras legítimas) = percentis da distância legítimo->legítimo
PERCENTIS_RS = [50, 90, 99]
# r = fator x p50. Fica abaixo de todos os r_s, como no exemplo da documentação.
FATOR_R_VDETECTOR = 0.5

# Uma configuração só "vale" se a precision chegar a este piso.
# Entre as que valem, ganha o maior recall. Se nenhuma vale, ganha o maior MCC.
PRECISION_MIN = 0.30

# A busca para sozinha depois deste tempo e segue para o relatório final.
# (O relatório final ainda treina de novo os melhores modelos, alguns minutos.)
TEMPO_MAX_BUSCA_H = 5.0

CHAVES_RNSA = [
    "default-NSA/supervisionado",
    "default-NSA/legitimo",
    "V-detector/supervisionado",
    "V-detector/legitimo",
]


# ====================================================
# Funções auxiliares
# ====================================================
def fmt_tempo(segundos):
    s = int(segundos)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def calcular_metricas(y_true, y_pred):
    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def chave(m):
    # Tuplas são comparadas em ordem: quem atinge o piso sempre vence
    if m["precision"] >= PRECISION_MIN:
        return (1, m["recall"])
    return (0, m["MCC"])


def novo_melhor():
    return {"chave": (-1, -np.inf)}


def atualizar_melhor(melhor, config, m):
    c = chave(m)
    if c > melhor["chave"]:
        melhor.update(chave=c, **config, **m)


def preparar(X_fit, y_fit, outros, k):
    """Seleciona k features (se k) e normaliza com o scaler ajustado no fit."""
    if k is not None and k < X_fit.shape[1]:
        sel = SelectKBest(f_classif, k=k).fit(X_fit, y_fit)
        cols = list(X_fit.columns[sel.get_support()])
    else:
        cols = list(X_fit.columns)

    scaler = MinMaxScaler(clip=True)
    X_fit_norm = scaler.fit_transform(X_fit[cols])
    outros_norm = [scaler.transform(o[cols]) for o in outros]
    return X_fit_norm, outros_norm, cols


def distancias_ao_legitimo(X_fit_norm, y_fit, X_alvo_norm):
    """Distância de cada exemplo ao legítimo mais próximo do treino."""
    nn = NearestNeighbors(n_neighbors=1).fit(X_fit_norm[y_fit == 0])
    return nn.kneighbors(X_alvo_norm)[0].ravel()


def baseline_no_mesmo_ponto(y_true, scores, prec_alvo, rec_alvo):
    """Na curva precision x recall do baseline:
    - maior recall com precision >= prec_alvo
    - maior precision com recall >= rec_alvo"""
    prec, rec, _ = precision_recall_curve(y_true, scores)
    ok_p = prec >= prec_alvo
    ok_r = rec >= rec_alvo
    rec_na_prec = rec[ok_p].max() if ok_p.any() else 0.0
    prec_no_rec = prec[ok_r].max() if ok_r.any() else 0.0
    return float(rec_na_prec), float(prec_no_rec)


def parametros(t):
    s = f"k={t['k']}, N={t['N']}, r={t['r']:.4f}"
    if t["r_s"] is not None:
        s += f", r_s={t['r_s']:.4f}"
    return s


def rotulo(t):
    s = f"{t['alg']:<10s} {t['modo']:<14s} k={t['k']:<2d} N={t['N']:<5d} r={t['r']:.4f}"
    if t["r_s"] is not None:
        s += f" r_s={t['r_s']:.4f}"
    return s


def executar(t, X_fit, y_fit, X_alvo):
    """Treina o RNSA da tarefa t e devolve as predições (0 legítima, 1 fraude)."""
    kwargs = dict(N=t["N"], r=t["r"], seed=SEED)
    if t["alg"] == "V-detector":
        kwargs.update(algorithm="V-detector", r_s=t["r_s"])
    model = RNSA(**kwargs)

    if t["modo"] == "supervisionado":
        model.fit(X_fit, y_fit, verbose=False)
        return np.asarray(model.predict(X_alvo)).astype(int)

    X_legit = X_fit[y_fit == 0]
    model.fit(
        X=X_legit,
        y=np.array(["self"] * len(X_legit)),
        verbose=False,
    )
    pred = np.asarray(model.predict(X_alvo))
    return np.where(pred == "non-self", 1, 0)


def imprimir_resultado(titulo, m):
    print(f"  {titulo}: MCC={m['MCC']:.4f} precision={m['precision']:.4f} "
          f"recall={m['recall']:.4f}")
    print("  Confusion Matrix:")
    print(m["confusion_matrix"])


# ====================================================
# Programa principal
# ====================================================
def main():
    sys.stdout.reconfigure(line_buffering=True)  # log aparece em tempo real
    t_inicio = time.time()

    # ----------------------------------------
    # Lê CSV e separa X e y por colunas
    # ----------------------------------------
    df = pd.read_csv(CSV)

    X = df.drop(columns=["Class"])
    y = df["Class"]  # 0 legitima, 1 fraude

    if PREPROCESSAR:
        X = X.drop(columns=["Time"], errors="ignore")
        if "Amount" in X.columns:
            X["Amount"] = np.log1p(X["Amount"])

    # --------------------------------
    # Teste / treino / validação
    # --------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )
    y_fit, y_val, y_test = map(np.asarray, (y_fit, y_val, y_test))

    print(f"Features: {X.shape[1]} | PREPROCESSAR={PREPROCESSAR}")
    print(
        f"Prevalência de fraude na validação: {y_val.mean():.4f} "
        f"({y_val.sum()} de {len(y_val)}). "
        "É a precision do modelo 'tudo é fraude'."
    )

    melhores = {"baseline": novo_melhor()}
    for nome in CHAVES_RNSA:
        melhores[nome] = novo_melhor()
    cache = {}
    tarefas = []

    # ----------------------------------------
    # Preparação por k: dados, baseline e fila de tarefas
    # ----------------------------------------
    for k in K_FEATURES:
        X_fit_norm, (X_val_norm, X_test_norm), cols = preparar(
            X_fit, y_fit, [X_val, X_test], k
        )
        d_val = distancias_ao_legitimo(X_fit_norm, y_fit, X_val_norm)
        d_test = distancias_ao_legitimo(X_fit_norm, y_fit, X_test_norm)
        cache[k] = {"Xf": X_fit_norm, "Xv": X_val_norm, "Xt": X_test_norm,
                    "dv": d_val, "dt": d_test}

        d_leg = d_val[y_val == 0]
        d_fra = d_val[y_val == 1]
        p_leg = np.percentile(d_leg, [50, 90, 99])

        print("\n" + "=" * 70)
        print(f"FEATURES: {len(cols)} (top {k})")
        print("  usadas:", cols)
        print("  distância legítimo p50/p90/p99:", np.round(p_leg, 4))
        print("  distância fraude   p10/p50/p90:", np.round(np.percentile(d_fra, [10, 50, 90]), 4))

        pr_real = average_precision_score(y_val, d_val)
        local = novo_melhor()
        for lim in np.unique(np.percentile(d_val, np.arange(80, 100, 0.25))):
            m = calcular_metricas(y_val, (d_val > lim).astype(int))
            atualizar_melhor(local, {"k": k, "limiar": float(lim), "pr_auc_real": pr_real}, m)
        print(
            f"  BASELINE: PR-AUC real={pr_real:.4f} | melhor limiar={local['limiar']:.4f} "
            f"-> precision={local['precision']:.3f} recall={local['recall']:.3f} "
            f"MCC={local['MCC']:.3f}"
        )
        if local["chave"] > melhores["baseline"]["chave"]:
            melhores["baseline"] = local

        # Fila: default-NSA
        r_default = sorted({round(float(p_leg[2] * f), 4) for f in FATORES_R_DEFAULT})
        for N, r in product(N_DEFAULT, r_default):
            for modo in ("supervisionado", "legitimo"):
                tarefas.append({"alg": "default-NSA", "modo": modo, "k": k,
                                "N": N, "r": r, "r_s": None})

        # Fila: V-detector
        r_vdet = round(float(p_leg[0] * FATOR_R_VDETECTOR), 4)
        valores_rs = sorted({round(float(v), 4) for v in np.percentile(d_leg, PERCENTIS_RS)})
        for N, r_s in product(N_VDETECTOR, valores_rs):
            for modo in ("supervisionado", "legitimo"):
                tarefas.append({"alg": "V-detector", "modo": modo, "k": k,
                                "N": N, "r": r_vdet, "r_s": r_s})
        print(f"  default-NSA: r={r_default} | V-detector: r={r_vdet}, r_s={valores_rs}")

    # Menor N primeiro: os resultados baratos aparecem logo, e se o limite de
    # tempo estourar, só os ajustes mais caros ficam de fora.
    tarefas.sort(key=lambda t: t["N"])
    total = len(tarefas)
    print("\n" + "=" * 70)
    print(f"BUSCA: {total} ajustes na fila (ordenados por N crescente). "
          f"Limite de {TEMPO_MAX_BUSCA_H} h.")
    print("Formato: [n/total | tempo acumulado] configuração | métricas (tempo do ajuste)\n")

    for i, t in enumerate(tarefas, 1):
        decorrido = time.time() - t_inicio
        if decorrido > TEMPO_MAX_BUSCA_H * 3600:
            print(f"\n*** Limite de tempo atingido. Busca encerrada com {i - 1} de {total} "
                  "ajustes; seguindo para o relatório final. ***")
            break

        c = cache[t["k"]]
        t0 = time.time()
        prefixo = f"[{i}/{total} | {fmt_tempo(decorrido)}] {rotulo(t)}"
        try:
            pred = executar(t, c["Xf"], y_fit, c["Xv"])
        except Exception as e:
            print(f"{prefixo} | ERRO {type(e).__name__}: {e}")
            continue

        m = calcular_metricas(y_val, pred)
        atualizar_melhor(melhores[f"{t['alg']}/{t['modo']}"], t, m)
        print(
            f"{prefixo} | MCC={m['MCC']:.3f} prec={m['precision']:.3f} "
            f"rec={m['recall']:.3f} alertas={int(pred.sum())} ({time.time() - t0:.0f}s)"
        )

    t_busca = time.time() - t_inicio

    # ====================================================
    # Melhores configurações + avaliação final no teste
    # ====================================================
    print("\n" + "=" * 70)
    print(f"MELHORES CONFIGURAÇÕES (recall com precision >= {PRECISION_MIN}; senão MCC)")
    print("O teste é avaliado uma única vez, com o modelo treinado só no fit.")
    print("=" * 70)

    resumo = []
    for nome, b in melhores.items():
        if "k" not in b:
            print(f"\n##### {nome}: nenhuma configuração executou com sucesso.")
            continue

        c = cache[b["k"]]
        if nome == "baseline":
            desc = f"k={b['k']}, limiar={b['limiar']:.4f}"
            pred_test = (c["dt"] > b["limiar"]).astype(int)
        else:
            desc = parametros(b)
            t0 = time.time()
            pred_test = executar(b, c["Xf"], y_fit, c["Xt"])
            desc += f" (reavaliação em {time.time() - t0:.0f}s)"

        mt = calcular_metricas(y_test, pred_test)

        print(f"\n##### {nome}: {desc}")
        if b["chave"][0] == 0:
            print(f"  (nenhuma configuração atingiu precision >= {PRECISION_MIN})")
        imprimir_resultado("VALIDAÇÃO", b)
        imprimir_resultado("TESTE", mt)

        linha = {"nome": nome, "k": b["k"], "m": mt, "rec_base": None}
        if nome == "baseline":
            print(f"  PR-AUC real: validação={b['pr_auc_real']:.4f} | "
                  f"teste={average_precision_score(y_test, c['dt']):.4f}")
        elif mt["recall"] > 0:
            # Comparação justa: o que o baseline (mesmas features) alcança no
            # mesmo nível de precision / de recall que este RNSA?
            rb, pb = baseline_no_mesmo_ponto(y_test, c["dt"], mt["precision"], mt["recall"])
            linha["rec_base"] = rb
            print(f"  BASELINE no mesmo ponto (curva do teste, k={b['k']}):")
            print(f"    com precision >= {mt['precision']:.3f}: recall {rb:.3f} "
                  f"(RNSA: {mt['recall']:.3f})")
            print(f"    com recall >= {mt['recall']:.3f}: precision {pb:.3f} "
                  f"(RNSA: {mt['precision']:.3f})")
            print("    (o baseline escolhe o ponto olhando o teste, então é levemente favorável a ele)")
        resumo.append(linha)

    # ----------------------------------------
    # Resumo e tempo
    # ----------------------------------------
    print("\n" + "=" * 70)
    print("RESUMO (teste)")
    print("=" * 70)
    print(f"{'método':<28s} {'k':>3s} {'prec':>6s} {'rec':>6s} {'MCC':>6s}  recall do baseline na mesma prec")
    for r in resumo:
        m = r["m"]
        rb = "-" if r["rec_base"] is None else f"{r['rec_base']:.3f}"
        print(f"{r['nome']:<28s} {r['k']:>3d} {m['precision']:>6.3f} {m['recall']:>6.3f} "
              f"{m['MCC']:>6.3f}  {rb}")

    print(f"\nTempo da busca: {fmt_tempo(t_busca)} | tempo total: {fmt_tempo(time.time() - t_inicio)}")


if __name__ == "__main__":
    main()
