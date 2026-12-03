import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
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
# Deixe False para manter o mesmo pré-processamento do baseline já medido.
PREPROCESSAR = False

# Quantas features usar: None = todas; inteiro = as k mais discriminativas
# (escolhidas só com o conjunto de treino "fit").
K_FEATURES = [None, 10]

VALORES_N = [500, 1000, 2000]

# O r é derivado da distância entre legítimos e seus vizinhos mais próximos:
# percentis dessa distribuição (ver diagnóstico impresso no início).
PERCENTIS_R = [50, 90, 99]

# Uma configuração só "vale" se a precision chegar a este piso.
# Entre as que valem, ganha o maior recall. Se nenhuma vale, ganha o maior MCC.
PRECISION_MIN = 0.30


# ====================================================
# Funções auxiliares
# ====================================================
def calcular_metricas(y_true, y_pred):
    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        # Com predição binária isto NÃO é uma PR-AUC de verdade
        "ap_binario": average_precision_score(y_true, y_pred),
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


def rnsa_supervisionado(N, r, X_fit, y_fit, X_alvo):
    model = RNSA(N=N, r=r, seed=SEED)
    model.fit(X_fit, y_fit, verbose=False)
    return np.asarray(model.predict(X_alvo)).astype(int)


def rnsa_legitimo(N, r, X_fit, y_fit, X_alvo):
    X_legit = X_fit[y_fit == 0]
    model = RNSA(N=N, r=r, seed=SEED)
    model.fit(
        X=X_legit,
        y=np.array(["self"] * len(X_legit)),
        verbose=False,
    )
    pred = np.asarray(model.predict(X_alvo))
    return np.where(pred == "non-self", 1, 0)


MODOS = {
    "supervisionado": rnsa_supervisionado,
    "legitimo": rnsa_legitimo,
}


def imprimir_resultado(titulo, m):
    print(f"\n{titulo}")
    print(f"  MCC: {m['MCC']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall: {m['recall']:.4f}")
    print("  Confusion Matrix:")
    print(m["confusion_matrix"])


# ====================================================
# Programa principal
# ====================================================
def main():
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

    melhores = {
        "baseline": novo_melhor(),
        "supervisionado": novo_melhor(),
        "legitimo": novo_melhor(),
    }
    cache = {}

    for k in K_FEATURES:
        X_fit_norm, (X_val_norm, X_test_norm), cols = preparar(
            X_fit, y_fit, [X_val, X_test], k
        )
        cache[k] = (X_fit_norm, X_val_norm, X_test_norm)

        print("\n" + "=" * 64)
        print(f"FEATURES: {len(cols)} ({'todas' if k is None else 'top ' + str(k)})")
        if k is not None:
            print("  usadas:", cols)

        # ----------------------------------------
        # Baseline: distância ao legítimo mais próximo
        # ----------------------------------------
        d_val = distancias_ao_legitimo(X_fit_norm, y_fit, X_val_norm)
        d_leg = d_val[y_val == 0]
        d_fra = d_val[y_val == 1]
        print("  distância legítimo p50/p90/p99:", np.round(np.percentile(d_leg, [50, 90, 99]), 3))
        print("  distância fraude   p10/p50/p90:", np.round(np.percentile(d_fra, [10, 50, 90]), 3))

        pr_real = average_precision_score(y_val, d_val)
        local = novo_melhor()
        for t in np.unique(np.percentile(d_val, np.arange(80, 100, 0.25))):
            m = calcular_metricas(y_val, (d_val > t).astype(int))
            atualizar_melhor(local, {"k": k, "limiar": float(t), "pr_auc_real": pr_real}, m)
        print(
            f"  BASELINE: PR-AUC real={pr_real:.4f} | melhor limiar={local['limiar']:.3f} "
            f"-> precision={local['precision']:.3f} recall={local['recall']:.3f} "
            f"MCC={local['MCC']:.3f}"
        )
        if local["chave"] > melhores["baseline"]["chave"]:
            melhores["baseline"] = local

        # ----------------------------------------
        # Busca de hiperparâmetros do RNSA
        # ----------------------------------------
        valores_r = sorted({round(float(v), 3) for v in np.percentile(d_leg, PERCENTIS_R)})
        print(f"  r testados: {valores_r} | N testados: {VALORES_N}\n")

        for N, r in product(VALORES_N, valores_r):
            for nome, func in MODOS.items():
                t0 = time.time()
                try:
                    pred = func(N, r, X_fit_norm, y_fit, X_val_norm)
                except Exception as e:
                    print(f"  {nome:15s} N={N:<5d} r={r:.3f} | ERRO {type(e).__name__}: {e}")
                    continue

                m = calcular_metricas(y_val, pred)
                atualizar_melhor(melhores[nome], {"k": k, "N": N, "r": r}, m)
                print(
                    f"  {nome:15s} N={N:<5d} r={r:.3f} | MCC={m['MCC']:.3f} "
                    f"prec={m['precision']:.3f} rec={m['recall']:.3f} "
                    f"alertas={int(pred.sum())} ({time.time() - t0:.0f}s)"
                )

    # ====================================================
    # Melhores configurações (validação) + avaliação final no teste
    # ====================================================
    print("\n" + "=" * 64)
    print(f"MELHORES CONFIGURAÇÕES (recall com precision >= {PRECISION_MIN}; senão MCC)")
    print("O teste é avaliado uma única vez, com o modelo treinado só no fit.")
    print("=" * 64)

    for nome, b in melhores.items():
        if "k" not in b:
            print(f"\n[{nome}] nenhuma configuração executou com sucesso.")
            continue

        X_fit_norm, X_val_norm, X_test_norm = cache[b["k"]]
        atingiu_piso = b["chave"][0] == 1

        if nome == "baseline":
            desc = f"k={b['k']}, limiar={b['limiar']:.3f}"
            d_test = distancias_ao_legitimo(X_fit_norm, y_fit, X_test_norm)
            pred_test = (d_test > b["limiar"]).astype(int)
            extra = (
                f"PR-AUC real: validação={b['pr_auc_real']:.4f} | "
                f"teste={average_precision_score(y_test, d_test):.4f}"
            )
        else:
            desc = f"k={b['k']}, N={b['N']}, r={b['r']}"
            pred_test = MODOS[nome](b["N"], b["r"], X_fit_norm, y_fit, X_test_norm)
            extra = None

        print(f"\n##### {nome}: {desc}")
        if not atingiu_piso:
            print(f"  (nenhuma configuração atingiu precision >= {PRECISION_MIN})")
        if extra:
            print("  " + extra)
        imprimir_resultado("VALIDAÇÃO", b)
        imprimir_resultado("TESTE", calcular_metricas(y_test, pred_test))


if __name__ == "__main__":
    main()
