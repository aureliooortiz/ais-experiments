# Tratamento de dados
import pandas as pd
import numpy as np
from itertools import product
from sklearn.model_selection import train_test_split

# Seleção negativa
from aisp.nsa import RNSA

# Pré-processamento
from sklearn.preprocessing import MinMaxScaler

# Auxilio
from sklearn.neighbors import NearestNeighbors

# Métricas
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    average_precision_score,
    precision_score,
    recall_score,
)


def calcular_metricas(y_true, y_pred):
    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def imprimir_metricas(nome, m):
    print(f"{nome} - MCC: {m['MCC']:.4f}")
    print(f"{nome} - precision: {m['precision']:.4f}")
    print(f"{nome} - recall: {m['recall']:.4f}")
    print(f"{nome} - pr_auc: {m['pr_auc']:.4f}")
    print(f"{nome} - cm:\n{m['confusion_matrix']}")


def atualizar_melhor(melhor, N, r, m):
    # Guarda a combinação com maior MCC
    if m["MCC"] > melhor["MCC"]:
        melhor.update(N=N, r=r, **m)


def main():
    # ----------------------------------------
    # Lê CSV e separa X e y por colunas
    # ----------------------------------------
    df = pd.read_csv("../csv/creditcard_40000.csv")

    X = df.drop(columns=["Class"])
    y = df["Class"]  # 0 legitima, 1 fraude

    # --------------------------------
    # Separa os dados em teste e treino
    # --------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )

    # -------------------------------------
    # Separa o treino para validação
    # -------------------------------------
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )

    # ----------------------------------
    # Normalização para Validação
    # ----------------------------------
    scaler = MinMaxScaler(clip=True)

    X_fit_norm = scaler.fit_transform(X_fit)
    X_val_norm = scaler.transform(X_val)

    y_fit = np.asarray(y_fit)
    y_val = np.asarray(y_val)

    # Só os dados legítimos, para o RNSA de classe única
    X_fit_legit = X_fit_norm[y_fit == 0]

    nn = NearestNeighbors(n_neighbors=1).fit(X_fit_legit)
    d_leg = nn.kneighbors(X_val_norm[y_val == 0])[0].ravel()
    d_fra = nn.kneighbors(X_val_norm[y_val == 1])[0].ravel()
    print("legit  p50/p90/p99:", np.percentile(d_leg, [50, 90, 99]))
    print("fraude p10/p50/p90:", np.percentile(d_fra, [10, 50, 90]))

    d_val = nn.kneighbors(X_val_norm)[0].ravel()
    print("PR-AUC real:", average_precision_score(y_val, d_val))
        for t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
            p = (d_val > t).astype(int)
            print(t, "prec=%.3f rec=%.3f alertas=%d" % (
                precision_score(y_val, p, zero_division=0),
                recall_score(y_val, p), p.sum()))
    '''		
    # ---------------------------------
    # Hiperparâmetros
    # ----------------------------------
    valores_N = [100, 300, 500]
    valores_r = [0.01, 0.02, 0.05]

    melhores = {
        "supervisionado": {"MCC": -np.inf},
        "legitimo": {"MCC": -np.inf},
    }

    # ====================================================
    # Busca de Hiperparâmetros
    # ====================================================
    for N, r in product(valores_N, valores_r):
        print(f"\nTestando N={N}, r={r}")

        # -----------------------------------
        # RNSA supervisionado
        # -----------------------------------
        model = RNSA(N=N, r=r, seed=42)
        model.fit(X_fit_norm, y_fit, verbose=False)
        pred = np.asarray(model.predict(X_val_norm)).astype(int)

        m = calcular_metricas(y_val, pred)
        imprimir_metricas("Supervisionado", m)
        atualizar_melhor(melhores["supervisionado"], N, r, m)

        # ----------------------------------
        # RNSA legitimo
        # ----------------------------------
        model = RNSA(N=N, r=r, seed=42)
        model.fit(
            X=X_fit_legit,
            y=np.array(["self"] * len(X_fit_legit)),
            verbose=False,
        )
        pred = model.predict(X_val_norm)
        pred = np.where(np.asarray(pred) == "non-self", 1, 0)

        m = calcular_metricas(y_val, pred)
        imprimir_metricas("Legitimo", m)
        atualizar_melhor(melhores["legitimo"], N, r, m)

    # -------------------------------------
    # Melhores Hiperparâmetros
    # -------------------------------------
    print("\n====================================")
    print("MELHORES HIPERPARÂMETROS (por MCC)")
    print("====================================")

    for nome, b in melhores.items():
        print(f"\n[{nome}] N={b['N']}, r={b['r']}")
        print(f"MCC: {b['MCC']:.4f}")
        print(f"PR-AUC: {b['pr_auc']:.4f}")
        print(f"Precision: {b['precision']:.4f}")
        print(f"Recall: {b['recall']:.4f}")
        print("Confusion Matrix:")
        print(b["confusion_matrix"])
   '''
		
if __name__ == "__main__":
    main()
