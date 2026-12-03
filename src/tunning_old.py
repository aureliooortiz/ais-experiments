# Tratamento de dados
import pandas as pd
import numpy as np
from itertools import product 
from sklearn.model_selection import train_test_split

# Seleção negativa 
from aisp.nsa import RNSA

# Pré-processamento
from sklearn.preprocessing import MinMaxScaler

# Métricas
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    average_precision_score,
    precision_score,
    recall_score
)

def avaliar(y_test, y_pred):
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(
          y_test,
          y_pred,
          zero_division=0
    ))
    print("MCC:", matthews_corrcoef(y_test, y_pred))
    print("PR-AUC:", average_precision_score(
          y_test,
          (y_pred == 1).astype(int)
    ))  

def main():
		# ----------------------------------------
		# Lê CSV e separa X e y por colunas
    # ----------------------------------------
    df = pd.read_csv("../csv/creditcard_40000.csv")
    
    X = df.drop(columns=["Class"])
    y = df["Class"] # 0 legitima, 1 fraude
    
    # --------------------------------
    # Separa os dados em teste e treino
    # --------------------------------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)   
    
    # -------------------------------------
    # Separa o treino para validação
    # -------------------------------------
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42, stratify=y_train)
    
    # ----------------------------------
    # Normalização para Validação
    # ------------------------------------
    scaler = MinMaxScaler(clip=True)

    X_fit_norm = scaler.fit_transform(X_fit)
    X_val_norm = scaler.transform(X_val)
    
    y_fit = np.asarray(y_fit)
    y_val = np.asarray(y_val)

    # ---------------------------------
    # Hiperparâmetros
    # ----------------------------------
    valores_N = [100, 300, 500]
    valores_r = [0.01, 0.02, 0.05]
    
    combinacoes = list(product(valores_N, valores_r))
    
    melhores = {
        "supervisionado": {"MCC": -np.inf},
        "legitimo": {"MCC": -np.inf}
    }
    
    # ====================================================
    # Busca de Hiperparâmetros
		# ====================================================
    best_metrics = None
    best_recall = -1
    for N, r in combinacoes:
        print(f"\nTestando N={N}, r={r}")
        
        # -----------------------------------
        # RNSA supervisionado
        # -----------------------------------
        model = RNSA(N=N, r=r, seed=42)
        
        model.fit(X_fit_norm, y_fit, verbose=False)
        
        pred = model.predict(X_val_norm)
        
        # -------------------------------------
        # Calcula métricas
        # -------------------------------------
        mcc = matthews_corrcoef(y_val, pred)                
        precision = precision_score(y_val, y_pred, zero_division=0)
				recall = recall_score(y_val, y_pred, zero_division=0)
				pr_auc = average_precision_score(y_val, y_pred)
				cm = confusion_matrix(y_val, y_pred)
				
				print(f"Supervisionado - MCC: {mcc:.4f}")
				print(f"Supervisionado - precision: {precision:.4f}")				
				print(f"Supervisionado - recall: {recall:.4f}")
				print(f"Supervisionado - pr_auc: {pr_auc:.4f}")
				print(f"Supervisionado - cm: {cm:.4f}")							
				
				if recall > best_recall:
					best_recall = recall
					best_N = N
					best_r = r

					best_metrics = {
						"precision": precision,
						"recall": recall,
						"pr_auc": pr_auc,
						"confusion_matrix": cm
					}

        # ----------------------------------
        # RNSA legitimo
        # ----------------------------------
        X_fit_legit = X_fit_norm[y_fit == 0]
        
        model = RNSA(N=N, r=r, seed=42)
        
        model.fit(
            X=X_fit_legit,
            y=np.array(["self"] * len(X_fit_legit)),
            verbose=False
        )
        pred = model.predict(X_val_norm)
        
        pred = np.where(pred == "non-self", 1, 0)
        
        # -------------------------------------
        # Calcula métricas
        # -------------------------------------
        mcc = matthews_corrcoef(y_val, pred)        
        precision = precision_score(y_val, y_pred, zero_division=0)
				recall = recall_score(y_val, y_pred, zero_division=0)
				pr_auc = average_precision_score(y_val, y_pred)
				cm = confusion_matrix(y_val, y_pred)
				
				print(f"Legitimo - MCC: {mcc:.4f}")
				print(f"Legitimo - precision: {precision:.4f}")				
				print(f"Legitimo - recall: {recall:.4f}")
				print(f"Legitimo - pr_auc: {pr_auc:.4f}")
				print(f"Legitimo - cm: {cm:.4f}")								
				
				if recall > best_recall:
					best_recall = recall
					best_N = N
					best_r = r

					best_metrics = {
						"precision": precision,
						"recall": recall,
						"pr_auc": pr_auc,
						"confusion_matrix": cm
					}

    # -------------------------------------
    # Melhores Hiperparâmetros
    # ---------------------------------------
    print("\n====================================")
    print("MELHORES HIPERPARÂMETROS")
    print("====================================")

    print(f"Melhores hiperparâmetros: N={best_N}, r={best_r}")
		print(f"MCC: {best_mcc:.4f}")
		print(f"PR-AUC: {best_metrics['pr_auc']:.4f}")
		print(f"Precision: {best_metrics['precision']:.4f}")
		print(f"Recall: {best_metrics['recall']:.4f}")
		print("Confusion Matrix:")
		print(best_metrics["confusion_matrix"])
                
if __name__ == "__main__":
    main()  
