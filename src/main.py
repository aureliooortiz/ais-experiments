# Tratamento de dados
import pandas as pd
import numpy as np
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
    average_precision_score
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
	'''
	X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42, stratify=y_train)
	'''
	
	# ----------------------------------
	# Pré-Processamento
	# ------------------------------------
	scaler = MinMaxScaler(clip=True)

	X_train_norm = scaler.fit_transform(X_train)
	X_test_norm = scaler.transform(X_test)

	y_train = np.asarray(y_train)
	y_test = np.asarray(y_test)
	
	# -----------------------------------------
	# Separa apenas as transações legítimas
	# -----------------------------------------
	X_train_legit = X_train_norm[y_train == 0]
	
	# -------------------------------------------------------
	# Treino Supervisionado
	# -------------------------------------------------------
	model_superv = RNSA(
		  N=300,
		  r=0.01,
		  seed=42
	)
	
	model_superv.fit(X_train_norm, y_train, verbose=True)
	
	# -------------------------------------------------------
	# Treino Legitimo
	# -------------------------------------------------------
	model_legit = RNSA(
		  N=100,
		  r=0.01,
		  seed=42
	)
	
	model_legit.fit(
		  X=X_train_legit,
		  y=np.array(["self"] * len(X_train_legit)),
		  verbose=True
	)
	
	# ----------------------------------------
	# Teste Supervisionado
	# ----------------------------------------
	
	y_pred_superv = model_superv.predict(X_test_norm)

	# ----------------------------------------
	# Teste Legitimo
	# ----------------------------------------
	
	predictions = model_legit.predict(X_test_norm) # Retorna o nome das classes como self e non-self

	# Conversão para as classes originais
	y_pred_legit = np.where(predictions == "non-self", 1, 0)
	
	# ------------------------------------
	# Avaliação Supervisionada
	# ------------------------------------
	print("-------------------------------------------------")
	print("Treinamento Supervisionado")
	print("-------------------------------------------------")
	avaliar(y_test, y_pred_superv)
	
	# ------------------------------------
	# Avaliação Legitima
	# ------------------------------------
	print("-------------------------------------------------")
	print("Treinamento Legitima")
	print("-------------------------------------------------")		
	avaliar(y_test, y_pred_legit)
		
if __name__ == "__main__":
	main()	
