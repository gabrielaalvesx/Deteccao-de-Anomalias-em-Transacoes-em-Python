import pandas as pd
import numpy as np

np.random.seed(42)

quantidade_transacoes = 1000

dados = {
    "id_transacao": range(1, quantidade_transacoes + 1),
    "valor": np.random.normal(150, 50, quantidade_transacoes).clip(5, None),
    "hora": np.random.randint(6, 23, quantidade_transacoes),
    "frequencia_transacoes": np.random.randint(1, 6, quantidade_transacoes),
    "distancia_km": np.random.uniform(0, 20, quantidade_transacoes)
}

df = pd.DataFrame(dados)

indices_anomalias = np.random.choice(df.index, 20, replace=False)

df.loc[indices_anomalias, "valor"] = np.random.uniform(1000, 5000, 20)
df.loc[indices_anomalias, "hora"] = np.random.randint(0, 5, 20)
df.loc[indices_anomalias, "frequencia_transacoes"] = np.random.randint(10, 20, 20)
df.loc[indices_anomalias, "distancia_km"] = np.random.uniform(100, 500, 20)

df["fraude_simulada"] = 0
df.loc[indices_anomalias, "fraude_simulada"] = 1

print("=== PRIMEIRAS TRANSAÇÕES ===")
print(df.head(10))

print("\n=== TOTAL DE TRANSAÇÕES ===")
print(len(df))

print("\n=== TRANSAÇÕES ANÔMALAS SIMULADAS ===")
print(df["fraude_simulada"].sum())

df.to_csv("transacoes.csv", index=False)

print("\nArquivo transacoes.csv criado com sucesso!")

# ==========================================
# ETAPA 3 - ANALISE EXPLORATORIA DOS DADOS
# ==========================================

print("\n=== ANALISE EXPLORATORIA ===")

print("\nEstatisticas dos valores:")
print(df["valor"].describe())

print("\nDistribuicao das transacoes:")
print(df["fraude_simulada"].value_counts())

print("\nTransacoes normais:")
print(df[df["fraude_simulada"] == 0].head())

print("\nTransacoes anomalas:")
print(df[df["fraude_simulada"] == 1].head())

print("\nMedia dos valores das transacoes:")
print(df["valor"].mean())

print("\nMaior valor de transacao:")
print(df["valor"].max())

print("\nMenor valor de transacao:")
print(df["valor"].min())

print("\nMedia de transacoes normais:")
print(df[df["fraude_simulada"] == 0]["valor"].mean())

print("\nMedia de transacoes anomalas:")
print(df[df["fraude_simulada"] == 1]["valor"].mean())


# ==========================================
# ETAPA 4 - VISUALIZACAO DOS DADOS
# ==========================================

import matplotlib.pyplot as plt

# Grafico 1 - Distribuicao dos valores
plt.figure(figsize=(10, 6))

plt.hist(df["valor"], bins=50)

plt.title("Distribuicao dos Valores das Transacoes")
plt.xlabel("Valor da transacao (R$)")
plt.ylabel("Quantidade de transacoes")

plt.savefig("imagens/distribuicao_valores.png", dpi=150)

plt.close()

# Grafico 2 - Transacoes normais e anomalas
plt.figure(figsize=(10, 6))

normais = df[df["fraude_simulada"] == 0]
anomalias = df[df["fraude_simulada"] == 1]

plt.scatter(
    normais["id_transacao"],
    normais["valor"],
    label="Normais"
)

plt.scatter(
    anomalias["id_transacao"],
    anomalias["valor"],
    label="Anomalias"
)

plt.title("Transacoes Normais versus Anomalias")
plt.xlabel("ID da transacao")
plt.ylabel("Valor da transacao (R$)")
plt.legend()

plt.savefig("imagens/transacoes_anomalias.png", dpi=150)

plt.close()

print("\nGraficos gerados com sucesso!")




# ==========================================
# ETAPA 5 - DETECCAO DE ANOMALIAS
# ==========================================

from sklearn.ensemble import IsolationForest

print("\n=== DETECCAO DE ANOMALIAS COM ISOLATION FOREST ===")

# Selecionando as variaveis para o modelo
caracteristicas = [
    "valor",
    "hora",
    "frequencia_transacoes",
    "distancia_km"
]

# Criando o modelo
modelo = IsolationForest(
    contamination=0.02,
    random_state=42
)

# Treinando o modelo
modelo.fit(df[caracteristicas])

# Realizando as previsoes
predicoes = modelo.predict(df[caracteristicas])

# Transformando as previsoes:
# 1 = anomalia
# 0 = normal
df["anomalia_detectada"] = (predicoes == -1).astype(int)

# Resultados
print("\nTotal de transacoes analisadas:")
print(len(df))

print("\nAnomalias detectadas pelo modelo:")
print(df["anomalia_detectada"].sum())

print("\nTransacoes identificadas como suspeitas:")
print(df[df["anomalia_detectada"] == 1].head(10))

# Salvando os resultados
df.to_csv("transacoes.csv", index=False)

print("\nResultados salvos em transacoes.csv")

# ==========================================
# GRAFICO 3 - ANOMALIAS DETECTADAS PELO MODELO
# ==========================================

plt.figure(figsize=(10, 6))

normais_modelo = df[df["anomalia_detectada"] == 0]
anomalias_modelo = df[df["anomalia_detectada"] == 1]

plt.scatter(
    normais_modelo["id_transacao"],
    normais_modelo["valor"],
    label="Normais"
)

plt.scatter(
    anomalias_modelo["id_transacao"],
    anomalias_modelo["valor"],
    label="Anomalias detectadas"
)

plt.title("Deteccao de Anomalias com Isolation Forest")
plt.xlabel("ID da transacao")
plt.ylabel("Valor da transacao (R$)")
plt.legend()

plt.savefig("imagens/anomalias_isolation_forest.png", dpi=150)

plt.close()

print("\nGrafico do Isolation Forest salvo na pasta imagens!")

# ==========================================
# ETAPA 6 - AVALIACAO DO MODELO
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("\n=== AVALIACAO DO MODELO ===")

# Valores reais e previsoes do modelo
valores_reais = df["fraude_simulada"]
valores_preditos = df["anomalia_detectada"]

# Calculando metricas
acuracia = accuracy_score(valores_reais, valores_preditos)
precisao = precision_score(valores_reais, valores_preditos, zero_division=0)
recall = recall_score(valores_reais, valores_preditos, zero_division=0)
f1 = f1_score(valores_reais, valores_preditos, zero_division=0)

print(f"\nAcuracia: {acuracia:.2%}")
print(f"Precisao: {precisao:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1-score: {f1:.2%}")

print("\n=== RELATORIO DE CLASSIFICACAO ===")
print(classification_report(
    valores_reais,
    valores_preditos,
    zero_division=0
))

# Matriz de confusao
matriz = confusion_matrix(valores_reais, valores_preditos)

print("\n=== MATRIZ DE CONFUSAO ===")
print(matriz)

# ==========================================
# GRAFICO 4 - MATRIZ DE CONFUSAO
# ==========================================

plt.figure(figsize=(8, 6))

plt.imshow(matriz)

plt.title("Matriz de Confusao - Isolation Forest")
plt.xlabel("Predicao do modelo")
plt.ylabel("Valor real")

plt.xticks([0, 1], ["Normal", "Anomalia"])
plt.yticks([0, 1], ["Normal", "Anomalia"])

for linha in range(2):
    for coluna in range(2):
        plt.text(
            coluna,
            linha,
            matriz[linha, coluna],
            ha="center",
            va="center",
            fontsize=14
        )

plt.colorbar()
plt.tight_layout()

plt.savefig("imagens/matriz_confusao.png", dpi=150)

plt.close()

print("\nMatriz de confusao salva na pasta imagens!")

# ==========================================
# GRAFICO 5 - METRICAS DE AVALIACAO
# ==========================================

metricas = {
    "Acuracia": acuracia,
    "Precisao": precisao,
    "Recall": recall,
    "F1-score": f1
}

plt.figure(figsize=(10, 6))

plt.bar(metricas.keys(), metricas.values())

plt.title("Metricas de Avaliacao do Modelo")
plt.ylabel("Desempenho")
plt.ylim(0, 1)

for indice, valor in enumerate(metricas.values()):
    plt.text(
        indice,
        valor + 0.02,
        f"{valor:.2%}",
        ha="center"
    )

plt.tight_layout()

plt.savefig("imagens/metricas_avaliacao.png", dpi=150)

plt.close()

print("\nGrafico de metricas salvo na pasta imagens!")
print("\n=== AVALIACAO CONCLUIDA ===")

# ==========================================
# ETAPA 7 - ANALISE DE ACERTOS E ERROS
# ==========================================

print("\n=== ANALISE DE ACERTOS E ERROS ===")

# Identificando o resultado de cada classificacao
df["resultado_modelo"] = " "

df.loc[
    (df["fraude_simulada"] == 0) & (df["anomalia_detectada"] == 0),
    "resultado_modelo"
] = "Verdadeiro Negativo"

df.loc[
    (df["fraude_simulada"] == 0) & (df["anomalia_detectada"] == 1),
    "resultado_modelo"
] = "Falso Positivo"

df.loc[
    (df["fraude_simulada"] == 1) & (df["anomalia_detectada"] == 0),
    "resultado_modelo"
] = "Falso Negativo"

df.loc[
    (df["fraude_simulada"] == 1) & (df["anomalia_detectada"] == 1),
    "resultado_modelo"
] = "Verdadeiro Positivo"

# Contagem de resultados
contagem_resultados = df["resultado_modelo"].value_counts()

print("\n=== CONTAGEM DE ACERTOS E ERROS ===")
print(contagem_resultados)

# Listando fraudes nao detectadas
fraudes_nao_detectadas = df[
    (df["fraude_simulada"] == 1) &
    (df["anomalia_detectada"] == 0)
]

print("\n=== FRAUDES NAO DETECTADAS ===")
print(fraudes_nao_detectadas)

# Listando falsos positivos
falsos_positivos = df[
    (df["fraude_simulada"] == 0) &
    (df["anomalia_detectada"] == 1)
]

print("\n=== FALSOS POSITIVOS ===")
print(falsos_positivos.head(10))

# Salvando tabela detalhada
df.to_csv("transacoes_classificadas.csv", index=False)

print("\nTabela detalhada salva em transacoes_classificadas.csv")

# ==========================================
# GRAFICO 6 - ACERTOS E ERROS
# ==========================================

categorias = [
    "Verdadeiro Negativo",
    "Falso Positivo",
    "Falso Negativo",
    "Verdadeiro Positivo"
]

quantidades = [
    (df["resultado_modelo"] == categoria).sum()
    for categoria in categorias
]

plt.figure(figsize=(10, 6))

plt.bar(categorias, quantidades)

plt.title("Acertos e Erros do Isolation Forest")
plt.ylabel("Quantidade de transacoes")
plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig("imagens/acertos_erros.png", dpi=150)

plt.close()

# ==========================================
# GRAFICO 7 - FRAUDES DETECTADAS E NAO DETECTADAS
# ==========================================

detectadas = df[
    (df["fraude_simulada"] == 1) &
    (df["anomalia_detectada"] == 1)
]

nao_detectadas = df[
    (df["fraude_simulada"] == 1) &
    (df["anomalia_detectada"] == 0)
]

plt.figure(figsize=(10, 6))

plt.scatter(
    detectadas["id_transacao"],
    detectadas["valor"],
    label="Fraudes detectadas"
)

plt.scatter(
    nao_detectadas["id_transacao"],
    nao_detectadas["valor"],
    label="Fraudes nao detectadas"
)

plt.title("Fraudes Simuladas: Detectadas versus Perdidas")
plt.xlabel("ID da transacao")
plt.ylabel("Valor da transacao (R$)")
plt.legend()

plt.tight_layout()

plt.savefig("imagens/fraudes_detectadas.png", dpi=150)

plt.close()

print("\nGraficos da etapa 7 salvos na pasta imagens!")
print("\n=== ETAPA 7 CONCLUIDA ===")

# ==========================================
# ETAPA 8 - DASHBOARD DE ANOMALIAS
# ==========================================

print("\n=== CRIANDO DASHBOARD ===")

fig, eixos = plt.subplots(2, 2, figsize=(16, 12))

# Grafico 1 - Distribuicao de transacoes
eixos[0, 0].hist(
    df["valor"],
    bins=40
)

eixos[0, 0].set_title("Distribuicao dos Valores")
eixos[0, 0].set_xlabel("Valor (R$)")
eixos[0, 0].set_ylabel("Quantidade")

# Grafico 2 - Transacoes suspeitas
eixos[0, 1].scatter(
    normais_modelo["id_transacao"],
    normais_modelo["valor"],
    label="Normais"
)

eixos[0, 1].scatter(
    anomalias_modelo["id_transacao"],
    anomalias_modelo["valor"],
    label="Suspeitas"
)

eixos[0, 1].set_title("Transacoes Normais e Suspeitas")
eixos[0, 1].set_xlabel("ID da transacao")
eixos[0, 1].set_ylabel("Valor (R$)")
eixos[0, 1].legend()

# Grafico 3 - Matriz de confusao
eixos[1, 0].imshow(matriz)

eixos[1, 0].set_title("Matriz de Confusao")
eixos[1, 0].set_xticks([0, 1])
eixos[1, 0].set_yticks([0, 1])
eixos[1, 0].set_xticklabels(["Normal", "Anomalia"])
eixos[1, 0].set_yticklabels(["Normal", "Anomalia"])
eixos[1, 0].set_xlabel("Predicao")
eixos[1, 0].set_ylabel("Real")

for linha in range(2):
    for coluna in range(2):
        eixos[1, 0].text(
            coluna,
            linha,
            matriz[linha, coluna],
            ha="center",
            va="center",
            fontsize=14
        )

# Grafico 4 - Metricas
nomes_metricas = list(metricas.keys())
valores_metricas = list(metricas.values())

eixos[1, 1].bar(
    nomes_metricas,
    valores_metricas
)

eixos[1, 1].set_title("Metricas do Modelo")
eixos[1, 1].set_ylim(0, 1)
eixos[1, 1].set_ylabel("Desempenho")

for indice, valor in enumerate(valores_metricas):
    eixos[1, 1].text(
        indice,
        valor + 0.02,
        f"{valor:.2%}",
        ha="center"
    )

# Titulo geral
fig.suptitle(
    "Dashboard - Detecao de Anomalias em Transacoes",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    "imagens/dashboard_anomalias.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nDashboard salvo em imagens/dashboard_anomalias.png")
print("\n=== ETAPA 8 CONCLUIDA ===")
