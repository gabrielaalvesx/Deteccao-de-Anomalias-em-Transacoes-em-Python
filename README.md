# Detecção de Anomalias em Transações em Python

## Sobre o projeto

Este projeto tem como objetivo desenvolver um sistema de detecção de anomalias em transações financeiras utilizando Python e Machine Learning.

Foram criadas 1.000 transações sintéticas, incluindo 20 anomalias simuladas. O algoritmo Isolation Forest foi utilizado para identificar comportamentos potencialmente suspeitos.

## Objetivos

- Criar dados sintéticos de transações financeiras.
- Realizar análise exploratória dos dados.
- Identificar padrões incomuns.
- Aplicar o algoritmo Isolation Forest.
- Avaliar o desempenho do modelo.
- Visualizar os resultados.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Etapas do projeto

1. Geração de dados sintéticos.
2. Análise exploratória dos dados.
3. Visualização dos dados.
4. Aplicação do Isolation Forest.
5. Avaliação do modelo.
6. Análise de acertos e erros.
7. Criação de gráficos.
8. Desenvolvimento de dashboard.

## Visualizações

### Distribuição dos valores

![Distribuição](imagens/distribuicao_valores.png)

### Transações normais e anomalias

![Transações](imagens/transacoes_anomalias.png)

### Anomalias detectadas

![Anomalias](imagens/anomalias_isolation_forest.png)

### Matriz de confusão

![Matriz](imagens/matriz_confusao.png)

### Métricas de avaliação

![Métricas](imagens/metricas_avaliacao.png)

### Acertos e erros

![Acertos e erros](imagens/acertos_erros.png)

### Fraudes detectadas

![Fraudes](imagens/fraudes_detectadas.png)

### Dashboard

![Dashboard](imagens/dashboard_anomalias.png)

## Como executar o projeto

Instale as dependências:

```bash
pip install -r requirements.txt
```

Execute o projeto:

```bash
python main.py
```

## Limitações

Os dados utilizados são sintéticos e as anomalias foram inseridas artificialmente. Portanto, os resultados não representam fraudes reais.

O Isolation Forest identifica comportamentos incomuns, mas uma anomalia não necessariamente representa fraude.

## Aprendizados

- Manipulação de dados com Pandas.
- Geração de dados com NumPy.
- Análise exploratória de dados.
- Visualização com Matplotlib.
- Machine Learning não supervisionado.
- Detecção de anomalias.
- Avaliação de modelos.

---

Projeto desenvolvido para fins educacionais e de aprendizado em Python e Machine Learning.
