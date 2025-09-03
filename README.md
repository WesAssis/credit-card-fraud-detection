# Detecção de Fraude em Transações de Cartão de Crédito

## Visão Geral do Projeto

Este projeto tem como objetivo desenvolver um modelo de Machine Learning para identificar transações fraudulentas em cartões de crédito. Utilizando um dataset real de transações, o foco é aplicar técnicas de pré-processamento de dados, balanceamento de classes e modelagem preditiva para construir um classificador robusto e preciso. A Regressão Logística foi escolhida devido à sua simplicidade, interpretabilidade e eficácia em problemas de classificação binária.

## Estrutura do Projeto

O projeto está organizado da seguinte forma:

- `credit_card_fraud_detection.ipynb`: O notebook Jupyter principal contendo toda a análise, desenvolvimento do modelo e avaliação.
- `creditcard.csv`: O dataset utilizado para treinar e testar o modelo.
- `README.md`: Este arquivo, fornecendo uma visão geral do projeto.

## Dataset

O dataset `creditcard.csv` foi obtido do Kaggle (Credit Card Fraud Detection) e contém transações realizadas com cartões de crédito durante dois dias, totalizando 284.807 transações. As características (V1, V2, ..., V28) são o resultado de uma transformação PCA para preservar a confidencialidade dos dados. As colunas `Time` e `Amount` são as únicas características originais.

- `Time`: Segundos decorridos entre cada transação e a primeira transação no dataset.
- `Amount`: Valor monetário da transação.
- `Class`: Variável alvo, onde `1` indica fraude e `0` indica transação legítima.

### Desbalanceamento do Dataset

É crucial notar que o dataset é altamente desbalanceado, com um número significativamente menor de transações fraudulentas (492) em comparação com as transações legítimas (284.315). Este desbalanceamento é tratado através de técnicas de subamostragem para garantir que o modelo aprenda padrões de ambas as classes de forma eficaz.

## Metodologia

O desenvolvimento do modelo seguiu as seguintes etapas:

1.  **Importação de Bibliotecas**: Carregamento de `pandas`, `numpy`, `matplotlib`, `seaborn`, `sklearn` para manipulação de dados, visualização e machine learning.
2.  **Carregamento e Inspeção dos Dados**: Leitura do `creditcard.csv` e análise inicial da estrutura, tipos de dados e estatísticas descritivas.
3.  **Análise Exploratória de Dados (EDA)**: Investigação da distribuição da variável alvo (`Class`), `Time` e `Amount` para entender as características do dataset.
4.  **Balanceamento do Dataset**: Aplicação de subamostragem para criar um dataset balanceado, selecionando um número igual de transações fraudulentas e não fraudulentas.
5.  **Divisão dos Dados**: Separação do dataset balanceado em conjuntos de treino (80%) e teste (20%), mantendo a proporção das classes.
6.  **Treinamento do Modelo**: Treinamento de um modelo de Regressão Logística com os dados de treino.
7.  **Avaliação do Modelo**: Avaliação do desempenho do modelo utilizando métricas como Precision, Recall, F1-Score, Accuracy e a Matriz de Confusão.

## Resultados

O modelo de Regressão Logística alcançou os seguintes resultados no conjunto de teste:

-   **Acurácia**: 95%
-   **Precision (Classe 0 - Não Fraude)**: 0.93
-   **Precision (Classe 1 - Fraude)**: 0.97
-   **Recall (Classe 0 - Não Fraude)**: 0.97
-   **Recall (Classe 1 - Fraude)**: 0.93
-   **F1-Score (Classe 0 - Não Fraude)**: 0.95
-   **F1-Score (Classe 1 - Fraude)**: 0.95

### Matriz de Confusão

A matriz de confusão demonstrou a capacidade do modelo em classificar corretamente a maioria das transações. Por exemplo, em um subconjunto de teste, 94 instâncias foram corretamente classificadas como "Não Fraude" e 91 como "Fraude", com um número mínimo de falsos positivos e falsos negativos.

## Conclusão

O modelo desenvolvido mostrou-se altamente eficaz na detecção de fraudes, com métricas de desempenho consistentes e uma acurácia geral de 95%. A capacidade de identificar a grande maioria das transações fraudulentas, minimizando os riscos financeiros e de segurança, valida a abordagem utilizada. Este projeto demonstra o poder da análise de dados e do machine learning na resolução de problemas complexos do mundo real e está pronto para ser considerado para implementação em um ambiente de produção.

## Como Executar o Projeto

Para executar este projeto, siga os passos abaixo:

1.  **Clone o repositório** (se aplicável).
2.  **Navegue até o diretório do projeto**.
3.  **Instale as dependências**:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn
    ```
4.  **Abra o notebook Jupyter**:
    ```bash
    jupyter notebook credit_card_fraud_detection.ipynb
    ```
5.  **Execute as células** do notebook sequencialmente para reproduzir a análise e o treinamento do modelo.

## Dataset

O dataset `creditcard.csv` foi obtido do Kaggle (Credit Card Fraud Detection) e contém transações realizadas com cartões de crédito durante dois dias, totalizando 284.807 transações. As características (V1, V2, ..., V28) são o resultado de uma transformação PCA para preservar a confidencialidade dos dados. As colunas `Time` e `Amount` são as únicas características originais.

- `Time`: Segundos decorridos entre cada transação e a primeira transação no dataset.
- `Amount`: Valor monetário da transação.
- `Class`: Variável alvo, onde `1` indica fraude e `0` indica transação legítima.

### Desbalanceamento do Dataset

É crucial notar que o dataset é altamente desbalanceado, com um número significativamente menor de transações fraudulentas (492) em comparação com as transações legítimas (284.315). Este desbalanceamento é tratado através de técnicas de subamostragem para garantir que o modelo aprenda padrões de ambas as classes de forma eficaz.

**Como obter o Dataset:**

Devido ao tamanho do arquivo, o `creditcard.csv` não está incluído neste repositório. Por favor, faça o download diretamente do Kaggle através do seguinte link:

[Credit Card Fraud Detection Dataset no Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Após o download, coloque o arquivo `creditcard.csv` no diretório raiz deste projeto (`credit_card_fraud_detection/`).

