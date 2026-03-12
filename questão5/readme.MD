# Exercício 5 — Análise de Sentimento com RNN (IMDb Dataset)

Este diretório contém a implementação do **Exercício 5**, focado na análise de sentimentos de resenhas de filmes do dataset IMDb utilizando uma **Rede Neural Recorrente (RNN)** do tipo **Bi-LSTM** (Long Short-Term Memory Bidirecional).

## Descrição do Projeto

O objetivo deste exercício é classificar resenhas de filmes como "positivas" ou "negativas". O script implementa um pipeline completo de Deep Learning, desde o pré-processamento de texto bruto até a avaliação final em um conjunto de teste separado.

### Arquitetura do Modelo: Bi-LSTM

A rede neural utiliza a seguinte arquitetura:
1.  **Camada de Embedding**: Converte índices de palavras em vetores densos (64 dimensões).
2.  **LSTM Bidirecional**: Processa a sequência em ambas as direções (forward e backward) para capturar contexto global.
    - `hidden_dim`: 64
    - `num_layers`: 1
3.  **Dropout**: Aplicado para regularização (0.5).
4.  **Camada Linear (FC)**: Mapeia a concatenação dos últimos estados ocultos das duas direções para um logit de saída.

## Pré-processamento e Dados

-   **Limpeza**: Remoção de tags HTML, caracteres especiais e normalização para minúsculas usando regex.
-   **Tokenização**: Divisão de texto em tokens baseada em espaços e pontuação.
-   **Vocabulário**: Construído dinamicamente a partir do conjunto de treino (limitado a 10.000 palavras mais frequentes com frequência mínima de 5).
-   **Padding/Truncating**: Sequências são padronizadas para o tamanho fixo de 200 palavras (pegando as últimas 200 para capturar o "veredito" da resenha).
-   **Lazy Loading**: O dataset utiliza carregamento sob demanda para economizar memória RAM.

## Execução

Certifique-se de que as dependências do arquivo `requirements.txt` na raiz do projeto estejam instaladas. Além disso, o arquivo `IMDB Dataset.csv` deve estar presente neste diretório.

1.  **Instale as dependências (se ainda não o fez):**
    ```bash
    pip install -r ../requirements.txt
    ```

2.  **Execute o script:**
    ```bash
    python exercicio5_rnn_sentiment.py
    ```

## Resultados e Artefatos

Ao final da execução, o script gera:
-   **`best_sentiment_model.pt`**: O estado do modelo com a menor perda (loss) de validação encontrada durante o treinamento.
-   **`sentiment_learning_curves.png`**: Gráficos comparando a Loss e a Acurácia entre os conjuntos de Treino e Validação.
-   **Avaliação no Teste**: Exibição da acurácia final e exemplos reais de predições com suas respectivas probabilidades.

---
*Este exercício faz parte da lista de Deep Learning - Estratégias de Treinamento e Arquiteturas Recorrentes.*
