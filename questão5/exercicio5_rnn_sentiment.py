import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.pyplot as plt
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import time

# Tokenizer helper nativo via regex pré compilada
REGEX_HTML = re.compile(r'<br\s*/?>')
REGEX_CHARS = re.compile(r'[^a-zA-Z\s\']')
REGEX_SPACES = re.compile(r'\s+')
REGEX_TOKENS = re.compile(r'([.,!?()])')

def clean_text(text):
    text = REGEX_HTML.sub(' ', text)
    text = REGEX_CHARS.sub(' ', text)
    text = REGEX_SPACES.sub(' ', text).strip()
    return text.lower()

def basic_english_tokenizer(text):
    text = text.lower()
    text = REGEX_TOKENS.sub(r' \1 ', text)
    text = REGEX_SPACES.sub(' ', text)
    return text.split()

# ==========================================
# 1. Hiperparâmetros e Configurações
# ==========================================
class Config:
    MAX_WORDS = 200        # Pre-truncating: últimas 200 palavras
    MAX_VOCAB_SIZE = 10000 # Reduzido para treinar mais rápido
    MIN_FREQ = 5           
    BATCH_SIZE = 128       # Maior batch
    EMBED_DIM = 64         # Apenas 64 dimensões
    HIDDEN_DIM = 64        # Dimensão da LSTM reduzida para CPU
    NUM_LAYERS = 1         # Apenas 1 camada LSTM
    DROPOUT = 0.5          
    EPOCHS = 5             # Apenas 5 épocas
    PATIENCE = 2           
    LR = 2e-3
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 2. Pré-processamento e Vocabulário
# ==========================================
# clean_text já foi definida no topo com regex compiladas para melhor performance

def build_vocabulary(texts, tokenizer):
    """Constrói o vocabulário a partir dos textos de treino usando dicionário customizado."""
    counter = Counter()
    for text in texts:
        tokens = tokenizer(text)
        counter.update(tokens)
    
    # Cria o vocabulário com as palavras mais frequentes
    vocab_dict = {'<pad>': 0, '<unk>': 1}
    idx = 2
    for word, freq in counter.items():
        if freq >= Config.MIN_FREQ:
            vocab_dict[word] = idx
            idx += 1
            if len(vocab_dict) >= Config.MAX_VOCAB_SIZE:
                break
                
    return vocab_dict

def dict_get(vocab, token):
    return vocab.get(token, vocab['<unk>'])

def process_and_pad_sequence(text, tokenizer, v):
    """Tokeniza, pre-trunca e pre-paddings uma sequência."""
    tokens = tokenizer(clean_text(text))
    
    # Pre-truncating: pega as últimas MAX_WORDS
    if len(tokens) > Config.MAX_WORDS:
        tokens = tokens[-Config.MAX_WORDS:]
        
    # Converte para índices
    indices = [dict_get(v, token) for token in tokens]
    
    # O tamanho real antes do padding
    length = len(indices)
    
    # Se a frase for 0, definir tamanho 1 por segurança
    if length == 0:
        indices = [v['<unk>']]
        length = 1
        
    # Post-padding: adiciona 0s à direita
    if length < Config.MAX_WORDS:
        pad_amount = Config.MAX_WORDS - length
        indices = indices + [v['<pad>']] * pad_amount
        
    return indices, length

# ==========================================
# 3. Dataset e DataLoader
# ==========================================
class IMDBDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, vocabulary):
        # Para evitar problemas de escalabilidade com memória, mantemos
        # apenas os textos brutos na memória e pre-processamos
        # sob demanda (lazy loading) no __getitem__.
        self.texts = texts.values if hasattr(texts, 'values') else list(texts)
        self.labels = labels.values if hasattr(labels, 'values') else list(labels)
        self.tokenizer = tokenizer
        self.vocabulary = vocabulary
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        text = self.texts[idx]
        label_raw = self.labels[idx]
        
        # Tokenização e padding acontecem aqui
        indices, length = process_and_pad_sequence(text, self.tokenizer, self.vocabulary)
        
        # Extração de classe
        label = 1.0 if str(label_raw).lower() == 'positive' else 0.0
        
        return (
            torch.tensor(indices, dtype=torch.long),
            torch.tensor(label, dtype=torch.float),
            torch.tensor(length, dtype=torch.long)
        )

def collate_fn(batch):
    """
    Função para organizar o batch. Para usar pack_padded_sequence sem enforce_sorted=False 
    (em versões antigas), precisaríamos ordenar. Por padrão atual, enforce_sorted=False lida com isso.
    """
    sequences, labels, lengths = zip(*batch)
    sequences = torch.stack(sequences)
    labels = torch.stack(labels)
    lengths = torch.stack(lengths)
    return sequences, labels, lengths

# ==========================================
# 4. Arquitetura Bi-LSTM
# ==========================================
class SentimentBiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super(SentimentBiLSTM, self).__init__()
        
        # Camada de Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # LSTM Bidirecional
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        
        # Como é bidirecional, a saída oculta tem o dobro do tamanho
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1) # Sem Sigmoid aqui (logits puros)
        
    def forward(self, x, lengths):
        # x shape: [batch_size, seq_len]
        embedded = self.embedding(x) # [batch_size, seq_len, embed_dim]
        
        # Pack the sequence to ignore padding
        # enforce_sorted=False permite que o batch não esteja ordenado por tamanho
        packed_embedded = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        
        # Passa pela LSTM
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        
        # hidden shape: [num_layers * num_directions, batch_size, hidden_dim]
        # Extrair os últimos hidden states das direções forward e backward na última camada
        # hidden[-2, :, :] é a última camada forward
        # hidden[-1, :, :] é a última camada backward
        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]
        
        # Concatena as duas direções
        hidden_concat = torch.cat((hidden_forward, hidden_backward), dim=1) # [batch_size, hidden_dim * 2]
        
        out = self.dropout(hidden_concat)
        logits = self.fc(out).squeeze(1) # [batch_size]
        
        return logits

# ==========================================
# 5. Treinamento e Avaliação
# ==========================================
def calculate_accuracy(logits, targets):
    # Logits > 0 equivale a Sigmoid > 0.5
    preds = (logits > 0.0).float()
    correct = (preds == targets).float()
    acc = correct.sum() / len(correct)
    return acc

def train_model(model, train_loader, val_loader, optimizer, criterion):
    print(f"\nDispositivo utilizado: {Config.DEVICE}")
    model = model.to(Config.DEVICE)
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(Config.EPOCHS):
        model.train()
        epoch_loss = 0
        epoch_acc = 0
        
        for batch_idx, (texts, labels, lengths) in enumerate(train_loader):
            texts, labels = texts.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            optimizer.zero_grad()
            logits = model(texts, lengths)
            loss = criterion(logits, labels)
            acc = calculate_accuracy(logits, labels)
            
            loss.backward()
            # Gradient clipping paraitar exploding gradients na LSTM
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_acc += acc.item()
            
            if (batch_idx + 1) % 5 == 0:
                print(f"Época {epoch+1}/{Config.EPOCHS} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {acc.item():.4f}")
                
        # Validação
        model.eval()
        val_loss = 0
        val_acc = 0
        with torch.no_grad():
            for texts, labels, lengths in val_loader:
                texts, labels = texts.to(Config.DEVICE), labels.to(Config.DEVICE)
                logits = model(texts, lengths)
                loss = criterion(logits, labels)
                acc = calculate_accuracy(logits, labels)
                
                val_loss += loss.item()
                val_acc += acc.item()
                
        # Calculando médias da época
        train_loss = epoch_loss / len(train_loader)
        train_acc = epoch_acc / len(train_loader)
        val_loss = val_loss / len(val_loader)
        val_acc = val_acc / len(val_loader)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        elapsed_time = time.time() - start_time
        print(f"\n--- Fim da Época {epoch+1} (Tempo: {elapsed_time:.1f}s) ---")
        print(f"Treino Loss: {train_loss:.4f} | Treino Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}\n")
        
        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
            torch.save(best_model_state, 'best_sentiment_model.pt')
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= Config.PATIENCE:
                print(f"Early Stopping acionado após {epoch+1} épocas!")
                break
                
    # Carrega os melhores pesos antes de retornar
    model.load_state_dict(best_model_state)
    return model, train_losses, val_losses, train_accs, val_accs

# ==========================================
# 6. Plotagem e Execução Principal
# ==========================================
def plot_metrics(train_losses, val_losses, train_accs, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss Plot
    axes[0].plot(train_losses, label='Treino')
    axes[0].plot(val_losses, label='Validação')
    axes[0].set_title('BCEWithLogitsLoss por Época')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy Plot
    axes[1].plot(train_accs, label='Treino')
    axes[1].plot(val_accs, label='Validação')
    axes[1].set_title('Acurácia por Época')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Acurácia')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('sentiment_learning_curves.png')
    print("Gráficos de treinamento salvos em 'sentiment_learning_curves.png'")

def main():
    print("Iniciando Pipeline Miniatura (Demo Rápida Mínima de RNN)...")
    
    # 0. Carregar Dados
    csv_path = 'IMDB Dataset.csv'
    if not os.path.exists(csv_path):
        print(f"Erro: Arquivo '{csv_path}' não encontrado. Por favor, baixe do Kaggle.")
        return
        
    df = pd.read_csv(csv_path)
    
    # 1. Pipeline Dados COMPLETO (25.000 Treino, 25.000 Teste)
    # IMDb standard split
    train_val_df = df.iloc[:25000].copy()
    test_df = df.iloc[25000:].copy()
    
    # Do conjunto de treino (25.000), separamos 5.000 para validação, ficando 20.000 para treino
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_val_df['review'], train_val_df['sentiment'], 
        test_size=5000, random_state=42, stratify=train_val_df['sentiment']
    )
    
    print(f"Tamanho Treino: {len(train_texts)} | Validação: {len(val_texts)} | Teste: {len(test_df)}")
    
    # 2. Tokenizador e Vocabulário
    tokenizer = basic_english_tokenizer
    print("Construindo vocabulário...")
    vocabulary = build_vocabulary(train_texts, tokenizer)
    vocab_size = len(vocabulary)
    print(f"Vocabulário construído com {vocab_size} tokens.")

    
    # 3. DataLoaders
    train_dataset = IMDBDataset(train_texts, train_labels, tokenizer, vocabulary)
    val_dataset = IMDBDataset(val_texts, val_labels, tokenizer, vocabulary)
    test_dataset = IMDBDataset(test_df['review'], test_df['sentiment'], tokenizer, vocabulary)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # 4. Inicializar Modelo, Otimizador e Loss
    model = SentimentBiLSTM(
        vocab_size=vocab_size, 
        embed_dim=Config.EMBED_DIM, 
        hidden_dim=Config.HIDDEN_DIM, 
        num_layers=Config.NUM_LAYERS, 
        dropout=Config.DROPOUT
    )
    
    # Tentativa de inicializar embeddings com vectores pré-treinados seria aqui
    # (Omitido para evitar download pesado de GLoVe via torchtext sem necessidade,
    # as inicializações padrão de nn.Embedding já gerarão um bom baseline)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LR)
    
    print(f"\nResumo do Modelo:")
    print(f"Parâmetros treináveis: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 5. Treinamento
    model, train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, optimizer, criterion
    )
    
    # Plotar gráficos
    plot_metrics(train_losses, val_losses, train_accs, val_accs)
    
    # 6. Avaliação Final no Teste
    print("\n--- Avaliação Final no Conjunto de Teste ---")
    model.eval()
    test_acc = 0
    test_examples = []
    
    with torch.no_grad():
        for batch_idx, (texts, labels, lengths) in enumerate(test_loader):
            texts, labels = texts.to(Config.DEVICE), labels.to(Config.DEVICE)
            logits = model(texts, lengths)
            acc = calculate_accuracy(logits, labels)
            test_acc += acc.item()
            
            # Guardamos os primeiros 5 exemplos
            if batch_idx == 0:
                preds = (logits > 0.0).float()
                for i in range(5):
                    # Recuperar o texto legível. texts[i] tem os índices numéricos.
                    # Mas temos os textos originais no DataFrame:
                    orig_text = test_df.iloc[i]['review']
                    # Limitar texto pra exibição visível:
                    short_text = " ".join(clean_text(orig_text).split()[-50:]) # Mostrando as últimas 50 palavras na tela para não sujar
                    
                    test_examples.append({
                        'resenha': short_text + "...",
                        'real': 'positive' if labels[i].item() == 1.0 else 'negative',
                        'previsto': 'positive' if preds[i].item() == 1.0 else 'negative',
                        'prob_positiva': torch.sigmoid(logits)[i].item()
                    })

    final_test_acc = test_acc / len(test_loader)
    print(f"Acurácia no Conjunto de Teste: {final_test_acc * 100:.2f}%\n")
    
    print("--- 5 Exemplos Específicos do Conjunto de Teste (Mostrando Contexto Final) ---")
    for i, ex in enumerate(test_examples):
        print(f"\nExemplo {i+1}:")
        print(f"Texto Final: ...{ex['resenha']}")
        print(f"Rótulo Real: {ex['real'].upper()}")
        print(f"Predição:    {ex['previsto'].upper()} (Prob. Ser Positivo: {ex['prob_positiva']:.4f})")
        print("-" * 50)

if __name__ == "__main__":
    main()
