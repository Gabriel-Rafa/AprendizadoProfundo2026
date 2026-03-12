import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from imblearn.over_sampling import SMOTE

def load_and_explore_data(train_path, test_path):
    print("--- Fase 1: Análise Exploratória e Carga ---")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    print(f"Dataset de Treino possui {train_df.shape[0]} linhas e {train_df.shape[1]} colunas.")
    print(f"Dataset de Teste possui {test_df.shape[0]} linhas e {test_df.shape[1]} colunas.\n")
    return train_df, test_df

def preprocess_data(train_df, test_df):
    # Trabalhar com cópias para evitar avisos
    train_df = train_df.copy()
    test_df = test_df.copy()
    
    # 1. Calcular estatísticas estritamente no conjunto de treino
    age_median = train_df['Age'].median()
    fare_median = train_df['Fare'].median()
    embarked_mode = train_df['Embarked'].mode()[0]
    
    # 2. Aplicar imputação em ambos os conjuntos
    for df in [train_df, test_df]:
        df['Age'] = df['Age'].fillna(age_median)
        df['Fare'] = df['Fare'].fillna(fare_median)
        df['Embarked'] = df['Embarked'].fillna(embarked_mode)
        df['Sex'] = df['Sex'].map({'female': 1, 'male': 0})
        
    # 3. Remover colunas desnecessárias
    drop_elements = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    train_df = train_df.drop(drop_elements, axis=1)
    test_df = test_df.drop(drop_elements, axis=1)
    
    # 4. One-hot encoding e tratamento de booleanos
    train_df = pd.get_dummies(train_df, columns=['Embarked'], drop_first=True)
    test_df = pd.get_dummies(test_df, columns=['Embarked'], drop_first=True)
    
    for df in [train_df, test_df]:
        bool_cols = df.select_dtypes(include=['bool']).columns
        df[bool_cols] = df[bool_cols].astype(int)
        
    # Garantir que o conjunto de teste tenha a mesma estrutura que o treino
    train_cols = train_df.drop('Survived', axis=1).columns
    for col in train_cols:
        if col not in test_df.columns:
            test_df[col] = 0
    test_df = test_df[train_cols] 
    
    return train_df, test_df

def analyze_correlation(train_df):
    print("\n--- Analisando Correlação ---")
    corr = train_df.corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Matriz de Correlação das Features')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png')
    print("Gráfico 'correlation_matrix.png' salvo.")
    plt.close()

def build_tensors(train_df):
    X = train_df.drop('Survived', axis=1).values
    y = train_df['Survived'].values
    
    # 1. Train test split ANTES de escalar para evitar data leakage
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Ajustar e transformar scaler apenas no treino; apenas transformar na validação
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    
    # 3. Aplicar SMOTE apenas no conjunto de treino balanceado
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    # 4. Converter para tensores
    X_train_tensor = torch.tensor(X_train_resampled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_resampled, dtype=torch.float32).view(-1, 1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
    
    return X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, scaler

class TitanicMLP(nn.Module):
    def __init__(self, input_size):
        super(TitanicMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(16, 8)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        self.output = nn.Linear(8, 1)
         

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu2(self.fc2(x))
        x = self.dropout2(x)
        x = self.output(x) # Retorna logits
        return x

def train_model(model, X_train, y_train, X_val, y_val, num_epochs=300, lr=0.01, patience=20):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_weights = None

    print("\n--- Iniciando Treinamento ---")
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
            val_losses.append(val_loss.item())
            
        # Early Stopping check
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            epochs_no_improve = 0
            best_model_weights = model.state_dict()
        else:
            epochs_no_improve += 1
            
        if (epoch+1) % 20 == 0:
            print(f'Época [{epoch+1}/{num_epochs}], Loss Treino: {loss.item():.4f}, Loss Validação: {val_loss.item():.4f}')
            
        if epochs_no_improve >= patience:
            print(f'Early stopping acionado na época {epoch+1}')
            model.load_state_dict(best_model_weights)
            break
            
    return train_losses, val_losses

def evaluate_and_plot(model, train_losses, val_losses, X_val, y_val):
    print("\n--- Avaliando Modelo ---")
    
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Treino Loss')
    plt.plot(val_losses, label='Validação Loss')
    plt.xlabel('Épocas')
    plt.ylabel('Erro Médio (BCE Loss)')
    plt.title('Curva de Erro Médio - Treino vs Validação')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curve.png')
    print("Gráfico 'loss_curve.png' salvo.")
    plt.close()
    
    model.eval()
    with torch.no_grad():
        logits = model(X_val)
        y_pred_prob = torch.sigmoid(logits) # Aplicar sigmóide para avaliação
        y_pred = (y_pred_prob >= 0.5).float()
        
    y_true_np = y_val.numpy()
    y_pred_np = y_pred.numpy()
    
    cm = confusion_matrix(y_true_np, y_pred_np)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Não Sobreviveu (0)', 'Sobreviveu (1)'], 
                yticklabels=['Não Sobreviveu (0)', 'Sobreviveu (1)'])
    plt.ylabel('Verdadeiro')
    plt.xlabel('Predito')
    plt.title('Matriz de Confusão')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("Gráfico 'confusion_matrix.png' salvo.")
    plt.close()
    
    accuracy = (y_pred_np == y_true_np).mean()
    print(f"Acurácia no Conjunto de Validação: {accuracy * 100:.2f}%")

if __name__ == '__main__':
    train_path = r"c:\Users\gabri\OneDrive\Área de Trabalho\Deep Learning(Lista)\Exercício 2\Dataset_Train.csv"
    test_path = r"c:\Users\gabri\OneDrive\Área de Trabalho\Deep Learning(Lista)\Exercício 2\Dataset_Test.csv"
    
    train_raw, test_raw = load_and_explore_data(train_path, test_path)
    train_clean, test_clean = preprocess_data(train_raw, test_raw)
    analyze_correlation(train_clean)
    
    X_train, y_train, X_val, y_val, scaler = build_tensors(train_clean)
    
    input_dim = X_train.shape[1]
    model = TitanicMLP(input_dim)
    
    train_losses, val_losses = train_model(model, X_train, y_train, X_val, y_val, num_epochs=300, lr=0.01, patience=20)
    evaluate_and_plot(model, train_losses, val_losses, X_val, y_val)