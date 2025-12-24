import sys
import os

# Proje ana dizinini (root) Python yoluna ekle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import csv # Yeni ekledik: Sonuçları kaydetmek için

# Kendi modüllerimiz
from src.dataset import DeepfakeDataset
from src.models.efficientnet_rnn import EfficientNetRNN
from src.utils.utils import load_config, seed_everything

def save_checkpoint(state, is_best, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    last_path = os.path.join(checkpoint_dir, 'last_checkpoint.pth')
    torch.save(state, last_path)
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_efficientnet_rnn.pth')
        torch.save(state['state_dict'], best_path)

def log_to_csv(log_path, epoch, train_loss, train_acc, val_loss, val_acc):
    """Verileri CSV dosyasina yazar"""
    file_exists = os.path.isfile(log_path)
    with open(log_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        # Dosya yoksa önce başlıkları yaz
        if not file_exists:
            writer.writerow(['Epoch', 'Train Loss', 'Train Acc', 'Val Loss', 'Val Acc'])
        writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])

def train():
    config = load_config()
    seed_everything(config['reproducibility']['seed'])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- SPRINT 1: LOGLAMA VE GRAFIK ALTYAPISI AKTIF ---")
    
    # Veri Yolları
    os.makedirs('outputs/logs', exist_ok=True)
    csv_path = 'outputs/logs/history.csv'

    # Dataset ve Loader
    train_ds = DeepfakeDataset(mode='train')
    val_ds = DeepfakeDataset(mode='val')
    
    train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0, pin_memory=True)
    
    model = EfficientNetRNN().to(device)
    
    lr = config['training']['learning_rate']
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # Resume Mantığı
    start_epoch = 0
    best_val_acc = 0.0
    checkpoint_path = 'outputs/models/last_checkpoint.pth'
    
    if os.path.exists(checkpoint_path):
        print(f"--> Checkpoint bulundu, devam ediliyor...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint['best_val_acc']
        
        # Eğer CSV yoksa ama checkpoint varsa (belki silindi), CSV başlığını oluşturmayız, append devam eder.
    else:
        # Yeni başlıyorsak ve eski CSV varsa silelim ki grafik karışmasın
        if os.path.exists(csv_path):
            os.remove(csv_path)

    epochs = config['training']['epoch_count']
    
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for videos, labels in loop:
            videos, labels = videos.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(videos)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            loop.set_postfix(loss=loss.item())
            
        train_acc = 100. * correct / total
        avg_train_loss = train_loss / len(train_loader)
        
        # --- Validation ---
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for videos, labels in val_loader:
                videos, labels = videos.to(device), labels.to(device)
                outputs = model(videos)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"--> Epoch {epoch+1} Sonucu: Train Acc: %{train_acc:.2f} | Val Acc: %{val_acc:.2f}")

        # --- LOGLAMA (EXCEL/CSV) ---
        log_to_csv(csv_path, epoch+1, avg_train_loss, train_acc, avg_val_loss, val_acc)

        # --- KAYDETME ---
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            
        save_checkpoint({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'best_val_acc': best_val_acc,
            'optimizer': optimizer.state_dict()
        }, is_best, 'outputs/models')

if __name__ == "__main__":
    train()