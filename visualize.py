import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import os
from tqdm import tqdm

# Kendi modüllerimiz
from src.dataset import DeepfakeDataset
from src.models.efficientnet_rnn import EfficientNetRNN
from src.utils.utils import load_config

def plot_training_history(csv_path='outputs/logs/history.csv', save_dir='outputs/visuals'):
    """Eğitim sürecinin Loss ve Accuracy grafiklerini çizer"""
    if not os.path.exists(csv_path):
        print("Henüz bir eğitim geçmişi (history.csv) bulunamadı.")
        return

    data = pd.read_csv(csv_path)
    os.makedirs(save_dir, exist_ok=True)

    # 1. Accuracy Grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(data['Epoch'], data['Train Acc'], label='Train Accuracy')
    plt.plot(data['Epoch'], data['Val Acc'], label='Validation Accuracy')
    plt.title('Model Doğruluk (Accuracy) Grafiği')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{save_dir}/accuracy_plot.png")
    plt.close()

    # 2. Loss Grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(data['Epoch'], data['Train Loss'], label='Train Loss')
    plt.plot(data['Epoch'], data['Val Loss'], label='Validation Loss')
    plt.title('Model Kayıp (Loss) Grafiği')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{save_dir}/loss_plot.png")
    plt.close()
    
    print(f"[Grafik] Eğitim grafikleri '{save_dir}' klasörüne kaydedildi.")

def calculate_advanced_metrics(model_path='outputs/models/best_efficientnet_rnn.pth', save_dir='outputs/visuals'):
    """AUC, ROC ve EER hesaplar"""
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(model_path):
        print("[Uyarı] En iyi model dosyası henüz oluşmamış. AUC hesaplanamıyor.")
        return

    print("[Analiz] Model yükleniyor ve gelişmiş metrikler hesaplanıyor...")
    
    # Modeli Yükle
    model = EfficientNetRNN().to(device)
    checkpoint = torch.load(model_path)
    # Checkpoint yapısına göre state_dict'i al (bazen direkt model, bazen dict olur)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()

    # Validation Setini Yükle
    val_ds = DeepfakeDataset(mode='val')
    val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0)

    y_true = []
    y_scores = [] # Fake olma ihtimali (Probability)

    with torch.no_grad():
        for videos, labels in tqdm(val_loader, desc="Metrik Hesaplanıyor"):
            videos = videos.to(device)
            outputs = model(videos)
            # Softmax ile olasılığa çeviriyoruz. [Real_Prob, Fake_Prob]
            probs = torch.softmax(outputs, dim=1)
            
            # Sadece 'Fake' (1) sınıfının olasılığını alıyoruz
            fake_probs = probs[:, 1].cpu().numpy()
            
            y_true.extend(labels.numpy())
            y_scores.extend(fake_probs)

    # --- ROC ve AUC ---
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    roc_auc = auc(fpr, tpr)

    # --- EER (Equal Error Rate) ---
    eer = brentq(lambda x : 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    thresh = interp1d(fpr, thresholds)(eer)

    # ROC Grafiğini Çiz
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.plot(eer, 1-eer, marker='o', markersize=5, color="red") # EER noktası
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve (EER = {eer:.4f})')
    plt.legend(loc="lower right")
    plt.savefig(f"{save_dir}/roc_auc_curve.png")
    plt.close()

    print(f"---------------------------------------")
    print(f"📊 SONUÇ RAPORU")
    print(f"---------------------------------------")
    print(f"AUC (Area Under Curve): {roc_auc:.4f}")
    print(f"EER (Equal Error Rate): {eer:.4f}")
    print(f"---------------------------------------")
    print(f"[Grafik] ROC eğrisi '{save_dir}' klasörüne kaydedildi.")

if __name__ == "__main__":
    # 1. Basit Eğitim Grafikleri (History.csv'den)
    plot_training_history()
    
    # 2. Gelişmiş Metrikler (Modeli çalıştırarak)
    calculate_advanced_metrics()