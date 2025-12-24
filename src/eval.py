import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

from src.dataset import DeepfakeDataset
from src.models.efficientnet_rnn import EfficientNetRNN
from src.utils.utils import load_config

def evaluate(model_path='outputs/models/best_efficientnet_rnn.pth'):
    # Config ve Cihaz
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- TEST MODU: {device} ---")

    # Test Veri Seti (Dataset.py içinde 'test' modunu tanımlamıştık)
    test_ds = DeepfakeDataset(mode='test')
    test_loader = DataLoader(test_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0)

    # Modeli Yükle
    model = EfficientNetRNN().to(device)
    
    # Eğitilmiş ağırlıkları yükle
    try:
        model.load_state_dict(torch.load(model_path))
        print(f"Model yüklendi: {model_path}")
    except FileNotFoundError:
        print("HATA: Eğitilmiş model dosyası bulunamadı! Önce eğitim yapmalısın.")
        return

    model.eval()
    
    all_preds = []
    all_labels = []

    print("Değerlendirme başlıyor...")
    with torch.no_grad():
        for videos, labels in tqdm(test_loader):
            videos = videos.to(device)
            labels = labels.to(device)

            outputs = model(videos)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Raporlama
    print("\n--- SONUÇLAR ---")
    print(classification_report(all_labels, all_preds, target_names=['Real', 'Fake']))
    
    print("\nKarışıklık Matrisi (Confusion Matrix):")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

if __name__ == "__main__":
    evaluate()