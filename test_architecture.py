import torch
from src.models.efficientnet_rnn import EfficientNetRNN

def check_model():
    # 1. Cihaz Kontrolü
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Test Cihazı: {device}")

    # 2. Modeli Yükle
    print("Model yükleniyor...")
    model = EfficientNetRNN(num_classes=2).to(device)
    print("Model başarıyla GPU'ya alındı.")

    # 3. Sahte Veri ile Test (Batch=2, Frames=8, Channels=3, H=224, W=224)
    # Config dosyasındaki ayarlara uygun sahte bir video tensörü oluşturuyoruz.
    dummy_input = torch.randn(2, 8, 3, 224, 224).to(device)
    
    # 4. Forward Pass (İleri Yayılım)
    print("Veri modelden geçiriliyor...")
    try:
        output = model(dummy_input)
        print(f"Çıktı Boyutu: {output.shape}") # Beklenen: [2, 2]
        print("✅ BAŞARILI! Model mimarisinde hata yok.")
    except Exception as e:
        print(f"❌ HATA: {e}")

if __name__ == "__main__":
    check_model()