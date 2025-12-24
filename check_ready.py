import os
import sys
import time

def print_status(step, msg, status):
    symbol = "✅" if status else "❌"
    print(f"[{step}] {msg.ljust(50)} {symbol}")
    if not status:
        print(f"   >>> KRİTİK HATA: Lütfen bu adımı düzeltin!")
        sys.exit(1)

print("\n===================================================")
print("   KAAN DEEPFAKE PROJESİ - UÇUŞ ÖNCESİ KONTROL   ")
print("===================================================\n")

# 1. Sanal Ortam Kontrolü
is_venv = sys.prefix != sys.base_prefix
print_status("1/6", "Sanal Ortam (venv) Aktif mi?", is_venv)

# 2. Dosya Yolları Kontrolü
files_to_check = [
    "config/base.yaml",
    "data/metadata.json",
    "src/train.py",
    "src/dataset.py",
    "src/models/efficientnet_rnn.py",
    "src/utils/utils.py",
    "auto_train.bat"
]

all_files_exist = True
for f in files_to_check:
    if not os.path.exists(f):
        print(f"   >>> EKSİK DOSYA: {f}")
        all_files_exist = False
print_status("2/6", "Tüm Proje Dosyaları Tamam mı?", all_files_exist)

# 3. Kütüphane Import Kontrolü (Dependency Check)
try:
    import torch
    import cv2
    import albumentations
    import lmdb
    import timm
    import pandas
    import sklearn
    import yaml
    import tqdm
    import numpy
    library_status = True
except ImportError as e:
    print(f"   >>> EKSİK KÜTÜPHANE: {e}")
    library_status = False
print_status("3/6", "Tüm Kütüphaneler Yüklü mü?", library_status)

# 4. GPU Kontrolü
gpu_status = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if gpu_status else "Yok"
print_status("4/6", f"GPU Algılandı mı? ({gpu_name})", gpu_status)

# 5. Config Dosyası Okuma Testi
try:
    from src.utils.utils import load_config
    config = load_config()
    config_status = 'training' in config and 'data' in config
except Exception as e:
    print(f"   >>> CONFIG HATASI: {e}")
    config_status = False
print_status("5/6", "Base.yaml Doğru Okunuyor mu?", config_status)

# 6. Model Yükleme Testi
try:
    from src.models.efficientnet_rnn import EfficientNetRNN
    model = EfficientNetRNN().to("cuda" if gpu_status else "cpu")
    dummy_input = torch.randn(2, 8, 3, 224, 224).to("cuda" if gpu_status else "cpu")
    _ = model(dummy_input)
    model_status = True
except Exception as e:
    print(f"   >>> MODEL HATASI: {e}")
    model_status = False
print_status("6/6", "EfficientNet+RNN Modeli Çalışıyor mu?", model_status)

print("\n===================================================")
print("   SONUÇ: HER ŞEY MÜKEMMEL! 🚀")
print("   Eksik Olan Tek Şey: 'data/lmdb/data.mdb'")
print("   Dosya geldiği an 'auto_train.bat'a tıklaman yeterli.")
print("===================================================")