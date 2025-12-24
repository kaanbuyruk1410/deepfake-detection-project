import torch
import numpy as np
import random
import yaml

def load_config(config_path="config/base.yaml"):
    """Config dosyasını yükler"""
    # encoding='utf-8' parametresini ekledik, Windows hatası düzelecek
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def seed_everything(seed):
    """Tüm rastgelelik kaynaklarını sabitler"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Sistem] Seed {seed} olarak sabitlendi.")