import torch
from torch.utils.data import Dataset
import lmdb
import pickle
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
from src.utils.utils import load_config

class DeepfakeDataset(Dataset):
    def __init__(self, mode='train', config_path='config/base.yaml'):
        self.config = load_config(config_path)
        self.mode = mode
        self.lmdb_path = 'data/lmdb' # Standart yol
        
        # Metadata'yı yükle
        with open('data/metadata.json', 'r') as f:
            meta = json.load(f)
            self.samples = meta['videos'][mode] # 'train', 'val', veya 'test' listesi

        # LMDB Bağlantısı (Init sırasında açmıyoruz, worker'lar için getitem'da açacağız veya global tutacağız)
        self.env = None
        
        # Etiket Haritası (Metadata'da 'real' ve 'fake' string olarak geliyor)
        self.label_map = {'real': 0, 'fake': 1}

        # Augmentation Pipeline (Base.yaml kurallarına göre)
        # YAML'daki ayarları okuyoruz
        img_size = self.config['data']['image_size']
        
        if mode == 'train':
            # YAML'da belirtilen augmentasyonlar
            aug_config = self.config['training']['augmentation_pipeline']
            transforms_list = [
                A.Resize(height=img_size, width=img_size),
                A.HorizontalFlip(p=aug_config.get('RandomHorizontalFlip', 0.5)),
                A.ColorJitter(
                    brightness=aug_config['ColorJitter']['brightness'],
                    contrast=aug_config['ColorJitter']['contrast'],
                    saturation=aug_config['ColorJitter']['saturation'],
                    hue=aug_config['ColorJitter']['hue'],
                    p=0.5
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ]
            self.transforms = A.Compose(transforms_list)
        else:
            # Val/Test için sadece Resize ve Normalize
            self.transforms = A.Compose([
                A.Resize(height=img_size, width=img_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def _init_db(self):
        self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self.env is None:
            self._init_db()

        # Hata durumunda sonsuz döngüye girmemek için maksimum deneme sayısı
        retries = 0
        max_retries = 10
        
        while retries < max_retries:
            try:
                item = self.samples[index]
                video_id = item['id']
                label_str = item['label']
                target = self.label_map[label_str]

                # LMDB'den veriyi çek
                with self.env.begin(write=False) as txn:
                    byteflow = txn.get(video_id.encode('ascii'))
                    
                if byteflow is None:
                    # Hata fırlatmak yerine logla ve bir sonraki index'i dene
                    # print(f"[UYARI] Video ID {video_id} LMDB içinde yok! Atlanıyor...")
                    index = (index + 1) % len(self.samples)
                    retries += 1
                    continue

                # Pickle load
                unpacked = pickle.loads(byteflow)
                frames = unpacked['frames']
                
                # Kare Sayısını Eşitleme
                frames = self.sample_frames(frames)

                # Tensor Oluşturma
                final_frames = []
                for frame in frames:
                    augmented = self.transforms(image=frame)
                    final_frames.append(augmented['image'])
                    
                video_tensor = torch.stack(final_frames)
                
                return video_tensor, torch.tensor(target, dtype=torch.long)
            
            except Exception as e:
                # Beklenmedik bir hata olursa da atla
                print(f"[HATA] İndex {index} işlenirken sorun: {e}. Sonrakine geçiliyor.")
                index = (index + 1) % len(self.samples)
                retries += 1
        
        # Eğer 10 kere üst üste hata alırsak (çok kötü durum), boş veri döndür (Crash olmasın diye)
        print("[KRİTİK] 10 kez denendi ama veri okunamadı. Boş tensor döndürülüyor.")
        return torch.zeros((self.config['data']['frames_per_video'], 3, 224, 224)), torch.tensor(0, dtype=torch.long)

    def sample_frames(self, frames):
        target_count = self.config['data']['frames_per_video']
        total_frames = len(frames)
        
        if total_frames == 0:
             # Boş video gelirse siyah kareler üret (Error handling)
             return [np.zeros((224,224,3), dtype=np.uint8)] * target_count
             
        if total_frames >= target_count:
            # Eşit aralıklarla seç
            indices = np.linspace(0, total_frames-1, target_count, dtype=int)
            return [frames[i] for i in indices]
        else:
            # Kare yetersizse son kareyi kopyalayarak tamamla (Padding)
            diff = target_count - total_frames
            padding = [frames[-1]] * diff
            return list(frames) + padding