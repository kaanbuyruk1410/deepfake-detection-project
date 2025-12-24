import torch
import torch.nn as nn
import timm

class EfficientNetRNN(nn.Module):
    def __init__(self, num_classes=2, hidden_dim=128, num_layers=1):
        super(EfficientNetRNN, self).__init__()
        
        # EfficientNet-B0 (Pretrained)
        # classifier'ı kaldırıyoruz (num_classes=0)
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        
        # EfficientNet-B0 çıktı boyutu (genelde 1280)
        feature_dim = self.backbone.num_features
        
        # RNN (LSTM) Katmanı
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Sınıflandırıcı
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x shape: (Batch, Frames, Channels, Height, Width)
        b, t, c, h, w = x.size()
        
        # CNN her kareyi ayrı ayrı işler, bu yüzden Batch ve Time boyutlarını birleştiriyoruz
        # (Batch * Frames, C, H, W)
        x = x.view(b * t, c, h, w)
        
        # Feature Extraction
        features = self.backbone(x) # (B*T, 1280)
        
        # LSTM için boyutları geri ayır: (Batch, Frames, 1280)
        features = features.view(b, t, -1)
        
        # LSTM'den geçir
        # out: (Batch, Frames, Hidden)
        # hn: (Num_Layers, Batch, Hidden) -> Son gizli durumu alacağız
        out, (hn, cn) = self.lstm(features)
        
        # Son zaman adımının çıktısını al (Many-to-One)
        last_hidden = out[:, -1, :]
        
        # Sınıflandırma
        logits = self.classifier(last_hidden)
        
        return logits