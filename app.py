import gradio as gr
import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os

# --- 1. MODEL MİMARİSİ ---
class EfficientNetRNN(nn.Module):
    def __init__(self, num_classes=2, hidden_dim=128, num_layers=1):
        super(EfficientNetRNN, self).__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
        self.lstm = nn.LSTM(input_size=self.backbone.num_features, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        if x.dim() == 4: x = x.unsqueeze(1)
        b, t, c, h, w = x.size()
        x = x.view(b * t, c, h, w)
        features = self.backbone(x)
        features = features.view(b, t, -1)
        out, (hn, cn) = self.lstm(features)
        last_hidden = out[:, -1, :]
        logits = self.classifier(last_hidden)
        return logits

# --- 2. AYARLAR ve YÜKLEME ---
DEVICE = torch.device("cpu")
MODEL_PATH = "best_efficientnet_rnn.pth"

def load_model():
    model = EfficientNetRNN(num_classes=2).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print("✅ Model Başarıyla Yüklendi.")
        except Exception as e:
            print(f"⚠️ Model yüklenirken hata oluştu: {e}")
    else:
        print("⚠️ Model dosyası bulunamadı!")
    model.eval()
    return model

model = load_model()

# --- 3. YARDIMCI FONKSİYONLAR ---
def crop_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        p = 20
        x, y = max(0, x-p), max(0, y-p)
        w, h = w + 2*p, h + 2*p
        h_img, w_img, _ = image.shape
        w = min(w, w_img - x)
        h = min(h, h_img - y)
        return image[y:y+h, x:x+w]
    return image

def generate_heatmap(model, frame_tensor, original_image):
    with torch.no_grad():
        features = model.backbone.forward_features(frame_tensor)
    heatmap = torch.mean(features, dim=1).squeeze().cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1
    
    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    superimposed = heatmap * 0.4 + original_image * 0.6
    return np.uint8(superimposed)

# --- 4. TAHMİN MOTORU ---
def predict_video(video_path):
    if video_path is None: return "Lütfen Video Yükleyin", None, None
    
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    
    if not frames: return "Video Okunamadı", None, None

    indices = np.linspace(0, len(frames)-1, 8, dtype=int)
    selected_frames = [frames[i] for i in indices]

    # SADECE RESIZE (Normalize Yok)
    transform = A.Compose([
        A.Resize(height=224, width=224),
        ToTensorV2()
    ])
    
    processed_frames = []
    display_face = None
    
    for i, frame in enumerate(selected_frames):
        face = crop_face(frame)
        if i == len(selected_frames) // 2:
            display_face = face
            
        aug = transform(image=face)['image']
        
        # --- İŞTE ÇÖZÜM BURADA ---
        # Resmi Ondalıklı Sayıya (Float) çevirip 0-1 arasına sıkıştırıyoruz.
        # Bu işlem Normalizasyon kadar agresif değildir, resmi bozmaz ama formatı düzeltir.
        aug = aug.float() / 255.0
        
        processed_frames.append(aug)

    inp = torch.stack(processed_frames).unsqueeze(0).to(DEVICE)
    
    print("\n--- ANALİZ ---")
    with torch.no_grad():
        out = model(inp)
        probs = torch.softmax(out, dim=1)
        p0 = float(probs[0][0])
        p1 = float(probs[0][1])
        print(f"📊 SKORLAR -> Real(0): {p0:.4f} | Fake(1): {p1:.4f}")

    # Karar Mekanizması
    if p1 > p0:
        label = "🔴 SAHTE (FAKE)"
        conf = p1
    else:
        label = "🟢 GERÇEK (REAL)"
        conf = p0

    # Heatmap Hazırlığı (Orta kare için de float dönüşümü lazım)
    mid_tensor = transform(image=display_face)['image'].float() / 255.0
    mid_tensor = mid_tensor.unsqueeze(0).to(DEVICE)
    heatmap_img = generate_heatmap(model, mid_tensor, display_face)

    return {label: conf, "Diğer": 1-conf}, display_face, heatmap_img

# --- 5. ARAYÜZ ---
with gr.Blocks(title="Deepfake Dedektörü", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🕵️‍♂️ Deepfake Tespit Sistemi
    ### 🎓 EfficientNet + RNN Mimarisi
    Bu proje, videolardaki yüzleri analiz ederek sahte (Deepfake) içerikleri tespit eder.
    """)
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Analiz Edilecek Video")
            analyze_btn = gr.Button("🚀 Analizi Başlat", variant="primary", size="lg")
        
        with gr.Column():
            result_label = gr.Label(label="Sonuç & Güven Skoru", num_top_classes=2)
            with gr.Row():
                face_out = gr.Image(label="Tespit Edilen Yüz")
                heat_out = gr.Image(label="Yapay Zeka Odağı (XAI)")
            gr.Markdown("*Isı haritası (Heatmap), modelin nereye odaklandığını gösterir.*")

    analyze_btn.click(predict_video, inputs=video_input, outputs=[result_label, face_out, heat_out])

if __name__ == "__main__":
    demo.launch()