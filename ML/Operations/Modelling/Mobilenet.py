import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# -----------------------------
# 1. Custom Dataset
# -----------------------------
class EMDS7Dataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_paths = glob.glob(os.path.join(img_dir, "*.png"))
        self.transform = transform

        # Extract unique class IDs from filenames (e.g., G001 → 0)
        self.class_ids = sorted({p.split("-")[1] for p in self.img_paths})
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_ids)}

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert("RGB")

        # Extract label from filename
        class_code = img_path.split("-")[1]   # e.g. "G001"
        label = self.class_to_idx[class_code]

        if self.transform:
            img = self.transform(img)

        return img, label

# -----------------------------
# 2. Data Transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# 3. Dataset & DataLoader
# -----------------------------
img_dir = "../../dataset/EMD/EMDS7"
dataset = EMDS7Dataset(img_dir, transform=transform)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

num_classes = len(dataset.class_ids)
print(f"Found {len(dataset)} images across {num_classes} classes.")

# -----------------------------
# 4. Define MobileNet
# -----------------------------
mobilenet = models.mobilenet_v2(weights=None)
mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mobilenet.parameters(), lr=1e-4)

# -----------------------------
# 5. Training Loop
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mobilenet.to(device)

epochs = 5
mobilenet.train()

for epoch in range(epochs):
    running_loss = 0.0
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = mobilenet(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(dataloader):.4f}")

# -----------------------------
# 6. Save Model
# -----------------------------
save_path = "mobilenet_emds7.pth"
torch.save(mobilenet.state_dict(), save_path)
print(f"Model saved at {save_path}")
