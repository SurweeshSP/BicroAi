import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import models, transforms
import matplotlib.pyplot as plt
import numpy as np
import os

from ..Augmentation.augment import FlyAugment
from ..Augmentation.xmlclassification import VOCDataset


IMG_DIR = "ML/dataset/EMD/EMDS7"
XML_DIR = "ML/dataset/EMD/EMDS7xml"
SAVE_PATH = "mobilenet_emds7.pth"


train_transform = transforms.Compose([
    FlyAugment(p=0.5),                 
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

dataset = VOCDataset(img_dir=IMG_DIR, xml_dir=XML_DIR, transform=train_transform)
num_classes = len(dataset.class_to_idx)
print(f"Dataset size: {len(dataset)}, Classes: {num_classes}")

if len(dataset) == 0:
    raise ValueError("ERROR: Dataset is empty! Check XML/image paths.")

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

test_dataset.dataset.transform = test_transform

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

mobilenet = models.mobilenet_v2(weights=None)
mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mobilenet.parameters(), lr=1e-4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mobilenet.to(device)

EPOCHS = 5
mobilenet.train()
for epoch in range(EPOCHS):
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = mobilenet(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss/len(train_loader):.4f}")

torch.save(mobilenet.state_dict(), SAVE_PATH)
print(f"Model saved at {SAVE_PATH}")

mobilenet.eval()
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = mobilenet(imgs)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = correct / total
print(f"Test Accuracy: {accuracy:.4f}")

inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

classes = {v: k for k, v in dataset.class_to_idx.items()}

def imshow(img, title):
    img = inv_normalize(img)  # de-normalize
    npimg = img.numpy().transpose((1, 2, 0))
    plt.imshow(np.clip(npimg, 0, 1))
    plt.title(title)
    plt.axis("off")

os.makedirs("test_results", exist_ok=True)
dataiter = iter(test_loader)
images, labels = next(dataiter)
outputs = mobilenet(images.to(device))
_, preds = torch.max(outputs, 1)

for i in range(min(5, len(images))):
    plt.figure()
    imshow(images[i].cpu(), f"Pred: {classes[preds[i].item()]} | True: {classes[labels[i].item()]}")
    plt.savefig(f"test_results/sample_{i}.png")
    plt.close()

print("Saved sample predictions in test_results/")
