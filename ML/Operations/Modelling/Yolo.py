import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
import sys
import os
from ..Augmentation.augment import FlyAugment
from ..Augmentation.xmlclassification import VOCDataset

IMG_DIR = "ML/dataset/EMD/EMDS7"
XML_DIR = "ML/dataset/EMD/EMDS7xml"
SAVE_PATH = "mobilenet_emds7.pth"

print("=== DEBUGGING PATHS ===")
print(f"Current working directory: {os.getcwd()}")
print(f"IMG_DIR path: {os.path.abspath(IMG_DIR)}")
print(f"XML_DIR path: {os.path.abspath(XML_DIR)}")

print(f"IMG_DIR exists: {os.path.exists(IMG_DIR)}")
print(f"XML_DIR exists: {os.path.exists(XML_DIR)}")

if os.path.exists(IMG_DIR):
    img_files = os.listdir(IMG_DIR)
    print(f"Image files found: {len(img_files)}")
    print(f"First 5 image files: {img_files[:5]}")
else:
    print("IMG_DIR does not exist!")

if os.path.exists(XML_DIR):
    xml_files = os.listdir(XML_DIR)
    print(f"XML files found: {len(xml_files)}")
    print(f"First 5 XML files: {xml_files[:5]}")
else:
    print("XML_DIR does not exist!")

print("========================")

train_transform = transforms.Compose([
    FlyAugment(p=0.5),                  
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Create dataset
print("Creating dataset...")
train_dataset = VOCDataset(img_dir=IMG_DIR, xml_dir=XML_DIR, transform=train_transform)

print(f"Dataset length: {len(train_dataset)}")
if hasattr(train_dataset, 'class_to_idx'):
    print("Class Mapping:", train_dataset.class_to_idx)

if len(train_dataset) == 0:
    print("ERROR: Dataset is empty! Check your paths and file matching logic.")
    exit(1)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

num_classes = len(train_dataset.class_to_idx)
print(f"Found {len(train_dataset)} samples across {num_classes} classes.")

mobilenet = models.mobilenet_v2(weights=None)
mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mobilenet.parameters(), lr=1e-4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mobilenet.to(device)

EPOCHS = 10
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