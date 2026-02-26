import os, random
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.transforms.functional as F


class FlyAugment:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img = F.rotate(img, random.choice([90, 180, 270]))
        if random.random() < self.p:
            img = F.hflip(img)
        if random.random() < self.p:
            img = F.vflip(img)
        if random.random() < self.p:
            img = F.adjust_brightness(img, random.choice([0.7, 1.3]))
        if random.random() < self.p:
            img = F.adjust_contrast(img, random.choice([0.7, 1.3]))
        if random.random() < self.p:
            img = F.gaussian_blur(img, kernel_size=random.choice([3, 5]))
        if random.random() < self.p:
            img_tensor = F.to_tensor(img)
            noise = torch.randn_like(img_tensor) * 0.05
            img_tensor = torch.clamp(img_tensor + noise, 0, 1)
            img = F.to_pil_image(img_tensor)
        return img

def get_dataloader(dataset_path="../../dataset/classify", batch_size=16):
    transform = transforms.Compose([
        FlyAugment(p=0.5),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return loader, dataset.classes  

if __name__ == "__main__":
    loader, classes = get_dataloader()
    print("Classes found:", classes)

    for imgs, labels in loader:
        print("Batch image shape:", imgs.shape)
        print("Batch labels:", labels)
        break
