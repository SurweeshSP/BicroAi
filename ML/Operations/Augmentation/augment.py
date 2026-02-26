import os, glob, random
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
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

class PNGDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        exts = ["*.png", "*.PNG", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG"]
        self.files = []
        for ext in exts:
            self.files.extend(glob.glob(os.path.join(root_dir, ext)))

        print(f"Looking in: {root_dir}")
        print(f"Found {len(self.files)} image files")

        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 0  


def get_dataloader(dataset_path="../../dataset/EMD/EMDS7", batch_size=16):
    transform = transforms.Compose([
        FlyAugment(p=0.5),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = PNGDataset(dataset_path, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader


if __name__ == "__main__":
    loader = get_dataloader()
    for imgs, labels in loader:
        print("Batch image shape:", imgs.shape)
        print("Batch labels:", labels)
        break
