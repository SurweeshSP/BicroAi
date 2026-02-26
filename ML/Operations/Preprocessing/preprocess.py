import os, glob, random
from deeplake import Dataset
import torch
import pretrained_microscopy_models as pmm
import torch.utils.model_zoo as model_zoo
import PIL.Image as Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

class FlyAugment:
    def __init__(self, img):
        self.img = img
    def __call__(self,img):
        model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=False)
        url = pmm.util.get_pretrained_microscopynet_url('resnet50', 'micronet')
        model.load_state_dict(model_zoo.load_url(url))
        model.eval() 
        return model
    
class DataClass(Dataset):
    def __init__(self, root_dir, transform=None):
        exts = ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']
        self.files = []
        for ext in exts:
            self.files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))

        print(f"Looking in: {root_dir}")
        print(f"Found {len(self.files)} image files")

        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        img = Image.open(img_path).convert("RGB")
        label = os.path.basename(os.path.dirname(img_path))

        if self.transform:
            img = self.transform(img)

        return img, label

    
def get_dataloader(dataset_path="../../dataset/classify", batch_size=16):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = DataClass(dataset_path, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


if __name__ == "__main__":
    loader = get_dataloader()
    for imgs, labels in loader:
        print("Batch image shape:", imgs.shape)
        print("Batch labels:", labels)
        break