import os, glob, json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import xml.etree.ElementTree as ET
import torchvision.transforms as T

import segmentation_models_pytorch as smp
import pretrained_microscopy_models as pmm
import torch.utils.model_zoo as model_zoo

from skimage import measure, morphology
from skimage.segmentation import watershed
from scipy import ndimage as ndi

class VOCDataset(Dataset):
    def __init__(self, img_dir, xml_dir, transform=None, mask_size=(224, 224)):
        self.img_dir = img_dir
        self.xml_dir = xml_dir
        self.files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        self.transform = transform
        self.mask_size = mask_size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        filename = os.path.basename(img_path)
        xml_path = os.path.join(self.xml_dir, filename.replace(".png", ".xml"))

        # Load image
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        mask = np.zeros((h, w), dtype=np.uint8)
        if os.path.exists(xml_path):
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for obj in root.findall("object"):
                bbox = obj.find("bndbox")
                xmin = int(bbox.find("xmin").text)
                ymin = int(bbox.find("ymin").text)
                xmax = int(bbox.find("xmax").text)
                ymax = int(bbox.find("ymax").text)
                mask[ymin:ymax, xmin:xmax] = 1 

        if self.transform:
            img = self.transform(img)
            mask = Image.fromarray(mask*255)
            mask = self.transform(mask)

        mask = (mask > 0).float()  

        return img, mask

def get_dataloader(img_dir, xml_dir, batch_size=4):
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor()
    ])
    dataset = VOCDataset(img_dir, xml_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader

def get_model(num_classes=1):
    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
    )
    url = pmm.util.get_pretrained_microscopynet_url("resnet50", "micronet")
    state_dict = model_zoo.load_url(url)
    model.encoder.load_state_dict(state_dict, strict=False)
    return model

def analyze_mask(mask):
    if mask.ndim == 3:  
        mask = mask[0]  

    results = []
    labeled = measure.label(mask > 0.5)
    props = measure.regionprops(labeled)

    for p in props:
        results.append({
            "id": p.label,
            "area": p.area,
            "perimeter": float(p.perimeter),
            "equivalent_diameter": float(p.equivalent_diameter),
            "centroid": p.centroid
        })

    distance = ndi.distance_transform_edt(mask)
    local_maxi = morphology.local_maxima(distance)
    markers = measure.label(local_maxi)
    labels_ws = watershed(-distance, markers, mask=mask)

    return json.dumps(results), labels_ws


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img_dir = "../../dataset/EMD/EMDS7"
    xml_dir = "../../dataset/EMD/EMDS7xml"
    loader = get_dataloader(img_dir, xml_dir, batch_size=2)

    model = get_model(num_classes=1).to(device)
    criterion = smp.losses.DiceLoss(mode="binary")
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = criterion(preds, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print("Loss:", loss.item())
        break

    model.eval()
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            preds = model(imgs)
            preds = torch.sigmoid(preds) > 0.5
            preds = preds.squeeze().cpu().numpy()

            morph, separated = analyze_mask(preds)
            print("Morphological features:", morph)
            break