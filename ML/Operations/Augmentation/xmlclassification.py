import os
import torch
from torch.utils.data import Dataset
import xml.etree.ElementTree as ET
from PIL import Image
import glob

class VOCDataset(Dataset):
    def __init__(self, img_dir, xml_dir, transform=None):
        self.img_dir = img_dir
        self.xml_dir = xml_dir
        self.transform = transform
        
        # Get all XML files
        xml_files = []
        if os.path.exists(xml_dir):
            xml_files = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]
        
        # Find matching image-XML pairs
        self.samples = []
        self.classes = set()
        
        print(f"Looking for XML files in: {xml_dir}")
        print(f"Found {len(xml_files)} XML files")
        
        # Image extensions to look for
        img_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        
        for xml_file in xml_files:
            xml_path = os.path.join(xml_dir, xml_file)
            
            # Find corresponding image file
            base_name = os.path.splitext(xml_file)[0]
            img_path = None
            
            for ext in img_extensions:
                potential_img_path = os.path.join(img_dir, base_name + ext)
                if os.path.exists(potential_img_path):
                    img_path = potential_img_path
                    break
            
            if img_path is None:
                print(f"Warning: No matching image found for {xml_file}")
                continue
                
            # Parse XML to get class label
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                
                # Look for object tags (VOC format)
                objects = root.findall('object')
                if objects:
                    # Use the first object's class name
                    class_name = objects[0].find('name').text
                    self.classes.add(class_name)
                    self.samples.append((img_path, class_name))
                else:
                    print(f"Warning: No objects found in {xml_file}")
                    
            except Exception as e:
                print(f"Error parsing {xml_file}: {e}")
                continue
        
        # Create class to index mapping
        self.classes = sorted(list(self.classes))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        print(f"Found {len(self.samples)} valid image-XML pairs")
        print(f"Classes found: {self.classes}")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, class_name = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Get class index
        label = self.class_to_idx[class_name]
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label