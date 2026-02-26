import torch
from PIL import Image
import open_clip

# Load BioCLIP model and preprocessing
model, _, preprocess_val = open_clip.create_model_and_transforms(
    "hf-hub:imageomics/bioclip"
)
tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
model.eval()

# Load the image
image_path = "dataset/EMD/EMDS7/EMDS7-G001-001-0400.png"  # update path if needed
image = preprocess_val(Image.open(image_path)).unsqueeze(0)

# Candidate organism classes
organisms = [
    "Oscillatoria",
    "Ankistrodesmus",
    "Microcystis",
    "Gomphonema",
    "Sphaerocystis",
    "Cosmarium",
    "Cocconeis",
    "Tribonema",
    "Chlorella",
    "Tetraedron",
    "Ankistrodesmus",
    "Brachionus",
    "Chaenea",
    "Pediastrum",
    "Spirulina",
    "Actinastrum",
    "Navicula",
    "Scenedesmus",
    "Golenkinia",
    "Pinnularia",
    "Staurastrum",
    "Phormidium",
    "Fragilaria",
    "Anabaenopsis",
    "Coelosphaerium",
    "Crucigenia",
    "Achnanthes",
    "Synedra",
    "Ceratium",
    "Pompholyx",
    "Merismopedia",
    "Spirogyra",
    "Coelastrum",
    "Raphidiopsis",
    "Gomphosphaeria",
    "Euglena",
    "Euchlanis",
    "Keratella",
    "diversicornis",
    "Surirella",
    "Characium",
    "unknown"
]

# Create prompts automatically
prompts = [f"a microscopic image of a {o}" for o in organisms]
text = tokenizer(prompts)

# Compute similarity
with torch.no_grad():
    img_feat = model.encode_image(image)
    txt_feat = model.encode_text(text)
    img_feat /= img_feat.norm(dim=-1, keepdim=True)
    txt_feat /= txt_feat.norm(dim=-1, keepdim=True)
    similarity = (100.0 * img_feat @ txt_feat.T).softmax(dim=-1)

# Predict the organism with highest probability
best_idx = similarity[0].argmax().item()
predicted_organism = organisms[best_idx]

# Output only the predicted organism name
print(predicted_organism)
