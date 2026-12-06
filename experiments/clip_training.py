import argparse
import os
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import average_precision_score
from torch import nn
from torch.optim import AdamW

# =========================
# Load CSV (Update your path!)
# =========================
parser = argparse.ArgumentParser(description="Train the historical CLIP retrieval model.")
parser.add_argument("captions_csv", type=Path)
parser.add_argument("image_root", type=Path)
args = parser.parse_args()
df = pd.read_csv(args.captions_csv)
df["image_path"] = df["image_path"].map(lambda name: str(args.image_root / name))

# =========================
# CLIP Model Setup
# =========================
model_name = "openai/clip-vit-base-patch32"
processor = CLIPProcessor.from_pretrained(model_name)

# =========================
# Image Preprocessing
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# =========================
# Dataset Class
# =========================
class CLIPDataset(Dataset):
    def __init__(self, dataframe, processor, transform=None):
        self.df = dataframe
        self.processor = processor
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row['image_path']
        caption = row['description']
        label_id = int(row['id'])

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        prompt = f"A photo of a person. {caption}"
        text_input = self.processor(
            text=prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=77
        )

        return image, text_input, label_id

# =========================
# Collate Function
# =========================
def collate_fn(batch):
    images, texts, labels = zip(*batch)
    images = torch.stack(images)
    input_ids = torch.cat([t['input_ids'] for t in texts], dim=0)
    attention_mask = torch.cat([t['attention_mask'] for t in texts], dim=0)
    labels = torch.tensor(labels)
    return images, {'input_ids': input_ids, 'attention_mask': attention_mask}, labels

# =========================
# DataLoader
# =========================
dataset = CLIPDataset(df, processor, transform)
loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

# =========================
# Model with Projection Head
# =========================
class CLIPRetrievalModel(nn.Module):
    def __init__(self, clip_model_name="openai/clip-vit-base-patch32", embed_dim=512):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(clip_model_name)
        self.proj_image = nn.Linear(self.clip.config.projection_dim, embed_dim)
        self.proj_text = nn.Linear(self.clip.config.projection_dim, embed_dim)

    def forward(self, input_ids, attention_mask, pixel_values):
        outputs = self.clip(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values)
        img_embed = F.normalize(self.proj_image(outputs.image_embeds), p=2, dim=1)
        txt_embed = F.normalize(self.proj_text(outputs.text_embeds), p=2, dim=1)
        return img_embed, txt_embed

# =========================
# Training Loop
# =========================
model = CLIPRetrievalModel().cuda()
optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1):
    model.train()
    total_loss = 0
    for images, text_inputs, labels in tqdm(loader, desc=f"Training Epoch {epoch+1}"):
        input_ids = text_inputs['input_ids'].cuda()
        attention_mask = text_inputs['attention_mask'].cuda()
        images = images.cuda()

        img_embed, txt_embed = model(input_ids, attention_mask, images)

        logits_per_image = img_embed @ txt_embed.T
        logits_per_text = txt_embed @ img_embed.T
        ground_truth = torch.arange(len(images)).cuda()

        loss_img = loss_fn(logits_per_image, ground_truth)
        loss_txt = loss_fn(logits_per_text, ground_truth)
        loss = (loss_img + loss_txt) / 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(loader):.4f}")

# =========================
# Save Fine-Tuned Model
# =========================
torch.save(model.state_dict(), "clip_finetuned.pt")

# =========================
# Evaluation Functions
# =========================
def recall_at_k(similarity_matrix, labels, k):
    correct = 0
    sorted_indices = np.argsort(similarity_matrix, axis=1)[:, ::-1]
    for i in range(len(labels)):
        if labels[i] in labels[sorted_indices[i, :k]]:
            correct += 1
    return correct / len(labels)

def compute_mAP(similarity_matrix, labels):
    aps = []
    sorted_indices = np.argsort(similarity_matrix, axis=1)[:, ::-1]
    for i in range(len(labels)):
        y_true = (labels == labels[i]).astype(int)
        y_score = similarity_matrix[i]
        aps.append(average_precision_score(y_true, y_score))
    return np.mean(aps)

# =========================
# Inference and Evaluation
# =========================
model.eval()
image_embeds = []
text_embeds = []
label_ids = []

with torch.no_grad():
    for images, text_inputs, labels in tqdm(loader, desc="Evaluating"):
        input_ids = text_inputs['input_ids'].cuda()
        attention_mask = text_inputs['attention_mask'].cuda()
        images = images.cuda()

        img_embed, txt_embed = model(input_ids, attention_mask, images)

        image_embeds.append(img_embed.cpu())
        text_embeds.append(txt_embed.cpu())
        label_ids.append(labels)

image_embeds = torch.cat(image_embeds).numpy()
text_embeds = torch.cat(text_embeds).numpy()
labels = torch.cat(label_ids).numpy()

# Handle multiple captions per image (optional simplification)
unique_images = {}
for idx, label in enumerate(labels):
    if label not in unique_images:
        unique_images[label] = image_embeds[idx]
image_embeds = np.array([unique_images[label] for label in labels])

similarity = np.dot(text_embeds, image_embeds.T)

print(f"Recall@1 : {recall_at_k(similarity, labels, 1):.4f}")
print(f"Recall@5 : {recall_at_k(similarity, labels, 5):.4f}")
print(f"Recall@10: {recall_at_k(similarity, labels, 10):.4f}")
print(f"mAP      : {compute_mAP(similarity, labels):.4f}")
