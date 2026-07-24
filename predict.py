import os
import torch
import torch.nn as nn
from torchvision import transforms, models  # Added 'models' here
from PIL import Image

# 1. Load the exact model architecture blueprint (Upgraded to ResNet18!)
# Create a blank ResNet18 framework
model = models.resnet18(weights=None)

# Modify the final layer to match our 2 classes (Abnormal vs Healthy)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

# 2. Load your saved weights into this upgraded blueprint
model.load_state_dict(torch.load('cell_model.pth', weights_only=True))
model.eval()  # Set model to evaluation mode

# 3. Match the class labels to your folder names in dataset/train
# (PyTorch alphabetizes the folders, so abnormal is 0, healthy is 1)
class_names = ['abnormal', 'healthy']

# 4. Preprocessing transform for a single image
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# The Prediction Engine
def classify_single_cell(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            raw_output = model(img_tensor)
            probabilities = torch.nn.functional.softmax(raw_output[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)

        predicted_label = class_names[predicted_idx.item()]
        confidence_percent = confidence.item() * 100

        print(f"File: {image_path}")
        print(f"Prediction: {predicted_label.upper()} ({confidence_percent:.2f}% confidence)\n")
    except Exception as e:
        print(f"Could not process {image_path}: {e}")

# 5. Automated Folder Scanning
test_folder = ('Samples')

print(f"Scanning the '{test_folder}' folder and all subfolders for images...\n")

# os.walk automatically hunts through the main folder AND any folders inside it
for dirpath, dirnames, filenames in os.walk(test_folder):
    for filename in filenames:
        # Make sure it only tries to predict image files
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            full_path = os.path.join(dirpath, filename)
            classify_single_cell(full_path)