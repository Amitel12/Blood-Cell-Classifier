import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models  # <-- Notice 'models' was added here
from torch.utils.data import DataLoader

# 1. Prepare the Data
train_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor(),
])

test_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# Load the datasets based on your folder structure using the separate transforms
train_dataset = datasets.ImageFolder(root='dataset/train', transform=train_transforms)
test_dataset = datasets.ImageFolder(root='dataset/test', transform=test_transforms)

# Create loaders to feed the data in batches of 16
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 2. Define the Neural Network (Using Transfer Learning with ResNet18)
print("Downloading ResNet18 brain...")

# Load the massive pre-trained model
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Find out how many connections go into its final layer
num_features = model.fc.in_features

# Replace the final layer to predict exactly 2 classes (abnormal vs healthy)
model.fc = nn.Linear(num_features, 2)

# 3. Setup Training
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. The Training Loop
epochs = 15
print("Starting training...")

for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch {epoch + 1} finished! Average Loss: {running_loss / len(train_loader):.4f}")

print("Training complete! Your AI is now trained.")

# 5. The Final Exam (Testing the Model)
print("\nGrading the AI on the unseen test images...")
model.eval()

correct_predictions = 0
total_images = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = outputs.max(1)
        total_images += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

accuracy = correct_predictions / total_images * 100
print(f"Final Score: The AI is {accuracy:.2f}% accurate!")

# 6. Save the AI's Brain
print("\nSaving the trained model...")
torch.save(model.state_dict(), 'cell_model.pth')
print("Model saved to cell_model.pth!")