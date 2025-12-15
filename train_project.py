import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
import time
import copy
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = '../data'  # Point this to your unzipped folder
BATCH_SIZE = 64      # M4 can handle this easily
EPOCHS = 10          # Enough for this dataset
LEARNING_RATE = 0.001

# MODE SELECTION: Change this to 'custom' or 'resnet'
# Run once with 'custom', save the results. Run again with 'resnet'.
MODEL_TYPE = 'resnet' 
# ==========================================

def get_device():
    """Auto-select the fastest available device for Mac/PC"""
    if torch.backends.mps.is_available():
        print("✅ Using Apple Metal Performance Shaders (MPS)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("✅ Using CUDA GPU")
        return torch.device("cuda")
    else:
        print("⚠️ Using CPU (This might be slow)")
        return torch.device("cpu")

def load_data(data_dir):
    """Loads data and splits into Train (80%) and Val (20%)"""
    # Standardize images for ResNet (224x224)
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(data_dir, transform=data_transforms)
    class_names = full_dataset.classes
    print(f"📂 Found {len(class_names)} classes: {class_names}")

    # 80/20 Split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, class_names

def build_model(model_type, num_classes):
    """Factory to build either a basic student model or a pro model"""
    if model_type == 'resnet':
        print("🏗️ Building ResNet18 (Transfer Learning)...")
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # Freeze early layers (optional, but good for speed)
        # for param in model.parameters():
        #     param.requires_grad = False
        
        # Replace the final layer for our number of classes
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        
    else:
        print("🏗️ Building Custom Simple CNN...")
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 112
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 56
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 28
            
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )
    return model

def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10):
    since = time.time()
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # Forward
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.float() / len(dataloader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    return model, history

def evaluate_and_plot(model, val_loader, class_names, device, history, model_type):
    """Generates the Confusion Matrix and Loss Plots for the Report"""
    
    # 1. Plot Training History
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title(f'{model_type} Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title(f'{model_type} Loss')
    plt.legend()
    plt.savefig(f'{model_type}_training_curves.png')
    print(f"📊 Saved {model_type}_training_curves.png")

    # 2. Confusion Matrix
    y_pred = []
    y_true = []
    
    model.eval()
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'{model_type} Confusion Matrix')
    plt.savefig(f'{model_type}_confusion_matrix.png')
    print(f"📊 Saved {model_type}_confusion_matrix.png")

if __name__ == '__main__':
    # 1. Setup
    device = get_device()
    train_loader, val_loader, class_names = load_data(DATA_DIR)
    num_classes = len(class_names)
    
    # 2. Build
    model = build_model(MODEL_TYPE, num_classes)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 3. Train
    model, history = train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=EPOCHS)
    
    # 4. Results
    evaluate_and_plot(model, val_loader, class_names, device, history, MODEL_TYPE)
    
    # Save the model
    torch.save(model.state_dict(), f'{MODEL_TYPE}_model.pth')
    print("✅ Done.")