import csv
import torch
import random
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from datetime import datetime
from models.cnn import SimpleCNN
from models.mlp import BaseLineMLP
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms.functional import to_pil_image


# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

USE_CNN = True

# Extract custom data
image_dir = Path("D:/test_data")
image_paths = list(image_dir.glob("*"))

# MNIST constants
input_dim = 28 * 28
num_classes = 10
batch_size = 64

# Dataset
transform = transforms.Compose([
    transforms.ToTensor()
])

# Transform custom data
inference_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

# Prepare training data
train_dataset = datasets.MNIST(
    root="D:/datasets",
    train=True,
    download=True,
    transform=transform
)

#prepare testing data
test_dataset = datasets.MNIST(
    root="D:/datasets",
    train=False,
    download=True,
    transform=transform
)

trainer_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


if USE_CNN:
    model = SimpleCNN(num_classes=num_classes).to(device)
    model_name = "SimpleCNN"
    hidden_dim = 0
else:
    model = BaseLineMLP(input_dim=input_dim,
                        hidden_dim=128,
                        num_classes=num_classes
                    ).to(device)
    model_name = "BaselineMLP"
    hidden_dim = 128



# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)



def evaluate_accuracy(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(x_batch)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == y_batch).sum().item()
            total += y_batch.size(0)

    accuracy = correct / total
    return accuracy



def log_training(model_name, hidden_dim, batch_size, num_epochs, test_accuracy, training_accuracy):
    log_path = Path("experiments.csv")
    file_exists = log_path.exists()

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)

        # Write headers only once
        if not file_exists:
            writer.writerow([
                "timestamp",
                "model",
                "hidden_dim",
                "learning_rate",
                "batch_size",
                "epochs",
                "test_accuracy",
                "training_accuracy"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            model_name,
            hidden_dim,
            1e-3,
            batch_size,
            num_epochs,
            f"{test_accuracy * 100:.2f}",
            f"{training_accuracy * 100:.2f}"
        ])



# Training loop
def train_one_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0.0

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Evaluate loss and accuracy per training epoch
    test_accuracy = evaluate_accuracy(model, test_loader, device)
    training_accuracy = evaluate_accuracy(model, trainer_loader, device)
    lost_per_epoch = total_loss / len(dataloader)

    return lost_per_epoch, test_accuracy, training_accuracy


# Run training
num_epochs = 10
final_accuracy = 0.0
for epoch in range(num_epochs):
    loss, test_accuracy, train_accuracy = train_one_epoch(model, trainer_loader, optimizer, criterion)
    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {loss:4f} - Training Accuracy: {train_accuracy * 100:.2f}% - Test Accuracy:  {test_accuracy * 100:.2f}%")
    f_test_accuracy = test_accuracy
    f_training_acc = train_accuracy


log_training(model_name, hidden_dim, batch_size, num_epochs, f_test_accuracy, f_training_acc)

# evaluating data
print("\n=== Interactive MNIST Classification ===")
print("Press ENTER to classify a new image")
print("Type 'x' and press ENTER to exit")

model.eval()

# Interactive inference loop
while True:
    user_input = input("\nNext image? ")
    if user_input.lower() == 'x':
        print("Exiting training model.")
        break

    image_path = random.choice(image_paths)
    image = Image.open(image_path)

    image_tensor = inference_transform(image).to(device)

    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0))
        prediction = output.argmax(dim=1).item()

    # Display image selected from dataset.
    plt.imshow(image_tensor.cpu().squeeze(0), cmap="gray")
    plt.title(f"True label: {image_path} | Predicted: {prediction}")
    plt.axis("off")
    plt.show()
    plt.close()
