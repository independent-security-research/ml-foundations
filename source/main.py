import torch
import random
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms.functional import to_pil_image


# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MNIST constants
input_dim = 28 * 28
num_classes = 10
batch_size = 64

# Dataset
transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = datasets.MNIST(
    root="D:/datasets",
    train=True,
    download=True,
    transform=transform
)

trainer_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


# Baseline model
class BaseLineMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)
    

model = BaseLineMLP(input_dim=input_dim,
                    hidden_dim=128,
                    num_classes=num_classes
                ).to(device)


# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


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

    return total_loss / len(dataloader)


# Run training
num_epochs = 10


for epoch in range(num_epochs):
    loss = train_one_epoch(model, trainer_loader, optimizer, criterion)
    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {loss:4f}")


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

    idx = random.randint(0, len(train_dataset) - 1)
    image, label = train_dataset[idx]

    with torch.no_grad():
        image = image.to(device)
        output = model(image.unsqueeze(0))
        prediction = output.argmax(dim=1).item()

    # Display image selected from dataset.
    plt.imshow(image.cpu().squeeze(0), cmap="gray")
    plt.title(f"True label: {label} | Predicted: {prediction}")
    plt.axis("off")
    plt.show()
    plt.close()
