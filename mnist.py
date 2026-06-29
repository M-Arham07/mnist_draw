
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms



class MNISTModel(nn.Module):
  
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            # Input shape: (batch_size, 1, 28, 28)
            # 1 input channel (grayscale)
            # Learn 32 different 3x3 filters
            # padding=1 keeps height and width at 28x28
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            # Apply ReLU to every pixel in every feature map
            nn.ReLU(),

            # Downsample each 28x28 feature map to 14x14
            # by taking the maximum value in each 2x2 region
            nn.MaxPool2d(kernel_size=2),

            # Input is now (batch_size, 32, 14, 14)
            # Learn 64 new filters from the previous 32 feature maps
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # 14x14 -> 7x7
            nn.MaxPool2d(kernel_size=2),

            # (batch_size, 64, 7, 7)
            # becomes
            # (batch_size, 64*7*7 = 3136)
            nn.Flatten(),

            # Fully connected layer
            nn.Linear(64 * 7 * 7, 128),

            nn.ReLU(),

            # Final classifier
            # Outputs one score for each digit (0-9)
            nn.Linear(128, 10)
        )
   
   
    def forward(self,x):
        return self.net(x)
 
 
 
def train():
    
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_data = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    test_data = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_data,batch_size=64,shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1000)   
    model = MNISTModel().to(device)


    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

    epochs = 12

    for epoch in range(epochs):
        model.train()
        total_loss =0
        
        for X,y in train_loader:
            X = X.to(device)
            y = y.to(device)  

            logits = model(X)
            loss = loss_fn(logits,y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}, Loss: {total_loss/len(train_loader):.4f}")
        

    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for X,y in test_loader:
            logits = model(X)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            
        

    accurracy = correct / total * 100 

    print(f"Accurracy is {accurracy:.2f}%")

    torch.save(model.state_dict(), "mnist_model.pth")


# train()