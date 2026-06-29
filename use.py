import torch
from get_img import mnist_input
from mnist import MNISTModel
model = MNISTModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load("mnist_model.pth", map_location=device))

model.eval()



img = mnist_input() 

with torch.no_grad():
    logits = model(img)
    pred = torch.softmax(logits,dim=1)
    
print(pred.argmax())