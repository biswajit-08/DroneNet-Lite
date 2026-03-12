# DroneNet-Lite

Get to know about how on pixels are passed 



import torch
import torch.nn as nn
import torch.nn.functional as F

class DroneNetLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc1   = nn.Linear(2048, 128, bias=False)
        self.fc2   = nn.Linear(128, 5, bias=False)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x))

model = DroneNetLite()
dummy = torch.zeros(1,1,64,64)

with torch.no_grad():
  out = model(dummy)

print(f"Input shape: {dummy.shape}")
print(f"Output shape: {out.shape}")
print(f"Output values: {out}")

model =DroneNetLite()
real_input = torch.rand(1,1,64,64)

with torch.no_grad():
  out = model(real_input)

print(f"Input shape  : {real_input.shape}")
print(f"Output shape : {out.shape}")
print(f"Output values: {out}")
print(f"\ncx   = {out[0][0].item():.4f}")
print(f"cy   = {out[0][1].item():.4f}")
print(f"w    = {out[0][2].item():.4f}")
print(f"h    = {out[0][3].item():.4f}")
print(f"conf = {out[0][4].item():.4f}")

total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")
print(f"FP32 size   : {total*4/1024:.1f} KB")
print(f"INT8 size   : {total*1/1024:.1f} KB")

def loss_fn(pred,trgt):
  bbox_loss = F.mse_loss(pred[:,:4],trgt[:,:4])
  conf_loss = F.binary_cross_entropy(pred[:,4],trgt[:,4])
  return 5.0 * bbox_loss + conf_loss

pred = torch.tensor([[.5,.5,.3,.3,.8]])
trgt = torch.tensor([[.5,.5,.3,1.0,1.0]]) # Added a 5th value for target confidence

loss = loss_fn(pred,trgt)
print(f"Loss {loss.item(): .4f}")

pred   = torch.tensor([[0.5, 0.5, 0.3, 0.3, 0.8]])
target = torch.tensor([[0.5, 0.5, 0.3, 0.3, 1.0]])

bbox_loss = F.mse_loss(pred[:, :4], target[:, :4])
conf_loss = F.binary_cross_entropy(pred[:, 4], target[:, 4])

print(f"bbox_loss : {bbox_loss.item():.4f}")
print(f"conf_loss : {conf_loss.item():.4f}")
print(f"total     : {(5.0 * bbox_loss + conf_loss).item():.4f}")

pred   = torch.tensor([[0.9, 0.9, 0.8, 0.8, 1.0]])
target = torch.tensor([[0.1, 0.1, 0.2, 0.2, 1.0]])

bbox_loss = F.mse_loss(pred[:, :4], target[:, :4])
conf_loss = F.binary_cross_entropy(pred[:, 4], target[:, 4])

print(f"bbox_loss : {bbox_loss.item():.4f}")
print(f"conf_loss : {conf_loss.item():.4f}")
print(f"total     : {(5.0 * bbox_loss + conf_loss).item():.4f}")

