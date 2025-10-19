import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from dataset import VitalWindowDataset
from models import LSTMAutoencoder
import os

os.makedirs('models', exist_ok=True)
df = pd.read_csv('data/sample_patient.csv')
ds = VitalWindowDataset(df, window_size=30)
loader = DataLoader(ds, batch_size=32, shuffle=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMAutoencoder(input_size=4, latent_size=64).to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 10
for epoch in range(epochs):
    model.train()
    total = 0.0
    count = 0
    for x in loader:
        x = x.to(device)
        recon = model(x)
        loss = loss_fn(recon, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        count += 1
    print(f"Epoch {epoch+1}/{epochs}: loss={total/count:.6f}")

torch.save(model.state_dict(), 'models/baseline_ae.pth')
print('Saved baseline model to models/baseline_ae.pth')
