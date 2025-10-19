import torch
from models import LSTMAutoencoder
from dataset import VitalWindowDataset
import numpy as np

def adapt_and_score(stream_df, meta_model_path=None, window_size=30, K=10, adapt_steps=5, adapt_lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMAutoencoder(input_size=4, latent_size=64).to(device)
    if meta_model_path:
        model.load_state_dict(torch.load(meta_model_path, map_location=device))
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=adapt_lr)
    loss_fn = torch.nn.MSELoss()
    ds = VitalWindowDataset(stream_df, window_size=window_size)
    if len(ds) == 0:
        return []
    K = min(K, len(ds)//4)
    support_idx = list(range(K))
    support_x = torch.stack([ds[i] for i in support_idx]).float().to(device)
    for _ in range(adapt_steps):
        pred = model(support_x)
        loss = loss_fn(pred, support_x)
        opt.zero_grad(); loss.backward(); opt.step()
    # score full stream
    scores = []
    for i in range(len(ds)):
        x = ds[i].unsqueeze(0).float().to(device)
        with torch.no_grad():
            recon = model(x)
            mse = torch.mean((recon - x)**2).item()
        scores.append(mse)
    return scores
