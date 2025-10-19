# Lightweight MAML-style meta-training scaffold using learn2learn.
# Optional: requires 'learn2learn' and can be slow without GPU.
import random
import torch, learn2learn as l2l
from torch import nn, optim
from models import LSTMAutoencoder
from simulator import simulate_patient
from dataset import VitalWindowDataset

def build_tasks(num_tasks=100, length=600, window_size=30, K_support=5, K_query=20):
    tasks = []
    for _ in range(num_tasks):
        df, anoms = simulate_patient(length_sec=length, anomaly_types=random.choice([[],['spike'],['drift'],['arrhythmia'],['spike','drift']]))
        ds = VitalWindowDataset(df, window_size=window_size)
        idxs = list(range(len(ds)))
        random.shuffle(idxs)
        if len(idxs) < K_support + K_query:
            continue
        support_idx = idxs[:K_support]
        query_idx = idxs[K_support:K_support+K_query]
        tasks.append((ds, support_idx, query_idx))
    return tasks

def meta_train():
    model = LSTMAutoencoder(input_size=4, latent_size=64)
    maml = l2l.algorithms.MAML(model, lr=0.01)
    meta_opt = optim.Adam(maml.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    tasks = build_tasks(num_tasks=200)
    meta_epochs = 100
    inner_steps = 3
    for epoch in range(meta_epochs):
        meta_opt.zero_grad()
        meta_loss = 0.0
        batch = random.sample(tasks, min(8, len(tasks)))
        for ds, support_idx, query_idx in batch:
            learner = maml.clone()
            support_x = torch.stack([ds[i] for i in support_idx]).float()
            for _ in range(inner_steps):
                pred = learner(support_x)
                l = loss_fn(pred, support_x)
                learner.adapt(l)
            query_x = torch.stack([ds[i] for i in query_idx]).float()
            qpred = learner(query_x)
            qloss = loss_fn(qpred, query_x)
            meta_loss += qloss
        meta_loss = meta_loss / len(batch)
        meta_loss.backward()
        meta_opt.step()
        if epoch % 10 == 0:
            print(f"Meta epoch {epoch}, meta_loss {meta_loss.item():.6f}")
    torch.save(maml.module.state_dict(), 'models/meta_init.pth')
    print('Saved meta init to models/meta_init.pth')

if __name__ == '__main__':
    print('Meta-training scaffold (may take a while).')
    meta_train()
