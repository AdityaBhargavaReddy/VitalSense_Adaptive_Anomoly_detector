import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size, latent_size=64):
        super().__init__()
        self.latent_size = latent_size
        self.encoder = nn.LSTM(input_size, latent_size, batch_first=True)
        self.decoder = nn.LSTM(latent_size, input_size, batch_first=True)
        self.fc_out = nn.Linear(input_size, input_size)

    def forward(self, x):
        # x: [B, T, F]
        _, (h, _) = self.encoder(x)
        z = h.permute(1, 0, 2)    # [B, 1, latent]
        z_rep = z.repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(z_rep)
        out = self.fc_out(dec_out)
        return out
