"""Feedforward Q-network."""

import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, input_dim, hidden_sizes, output_dim):
        super().__init__()
        sizes = [input_dim, *hidden_sizes]
        self.hidden = nn.ModuleList(
            nn.Linear(n_in, n_out) for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True)
        )
        self.output = nn.Linear(sizes[-1], output_dim)
        self.activation = nn.LeakyReLU(0.01)

        for layer in self.hidden:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="leaky_relu")
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        for layer in self.hidden:
            x = self.activation(layer(x))
        return self.output(x)
