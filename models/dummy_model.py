import torch
import torch.nn as nn

class DummyModel(nn.Module):
    def __init__(self):
        super(DummyModel, self).__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=2)  # Conv layer
        self.fc = nn.Linear(16 * 111 * 111, 128)  # Fully connected layer

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # Flatten the output
        x = self.fc(x)
        return x

