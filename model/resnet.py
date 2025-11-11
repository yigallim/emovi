import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.proj  = None
        if in_ch != out_ch:
            self.proj = nn.Conv2d(in_ch, out_ch, 1, 1, bias=False)

        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')
        if self.proj is not None:
            nn.init.kaiming_normal_(self.proj.weight, nonlinearity='linear')

    def forward(self, x):
        identity = x
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        if self.proj is not None:
            identity = self.proj(identity)
        return F.relu(out + identity)

class ResNet(nn.Module):
    def __init__(self, num_classes: int = 7, dropout_p: float = 0.2, in_ch: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 5, 1, 2, bias=False)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')

        self.pool1 = nn.MaxPool2d(5, 2, 0)
        self.block64  = ResidualBlock(64, 64)
        self.pool2    = nn.AvgPool2d(3, 2, 0)
        self.block128 = ResidualBlock(64, 128)
        self.pool3    = nn.AvgPool2d(3, 2, 0)

        self.adapool  = nn.AdaptiveAvgPool2d((9, 9))

        self.fc1   = nn.Linear(128 * 9 * 9, 1024)
        self.drop1 = nn.Dropout(dropout_p)
        self.fc2   = nn.Linear(1024, 1024)
        self.drop2 = nn.Dropout(dropout_p)
        self.fc_out = nn.Linear(1024, num_classes)

        for m in (self.fc1, self.fc2, self.fc_out):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.conv1(x)); x = self.pool1(x)
        x = self.block64(x);       x = self.pool2(x)
        x = self.block128(x);      x = self.pool3(x)
        x = self.adapool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x)); x = self.drop1(x)
        x = F.relu(self.fc2(x)); x = self.drop2(x)
        return self.fc_out(x)
