import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(1, in_channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x))
        return out

class SEResNet(nn.Module):
    def __init__(self, num_classes=7, in_chans=3):
        super().__init__()
        c1, c2, c3   = 32, 64, 128
        s1, s2, s3   = 256, 512, 1024
        fc1_w, fc2_w = 256, 64

        # Stem for RGB (3 channels)
        self.conv1 = nn.Conv2d(in_chans, c1, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(c1)

        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(c2)

        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1, bias=False)
        self.bn3   = nn.BatchNorm2d(c3)

        self.se = SEBlock(c3)

        # Downstream stages
        self.res_block1 = ResidualBlock(c3,  s1, stride=2)
        self.res_block2 = ResidualBlock(s1, s2, stride=2)
        self.res_block3 = ResidualBlock(s2, s3, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        self.fc1 = nn.Linear(s3,   fc1_w, bias=False)
        self.fc2 = nn.Linear(fc1_w, fc2_w, bias=False)
        self.fc3 = nn.Linear(fc2_w, num_classes, bias=True)

        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.35)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        x = self.se(x)

        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)

        x = self.pool(x).flatten(1)

        x = self.dropout2(F.relu(self.fc1(x)))
        x = self.dropout2(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x
