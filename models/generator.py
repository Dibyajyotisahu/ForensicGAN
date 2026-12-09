import torch, torch.nn as nn

def _down(i, o, norm=True):
    L = [nn.Conv2d(i, o, 4, 2, 1, bias=not norm)]
    if norm: L.append(nn.BatchNorm2d(o))
    return nn.Sequential(*L, nn.LeakyReLU(0.2, True))

def _up(i, o, drop=False):
    L = [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o)]
    if drop: L.append(nn.Dropout(0.3))
    return nn.Sequential(*L, nn.ReLU(True))

class UNetGenerator(nn.Module):
    """U-Net: 5 stride-2 encoder blocks, 5 decoder blocks, skip connections, Tanh output.
    Input/Output: (B,1,H,W) in [-1,1]; H,W divisible by 32."""
    def __init__(self, ch=32):
        super().__init__()
        self.d1, self.d2 = _down(1, ch, False), _down(ch, ch*2)
        self.d3, self.d4, self.d5 = _down(ch*2, ch*4), _down(ch*4, ch*8), _down(ch*8, ch*8)
        self.u1, self.u2 = _up(ch*8, ch*8, True), _up(ch*16, ch*4)
        self.u3, self.u4 = _up(ch*8, ch*2), _up(ch*4, ch)
        self.out = nn.Sequential(nn.ConvTranspose2d(ch*2, 1, 4, 2, 1), nn.Tanh())
    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3); d5 = self.d5(d4)
        u = self.u1(d5)
        u = self.u2(torch.cat([u, d4], 1)); u = self.u3(torch.cat([u, d3], 1))
        u = self.u4(torch.cat([u, d2], 1))
        return self.out(torch.cat([u, d1], 1))
