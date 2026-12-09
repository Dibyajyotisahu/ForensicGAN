import torch, torch.nn as nn

class PatchDiscriminator(nn.Module):
    """Conditional PatchGAN: sees (degraded, candidate) pair, returns patch logits."""
    def __init__(self, ch=32):
        super().__init__()
        def blk(i, o, s, norm=True):
            L = [nn.Conv2d(i, o, 4, s, 1, bias=not norm)]
            if norm: L.append(nn.BatchNorm2d(o))
            return L + [nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*blk(2, ch, 2, False), *blk(ch, ch*2, 2), *blk(ch*2, ch*4, 2),
                                 *blk(ch*4, ch*8, 1), nn.Conv2d(ch*8, 1, 4, 1, 1))
    def forward(self, x, y):
        return self.net(torch.cat([x, y], 1))
