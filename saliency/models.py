"""
Saliency models used in the benchmark.

* `TransferSaliencyNet` - frozen ImageNet encoder (any timm backbone) + light multi-scale decoder
  + learnable centre-bias prior. Outputs a log-probability map (sums to 1 over pixels).
* `GazeGANGenerator` / `PatchDiscriminator` - a re-implementation of the GazeGAN idea
  (Che et al., IEEE TIP 2020): U-Net generator with centre-surround connections, trained adversarially
  together with a distribution loss.
* `saliency_loss` - KL divergence + (1 - CC) + (1 - NSS-style) loss on probability maps.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- losses
def log_softmax_2d(x):
    b = x.shape[0]
    return F.log_softmax(x.reshape(b, -1), dim=1).reshape_as(x)


def saliency_loss(log_p, target, w_kld=1.0, w_cc=1.0):
    """log_p: (B,1,H,W) log-probabilities; target: (B,1,H,W) density maps (any scale)."""
    b = log_p.shape[0]
    q = target.reshape(b, -1)
    q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
    lp = log_p.reshape(b, -1)
    kld = (q * (torch.log(q.clamp_min(1e-12)) - lp)).sum(1).mean()
    p = lp.exp()
    pc, qc = p - p.mean(1, keepdim=True), q - q.mean(1, keepdim=True)
    cc = (pc * qc).sum(1) / (pc.norm(dim=1) * qc.norm(dim=1)).clamp_min(1e-12)
    return w_kld * kld + w_cc * (1 - cc.mean())


# ---------------------------------------------------------------- centre-bias prior
class GaussianPrior(nn.Module):
    """A mixture of learnable 2-D Gaussians added in log space (the classic centre-bias prior)."""
    def __init__(self, n=8):
        super().__init__()
        g = torch.linspace(-0.3, 0.3, n)
        self.mu = nn.Parameter(torch.stack([g, g.flip(0) * 0.5], 1))
        self.log_sigma = nn.Parameter(torch.full((n, 2), -1.0))
        self.weight = nn.Parameter(torch.zeros(n))

    def forward(self, h, w, device):
        ys, xs = torch.linspace(-0.5, 0.5, h, device=device), torch.linspace(-0.5, 0.5, w, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        s = self.log_sigma.exp()
        g = torch.exp(-((xx[None] - self.mu[:, 0, None, None]) ** 2 / (2 * s[:, 0, None, None] ** 2)
                        + (yy[None] - self.mu[:, 1, None, None] * (h / w)) ** 2 / (2 * s[:, 1, None, None] ** 2)))
        return torch.log((F.softmax(self.weight, 0)[:, None, None] * g).sum(0) + 1e-6)[None, None]


# ---------------------------------------------------------------- transfer-learning model
class TransferSaliencyNet(nn.Module):
    """Decoder over pre-computed multi-scale features of a frozen encoder."""
    def __init__(self, in_channels=(40, 112, 320), width=64, dropout=0.2):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(width * len(in_channels), width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(width, width // 2, 3, padding=2, dilation=2), nn.BatchNorm2d(width // 2), nn.ReLU(inplace=True),
            nn.Conv2d(width // 2, 1, 1))
        self.prior = GaussianPrior()
        self.prior_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, feats):
        size = feats[0].shape[-2:]
        x = torch.cat([F.interpolate(l(f), size=size, mode="bilinear", align_corners=False)
                       for l, f in zip(self.lateral, feats)], 1)
        x = self.fuse(x) + self.prior_weight * self.prior(*size, x.device)
        return log_softmax_2d(x)


# ---------------------------------------------------------------- GazeGAN
class CenterSurround(nn.Module):
    """Centre-surround connection: parallel normal and dilated convolutions, concatenated."""
    def __init__(self, c):
        super().__init__()
        self.center = nn.Conv2d(c, c // 2, 3, padding=1)
        self.surround = nn.Conv2d(c, c // 2, 3, padding=3, dilation=3)

    def forward(self, x):
        return x + torch.cat([self.center(x), self.surround(x)], 1)       # residual


def _down(i, o, csc):
    layers = [nn.Conv2d(i, o, 4, 2, 1), nn.InstanceNorm2d(o, affine=True), nn.LeakyReLU(0.2, inplace=True)]
    return nn.Sequential(*layers, *( [CenterSurround(o)] if csc else []))


class _Up(nn.Module):
    def __init__(self, i, o, csc):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                nn.Conv2d(i, o, 3, padding=1), nn.InstanceNorm2d(o, affine=True), nn.ReLU(inplace=True),
                                *([CenterSurround(o)] if csc else []))

    def forward(self, x, skip):
        return torch.cat([self.up(x), skip], 1)


class GazeGANGenerator(nn.Module):
    """U-Net generator with centre-surround connections; returns log-probability maps."""
    def __init__(self, base=32, csc=True):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 8]
        self.d1, self.d2, self.d3, self.d4, self.d5 = (_down(3, c[0], csc), _down(c[0], c[1], csc), _down(c[1], c[2], csc),
                                                       _down(c[2], c[3], csc), _down(c[3], c[4], csc))
        self.u1, self.u2 = _Up(c[4], c[3], csc), _Up(c[3] * 2, c[2], csc)
        self.u3, self.u4 = _Up(c[2] * 2, c[1], csc), _Up(c[1] * 2, c[0], csc)
        self.out = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(c[0] * 2, 1, 3, padding=1))
        self.prior = GaussianPrior()

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3); d5 = self.d5(d4)
        u = self.u4(self.u3(self.u2(self.u1(d5, d4), d3), d2), d1)
        y = self.out(u)
        return log_softmax_2d(y + self.prior(*y.shape[-2:], y.device))


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator on (image, saliency map) pairs."""
    def __init__(self, base=32):
        super().__init__()
        def blk(i, o, norm=True):
            return [nn.Conv2d(i, o, 4, 2, 1)] + ([nn.InstanceNorm2d(o, affine=True)] if norm else []) + [nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*blk(4, base, False), *blk(base, base * 2), *blk(base * 2, base * 4),
                                 nn.Conv2d(base * 4, 1, 3, padding=1))

    def forward(self, img, sal_map):
        # maps are probability maps: rescale each to [0, 1] so the discriminator sees shape, not scale
        b = sal_map.shape[0]
        m = sal_map.reshape(b, -1)
        m = (m / m.amax(1, keepdim=True).clamp_min(1e-12)).reshape_as(sal_map)
        return self.net(torch.cat([img, m], 1))
