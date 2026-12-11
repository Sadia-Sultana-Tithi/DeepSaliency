"""
Train the GazeGAN-style saliency generator on Saliency4ASD and evaluate it on a held-out split.

Example
-------
    python scripts/train_gazegan.py --data Saliency4ASD/TrainingData --target TD --epochs 60 --base 32

The split (210 train / 30 val / 60 test, seed 42) matches `saliency4asd_benchmark.ipynb`.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saliency import data as sdata, metrics as M                      # noqa: E402
from saliency.models import GazeGANGenerator, PatchDiscriminator, saliency_loss  # noqa: E402


def resize_prob(m, shape):
    t = F.interpolate(torch.as_tensor(m, dtype=torch.float32)[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0].numpy()
    t = np.clip(t, 0, None)
    return t / max(t.sum(), 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to the extracted TrainingData folder")
    ap.add_argument("--target", choices=sdata.GROUPS, default="TD", help="whose gaze to learn")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--base", type=int, default=32, help="generator width")
    ap.add_argument("--size", type=int, nargs=2, default=(128, 192), metavar=("H", "W"), help="training resolution (multiples of 32)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lam-adv", type=float, default=0.05, help="weight of the adversarial term")
    ap.add_argument("--lr", type=float, default=2e-4, help="generator learning rate (discriminator uses half)")
    ap.add_argument("--out", default="gazegan.pt")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = sdata.load_all(a.data, max_side=512)
    ids = sorted(D)
    perm = np.random.default_rng(a.seed).permutation(ids)
    test, val, train = sorted(perm[:60]), sorted(perm[60:90]), sorted(perm[90:])
    H, W = a.size
    img = {i: torch.as_tensor(np.array(Image.fromarray(D[i]["image"]).resize((W, H), Image.BICUBIC)), dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1 for i in ids}
    tgt = {i: torch.as_tensor(resize_prob(D[i][f"dens_{a.target}"], (H, W)))[None] for i in ids}

    G, Dn = GazeGANGenerator(a.base).to(dev), PatchDiscriminator(a.base).to(dev)
    oG = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(Dn.parameters(), a.lr / 2, betas=(0.5, 0.999))
    best = (np.inf, None)
    for ep in range(a.epochs):
        t0, G = time.time(), G.train()
        order, losses = np.random.permutation(train), []
        for k in range(0, len(order), a.batch):
            b = order[k:k + a.batch]
            x = torch.stack([img[i] for i in b]).to(dev); y = torch.stack([tgt[i] for i in b]).to(dev)
            if np.random.rand() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            fake = G(x).exp()
            d_loss = 0.5 * ((Dn(x, y) - 1) ** 2).mean() + 0.5 * (Dn(x, fake.detach()) ** 2).mean()
            oD.zero_grad(); d_loss.backward(); oD.step()
            g_loss = saliency_loss(torch.log(fake.clamp_min(1e-12)), y) + a.lam_adv * ((Dn(x, fake) - 1) ** 2).mean()
            oG.zero_grad(); g_loss.backward(); oG.step(); losses.append(g_loss.item())
        G.eval()
        with torch.no_grad():
            vl = np.mean([saliency_loss(G(img[i][None].to(dev)), tgt[i][None].to(dev)).item() for i in val])
        if vl < best[0]:
            best = (vl, {k: v.detach().cpu().clone() for k, v in G.state_dict().items()})
            torch.save(best[1], a.out)
        print(f"epoch {ep + 1:3d}/{a.epochs}  train {np.mean(losses):.3f}  val {vl:.3f}  ({time.time() - t0:.0f}s)")

    G.load_state_dict(best[1]); G.eval()
    rows = []
    with torch.no_grad():
        for i in test:
            p = resize_prob(G(img[i][None].to(dev)).exp()[0, 0].cpu().numpy(), D[i]["image"].shape[:2])
            for g in sdata.GROUPS:
                rows.append((g, M.NSS(p, D[i][f"fixmap_{g}"]), M.CC(p, D[i][f"dens_{g}"]), M.AUC_Judd(p, D[i][f"fixmap_{g}"])))
    for g in sdata.GROUPS:
        r = np.array([x[1:] for x in rows if x[0] == g])
        print(f"test, scored on {g:3s}: NSS {r[:, 0].mean():.3f}  CC {r[:, 1].mean():.3f}  AUC-Judd {r[:, 2].mean():.3f}")
    print("saved best generator to", a.out)


if __name__ == "__main__":
    main()
