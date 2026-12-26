"""video_probe.py - Phase 5 video transformers with public weights (registry S15, S16), first-pass check (S-infer).

    python p5/video_probe.py --model timesformer      # timesformer vivit
Frozen Kinetics-400 encoders on KITTI-MOTS clips (64 x 192 frames, stretched to 224 x 224). A ridge regression on the clip
feature predicts forward speed and yaw rate (OXTS mean over the clip). Sequences 0000-0015 train, 0016-0020 test.
Metric: mean R2 of the two targets. Reference: the same network with random weights and the same probe.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import DATA, finish, make_run, seed  # noqa: E402

NOTES = {
    "timesformer": ("facebook/timesformer-base-finetuned-k400", 8, 2, "TimeSformer-B, divided space-time attention "
                    "(Bertasius et al. 2021), weights CC BY-NC 4.0"),
    "vivit": ("google/vivit-b-16x2-kinetics400", 32, 1, "ViViT-B/16x2, factorised encoder paper model 1 (Arnab et al. 2021)"),
}


def build(m, pretrained):
    from transformers import TimesformerConfig, TimesformerModel, VivitConfig, VivitModel
    name = NOTES[m][0]
    cls, cfg = (TimesformerModel, TimesformerConfig) if m == "timesformer" else (VivitModel, VivitConfig)
    if pretrained:
        return cls.from_pretrained(name)
    if os.environ.get("P5_NO_WEIGHTS") == "1":
        return cls(cfg(num_hidden_layers=2, num_frames=NOTES[m][1]))              # code test without a network
    return cls(cfg.from_pretrained(name))


def r2(x, y, xt, yt):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    x, xt = (x - mu) / sd, (xt - mu) / sd
    ym = y.mean(0)
    w = np.linalg.solve(x.T @ x + len(x) * np.eye(x.shape[1]), x.T @ (y - ym))
    e = yt - (xt @ w + ym)
    return 1 - (e ** 2).sum(0) / ((yt - yt.mean(0)) ** 2).sum(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed()
    name, T, step, what = NOTES[a.model]
    run = make_run(f"video_{a.model}", "SCENE", "S-infer", a.max_min)
    try:
        z = np.load(DATA / "kmots_vid.npz")
    except FileNotFoundError as e:
        finish(run, "blocked", f"data: {e}", notes=what)
        return
    import torch
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clips = {"tr": [], "te": []}
    for s in range(21):
        q = f"{s:04d}"
        if f"f_{q}" in z:
            fr, mo = z[f"f_{q}"], z[f"m_{q}"]
            for i in range(0, len(fr) - T * step + 1, a.stride):
                clips["tr" if s < 16 else "te"].append((fr[i:i + T * step:step], mo[i:i + T * step].mean(0)))

    @torch.no_grad()
    def feats(net, part):
        out = []
        for i in range(0, len(clips[part]), 8):
            x = torch.from_numpy(np.stack([c[0] for c in clips[part][i:i + 8]])).to(dev).float() / 255    # B T H W 3
            b = len(x)
            x = F.interpolate(x.flatten(0, 1).permute(0, 3, 1, 2), (224, 224), mode="bilinear")
            x = ((x - 0.5) / 0.5 if a.model == "vivit" else (x - 0.45) / 0.225).view(b, T, 3, 224, 224)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                out.append(net(pixel_values=x).last_hidden_state.mean(1).float().cpu())
        return torch.cat(out).numpy().astype(np.float64)
    ys = {k: np.stack([c[1] for c in v]).astype(np.float64) for k, v in clips.items()}
    res = {}
    for k, pre in (("random", False), ("public", os.environ.get("P5_NO_WEIGHTS") != "1")):
        net = build(a.model, pre).to(dev).eval()
        f, ft = feats(net, "tr"), feats(net, "te")
        res[k] = r2(f, ys["tr"], ft, ys["te"])
        if k == "public":
            rep = float(np.abs(feats(net, "te")[:8] - ft[:8]).max())
        run.log(len(res), r2=float(res[k].mean()))
        del net
    v, r = float(res["public"].mean()), float(res["random"].mean())
    ok = v > r and v > 0 and rep < 1e-3
    finish(run, "pass" if ok else "fail", "above the random-weight network, repeatable" if ok else
           "not above the random-weight network, R2 not positive, or not repeatable", "mean R2 (speed, yaw rate)",
           round(v, 4), round(r, 4), f"{what}; {name}; {len(ys['tr'])} / {len(ys['te'])} clips of {T} frames, step {step}; "
           f"R2 speed {res['public'][0]:.3f}, yaw rate {res['public'][1]:.3f} (random weights {res['random'][0]:.3f}, "
           f"{res['random'][1]:.3f})")
    print(f"video_{a.model}: {'pass' if ok else 'fail'} R2 {v:.4f} (random weights {r:.4f}), {len(ys['tr'])} clips")


if __name__ == "__main__":
    main()
