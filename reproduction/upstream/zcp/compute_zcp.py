"""Untrained CNN scores. No optimizer, accuracy labels, or test images are used.

SNIP/GraSP/SynFlow definitions follow rubinxin/zero-cost-nas (Apache-2.0).
NASWOT is logdet of binary ReLU activation agreement, summed over four layers.
The independent PyTorch implementation preserves Keras SAME/group semantics.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
SEEDS = (11, 22, 33)
BATCH = 128
VERSION = "v1-b128-s3-glorot-same-T1"
SCORES = ("naswot", "snip", "grasp", "synflow")


class Net(nn.Module):
    def __init__(self, row, seed, classes):
        super().__init__()
        self.layers = nn.ModuleList()
        self.strides = []
        cin = 3
        for i, cout in enumerate((16, 32, 64, 128)):
            k, g, s = (int(row[f"{key}{i}"]) for key in ("kernel", "groups", "stride"))
            layer = nn.Conv2d(cin, cout, k, stride=s, groups=g, padding=0, bias=True)
            # Same distribution and arrays as the earlier NumPy NASWOT experiment.
            rng = np.random.default_rng([seed, i, k, g])
            limit = math.sqrt(6 / (k * k * (cin / g + cout)))
            w = rng.uniform(-limit, limit, (k, k, cin // g, cout)).astype("float32")
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w.transpose(3, 2, 0, 1).copy()))
                layer.bias.zero_()
            self.layers.append(layer)
            self.strides.append(s)
            cin = cout
        self.head = nn.Linear(128, classes)
        rng = np.random.default_rng([seed, 4, classes])
        w = rng.uniform(-math.sqrt(6/(128+classes)), math.sqrt(6/(128+classes)),
                        (128, classes)).astype("float32")
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(w.T.copy()))
            self.head.bias.zero_()
        self.collect = False
        self.activations = []

    def forward(self, x):
        self.activations = []
        for layer, stride in zip(self.layers, self.strides):
            k = layer.kernel_size[0]
            h, w = x.shape[-2:]
            ph = max(0, math.ceil(h/stride)*stride-stride+k-h)
            pw = max(0, math.ceil(w/stride)*stride-stride+k-w)
            x = F.pad(x, (pw//2, pw-pw//2, ph//2, ph-ph//2))
            x = F.relu(layer(x))
            if self.collect:
                self.activations.append(x.detach())
        return self.head(x.mean(dim=(2, 3)))

    def weights(self):
        return [layer.weight for layer in self.layers] + [self.head.weight]


def data_batches(ds, image_dir, output):
    path = image_dir / f"{ds}.parquet"
    pf = pq.ParquetFile(path)
    imgcol = "image" if ds == "svhn" else "img"
    labcol = "fine_label" if ds == "cifar100" else "label"
    n = pf.metadata.num_rows
    assert n == (73257 if ds == "svhn" else 50000)
    ids = np.random.default_rng(20261116).choice(n, len(SEEDS)*BATCH, replace=False)
    samples = {}
    offset = 0
    for group in range(pf.num_row_groups):
        end = offset + pf.metadata.row_group(group).num_rows
        wanted = ids[(ids >= offset) & (ids < end)]
        if len(wanted):
            part = pf.read_row_group(group, columns=[imgcol, labcol])
            for idx in wanted:
                raw = part[imgcol][int(idx-offset)].as_py()["bytes"]
                img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype="uint8")
                label = int(part[labcol][int(idx-offset)].as_py())
                samples[int(idx)] = (img, label)
        offset = end
    result, manifest = {}, []
    for i, seed in enumerate(SEEDS):
        chosen = ids[i*BATCH:(i+1)*BATCH]
        imgs = np.stack([samples[int(j)][0] for j in chosen])
        labs = np.array([samples[int(j)][1] for j in chosen], dtype="int64")
        assert imgs.shape == (BATCH, 32, 32, 3)
        assert labs.min() >= 0 and labs.max() < (100 if ds == "cifar100" else 10)
        result[seed] = (torch.from_numpy((imgs.astype("float32")/255).transpose(0,3,1,2).copy()),
                        torch.from_numpy(labs))
        for idx, lab in zip(chosen, labs):
            manifest.append({"dataset": ds, "seed": seed, "source_train_row": int(idx), "label": int(lab)})
    pd.DataFrame(manifest).to_csv(output / f"batch_indices_{ds}.csv", index=False)
    return result


def scores(row, seed, classes, x, y, cached_syn=None):
    start = time.perf_counter()
    net = Net(row, seed, classes).eval()
    assert sum(p.numel() for p in net.parameters()) == int(row["params"])
    weights = net.weights()
    net.collect = True
    logits = net(x)
    loss = F.cross_entropy(logits, y)
    grad = torch.autograd.grad(loss, weights, create_graph=True)
    snip = sum((w*g.detach()).abs().double().sum().item() for w,g in zip(weights, grad))
    # Holding the first gradient constant gives H*g, not 2*H*g.
    dot = sum((g.detach()*g).sum() for g in grad)
    hg = torch.autograd.grad(dot, weights)
    grasp = sum((-w.detach()*h).double().sum().item() for w,h in zip(weights, hg))
    gradient_seconds = time.perf_counter()-start
    start = time.perf_counter()
    K = torch.zeros((len(x), len(x)), dtype=torch.float64)
    for a in net.activations:
        s = (a.flatten(1)>0).float().mul_(2).sub_(1)
        K += (s @ s.T).double().add_(s.shape[1]).mul_(0.5)
    sign, logdet = torch.linalg.slogdet(K)
    if sign.item() <= 0:
        raise ValueError("Non-positive NASWOT determinant; no jitter silently added")
    naswot_seconds = time.perf_counter()-start
    naswot = logdet.item()
    del grad, hg, logits, loss, dot
    net.activations = []
    net.collect = False
    start = time.perf_counter()
    if cached_syn is None:
        net.double()
        with torch.no_grad():
            for p in net.parameters():
                p.abs_()
        net.zero_grad(set_to_none=True)
        net(torch.ones((1,3,32,32), dtype=torch.float64)).sum().backward()
        synflow = sum((w*w.grad).abs().sum().item() for w in net.weights())
    else:
        synflow = cached_syn
    synflow_seconds = time.perf_counter()-start
    vals = dict(naswot=naswot, snip=snip, grasp=grasp, synflow=synflow)
    assert all(math.isfinite(v) for v in vals.values())
    assert snip > 0 and synflow > 0
    return dict(**vals, gradient_seconds=gradient_seconds, naswot_seconds=naswot_seconds,
                synflow_seconds=synflow_seconds, synflow_reused=cached_syn is not None)


# NumPy reference from the study's original NASWOT implementation.
def convolution_reference(x, w, groups, stride):
    n, h, _, c = x.shape
    k, _, cg, out = w.shape
    assert cg*groups == c and out % groups == 0
    ho = (h+stride-1)//stride
    pad = max(0, (ho-1)*stride+k-h)
    y = np.empty((n,ho,ho,out), dtype=np.float32)
    for start in range(0,n,8):
        xp = np.pad(x[start:start+8], ((0,0),(pad//2,pad-pad//2),(pad//2,pad-pad//2),(0,0)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (k,k), axis=(1,2))
        win = win[:,::stride,::stride].transpose(0,1,2,4,5,3)
        for g in range(groups):
            sl = slice(g*(out//groups),(g+1)*(out//groups))
            patches = np.ascontiguousarray(win[...,g*cg:(g+1)*cg]).reshape(-1,k*k*cg)
            weights = np.ascontiguousarray(w[...,sl]).reshape(k*k*cg,-1)
            y[start:start+8,:,:,sl] = (patches @ weights).reshape(len(xp),ho,ho,-1)
    return np.maximum(y, 0, out=y)


def self_test():
    # Compare against the independent NumPy reference above.
    rng = np.random.default_rng(17)
    a = rng.normal(size=(2,8,8,4)).astype("float32")
    w = rng.normal(size=(3,3,2,6)).astype("float32")
    ref = convolution_reference(a, w, 2, 2)
    pt = F.relu(F.conv2d(F.pad(torch.from_numpy(a.transpose(0,3,1,2).copy()), (0,1,0,1)),
                       torch.from_numpy(w.transpose(3,2,0,1).copy()), stride=2, groups=2))
    np.testing.assert_allclose(ref, pt.numpy().transpose(0,2,3,1), atol=3e-6, rtol=1e-5)
    # Analytic Hessian-vector and masking checks for the score formulas.
    v = torch.tensor([.2, -.3, .7], dtype=torch.float64, requires_grad=True)
    def loss(t):
        return (t.sin().sum())**2 + (t**4).sum()
    g = torch.autograd.grad(loss(v), v, create_graph=True)[0]
    hg = torch.autograd.grad((g.detach()*g).sum(), v)[0]
    H = torch.autograd.functional.hessian(loss, v)
    torch.testing.assert_close(hg, H @ g.detach())
    mask = torch.ones_like(v, requires_grad=True)
    gm = torch.autograd.grad(loss(v.detach()*mask), mask)[0]
    torch.testing.assert_close(gm, v.detach()*g.detach())
    print("SELF TEST PASSED: SAME/grouped convolution, SNIP mask, GraSP Hessian", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inputs", type=Path, default=HERE.parents[1] / "data/architecture_features.csv")
    ap.add_argument("--image-dir", type=Path, required=True, help="Directory of official training-split Parquet files")
    ap.add_argument("--output", type=Path, required=True, help="New output directory for scores and checkpoints")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    self_test()
    inputs = pd.read_csv(args.inputs)
    keys = {"architecture_id", "dataset", "split", "params"}
    for layer in range(4):
        keys.update(f"{name}{layer}" for name in ("kernel", "groups", "stride"))
    if len(inputs) != 648 or not keys.issubset(inputs.columns):
        raise ValueError("Expected the 648 released architecture and dataset records")
    inputs = inputs[sorted(keys)]
    checkpoint = args.output / "checkpoints"
    checkpoint.mkdir(exist_ok=True)
    raw = []
    syn_cache = {}
    start = time.perf_counter()
    for ds in ("cifar100", "cifar10", "svhn"):
        batches = data_batches(ds, args.image_dir, args.output)
        d = inputs[inputs.dataset == ds].sort_values("architecture_id")
        classes = 100 if ds == "cifar100" else 10
        if args.smoke:
            d = d.iloc[[0, 100, 215]]
        for _, row in d.iterrows():
            for seed in (SEEDS[:1] if args.smoke else SEEDS):
                name = f"{ds}_{row.architecture_id}_{seed}"
                path = checkpoint / (name + ".json")
                key = (row.architecture_id, classes, seed)
                if path.exists():
                    obj = json.loads(path.read_text())
                    assert obj["version"] == VERSION
                else:
                    vals = scores(row, seed, classes, *batches[seed], cached_syn=syn_cache.get(key))
                    obj = dict(dataset=ds, architecture_id=row.architecture_id, seed=seed,
                               split=row["split"], version=VERSION, **vals)
                    path.write_text(json.dumps(obj, indent=2))
                syn_cache[key] = obj["synflow"]
                raw.append(obj)
            if args.smoke or len(raw) % 54 == 0:
                print(f"{len(raw)}/1944 {ds} {row.architecture_id} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    out = pd.DataFrame(raw)
    if args.smoke:
        out.to_csv(args.output / "smoke_results.csv", index=False)
        print(out[["dataset","architecture_id","gradient_seconds","naswot_seconds","synflow_seconds"]].to_string(index=False))
        return
    assert len(out) == 1944 and not out.duplicated(["dataset","architecture_id","seed"]).any()
    out.to_csv(args.output / "zcp_per_seed.csv", index=False)
    avg = out.groupby(["dataset","architecture_id","split"])[list(SCORES)].mean().reset_index()
    merged = inputs.merge(avg, on=["dataset","architecture_id","split"], validate="one_to_one")
    assert len(merged) == 648 and not merged[list(SCORES)].isna().any().any()
    merged.to_csv(args.output / "analysis_inputs.csv", index=False)
    metadata = dict(version=VERSION, torch=torch.__version__, numpy=np.__version__,
                    batch=BATCH, seeds=SEEDS, threads=torch.get_num_threads(),
                    image_source="Existing naswot_inputs/*.parquet, official training splits only",
                    sampling="Same 384 train rows per dataset as previous NASWOT; batches shared across architectures",
                    svhn_note="Scores sample official full 73257 train split, not the prior 50000-image subset",
                    implementation="PyTorch reimplementation; Keras Glorot distribution, not TensorFlow bitwise RNG",
                    elapsed_seconds=time.perf_counter()-start)
    (args.output / "score_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("ALL SCORES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
