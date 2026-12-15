# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["torch>=2.6", "numpy>=1.26", "rdkit>=2024.3"]
# ///
"""Train a molecular graph network to predict aqueous log10(solubility in mol/L).

uv run solubility_gnn.py --demo --epochs 30 --save esol.pt --predict CCO
uv run solubility_gnn.py --load esol.pt --predict CCO 'c1ccccc1'
uv run solubility_gnn.py --csv measurements.csv --units mol/L --save local.pt

Custom CSV: smiles,solubility. Set --units logS for log10 mol/L, or mol/L for
positive concentrations. Use a consistent solvent, temperature and pH.
--demo uses the measured column of Delaney ESOL, never its predicted column.
Source: https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/delaney_datasets.py
"""

import argparse
import copy
import csv
import hashlib
import io
import math
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from torch import nn

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
SHA = "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"
LABEL = "measured log solubility in mols per litre"
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def molecule(text):
    mol = Chem.MolFromSmiles(text.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {text!r}")
    return mol


def atom_features(a):
    # 10 explicit element flags, other, then eight atomic properties.
    elements = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5)
    z = a.GetAtomicNum()
    return [
        *(z == element for element in elements),
        z not in elements,
        a.GetDegree() / 4,
        a.GetFormalCharge() / 3,
        a.GetTotalNumHs() / 4,
        a.GetMass() / 150,
        a.GetIsAromatic(),
        a.IsInRing(),
        a.GetHybridization() == Chem.HybridizationType.SP2,
        a.GetHybridization() == Chem.HybridizationType.SP3,
    ]


def bond_features(b):
    t, s = Chem.BondType, Chem.BondStereo
    return [
        *(b.GetBondType() == x for x in (t.SINGLE, t.DOUBLE, t.TRIPLE, t.AROMATIC)),
        b.GetIsConjugated(),
        b.IsInRing(),
        *(b.GetStereo() == x for x in (s.STEREONONE, s.STEREOANY, s.STEREOZ, s.STEREOE)),
        b.GetStereo() in (s.STEREOCIS, s.STEREOTRANS),
    ]


def graph(mol):
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    edges, feats = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(i, j), (j, i)])
        feats.extend([bond_features(bond)] * 2)
    index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T
    attr = torch.tensor(feats, dtype=torch.float32).reshape(-1, 11)
    fp = torch.from_numpy(FP.GetFingerprintAsNumPy(mol)).float()
    return x, index, attr, fp


def batch(graphs):
    sizes = torch.tensor([len(g[0]) for g in graphs])
    starts = (sizes.cumsum(0) - sizes).tolist()
    return (
        torch.cat([g[0] for g in graphs]),
        torch.cat([g[1] + offset for g, offset in zip(graphs, starts)], dim=1),
        torch.cat([g[2] for g in graphs]),
        torch.arange(len(graphs)).repeat_interleave(sizes),
        torch.stack([g[3] for g in graphs]),
    )


class SolubilityGNN(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.atom = nn.Linear(19, hidden)
        self.bond = nn.Linear(11, hidden)
        self.steps = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                for _ in range(3)
            ]
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.steps)
        self.head = nn.Sequential(
            nn.Linear(hidden + 1024 + 1, 128), nn.SiLU(), nn.Dropout(0.15), nn.Linear(128, 1)
        )

    def forward(self, x, index, attr, owner, fp):
        src, dst = index
        h, e = self.atom(x), self.bond(attr)
        for step, norm in zip(self.steps, self.norms):
            messages = step(torch.cat((h[src], e), dim=1))
            h = norm(h + torch.zeros_like(h).index_add_(0, dst, messages))
        pooled = h.new_zeros((len(fp), h.shape[1])).index_add_(0, owner, h)
        size = torch.bincount(owner, minlength=len(fp)).float().unsqueeze(1)
        return self.head(torch.cat([pooled / size, size.log(), fp], dim=1)).squeeze(1)


def read_rows(args):
    if args.demo:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected ESOL CSV checksum")
    else:
        data = args.csv.read_bytes()
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    label = LABEL if args.demo else args.target
    if not {"smiles", label}.issubset(rows.fieldnames or []):
        raise ValueError(f"Expected columns smiles and {label!r}")
    groups = defaultdict(list)
    for line, row in enumerate(rows, 2):
        try:
            mol = molecule(row["smiles"])
            y = float(row[label])
            if not math.isfinite(y):
                raise ValueError("nonfinite target")
            if args.units == "mol/L":
                y = math.log10(y)
        except (TypeError, AttributeError, ValueError) as err:
            raise ValueError(f"Invalid molecule or target on CSV line {line}") from err
        groups[MurckoScaffoldSmiles(mol=mol)].append((graph(mol), y))
    if len(groups) < 3:
        raise ValueError("Need at least three distinct scaffold groups to split the data")
    # Hold out complete scaffold groups. Acyclic molecules share one group.
    ordered = sorted(groups, key=lambda k: (-len(groups[k]), k))
    parts = [[], [], []]
    n = sum(map(len, groups.values()))
    targets = [0.8 * n, 0.1 * n, 0.1 * n]
    for i, key in enumerate(ordered):
        empty = [j for j, p in enumerate(parts) if not p]
        options = empty if len(ordered) - i == len(empty) else range(3)
        j = max(options, key=lambda k: targets[k] - len(parts[k]))
        parts[j].extend(groups[key])
    return parts


def batches(rows, shuffle=False):
    order = torch.randperm(len(rows)).tolist() if shuffle else list(range(len(rows)))
    for start in range(0, len(order), 64):
        graphs, targets = zip(*(rows[i] for i in order[start : start + 64]))
        yield batch(graphs), torch.tensor(targets, dtype=torch.float32)


@torch.no_grad()
def metrics(model, rows, mean, scale):
    model.eval()
    errors = torch.cat([model(*g) * scale + mean - y for g, y in batches(rows)])
    return errors.square().mean().sqrt().item(), errors.abs().mean().item()


def train(args, model):
    train_set, val, test = read_rows(args)
    print(f"Scaffold split: {len(train_set)} train, {len(val)} validation, {len(test)} test")
    labels = np.asarray([y for _, y in train_set], dtype=np.float64)
    mean, scale = float(labels.mean()), float(labels.std())
    if scale <= 0:
        raise ValueError("No target variation in the training set")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for g, y in batches(train_set, True):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(*g), (y - mean) / scale)
            loss.backward()
            optimizer.step()
        score, _ = metrics(model, val, mean, scale)
        if score < best:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch}: validation RMSE {score:.3f} logS")
        if epoch - best_epoch >= 10:
            break
    if state is None:
        raise RuntimeError("No finite validation loss")
    model.load_state_dict(state)
    rmse, mae = metrics(model, test, mean, scale)
    print(f"Best epoch {best_epoch}, test RMSE {rmse:.3f}, MAE {mae:.3f} logS")
    if args.save:
        with args.save.open("xb") as out:
            torch.save({"state": state, "mean": mean, "scale": scale}, out)
    return mean, scale


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Download the public ESOL data")
    mode.add_argument("--csv", type=Path)
    mode.add_argument("--load", type=Path)
    cli.add_argument("--units", choices=["mol/L", "logS"])
    cli.add_argument("--target", default="solubility")
    cli.add_argument("--save", type=Path)
    cli.add_argument("--predict", nargs="+", metavar="SMILES")
    cli.add_argument("--epochs", default=30, type=int)
    args = cli.parse_args()
    if bool(args.csv) != bool(args.units):
        cli.error("Use --units with --csv only and specify the target units")
    if args.epochs < 1 or (args.load and (args.save or not args.predict)):
        cli.error("Use positive epochs. --load requires --predict and excludes --save.")
    if args.save and args.save.exists():
        cli.error("Choose a new --save path")
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = SolubilityGNN()
    if args.load:
        checkpoint = torch.load(args.load, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state"])
        mean, scale = checkpoint["mean"], checkpoint["scale"]
    else:
        mean, scale = train(args, model)
    if args.predict:
        model.eval()
        with torch.no_grad():
            scores = model(*batch([graph(molecule(s)) for s in args.predict])) * scale + mean
        for smiles, log_s in zip(args.predict, scores.tolist()):
            print(f"{smiles}: logS {log_s:.4f}  ({10**log_s:.4g} mol/L)")


if __name__ == "__main__":
    main()
