import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore", message=".*Secure RNG turned off.*")
warnings.filterwarnings("ignore", message=".*Using a non-full backward hook.*")
warnings.filterwarnings("ignore", message=".*Optimal order is the.*")
warnings.filterwarnings("ignore", message=".*Full backward hook is firing.*")

BROJ_ULAZA = 561
BROJ_KLASA = 6


class Mreza(nn.Module):

    def __init__(self):
        super().__init__()
        self.slojevi = nn.Sequential(
            nn.Linear(BROJ_ULAZA, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, BROJ_KLASA),
        )

    def forward(self, x):
        return self.slojevi(x)


def broj_parametara(model):
    return sum(p.numel() for p in model.parameters())


def treniraj(model, x, y, epohe, lr, batch, mu=0.0, dp_sum=0.0, dp_klip=1.0, seed=0):
    torch.manual_seed(seed)
    skup = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = DataLoader(skup, batch_size=batch, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    kriterijum = nn.CrossEntropyLoss()
    globalne = [p.detach().clone() for p in model.parameters()]

    privacy = None
    if dp_sum > 0:
        from opacus import PrivacyEngine
        privacy = PrivacyEngine(accountant="rdp")
        model, optimizer, loader = privacy.make_private(
            module=model, optimizer=optimizer, data_loader=loader,
            noise_multiplier=dp_sum, max_grad_norm=dp_klip)

    model.train()
    for _ in range(epohe):
        for xb, yb in loader:
            if len(xb) == 0:
                continue
            optimizer.zero_grad()
            gubitak = kriterijum(model(xb), yb)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), globalne))
                gubitak = gubitak + mu / 2 * prox
            gubitak.backward()
            optimizer.step()

    return len(x)


def testiraj(model, x, y):
    model.eval()
    with torch.no_grad():
        izlaz = model(torch.from_numpy(x))
        gubitak = nn.functional.cross_entropy(izlaz, torch.from_numpy(y)).item()
        predikcija = izlaz.argmax(dim=1).numpy()
    tacnost = float((predikcija == y).mean())
    f1 = float(f1_score(y, predikcija, average="macro"))
    return gubitak, tacnost, f1


def epsilon_za_klijenta(broj_primera, batch, epohe, dp_sum, broj_ucesca, delta):
    from opacus.accountants import RDPAccountant
    if broj_ucesca == 0:
        return 0.0
    if dp_sum <= 0:
        return float("inf")
    stopa = batch / broj_primera
    koraka = int(np.ceil(epohe * broj_primera / batch)) * broj_ucesca
    racun = RDPAccountant()
    for _ in range(koraka):
        racun.step(noise_multiplier=dp_sum, sample_rate=stopa)
    return racun.get_epsilon(delta=delta)
