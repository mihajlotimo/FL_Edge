import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from model import Mreza, epsilon_za_klijenta, testiraj, treniraj
from podaci import napravi_podelu, ucitaj_podatke
from simulacija import OSNOVNA_PODESAVANJA, pokreni

REZULTATI = "rezultati"
SEMENA = [1, 2, 3]
DELTA = 1e-5


def napravi_listu():
    lista = []

    for seed in SEMENA:
        lista.append({"grupa": "E1", "naziv": "E1_fedavg_iid_s" + str(seed), "algoritam": "fedavg",
                      "podela": "iid", "seed": seed})
        lista.append({"grupa": "E1", "naziv": "E1_fedprox_iid_s" + str(seed), "algoritam": "fedprox",
                      "mu": 0.1, "podela": "iid", "seed": seed})

    for alfa in [0.5, 0.1]:
        for seed in SEMENA:
            lista.append({"grupa": "E2", "naziv": "E2_fedavg_a" + str(alfa) + "_s" + str(seed),
                          "algoritam": "fedavg", "podela": "noniid", "alfa": alfa, "seed": seed})
            lista.append({"grupa": "E2", "naziv": "E2_fedprox_a" + str(alfa) + "_s" + str(seed),
                          "algoritam": "fedprox", "mu": 0.1, "podela": "noniid", "alfa": alfa, "seed": seed})

    for mu in [0.01, 1.0]:
        for seed in SEMENA:
            lista.append({"grupa": "E3", "naziv": "E3_mu" + str(mu) + "_s" + str(seed), "algoritam": "fedprox",
                          "mu": mu, "podela": "noniid", "alfa": 0.1, "seed": seed})

    for klijenata in [10, 30, 50]:
        for algoritam in ["fedavg", "fedprox"]:
            lista.append({"grupa": "E4", "naziv": "E4_" + algoritam + "_k" + str(klijenata), "algoritam": algoritam,
                          "mu": 0.1, "podela": "noniid", "alfa": 0.5, "klijenata": klijenata, "seed": 1})

    for ispadanje in [0.0, 0.2, 0.4, 0.6]:
        for algoritam in ["fedavg", "fedprox"]:
            lista.append({"grupa": "E5", "naziv": "E5_" + algoritam + "_drop" + str(ispadanje),
                          "algoritam": algoritam, "mu": 0.1, "podela": "noniid", "alfa": 0.5,
                          "ispadanje": ispadanje, "seed": 1})

    for jacina in [0.0, 0.5, 1.0, 2.0]:
        lista.append({"grupa": "E6", "naziv": "E6_dp" + str(jacina), "algoritam": "fedavg", "podela": "iid",
                      "dp_sum": jacina, "seed": 1})
    lista.append({"grupa": "E6", "naziv": "E6_k1_dp0.01", "algoritam": "fedavg", "podela": "iid",
                  "dp_sum": 0.01, "dp_klip": 1.0, "seed": 1})
    for jacina in [1.0, 2.0]:
        lista.append({"grupa": "E6", "naziv": "E6_k5_dp" + str(jacina), "algoritam": "fedavg", "podela": "iid",
                      "dp_sum": jacina, "dp_klip": 5.0, "seed": 1})

    for seed in SEMENA:
        lista.append({"grupa": "E7", "naziv": "E7_fedavg_osoba_s" + str(seed), "algoritam": "fedavg",
                      "podela": "osoba", "seed": seed})
        lista.append({"grupa": "E7", "naziv": "E7_fedprox_osoba_s" + str(seed), "algoritam": "fedprox",
                      "mu": 0.1, "podela": "osoba", "seed": seed})

    for seed in SEMENA:
        lista.append({"grupa": "E8", "naziv": "E8_fedavg_e5_s" + str(seed), "algoritam": "fedavg",
                      "podela": "noniid", "alfa": 0.1, "epohe": 5, "seed": seed})
        lista.append({"grupa": "E8", "naziv": "E8_fedprox_e5_s" + str(seed), "algoritam": "fedprox",
                      "mu": 0.1, "podela": "noniid", "alfa": 0.1, "epohe": 5, "seed": seed})

    return lista


def centralno_ucenje(epohe, seed):
    x_train, y_train, _, x_test, y_test = ucitaj_podatke()
    torch.manual_seed(seed)
    model = Mreza()
    redovi = []
    gubitak, tacnost, f1 = testiraj(model, x_test, y_test)
    redovi.append({"runda": 0, "tacnost": tacnost, "gubitak": gubitak, "f1": f1, "trajanje": 0.0})
    for epoha in range(1, epohe + 1):
        pocetak = time.time()
        treniraj(model, x_train, y_train, 1, OSNOVNA_PODESAVANJA["lr"], OSNOVNA_PODESAVANJA["batch"],
                 seed=seed * 1000 + epoha)
        gubitak, tacnost, f1 = testiraj(model, x_test, y_test)
        redovi.append({"runda": epoha, "tacnost": tacnost, "gubitak": gubitak, "f1": f1,
                       "trajanje": time.time() - pocetak})
    tabela = pd.DataFrame(redovi)
    tabela["naziv"] = "E0_centralno_s" + str(seed)
    tabela["seed"] = seed
    return tabela


def dodaj_epsilon(tabela, podesavanja):
    p = dict(OSNOVNA_PODESAVANJA)
    p.update(podesavanja)
    _, y_train, s_train, _, _ = ucitaj_podatke()
    delovi = napravi_podelu(p["podela"], y_train, s_train, p["klijenata"], p["alfa"], p["seed"])
    velicina = int(np.median([len(d) for d in delovi]))
    epsiloni = []
    for runda in tabela["runda"]:
        ucesca = int(np.ceil(runda * p["udeo"]))
        epsiloni.append(epsilon_za_klijenta(velicina, p["batch"], p["epohe"], p["dp_sum"], ucesca, DELTA))
    tabela["epsilon"] = epsiloni
    return tabela


def main():
    os.makedirs(REZULTATI, exist_ok=True)
    grupe = sys.argv[1:]

    if not grupe or "E0" in grupe:
        for seed in SEMENA:
            putanja = os.path.join(REZULTATI, "E0_centralno_s" + str(seed) + ".csv")
            if not os.path.exists(putanja):
                tabela = centralno_ucenje(OSNOVNA_PODESAVANJA["runde"], seed)
                tabela["grupa"] = "E0"
                tabela.to_csv(putanja, index=False)
                print("Gotovo:", putanja, "tacnost", round(tabela["tacnost"].iloc[-1], 4), flush=True)

    lista = napravi_listu()
    for i, podesavanja in enumerate(lista):
        if grupe and podesavanja["grupa"] not in grupe:
            continue
        putanja = os.path.join(REZULTATI, podesavanja["naziv"] + ".csv")
        if os.path.exists(putanja):
            print("Preskacem:", putanja, flush=True)
            continue

        pocetak = time.time()
        tabela = pokreni(podesavanja)
        if podesavanja["grupa"] == "E6":
            tabela = dodaj_epsilon(tabela, podesavanja)
        tabela["grupa"] = podesavanja["grupa"]
        tabela.to_csv(putanja, index=False)
        print("Gotovo", i + 1, "/", len(lista), ":", podesavanja["naziv"],
              "tacnost", round(tabela["tacnost"].iloc[-1], 4),
              "vreme", round(time.time() - pocetak), "s", flush=True)


if __name__ == "__main__":
    main()
