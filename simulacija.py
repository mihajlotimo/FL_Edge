import random
import time

import pandas as pd
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx
from flwr.simulation import run_simulation

from model import Mreza, broj_parametara, testiraj, treniraj
from podaci import napravi_podelu, ucitaj_podatke

OSNOVNA_PODESAVANJA = {
    "naziv": "proba",
    "algoritam": "fedavg",
    "mu": 0.0,
    "podela": "iid",
    "alfa": 0.5,
    "klijenata": 30,
    "udeo": 0.5,
    "runde": 30,
    "epohe": 2,
    "lr": 0.05,
    "batch": 32,
    "ispadanje": 0.0,
    "dp_sum": 0.0,
    "dp_klip": 1.0,
    "seed": 367,
}


def prebroj_klijente(zapisi, kljuc):
    primera = 0
    for zapis in zapisi:
        for metrike in zapis.metric_records.values():
            primera += metrike[kljuc]
    return MetricRecord({"klijenata": len(zapisi), "primera": primera})


def napravi_klijenta(p, delovi):
    app = ClientApp()

    @app.train()
    def train(msg: Message, context: Context):
        torch.set_num_threads(1)
        broj = context.node_config["partition-id"]
        runda = msg.content["config"]["server-round"]

        kocka = random.Random(p["seed"] * 100000 + runda * 1000 + broj)
        if kocka.random() < p["ispadanje"]:
            raise RuntimeError("Klijent " + str(broj) + " je ispao u rundi " + str(runda))

        x_train, y_train, _, _, _ = ucitaj_podatke()
        deo = delovi[broj]
        mu = 0.0
        if "proximal-mu" in msg.content["config"]:
            mu = msg.content["config"]["proximal-mu"]

        model = Mreza()
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
        n = treniraj(model, x_train[deo], y_train[deo], p["epohe"], p["lr"], p["batch"],
                     mu=mu, dp_sum=p["dp_sum"], dp_klip=p["dp_klip"], seed=p["seed"] + runda * 1000 + broj)

        odgovor = RecordDict({
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord({"num-examples": n}),
        })
        return Message(content=odgovor, reply_to=msg)

    return app


def napravi_server(p, redovi):
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context):
        _, _, _, x_test, y_test = ucitaj_podatke()
        torch.manual_seed(p["seed"])
        model = Mreza()

        if p["algoritam"] == "fedprox":
            strategija = FedProx(fraction_train=p["udeo"], fraction_evaluate=0.0, min_train_nodes=2,
                                 min_available_nodes=p["klijenata"], proximal_mu=p["mu"],
                                 train_metrics_aggr_fn=prebroj_klijente)
        else:
            strategija = FedAvg(fraction_train=p["udeo"], fraction_evaluate=0.0, min_train_nodes=2,
                                min_available_nodes=p["klijenata"], train_metrics_aggr_fn=prebroj_klijente)

        pocetak = [time.time()]

        def ocena(runda, tezine):
            globalni = Mreza()
            globalni.load_state_dict(tezine.to_torch_state_dict())
            gubitak, tacnost, f1 = testiraj(globalni, x_test, y_test)
            sada = time.time()
            redovi.append({"runda": runda, "tacnost": tacnost, "gubitak": gubitak, "f1": f1,
                           "trajanje": sada - pocetak[0]})
            pocetak[0] = sada
            return MetricRecord({"tacnost": tacnost, "gubitak": gubitak})

        rezultat = strategija.start(grid=grid, initial_arrays=ArrayRecord(model.state_dict()),
                                    num_rounds=p["runde"], evaluate_fn=ocena)

        for red in redovi:
            metrike = rezultat.train_metrics_clientapp.get(red["runda"])
            red["vratilo"] = metrike["klijenata"] if metrike else 0

    return app


def pokreni(podesavanja):
    p = dict(OSNOVNA_PODESAVANJA)
    p.update(podesavanja)

    x_train, y_train, s_train, _, _ = ucitaj_podatke()
    delovi = napravi_podelu(p["podela"], y_train, s_train, p["klijenata"], p["alfa"], p["seed"])
    p["klijenata"] = len(delovi)

    redovi = []
    run_simulation(
        server_app=napravi_server(p, redovi),
        client_app=napravi_klijenta(p, delovi),
        num_supernodes=p["klijenata"],
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )

    tabela = pd.DataFrame(redovi)
    poslato = max(int(p["klijenata"] * p["udeo"]), 2)
    velicina_mb = broj_parametara(Mreza()) * 4 / 1024 / 1024
    tabela["poslato"] = [0 if r == 0 else poslato for r in tabela["runda"]]
    tabela["mb"] = (tabela["poslato"] + tabela["vratilo"]) * velicina_mb
    for kljuc in ["naziv", "algoritam", "mu", "podela", "alfa", "klijenata", "udeo", "ispadanje", "dp_sum", "dp_klip", "epohe", "seed"]:
        tabela[kljuc] = p[kljuc]
    return tabela


if __name__ == "__main__":
    t = time.time()
    tabela = pokreni({"naziv": "proba", "runde": 3, "klijenata": 10})
    print(tabela[["runda", "tacnost", "f1", "trajanje", "poslato", "vratilo", "mb"]])
    print("Ukupno sekundi:", round(time.time() - t, 1))
