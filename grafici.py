import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from podaci import napravi_podelu, ucitaj_podatke

REZULTATI = "rezultati"
SLIKE = "slike"

PLAVA = "#257de0"
NARANDZASTA = "#f47230"
SIVA = "#8a8a8a"
NIJANSE_PLAVE = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
AKTIVNOSTI = ["ходање", "уз степенице", "низ степенице", "седење", "стајање", "лежање"]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def ucitaj(pocetak):
    fajlovi = sorted(glob.glob(os.path.join(REZULTATI, pocetak + "*.csv")))
    if not fajlovi:
        return None
    return pd.concat([pd.read_csv(f) for f in fajlovi], ignore_index=True)


def po_rundi(tabela):
    return tabela.groupby("runda")["tacnost"].mean() * 100


def konacna_tacnost(tabela):
    poslednje = tabela[tabela["runda"] > tabela["runda"].max() - 5]
    po_pokretanju = poslednje.groupby("naziv")["tacnost"].mean() * 100
    return po_pokretanju.mean(), po_pokretanju.std()


def broj(x):
    return str(round(x, 1)).replace(".", ",")


def sacuvaj(fig, ime):
    fig.savefig(os.path.join(SLIKE, ime))
    plt.close(fig)
    print("Sacuvano:", ime)


def slika_iid_noniid():
    fig, ose = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    paneli = [("iid", "IID подела"), ("a0.5", "Non-IID, α = 0,5"), ("a0.1", "Non-IID, α = 0,1")]
    for osa, (oznaka, naslov) in zip(ose, paneli):
        if oznaka == "iid":
            fedavg = ucitaj("E1_fedavg_iid")
            fedprox = ucitaj("E1_fedprox_iid")
            centralno = ucitaj("E0_centralno")
            p = po_rundi(centralno)
            osa.plot(p.index, p.values, color=SIVA, linestyle="--", label="Централизовано")
        else:
            fedavg = ucitaj("E2_fedavg_" + oznaka)
            fedprox = ucitaj("E2_fedprox_" + oznaka)
        p = po_rundi(fedavg)
        osa.plot(p.index, p.values, color=PLAVA, label="FedAvg")
        p = po_rundi(fedprox)
        osa.plot(p.index, p.values, color=NARANDZASTA, label="FedProx (μ = 0,1)")
        osa.set_title(naslov)
        osa.set_xlabel("Рунда")
        osa.set_ylim(0, 100)
    ose[0].set_ylabel("Тачност на тест скупу (%)")
    ose[0].legend(loc="lower right")
    sacuvaj(fig, "slika1_iid_noniid.png")


def slika_mu():
    vrednosti = [("0 (FedAvg)", ucitaj("E2_fedavg_a0.1")), ("0,01", ucitaj("E3_mu0.01")),
                 ("0,1", ucitaj("E2_fedprox_a0.1")), ("1,0", ucitaj("E3_mu1.0"))]
    imena = []
    proseci = []
    odstupanja = []
    for ime, tabela in vrednosti:
        prosek, odstupanje = konacna_tacnost(tabela)
        imena.append(ime)
        proseci.append(prosek)
        odstupanja.append(odstupanje)
    fig, osa = plt.subplots(figsize=(5.5, 3.6))
    boje = [PLAVA, NARANDZASTA, NARANDZASTA, NARANDZASTA]
    osa.bar(imena, proseci, yerr=odstupanja, color=boje, width=0.55, capsize=4)
    for i, prosek in enumerate(proseci):
        osa.text(i, prosek + odstupanja[i] + 2, broj(prosek), ha="center", va="bottom")
    osa.set_xlabel("Параметар μ")
    osa.set_ylabel("Тачност на тест скупу (%)")
    osa.set_ylim(0, 100)
    osa.grid(axis="x", visible=False)
    sacuvaj(fig, "slika2_mu.png")


def slika_klijenti():
    broj = [10, 30, 50]
    fig, ose = plt.subplots(1, 2, figsize=(10, 3.6))
    for algoritam, boja, ime in [("fedavg", PLAVA, "FedAvg"), ("fedprox", NARANDZASTA, "FedProx")]:
        tacnosti = []
        megabajti = []
        for k in broj:
            tabela = ucitaj("E4_" + algoritam + "_k" + str(k))
            tacnosti.append(konacna_tacnost(tabela)[0])
            megabajti.append(tabela["mb"].sum())
        ose[0].plot(broj, tacnosti, color=boja, marker="o", markersize=7, label=ime)
    ose[1].plot(broj, megabajti, color=PLAVA, marker="o", markersize=7)
    for k, mb in zip(broj, megabajti):
        ose[1].text(k - 1.5, mb + 10, str(round(mb)) + " MB", ha="right")
    ose[1].set_xlim(0, 55)
    ose[0].set_ylabel("Тачност на тест скупу (%)")
    ose[0].set_ylim(0, 100)
    ose[1].set_ylabel("Укупан саобраћај за 30 рунди (MB)")
    ose[1].set_ylim(bottom=0)
    for osa in ose:
        osa.set_xlabel("Број клијената")
        osa.set_xticks(broj)
    ose[0].legend(loc="lower right")
    sacuvaj(fig, "slika3_klijenti.png")


def slika_ispadanje():
    procenti = [0.0, 0.2, 0.4, 0.6]
    fig, osa = plt.subplots(figsize=(5.5, 3.6))
    for algoritam, boja, ime in [("fedavg", PLAVA, "FedAvg"), ("fedprox", NARANDZASTA, "FedProx")]:
        tacnosti = []
        for procenat in procenti:
            tabela = ucitaj("E5_" + algoritam + "_drop" + str(procenat))
            tacnosti.append(konacna_tacnost(tabela)[0])
        osa.plot([p * 100 for p in procenti], tacnosti, color=boja, marker="o", markersize=7, label=ime)
    osa.set_xlabel("Проценат клијената који испадну у рунди (%)")
    osa.set_ylabel("Тачност на тест скупу (%)")
    osa.set_xticks([0, 20, 40, 60])
    osa.set_ylim(0, 100)
    osa.legend(loc="lower left")
    sacuvaj(fig, "slika4_ispadanje.png")


def slika_privatnost():
    varijante = [("Без DP", "E6_dp0.0", SIVA),
                 ("C = 1, σ = 0,01", "E6_k1_dp0.01", PLAVA),
                 ("C = 1, σ = 0,5", "E6_dp0.5", PLAVA),
                 ("C = 1, σ = 1,0", "E6_dp1.0", PLAVA),
                 ("C = 1, σ = 2,0", "E6_dp2.0", PLAVA),
                 ("C = 5, σ = 1,0", "E6_k5_dp1.0", NARANDZASTA),
                 ("C = 5, σ = 2,0", "E6_k5_dp2.0", NARANDZASTA)]
    imena = []
    tacnosti = []
    boje = []
    oznake = []
    for ime, naziv, boja in varijante:
        tabela = ucitaj(naziv)
        if tabela is None:
            continue
        epsilon = tabela["epsilon"].iloc[-1]
        imena.append(ime)
        tacnosti.append(konacna_tacnost(tabela)[0])
        boje.append(boja)
        if epsilon == float("inf"):
            oznake.append("")
        elif epsilon > 1000:
            oznake.append("ε > 1000")
        else:
            oznake.append("ε = " + broj(epsilon))
    fig, osa = plt.subplots(figsize=(7, 4))
    pozicije = list(range(len(imena)))[::-1]
    osa.barh(pozicije, tacnosti, color=boje, height=0.6)
    for y, tacnost, oznaka in zip(pozicije, tacnosti, oznake):
        osa.text(tacnost + 1, y, broj(tacnost) + "%   " + oznaka, va="center")
    osa.set_yticks(pozicije)
    osa.set_yticklabels(imena)
    osa.set_xlim(0, 125)
    osa.set_xticks([0, 20, 40, 60, 80, 100])
    osa.set_xlabel("Тачност на тест скупу (%)")
    osa.grid(axis="y", visible=False)
    sacuvaj(fig, "slika5_privatnost.png")


def slika_osobe():
    fig, osa = plt.subplots(figsize=(6, 3.6))
    p = po_rundi(ucitaj("E1_fedavg_iid"))
    osa.plot(p.index, p.values, color=SIVA, linestyle="--", label="FedAvg, IID (поређења ради)")
    p = po_rundi(ucitaj("E7_fedavg_osoba"))
    osa.plot(p.index, p.values, color=PLAVA, label="FedAvg, клијент = особа")
    p = po_rundi(ucitaj("E7_fedprox_osoba"))
    osa.plot(p.index, p.values, color=NARANDZASTA, label="FedProx, клијент = особа")
    osa.set_xlabel("Рунда")
    osa.set_ylabel("Тачност на тест скупу (%)")
    osa.set_ylim(0, 100)
    osa.legend(loc="lower right")
    sacuvaj(fig, "slika6_osobe.png")


def slika_epohe():
    grupe = [("2 локалне епохе", "E2_fedavg_a0.1", "E2_fedprox_a0.1"),
             ("5 локалних епоха", "E8_fedavg_e5", "E8_fedprox_e5")]
    fig, osa = plt.subplots(figsize=(5.5, 3.6))
    for i, (ime, fedavg, fedprox) in enumerate(grupe):
        for pomeraj, naziv, boja, oznaka in [(-0.18, fedavg, PLAVA, "FedAvg"), (0.18, fedprox, NARANDZASTA, "FedProx (μ = 0,1)")]:
            prosek, odstupanje = konacna_tacnost(ucitaj(naziv))
            osa.bar(i + pomeraj, prosek, width=0.34, yerr=odstupanje, capsize=4, color=boja,
                    label=oznaka if i == 0 else None)
            osa.text(i + pomeraj, prosek + odstupanje + 2, broj(prosek), ha="center", va="bottom")
    osa.set_xticks([0, 1])
    osa.set_xticklabels([g[0] for g in grupe])
    osa.set_ylabel("Тачност на тест скупу (%)")
    osa.set_ylim(0, 100)
    osa.grid(axis="x", visible=False)
    osa.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    sacuvaj(fig, "slika7_epohe.png")


def slika_raspodela():
    _, y_train, s_train, _, _ = ucitaj_podatke()
    boje = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig, ose = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for osa, (nacin, alfa, naslov) in zip(ose, [("iid", 0.0, "IID подела"), ("noniid", 0.1, "Non-IID, α = 0,1")]):
        delovi = napravi_podelu(nacin, y_train, s_train, 30, alfa, 1)[:10]
        dno = np.zeros(len(delovi))
        for klasa in range(6):
            broj = np.array([np.sum(y_train[d] == klasa) for d in delovi])
            osa.bar(range(1, len(delovi) + 1), broj, bottom=dno, color=boje[klasa], width=0.7,
                    edgecolor="white", linewidth=1, label=AKTIVNOSTI[klasa])
            dno = dno + broj
        osa.set_title(naslov)
        osa.set_xlabel("Клијент")
        osa.set_xticks(range(1, len(delovi) + 1))
        osa.grid(axis="x", visible=False)
    ose[0].set_ylabel("Број примера")
    ose[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    sacuvaj(fig, "slika0_raspodela.png")


def zbirna_tabela():
    redovi = []
    for grupa in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]:
        tabela = ucitaj(grupa + "_")
        if tabela is None:
            continue
        tabela["konfiguracija"] = tabela["naziv"].str.replace(r"_s\d+$", "", regex=True)
        for konfiguracija, deo in tabela.groupby("konfiguracija", sort=False):
            prosek, odstupanje = konacna_tacnost(deo)
            poslednja = deo[deo["runda"] == deo["runda"].max()]
            red = {"grupa": grupa, "konfiguracija": konfiguracija, "pokretanja": deo["naziv"].nunique(),
                   "tacnost": round(prosek, 2), "odstupanje": round(odstupanje, 2) if deo["naziv"].nunique() > 1 else "",
                   "f1": round(poslednja["f1"].mean(), 3)}
            if "mb" in deo.columns:
                red["mb"] = round(deo.groupby("naziv")["mb"].sum().mean(), 1)
            if "epsilon" in deo.columns:
                red["epsilon"] = round(poslednja["epsilon"].iloc[0], 2)
            redovi.append(red)
    zbir = pd.DataFrame(redovi)
    zbir.to_csv(os.path.join(REZULTATI, "zbirno.csv"), index=False)
    print(zbir.to_string(index=False))


if __name__ == "__main__":
    os.makedirs(SLIKE, exist_ok=True)
    zbirna_tabela()
    slika_raspodela()
    slika_iid_noniid()
    slika_mu()
    slika_klijenti()
    slika_ispadanje()
    slika_privatnost()
    slika_osobe()
    slika_epohe()
