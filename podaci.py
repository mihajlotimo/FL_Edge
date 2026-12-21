import io
import os
import urllib.request
import zipfile

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
FOLDER = "data"
HAR = os.path.join(FOLDER, "UCI HAR Dataset")
KES = os.path.join(FOLDER, "har.npz")

AKTIVNOSTI = ["hodanje", "uz stepenice", "niz stepenice", "sedenje", "stajanje", "lezanje"]


def skini_podatke():
    if os.path.exists(HAR):
        return
    os.makedirs(FOLDER, exist_ok=True)
    print("Skidam UCI HAR skup podataka...")
    spoljni = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
    unutrasnji = zipfile.ZipFile(io.BytesIO(spoljni.read("UCI HAR Dataset.zip")))
    unutrasnji.extractall(FOLDER)


def ucitaj_podatke():
    if os.path.exists(KES):
        d = np.load(KES)
        return d["x_train"], d["y_train"], d["s_train"], d["x_test"], d["y_test"]

    skini_podatke()
    x_train = np.loadtxt(os.path.join(HAR, "train", "X_train.txt"), dtype=np.float32)
    y_train = np.loadtxt(os.path.join(HAR, "train", "y_train.txt"), dtype=np.int64) - 1
    s_train = np.loadtxt(os.path.join(HAR, "train", "subject_train.txt"), dtype=np.int64)
    x_test = np.loadtxt(os.path.join(HAR, "test", "X_test.txt"), dtype=np.float32)
    y_test = np.loadtxt(os.path.join(HAR, "test", "y_test.txt"), dtype=np.int64) - 1
    np.savez(KES, x_train=x_train, y_train=y_train, s_train=s_train, x_test=x_test, y_test=y_test)
    return x_train, y_train, s_train, x_test, y_test


def podela_iid(y, broj_klijenata, seed):
    rng = np.random.default_rng(seed)
    indeksi = rng.permutation(len(y))
    return [np.sort(deo) for deo in np.array_split(indeksi, broj_klijenata)]


def podela_dirichlet(y, broj_klijenata, alfa, seed, najmanje=20):
    rng = np.random.default_rng(seed)
    broj_klasa = int(y.max()) + 1
    while True:
        delovi = [[] for _ in range(broj_klijenata)]
        for k in range(broj_klasa):
            indeksi = rng.permutation(np.where(y == k)[0])
            udeli = rng.dirichlet([alfa] * broj_klijenata)
            granice = (np.cumsum(udeli) * len(indeksi)).astype(int)[:-1]
            for i, deo in enumerate(np.split(indeksi, granice)):
                delovi[i].extend(deo.tolist())
        if min(len(d) for d in delovi) >= najmanje:
            return [np.sort(np.array(d)) for d in delovi]


def podela_po_osobi(osobe):
    return [np.where(osobe == o)[0] for o in np.unique(osobe)]


def napravi_podelu(nacin, y, osobe, broj_klijenata, alfa, seed):
    if nacin == "iid":
        return podela_iid(y, broj_klijenata, seed)
    if nacin == "noniid":
        return podela_dirichlet(y, broj_klijenata, alfa, seed)
    if nacin == "osoba":
        return podela_po_osobi(osobe)
    raise ValueError("Nepoznat nacin podele: " + nacin)


def opis_podele(delovi, y):
    broj_klasa = int(y.max()) + 1
    tabela = np.zeros((len(delovi), broj_klasa), dtype=int)
    for i, deo in enumerate(delovi):
        tabela[i] = np.bincount(y[deo], minlength=broj_klasa)
    return tabela


if __name__ == "__main__":
    x_train, y_train, s_train, x_test, y_test = ucitaj_podatke()
    print("Trening:", x_train.shape, "Test:", x_test.shape, "Osoba u treningu:", len(np.unique(s_train)))
    for nacin, alfa in [("iid", 0), ("noniid", 0.5), ("noniid", 0.1), ("osoba", 0)]:
        delovi = napravi_podelu(nacin, y_train, s_train, 30, alfa, 367)
        tabela = opis_podele(delovi, y_train)
        print()
        print(nacin, "alfa =", alfa, "klijenata:", len(delovi))
        print("prvih 5 klijenata (broj primera po aktivnosti):")
        print(tabela[:5])
