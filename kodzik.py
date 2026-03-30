import cv2
import numpy as np
import rasterio
import matplotlib.pyplot as plt

def popraw_kontrast_hsv(image):
    hsv_img = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_img[:, :, 2] = cv2.equalizeHist(hsv_img[:, :, 2])
    return cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)

#konwersja
def rozdziel_kanaly_rgb(image):
    img_float = image.astype(np.float32)
    b, g, r = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
    return r, g, b

def oblicz_vari(image):
    r, g, b = rozdziel_kanaly_rgb(image)
    with np.errstate(divide='ignore', invalid='ignore'):
        vari = np.where((g + r - b) != 0, (g - r) / (g + r - b), 0)
    return np.nan_to_num(vari)

def oblicz_gli(image):
    r, g, b = rozdziel_kanaly_rgb(image)
    with np.errstate(divide='ignore', invalid='ignore'):
        gli = np.where((2 * g + r + b) != 0, (2 * g - r - b) / (2 * g + r + b), 0)
    return np.nan_to_num(gli)

def oblicz_vigreen(image):
    r, g, _ = rozdziel_kanaly_rgb(image)
    with np.errstate(divide='ignore', invalid='ignore'):
        vi = np.where((g + r) != 0, (g - r) / (g + r), 0)
    return np.nan_to_num(vi)

#progowani do binarnej maski
def generuj_maske_binarna(index_data, threshold):
    return (index_data > threshold).astype(np.uint8)


def oblicz_procent_pokrycia(mask_data):
    return (np.count_nonzero(mask_data) / mask_data.size) * 100

#czerw i podczerw
def wczytaj_pasma_geotiff(filepath):
    with rasterio.open(filepath) as dataset:
        red_band = dataset.read(3).astype(np.float32)
        nir_band = dataset.read(4).astype(np.float32)
    return red_band, nir_band

def oblicz_ndvi(red, nir):
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = np.where((nir + red) != 0, (nir - red) / (nir + red), 0)
    return np.nan_to_num(ndvi)

def progowanie_ndvi(ndvi_data, threshold):
    ndvi_wygladzony = cv2.GaussianBlur(ndvi_data, (5, 5), 0)
    return (ndvi_wygladzony > threshold).astype(np.uint8)


def wizualizuj_wskazniki(dane_slownik, tytul_wskaznika, v_min, v_max, kolory="viridis"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Rozkład przestrzenny wskaźnika: {tytul_wskaznika}", fontsize=16, fontweight='bold')

    for ax, (rok, obraz) in zip(axes.flat, dane_slownik.items()):
        im = ax.imshow(obraz, cmap=kolory, vmin=v_min, vmax=v_max)
        ax.set_title(f"Rok: {rok}", fontsize=12)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()

def wizualizuj_maski(maski_slownik, nazwa, prog):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"Zasięg terenów zielonych - {nazwa} (Próg odcięcia > {prog})", fontsize=14)

    for ax, (rok, maska) in zip(axes.flat, maski_slownik.items()):
        ax.imshow(maska, cmap="Greens", vmin=0, vmax=1)
        ax.set_title(f"Sezon {rok}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    lata_badawcze = [1985, 1993, 2001, 2011]
    sciezki_rgb = {
        1985: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images\1985.png",
        1993: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images\1993.png",
        2001: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images\2001.png",
        2011: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images\2011.png"
    }
    sciezki_tiff = {
        1985: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images_geotiff\1985api.tif",
        1993: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images_geotiff\1993api.tif",
        2001: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images_geotiff\2001api.tif",
        2011: r"C:\Users\lukas\Desktop\jeden\Analiza_obrazow\deforestation_analysis\images_geotiff\2011api.tif"
    }

   #odcienia z ortginalu
    progi = {
        "VARI": 0.05,
        "GLI": 0.07,
        "VIGREEN": 0.04,
        "NDVI": 0.57
    }

    obrazy_rgb_eq = {}
    wyniki_vari = {}
    wyniki_gli = {}
    wyniki_vigreen = {}

    for rok in lata_badawcze:
        img_raw = cv2.imread(sciezki_rgb[rok])
        img_eq = popraw_kontrast_hsv(img_raw)
        obrazy_rgb_eq[rok] = img_eq
        wyniki_vari[rok] = oblicz_vari(img_raw)
        wyniki_gli[rok] = oblicz_gli(img_raw)
        wyniki_vigreen[rok] = oblicz_vigreen(img_raw)

    #rysowanie
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Zdjęcia RGB po poprawie kontrastu (Equalizacja histogramu)", fontsize=15)
    for ax, (rok, img) in zip(axes.flat, obrazy_rgb_eq.items()):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Zobrazowanie z roku {rok}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


    #wskazniki
    def pobierz_zakresy(dane_slownik):
        zbiorcze = np.concatenate([arr.ravel() for arr in dane_slownik.values()])
        return np.percentile(zbiorcze, [2, 98])

    vmin_v, vmax_v = pobierz_zakresy(wyniki_vari)
    vmin_g, vmax_g = pobierz_zakresy(wyniki_gli)
    vmin_vi, vmax_vi = pobierz_zakresy(wyniki_vigreen)
    wizualizuj_wskazniki(wyniki_vari, "VARI", vmin_v, vmax_v, kolory="Spectral")
    wizualizuj_wskazniki(wyniki_gli, "GLI", vmin_g, vmax_g, kolory="Spectral")
    wizualizuj_wskazniki(wyniki_vigreen, "VIGREEN", vmin_vi, vmax_vi, kolory="Spectral")
    #mask
    maski_vari = {rok: generuj_maske_binarna(wyniki_vari[rok], progi["VARI"]) for rok in lata_badawcze}
    maski_gli = {rok: generuj_maske_binarna(wyniki_gli[rok], progi["GLI"]) for rok in lata_badawcze}
    maski_vigreen = {rok: generuj_maske_binarna(wyniki_vigreen[rok], progi["VIGREEN"]) for rok in lata_badawcze}
    wizualizuj_maski(maski_vari, "VARI", progi["VARI"])
    wizualizuj_maski(maski_gli, "GLI", progi["GLI"])
    wizualizuj_maski(maski_vigreen, "VIGREEN", progi["VIGREEN"])

    #%udzial
    pokrycie_vari = [oblicz_procent_pokrycia(maski_vari[r]) for r in lata_badawcze]
    pokrycie_gli = [oblicz_procent_pokrycia(maski_gli[r]) for r in lata_badawcze]
    pokrycie_vigreen = [oblicz_procent_pokrycia(maski_vigreen[r]) for r in lata_badawcze]

    #zmiany rgb
    plt.figure(figsize=(11, 6))
    plt.plot(lata_badawcze, pokrycie_vari, marker="s", linestyle="--", linewidth=2.5, color="#1f77b4",
             label="IVARI")
    plt.plot(lata_badawcze, pokrycie_gli, marker="^", linestyle="-.", linewidth=2.5, color="#ff7f0e",
             label="GLI")
    plt.plot(lata_badawcze, pokrycie_vigreen, marker="o", linestyle="-", linewidth=2.5, color="#2ca02c",
             label="VIGREEN")

    plt.xlabel("lata obserwacji", fontsize=12)
    plt.ylabel("Powierzchnia szaty roślinnej %", fontsize=12)
    plt.title("dynamika zmian wylesiania (na podstawie danych rgb)", fontsize=14, fontweight='bold')
    plt.ylim(0, 100)
    plt.xticks(lata_badawcze)
    plt.yticks(np.arange(0, 101, 10))
    plt.grid(color='gray', linestyle=':', linewidth=0.8, alpha=0.6)
    plt.legend(loc="lower left", fontsize=11)
    plt.tight_layout()
    plt.show()
    wyniki_ndvi = {}
    for rok in lata_badawcze:
        red_b, nir_b = wczytaj_pasma_geotiff(sciezki_tiff[rok])
        wyniki_ndvi[rok] = oblicz_ndvi(red_b, nir_b)

    #staty
    wszystkie_wartosci_ndvi = np.concatenate([arr.ravel() for arr in wyniki_ndvi.values()])
    print("percentyle dla wskaźnika NDVI (1%, 50%, 99%):",
          np.percentile(wszystkie_wartosci_ndvi, [1, 50, 99]))

    wizualizuj_wskazniki(wyniki_ndvi, "NDVI (Znormalizowany Różnicowy Wskaźnik Wegetacji)", -1, 1, kolory="RdYlGn")

    # mask i % ndvi
    maski_ndvi = {rok: progowanie_ndvi(wyniki_ndvi[rok], progi["NDVI"]) for rok in lata_badawcze}
    wizualizuj_maski(maski_ndvi, "NDVI", progi["NDVI"])
    pokrycie_ndvi = [oblicz_procent_pokrycia(maski_ndvi[r]) for r in lata_badawcze]
    plt.figure(figsize=(10, 5))
    plt.plot(lata_badawcze, pokrycie_ndvi, marker="D", markersize=8, color="#d62728", linewidth=3, label="NDVI")

    #wykresik
    plt.xlabel("Rok analizy", fontsize=12)
    plt.ylabel("Procentowe pokrycie roślinnością [%]", fontsize=12)
    plt.title("Trend wylesiania obszaru wyznaczony metodą NDVI", fontsize=14, fontweight='bold')
    plt.ylim(0, 100)
    plt.xticks(lata_badawcze)
    plt.yticks(np.arange(0, 101, 10))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.fill_between(lata_badawcze, pokrycie_ndvi, color="#d62728", alpha=0.1)  # Dodano wypełnienie pod wykresem
    plt.legend()
    plt.tight_layout()
    plt.show()