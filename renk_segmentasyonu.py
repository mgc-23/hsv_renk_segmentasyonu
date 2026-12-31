from pathlib import Path
import cv2
import numpy as np

klasor = Path(__file__).resolve().parent
cikti_koku = klasor / "ciktilar"

hedef_adlar = ["Kahve", "kitaplar", "meyveler"]
uzantilar = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

sari_min = np.array([18, 90, 90], dtype=np.uint8)
sari_max = np.array([35, 255, 255], dtype=np.uint8)


def dosya_bul(dosya_adi: str) -> Path | None:
    tam_yol = klasor / dosya_adi
    if tam_yol.is_file():
        return tam_yol

    for uzanti in uzantilar:
        aday = klasor / f"{dosya_adi}{uzanti}"
        if aday.is_file():
            return aday

    for dosya in klasor.iterdir():
        if dosya.is_file() and dosya.stem.lower() == dosya_adi.lower():
            if dosya.suffix.lower() in (".jpg", ".jpeg", ".png"):
                return dosya

    return None


def resim_oku(yol: Path) -> np.ndarray | None:
    try:
        veri = np.fromfile(str(yol), dtype=np.uint8)
        if veri.size == 0:
            return None
        return cv2.imdecode(veri, cv2.IMREAD_COLOR)
    except Exception:
        return None


def yan_yana_goster(
    isim: str,
    orijinal: np.ndarray,
    maske: np.ndarray,
    sonuc: np.ndarray,
    cikti_klasoru: Path,
    yukseklik: int = 540,
) -> None:
    if maske.ndim == 2:
        maske_bgr = cv2.cvtColor(maske, cv2.COLOR_GRAY2BGR)
    else:
        maske_bgr = maske

    def boyutlandir(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        yeni_w = max(1, int(w * (yukseklik / h)))
        return cv2.resize(img, (yeni_w, yukseklik), interpolation=cv2.INTER_AREA)

    ayirici = np.full((yukseklik, 12, 3), 30, dtype=np.uint8)
    kolaj = np.hstack(
        [
            boyutlandir(orijinal),
            ayirici,
            boyutlandir(maske_bgr),
            ayirici,
            boyutlandir(sonuc),
        ]
    )

    kolaj_yolu = cikti_klasoru / f"{isim}_kolaj.png"
    cv2.imwrite(str(kolaj_yolu), kolaj)

    baslik = f"{isim} - Orijinal | Maske | Sonuc"
    cv2.namedWindow(baslik, cv2.WINDOW_NORMAL)
    cv2.imshow(baslik, kolaj)
    cv2.moveWindow(baslik, 80, 60)


def resim_isle(dosya_adi: str) -> None:
    giris_yolu = dosya_bul(dosya_adi)
    if giris_yolu is None:
        print(f"[UYARI] Dosya bulunamadi: {dosya_adi}")
        return

    resim = resim_oku(giris_yolu)
    if resim is None:
        print(f"[UYARI] Okunamadi: {giris_yolu}")
        return

    hsv = cv2.cvtColor(resim, cv2.COLOR_BGR2HSV)
    maske = cv2.inRange(hsv, sari_min, sari_max)
    sonuc = cv2.bitwise_and(resim, resim, mask=maske)

    isim = giris_yolu.stem
    cikti_klasoru = cikti_koku / isim
    cikti_klasoru.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(cikti_klasoru / f"{isim}_orijinal.png"), resim)
    cv2.imwrite(str(cikti_klasoru / f"{isim}_maske.png"), maske)
    cv2.imwrite(str(cikti_klasoru / f"{isim}_sonuc.png"), sonuc)

    beyaz_piksel = int(cv2.countNonZero(maske))
    oran = (beyaz_piksel / maske.size) * 100.0
    print(f"[OK] {giris_yolu.name} -> maskeli alan: %{oran:.2f} (cikti: {cikti_klasoru})")

    yan_yana_goster(isim, resim, maske, sonuc, cikti_klasoru)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main() -> None:
    cikti_koku.mkdir(parents=True, exist_ok=True)
    for ad in hedef_adlar:
        resim_isle(ad)


if __name__ == "__main__":
    main()
