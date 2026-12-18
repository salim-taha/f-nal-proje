# CNN Handwritten Digit Recognition

El yazisi rakamlarini (0-9) CNN kullanarak tanimlayan Python projesi.

## Teknolojiler
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Pillow

## Veri seti
MNIST veri seti, TensorFlow/Keras tarafindan ilk egitimde otomatik indirilir.

## Kurulum

Windows PowerShell veya CMD:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Modeli egitme

```bash
python train.py
```

Egitim sonunda model `models/digit_model.keras` konumuna kaydedilir.

## Rakam tahmini

```bash
python predict.py
```

Ardindan gorsel dosyasinin yolunu girin. Alternatif olarak:

```bash
python predict.py digit.png
```

## Gorsel ipuclari
- Tek bir rakam kullanin.
- Rakam koyu renkte, arka plan acik renkte olabilir.
- Rakam gorselin ortasinda ve okunakli olsun.
- Tahmin kodu goruntuyu MNIST'in 28x28 formatina donusturur.
