import sys
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, ImageChops

MODEL_PATH = "models/digit_model.keras"

def prepare_image(path):
    image = Image.open(path).convert("L")
    image = ImageOps.autocontrast(image)

    # MNIST: siyah arka plan, beyaz rakam.
    # Acik renkli arka planli kagit fotograflarini otomatik ters cevir.
    pixels = np.asarray(image)
    if pixels.mean() > 127:
        image = ImageOps.invert(image)

    # Rakam disindaki boslugu kirp ve 20x20 alana ortala.
    image = image.point(lambda p: 255 if p > 40 else 0)
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)

    image.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28), 0)
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2
    canvas.paste(image, (x, y))

    array = np.asarray(canvas, dtype="float32") / 255.0
    return array.reshape(1, 28, 28, 1)

def main():
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Gorsel dosyasinin yolunu girin: ").strip().strip('"')

    model = tf.keras.models.load_model(MODEL_PATH)
    image = prepare_image(image_path)
    probabilities = model.predict(image, verbose=0)[0]

    digit = int(np.argmax(probabilities))
    confidence = float(probabilities[digit] * 100)

    print("------------------------------")
    print(f"Tahmin edilen rakam: {digit}")
    print(f"Guven skoru: %{confidence:.2f}")
    print("------------------------------")

if __name__ == "__main__":
    main()
