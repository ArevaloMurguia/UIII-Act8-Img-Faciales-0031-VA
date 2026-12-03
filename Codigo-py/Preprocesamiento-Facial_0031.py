#   Arevalo Rafael NC:0031
import cv2
import numpy as np
import os

print("PREPROCESAMIENTO FACIAL")
print("Persona: Leonardo da Vinci")

# Cargar imagen
img = cv2.imread("leonardo_da_vinci.jpg")

if img is None:
    print("No se encontro la imagen.")
    exit()

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# Convertir a escala de grises
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("resultados/escala_grises.jpg", gray)

# Cargar clasificador facial
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Cargar clasificador de ojos
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

# Detectar rostros
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=4,
    minSize=(30, 30)
)

print("Rostros detectados:", len(faces))

# Procesar cada rostro
for i, (x, y, w, h) in enumerate(faces):

    # Recortar rostro
    face = gray[y:y+h, x:x+w]

    # Detectar ojos
    eyes = eye_cascade.detectMultiScale(
        face,
        scaleFactor=1.1,
        minNeighbors=4
    )

    print("Ojos detectados:", len(eyes))

    # Dibujar rectangulo del rostro
    cv2.rectangle(
        img,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    # Dibujar rectangulos de los ojos
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            img,
            (x+ex, y+ey),
            (x+ex+ew, y+ey+eh),
            (255, 0, 0),
            2
        )

    # Redimensionar rostro
    resized = cv2.resize(
        face,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    # Normalizar imagen
    normalized = resized.astype(
        np.float32
    ) / 255.0

    # Guardar rostro
    cv2.imwrite(
        f"resultados/rostro_{i}.jpg",
        resized
    )

    np.save(
        f"resultados/rostro_{i}_normalizado.npy",
        normalized
    )

# Guardar imagen con detecciones
cv2.imwrite(
    "resultados/detecciones.jpg",
    img
)

print("Proceso terminado correctamente.")

# Mostrar resultados
cv2.imshow("Leonardo da Vinci - Deteccion", img)
cv2.imshow("Escala de grises", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("========== Arevalo Rafael NC:0031 ============")