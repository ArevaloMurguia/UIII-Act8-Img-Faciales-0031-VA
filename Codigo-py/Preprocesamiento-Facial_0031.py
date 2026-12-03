
# Arevalo Rafael NC:0031

import cv2
import numpy as np
import os

print("PREPROCESAMIENTO FACIAL")
print("Persona: Leonardo da Vinci")

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# Cargar imagen a color
img = cv2.imread("leonardo_da_vinci.jpg", cv2.IMREAD_COLOR)

if img is None:
    print("No se encontro la imagen.")
    exit()

# Guardar imagen original
cv2.imwrite("resultados/imagen_original.jpg", img)

# Mostrar canales de color
canal_azul = img[:, :, 0]
canal_verde = img[:, :, 1]
canal_rojo = img[:, :, 2]

cv2.imwrite("resultados/canal_azul.jpg", canal_azul)
cv2.imwrite("resultados/canal_verde.jpg", canal_verde)
cv2.imwrite("resultados/canal_rojo.jpg", canal_rojo)

# Convertir a escala de grises
gray = cv2.imread(
    "leonardo_da_vinci.jpg",
    cv2.IMREAD_GRAYSCALE
)

cv2.imwrite("resultados/escala_grises.jpg", gray)

# Cargar clasificadores
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

# Detectar rostros
faces_detected = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print("Rostros detectados:", len(faces_detected))

# Conservar imagen original para dibujar
img_detections = img.copy()

# Procesar rostros
for i, (x, y, w, h) in enumerate(faces_detected):

    # Recortar rostro
    face = gray[y:y+h, x:x+w]
    face_orig = img[y:y+h, x:x+w].copy()

    # Detectar ojos dentro del rostro
    eyes = eyes_cascade.detectMultiScale(
        face,
        scaleFactor=1.1,
        minNeighbors=4
    )

    print("Ojos detectados:", len(eyes))

    # Dibujar rectángulo del rostro
    cv2.rectangle(
        img_detections,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    # Dibujar rectángulos de los ojos
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            img_detections,
            (x+ex, y+ey),
            (x+ex+ew, y+ey+eh),
            (255, 255, 255),
            2
        )

    # Guardar rostro recortado
    cv2.imwrite(
        f"resultados/rostro_{i}.jpg",
        face
    )

    # Rotar rostro
    rows, cols = face_orig.shape[:2]

    M = cv2.getRotationMatrix2D(
        (cols/2, rows/2),
        0,
        1
    )

    img_rotated = cv2.warpAffine(
        face_orig,
        M,
        (cols, rows)
    )

    cv2.imwrite(
        f"resultados/rostro_rotado_{i}.jpg",
        img_rotated
    )

    # Recorte con margen
    p = 10

    y1 = max(0, y-p)
    y2 = min(gray.shape[0], y+h+p)
    x1 = max(0, x-p)
    x2 = min(gray.shape[1], x+w+p)

    crop = gray[y1:y2, x1:x2]

    cv2.imwrite(
        f"resultados/crop_{i}.jpg",
        crop
    )

    # Redimensionar rostro
    resized = cv2.resize(
        face,
        (224, 224),
        interpolation=cv2.INTER_LINEAR
    )

    cv2.imwrite(
        f"resultados/rostro_redimensionado_{i}.jpg",
        resized
    )

    # Normalizar imagen
    norm_img = np.zeros((300, 300), dtype=np.uint8)

    norm_img = cv2.normalize(
        resized,
        norm_img,
        0,
        255,
        cv2.NORM_MINMAX
    )

    cv2.imwrite(
        f"resultados/rostro_normalizado_{i}.jpg",
        norm_img
    )

    # Normalización para redes neuronales
    normalized = resized.astype(np.float32) / 255.0

    np.save(
        f"resultados/rostro_{i}_normalizado.npy",
        normalized
    )

# Guardar imagen con detecciones
cv2.imwrite(
    "resultados/detecciones.jpg",
    img_detections
)

# Mostrar resultados
cv2.imshow("Imagen original", img)
cv2.imshow("Canal verde", canal_verde)
cv2.imshow("Escala de grises", gray)
cv2.imshow("Deteccion de rostro y ojos", img_detections)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("Proceso terminado correctamente.")
print("========== Arevalo Rafael NC:0031 ============")
