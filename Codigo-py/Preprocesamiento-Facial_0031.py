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

# Separar canales de color
azul = img.copy()
verde = img.copy()
rojo = img.copy()

azul[:, :, 1] = 0
azul[:, :, 2] = 0

verde[:, :, 0] = 0
verde[:, :, 2] = 0

rojo[:, :, 0] = 0
rojo[:, :, 1] = 0

# Guardar canales de color
cv2.imwrite("resultados/color_azul.jpg", azul)
cv2.imwrite("resultados/color_verde.jpg", verde)
cv2.imwrite("resultados/color_rojo.jpg", rojo)

# Convertir a escala de grises
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("resultados/escala_grises.jpg", gray)

# Cargar clasificador facial
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Cargar clasificador de ojos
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

# Copiar imagen para dibujar detecciones
img_detections = img.copy()

# Procesar cada rostro
for i, (x, y, w, h) in enumerate(faces_detected):

    # Recortar rostro
    face = gray[y:y+h, x:x+w]
    face_orig = img[y:y+h, x:x+w].copy()

    # Detectar ojos
    eyes = eyes_cascade.detectMultiScale(
        face,
        scaleFactor=1.1,
        minNeighbors=4
    )

    print("Ojos detectados:", len(eyes))

    # PRIMER CUADRO VERDE: ROSTRO
    cv2.rectangle(
        img_detections,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        3
    )

    # SEGUNDO CUADRO VERDE: ZONA DE LOS OJOS
    if len(eyes) > 0:

        ex_min = min(e[0] for e in eyes)
        ey_min = min(e[1] for e in eyes)
        ex_max = max(e[0] + e[2] for e in eyes)
        ey_max = max(e[1] + e[3] for e in eyes)

        cv2.rectangle(
            img_detections,
            (x+ex_min, y+ey_min),
            (x+ex_max, y+ey_max),
            (0, 255, 0),
            3
        )

    # Dibujar rectángulos individuales de los ojos
    for (ex, ey, ew, eh) in eyes:

        cv2.rectangle(
            img_detections,
            (x+ex, y+ey),
            (x+ex+ew, y+ey+eh),
            (255, 0, 0),
            2
        )

    # Guardar rostro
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

    # Recortar con margen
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
    norm_img = np.zeros(
        (300, 300),
        dtype=np.uint8
    )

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

# MOSTRAR TODAS LAS IMAGENES
cv2.imshow("Imagen original a color", img)

cv2.imshow("Canal azul", azul)
cv2.imshow("Canal verde", verde)
cv2.imshow("Canal rojo", rojo)

cv2.imshow("Escala de grises", gray)

cv2.imshow(
    "Deteccion de rostro y ojos - Cuadros verdes",
    img_detections
)

# Esperar tecla para cerrar
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Proceso terminado correctamente.")
print("========== Arevalo Rafael NC:0031 ============")
