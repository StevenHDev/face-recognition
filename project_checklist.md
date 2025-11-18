# Checklist Completa -- Proyecto de Reconocimiento Facial (MediaPipe + Streamlit)

## ✅ 1. Preparación del entorno

- [x] Instalar Python 3.10+
- [x] Crear entorno virtual
- [x] Instalar dependencias:
  - [x] mediapipe
  - [x] opencv-python
  - [x] streamlit
  - [x] numpy
  - [x] scipy
  - [x] pillow
  - [x] scikit-learn (opcional para normalización)

---

## ✅ 2. Estructura del proyecto

- [x] Crear carpetas base:
  - [x] `/modules/`
  - [x] `/data/`
  - [x] `/data/images/`
  - [x] `/data/embeddings/`
  - [x] `/assets/`
- [x] Crear archivo principal: `app.py`

- [x] Crear estructura de archivos:
  - [x] `app.py` (Archivo principal Streamlit)
  - [x] `modules/face_detection.py` (Lógica de MediaPipe)
  - [x] `modules/face_recognition.py` (Comparación, embeddings, normalización)
  - [x] `modules/filters.py` (Filtros, zoom, mejoras)
  - [x] `modules/utils.py` (EMA, cálculos auxiliares)
  - [x] `data/users.csv` (Datos de usuarios)
  - [x] `assets/styles.css` (Estilos opcional)

---

## ✅ 3. Módulo de detección facial (MediaPipe)

- [x] Inicializar FaceMesh o MediaPipe Face Detection
- [x] Procesar cada frame de la cámara
- [x] Obtener:
  - [x] Bounding box
  - [x] 468 landmarks (si se usa FaceMesh)
- [x] Convertir landmarks a formato NumPy
- [x] Normalizar landmarks:
  - [x] Centrado
  - [x] Escalado
  - [x] Ajuste por distancia

---

## ✅ 4. Módulo de reconocimiento facial

- [x] Crear función para calcular embeddings
- [x] Almacenar embedding de cada usuario
- [x] Implementar comparación:
  - [x] Euclidean distance o cosine similarity
- [x] Implementar threshold para determinar coincidencia
- [x] Agregar suavizado EMA:
  - [x] Aplicar EMA a la confianza de reconocimiento
  - [x] Definir α (0.2--0.5 recomendado)

---

## ✅ 5. Mejoras de precisión

- [x] Agregar opción de aumentar resolución:
  - [x] 720p → 1080p cuando está lejos
- [x] Implementar filtros de OpenCV:
  - [x] Gamma correction
  - [x] CLAHE (mejora contraste)
- [x] Implementar zoom automático:
  - [x] Cropear rostro según bounding box
  - [x] Reescalar para mostrar

---

## ✅ 6. Interfaz web con Streamlit

- [x] Crear layout principal con columnas
- [x] Mostrar la cámara en tiempo real
- [x] Crear tarjeta de usuario:
  - [x] Foto
  - [x] Nombre
  - [x] Fecha de registro
- [x] Botones:
  - [x] "Iniciar cámara"
  - [x] "Detener cámara"
  - [x] "Modo Largo Alcance"
- [x] Controles:
  - [x] Slider para el threshold
  - [x] Checkbox para mejorar iluminación
- [x] Integrar estilos:
  - [x] Tema visual
  - [x] CSS opcional
- [x] Mostrar logs:
  - [x] Confianza
  - [x] Estado del reconocimiento

---

## ✅ 7. Persistencia de usuarios

- [x] Crear archivo `users.csv`
- [x] Cuando se registre un usuario:
  - [x] Guardar nombre
  - [x] Guardar fecha
  - [x] Guardar ruta de imagen
  - [x] Guardar embedding en `.npy`
- [x] Función para cargar embeddings al iniciar la app

---

## ✅ 8. Flujo principal de la aplicación

- [x] Cargar cámara
- [x] Procesar frame
- [x] Detectar rostro
- [x] Aplicar mejoras (si activadas)
- [x] Calcular embedding
- [x] Comparar con base de usuarios
- [x] Mostrar resultado en la UI
- [x] Actualizar EMA de confianza

---

## ✅ 9. Pruebas

- [ ] Probar con diferentes distancias
- [ ] Probar con poca luz
- [ ] Probar con ángulos difíciles
- [ ] Ajustar threshold ideal

---

## ✅ 10. Deploy (opcional)

- [ ] Preparar `requirements.txt`
- [ ] Deploy en:
  - [ ] Streamlit Cloud\
  - [ ] Railway\
  - [ ] EC2 / VPS

---

## 🎉 Checklist completada

Con esto tienes una guía completa para construir el proyecto paso a
paso.

##
