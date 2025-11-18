# 🎭 Sistema de Reconocimiento Facial

Sistema de reconocimiento facial en tiempo real desarrollado con **MediaPipe**, **OpenCV** y **Streamlit**. Permite detectar, registrar y reconocer rostros mediante embeddings de landmarks faciales.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-latest-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-latest-red.svg)

## ✨ Características

- 📹 **Captura de video en tiempo real** con OpenCV
- 👤 **Detección facial** usando MediaPipe FaceMesh (468 landmarks)
- 🧠 **Reconocimiento facial** mediante embeddings normalizados
- 📊 **Interfaz web intuitiva** con Streamlit
- 💾 **Persistencia de datos** en CSV y archivos .npy
- 🎨 **Mejoras de imagen** (corrección gamma, CLAHE)
- 🔍 **Zoom automático** sobre rostros detectados
- 📈 **Suavizado EMA** para confianza estable
- 🎯 **Umbral ajustable** de reconocimiento
- 🔭 **Modo largo alcance** (720p/1080p)

## 🚀 Instalación

### Prerrequisitos

- Python 3.10 o superior
- pip (gestor de paquetes de Python)
- Cámara web

### Pasos de instalación

1. **Clonar el repositorio**

```bash
git clone https://github.com/tu-usuario/face-recognition.git
cd face-recognition
```

2. **Crear y activar entorno virtual**

**En macOS/Linux:**

```bash
python3 -m venv face
source face/bin/activate
```

**En Windows:**

```bash
python -m venv face
face\Scripts\activate
```

3. **Instalar dependencias**

```bash
pip install mediapipe opencv-python streamlit numpy scipy pillow scikit-learn
```

O usando el archivo requirements.txt:

```bash
pip install -r requirements.txt
```

## 🎮 Uso

### Iniciar la aplicación

```bash
streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador en `http://localhost:8501`

### Registrar un nuevo usuario

1. Ingresa el nombre del usuario en el campo de texto
2. Haz clic en **"Tomar foto"** para capturar una imagen
3. Asegúrate de que tu rostro esté bien iluminado y centrado
4. Presiona **"Guardar Usuario"**
5. El sistema detectará tu rostro y guardará el embedding

### Reconocer usuarios

1. Haz clic en **"Iniciar Cámara"**
2. El sistema detectará y reconocerá automáticamente a los usuarios registrados
3. La confianza del reconocimiento se muestra en tiempo real
4. Puedes ajustar el umbral de reconocimiento desde el panel de configuración

## 📁 Estructura del Proyecto

```
face-recognition/
├── app.py                      # Aplicación principal de Streamlit
├── modules/                    # Módulos del sistema
│   ├── __init__.py
│   ├── face_detection.py      # Detección facial con MediaPipe
│   ├── face_recognition.py    # Reconocimiento y embeddings
│   ├── filters.py             # Filtros y mejoras de imagen
│   └── utils.py               # Utilidades (EMA, cálculos)
├── data/                       # Datos del sistema
│   ├── users.csv              # Base de datos de usuarios
│   ├── images/                # Fotos de usuarios registrados
│   └── embeddings/            # Embeddings faciales (.npy)
├── assets/                     # Recursos
│   └── styles.css             # Estilos CSS personalizados
├── face/                       # Entorno virtual (no incluir en git)
├── README.md                   # Este archivo
└── requirements.txt           # Dependencias del proyecto
```

## ⚙️ Configuración

### Panel de Control

- **🎯 Umbral de Reconocimiento:** Ajusta la sensibilidad (0.0 - 1.0)

  - Valores más altos = reconocimiento más estricto
  - Recomendado: 0.6 - 0.7

- **💡 Mejorar Iluminación:** Aplica corrección gamma
- **🌗 Mejorar Contraste:** Aplica CLAHE
- **📍 Mostrar Landmarks:** Visualiza los 468 puntos faciales
- **🔭 Modo Largo Alcance:** Aumenta resolución a 1080p
- **🔍 Zoom Automático:** Amplía el rostro detectado

## 🔧 Tecnologías Utilizadas

- **[MediaPipe](https://google.github.io/mediapipe/)** - Detección facial y extracción de landmarks
- **[OpenCV](https://opencv.org/)** - Procesamiento de video e imagen
- **[Streamlit](https://streamlit.io/)** - Framework de interfaz web
- **[NumPy](https://numpy.org/)** - Operaciones numéricas
- **[SciPy](https://scipy.org/)** - Cálculos científicos
- **[scikit-learn](https://scikit-learn.org/)** - Normalización y métricas

## 📊 Cómo Funciona

1. **Detección Facial:** MediaPipe FaceMesh detecta rostros y extrae 468 landmarks 3D
2. **Normalización:** Los landmarks se centran y escalan para ser invariantes a posición/tamaño
3. **Embedding:** Se crea un vector de características a partir de los landmarks normalizados
4. **Comparación:** Se usa similitud coseno o distancia euclidiana para comparar embeddings
5. **Suavizado EMA:** Se aplica promedio móvil exponencial a la confianza para estabilidad
6. **Reconocimiento:** Si la similitud supera el umbral, se reconoce al usuario

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📝 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

## 👨‍💻 Autor

**Steven Herrera**

## 🙏 Agradecimientos

- Google MediaPipe por la increíble librería de detección facial
- Comunidad de Streamlit por el excelente framework
- OpenCV por las herramientas de procesamiento de imagen

## 📞 Soporte

Si encuentras algún problema o tienes sugerencias, por favor abre un [issue](https://github.com/tu-usuario/face-recognition/issues).

---

⭐ Si este proyecto te fue útil, considera darle una estrella en GitHub!
