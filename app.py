import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import pandas as pd
from datetime import datetime
from PIL import Image
import time

# Importar módulos personalizados
from modules.face_detection import FaceDetector
from modules.face_recognition import FaceRecognizer
from modules.filters import enhance_frame, crop_and_zoom_face, resize_frame
from modules.utils import EMA, calculate_face_distance, format_confidence, get_timestamp

# Configuración de la página
st.set_page_config(
    page_title="Reconocimiento Facial",
    page_icon="👤",
    layout="wide"
)

# Cargar CSS personalizado
def load_css():
    css_file = Path("assets/styles.css")
    if css_file.exists():
        with open(css_file) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Inicializar estado de sesión
def init_session_state():
    if 'camera_active' not in st.session_state:
        st.session_state.camera_active = False
    if 'face_detector' not in st.session_state:
        st.session_state.face_detector = FaceDetector()
    if 'face_recognizer' not in st.session_state:
        st.session_state.face_recognizer = FaceRecognizer(threshold=0.6)
        # Cargar usuarios existentes
        st.session_state.face_recognizer.load_users("data/embeddings")
    if 'confidence_ema' not in st.session_state:
        st.session_state.confidence_ema = EMA(alpha=0.3)
    if 'logs' not in st.session_state:
        st.session_state.logs = []
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None
    if 'stop_camera' not in st.session_state:
        st.session_state.stop_camera = False

# Cargar usuarios desde CSV
def load_users_data():
    csv_path = Path("data/users.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        return df
    return pd.DataFrame(columns=['user_id', 'name', 'date', 'image_path', 'embedding_path'])

# Guardar usuario en CSV
def save_user_to_csv(user_id, name, image_path, embedding_path):
    csv_path = Path("data/users.csv")
    date = get_timestamp()
    
    new_data = pd.DataFrame([{
        'user_id': user_id,
        'name': name,
        'date': date,
        'image_path': image_path,
        'embedding_path': embedding_path
    }])
    
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = pd.concat([df, new_data], ignore_index=True)
    else:
        df = new_data
    
    df.to_csv(csv_path, index=False)

# Agregar log
def add_log(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{timestamp}] {message}")
    if len(st.session_state.logs) > 10:
        st.session_state.logs.pop(0)

# Procesar frame de video
def process_frame(frame, improve_lighting, improve_contrast, show_landmarks, long_range, auto_zoom=False):
    """Procesa un frame de video y realiza detección/reconocimiento"""
    
    original_frame = frame.copy()
    
    # Aplicar mejoras de imagen si está activado
    if improve_lighting or improve_contrast:
        frame = enhance_frame(frame, improve_lighting, improve_contrast)
    
    # Detección facial
    detection_result = st.session_state.face_detector.detect_faces(frame)
    
    if detection_result is None:
        st.session_state.current_user = None
        return original_frame, None
    
    bbox = detection_result['bbox']
    landmarks = detection_result['landmarks']
    raw_landmarks = detection_result['raw_landmarks']
    
    # Aplicar zoom automático si está activado
    display_frame = frame.copy()
    if auto_zoom:
        try:
            zoomed = crop_and_zoom_face(frame, bbox, zoom_factor=2.0)
            if zoomed is not None and zoomed.size > 0:
                # Redimensionar al tamaño original para mostrar
                h, w = frame.shape[:2]
                display_frame = cv2.resize(zoomed, (w, h))
        except:
            display_frame = frame
    
    # Dibujar bounding box en el frame de visualización
    x, y, w, h = bbox
    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Dibujar landmarks si está activado
    if show_landmarks:
        display_frame = st.session_state.face_detector.draw_landmarks(display_frame, raw_landmarks)
    
    # Normalizar landmarks
    normalized_landmarks = st.session_state.face_detector.normalize_landmarks(landmarks)
    
    # Crear embedding
    embedding = st.session_state.face_recognizer.create_embedding(normalized_landmarks)
    
    # Reconocimiento
    recognition_result = st.session_state.face_recognizer.recognize(embedding)
    
    if recognition_result:
        # Usuario reconocido
        name = recognition_result['name']
        confidence = recognition_result['confidence']
        
        # Aplicar EMA a la confianza
        smoothed_confidence = st.session_state.confidence_ema.update(confidence)
        
        # Dibujar información en el frame
        color = (0, 255, 0) if smoothed_confidence >= 0.7 else (0, 165, 255)
        cv2.putText(display_frame, f"{name}", (x, y - 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(display_frame, f"Confianza: {format_confidence(smoothed_confidence)}", 
                   (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        st.session_state.current_user = recognition_result
    else:
        # No reconocido
        cv2.putText(display_frame, "Desconocido", (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        st.session_state.current_user = None
        st.session_state.confidence_ema.reset()
    
    # Calcular distancia
    distance = calculate_face_distance(bbox, frame.shape[1])
    cv2.putText(display_frame, f"Distancia: {distance}", (x, y + h + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return display_frame, embedding

# Capturar y registrar usuario
def register_user(frame, embedding, name):
    """Registra un nuevo usuario"""
    users_df = load_users_data()
    user_id = f"user_{len(users_df) + 1}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    # Guardar imagen
    image_dir = Path("data/images")
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{user_id}.jpg"
    cv2.imwrite(str(image_path), frame)
    
    # Guardar embedding
    embedding_path = f"data/embeddings/{user_id}.npy"
    st.session_state.face_recognizer.save_embedding(user_id, embedding, "data/embeddings")
    
    # Agregar a la base de datos del reconocedor
    date = get_timestamp()
    st.session_state.face_recognizer.add_user(user_id, name, embedding, date, str(image_path))
    
    # Guardar en CSV
    save_user_to_csv(user_id, name, str(image_path), embedding_path)
    
    add_log(f"Usuario '{name}' registrado exitosamente")
    return user_id

def main():
    load_css()
    init_session_state()
    
    st.title("🎭 Sistema de Reconocimiento Facial")
    st.markdown("### MediaPipe + Streamlit")
    st.markdown("---")
    
    # Layout principal con columnas
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("⚙️ Configuración")
        
        # Slider de threshold
        threshold = st.slider(
            "🎯 Umbral de Reconocimiento",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
            help="Mayor valor = más estricto"
        )
        st.session_state.face_recognizer.update_threshold(threshold)
        
        # Opciones de mejora
        st.markdown("#### 🎨 Mejoras de Imagen")
        improve_lighting = st.checkbox("💡 Mejorar Iluminación", value=True)
        improve_contrast = st.checkbox("🌗 Mejorar Contraste", value=True)
        show_landmarks = st.checkbox("📍 Mostrar Landmarks", value=False)
        long_range = st.checkbox("🔭 Modo Largo Alcance")
        auto_zoom = st.checkbox("🔍 Zoom Automático", value=False, help="Amplía el rostro detectado")
        
        st.markdown("---")
        
        # Métricas
        st.subheader("📊 Estadísticas")
        users_df = load_users_data()
        
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric("👥 Usuarios", len(users_df))
        with metric_col2:
            confidence_val = st.session_state.confidence_ema.get()
            st.metric("🎯 Confianza", format_confidence(confidence_val))
        
        # Logs
        st.markdown("---")
        st.subheader("📝 Logs del Sistema")
        log_container = st.container()
        with log_container:
            if st.session_state.logs:
                st.code("\n".join(st.session_state.logs), language=None)
            else:
                st.text("Sin actividad reciente...")
    
    with col1:
        st.subheader("📹 Cámara en Tiempo Real")
        
        # Controles de cámara
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        
        with col_btn1:
            if st.button("🎥 Iniciar Cámara", use_container_width=True):
                st.session_state.camera_active = True
                st.session_state.stop_camera = False
                add_log("Cámara iniciada")
        
        with col_btn2:
            if st.button("⏹️ Detener Cámara", use_container_width=True):
                st.session_state.camera_active = False
                st.session_state.stop_camera = True
                st.session_state.confidence_ema.reset()
                add_log("Cámara detenida")
        
        # Placeholder para video
        video_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # Procesamiento de video en tiempo real
        if st.session_state.camera_active:
            # Abrir cámara
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                status_placeholder.error("❌ No se pudo acceder a la cámara")
                st.session_state.camera_active = False
            else:
                # Configurar resolución
                if long_range:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                else:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                
                # Loop continuo de video
                import time
                frame_count = 0
                while st.session_state.camera_active and not st.session_state.stop_camera:
                    ret, frame = cap.read()
                    
                    if not ret:
                        status_placeholder.error("❌ Error al capturar frame")
                        break
                    
                    # Procesar frame
                    processed_frame, embedding = process_frame(
                        frame, improve_lighting, improve_contrast, 
                        show_landmarks, long_range, auto_zoom
                    )
                    
                    # Convertir BGR a RGB para Streamlit
                    processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    
                    # Mostrar frame
                    video_placeholder.image(processed_frame, channels="RGB", use_container_width=True)
                    
                    # Información de usuario actual
                    if st.session_state.current_user:
                        user = st.session_state.current_user
                        status_placeholder.success(
                            f"✅ **{user['name']}** detectado | "
                            f"Confianza: {format_confidence(st.session_state.confidence_ema.get())}"
                        )
                    else:
                        status_placeholder.info("👤 Buscando rostros...")
                    
                    # Pequeña pausa para reducir carga de CPU
                    time.sleep(0.03)
                    frame_count += 1
                
                cap.release()
                st.session_state.stop_camera = False
        else:
            video_placeholder.info("👆 Presiona 'Iniciar Cámara' para comenzar")
    
    # Sección de usuarios registrados
    st.markdown("---")
    st.subheader("👤 Usuarios Registrados")
    
    if len(users_df) > 0:
        # Mostrar usuarios en cards
        cols = st.columns(4)
        for idx, user in users_df.iterrows():
            with cols[idx % 4]:
                # Container con estilo
                with st.container():
                    # Verificar si existe la imagen
                    has_image = pd.notna(user['image_path']) and Path(user['image_path']).exists()
                    
                    # Mostrar imagen o icono
                    if has_image:
                        try:
                            img = Image.open(user['image_path'])
                            st.image(img, use_container_width=True)
                        except:
                            st.markdown('<div style="font-size: 4rem; text-align: center; margin: 1rem 0;">👤</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div style="font-size: 4rem; text-align: center; margin: 1rem 0;">👤</div>', unsafe_allow_html=True)
                    
                    # Nombre del usuario
                    st.markdown(f"""
                    <h3 style="margin: 0.5rem 0; font-size: 1.4rem; font-weight: 600; text-align: center; color: #e0e0e0;">{user['name'].title()}</h3>
                    """, unsafe_allow_html=True)
                    
                    # Card de información con gradiente
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        padding: 1rem;
                        border-radius: 12px;
                        margin-top: 0.5rem;
                        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2);
                    ">
                        <p style="margin: 0.3rem 0; font-size: 0.9rem; color: white; text-align: center;">
                            <strong>📅 Registro:</strong>
                            {user['date'].split()[0] if pd.notna(user['date']) else 'N/A'}
                        </p>
                        <p style="margin: 0.5rem 0 0 0; font-size: 0.8rem; color: rgba(255, 255, 255, 0.9); text-align: center;">
                            <strong>🪪 ID:</strong> {user['user_id'][:20]}...
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br/>", unsafe_allow_html=True)
    else:
        st.info("📭 No hay usuarios registrados todavía")
    
    # Sección de registro de nuevo usuario
    st.markdown("---")
    st.subheader("➕ Registrar Nuevo Usuario")
    
    col_reg1, col_reg2, col_reg3 = st.columns([2, 1, 1])
    with col_reg1:
        new_user_name = st.text_input("Nombre del usuario", placeholder="Ej: Juan Pérez")
    with col_reg2:
        # Tomar foto para registro
        capture_photo = st.camera_input("📸 Tomar foto")
    with col_reg3:
        st.write("")  # Espaciado
        st.write("")  # Espaciado
        if st.button("💾 Guardar Usuario", use_container_width=True):
            if new_user_name and capture_photo:
                # Leer la imagen capturada
                bytes_data = capture_photo.getvalue()
                nparr = np.frombuffer(bytes_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Detectar rostro y crear embedding
                detection_result = st.session_state.face_detector.detect_faces(frame)
                
                if detection_result:
                    landmarks = detection_result['landmarks']
                    normalized_landmarks = st.session_state.face_detector.normalize_landmarks(landmarks)
                    embedding = st.session_state.face_recognizer.create_embedding(normalized_landmarks)
                    
                    # Registrar usuario
                    user_id = register_user(frame, embedding, new_user_name)
                    st.success(f"✅ Usuario '{new_user_name}' registrado exitosamente!")
                    add_log(f"Usuario '{new_user_name}' registrado con ID: {user_id}")
                    st.rerun()
                else:
                    st.error("❌ No se detectó ningún rostro en la imagen. Inténtalo de nuevo.")
            elif not new_user_name:
                st.warning("⚠️ Por favor ingresa un nombre")
            else:
                st.warning("⚠️ Por favor toma una foto")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>🚀 Sistema de Reconocimiento Facial | Powered by MediaPipe & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
