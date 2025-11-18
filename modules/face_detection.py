"""
Módulo de detección facial usando MediaPipe
"""

import cv2
import mediapipe as mp
import numpy as np


class FaceDetector:
    """Clase para detectar rostros y extraer landmarks usando MediaPipe"""
    
    def __init__(self):
        """Inicializa MediaPipe FaceMesh"""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def detect_faces(self, frame):
        """
        Detecta rostros en un frame y extrae landmarks
        
        Args:
            frame: Imagen en formato BGR (OpenCV)
            
        Returns:
            dict: Diccionario con 'bbox', 'landmarks' y 'frame' procesado
        """
        # Convertir BGR a RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Procesar con MediaPipe
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        # Obtener el primer rostro detectado
        face_landmarks = results.multi_face_landmarks[0]
        
        # Convertir landmarks a numpy array
        h, w, _ = frame.shape
        landmarks = []
        for landmark in face_landmarks.landmark:
            x = landmark.x * w
            y = landmark.y * h
            z = landmark.z
            landmarks.append([x, y, z])
        
        landmarks = np.array(landmarks)
        
        # Calcular bounding box
        bbox = self._get_bounding_box(landmarks, w, h)
        
        return {
            'bbox': bbox,
            'landmarks': landmarks,
            'raw_landmarks': face_landmarks
        }
    
    def _get_bounding_box(self, landmarks, width, height):
        """
        Calcula el bounding box del rostro
        
        Args:
            landmarks: Array de landmarks (N, 3)
            width: Ancho de la imagen
            height: Alto de la imagen
            
        Returns:
            tuple: (x, y, w, h) del bounding box
        """
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        x_min = int(max(0, np.min(x_coords)))
        y_min = int(max(0, np.min(y_coords)))
        x_max = int(min(width, np.max(x_coords)))
        y_max = int(min(height, np.max(y_coords)))
        
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    def normalize_landmarks(self, landmarks):
        """
        Normaliza los landmarks (centrado, escalado)
        
        Args:
            landmarks: Array de landmarks (N, 3)
            
        Returns:
            np.array: Landmarks normalizados
        """
        # Centrar landmarks
        centroid = np.mean(landmarks, axis=0)
        centered = landmarks - centroid
        
        # Escalar por distancia
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale > 0:
            normalized = centered / scale
        else:
            normalized = centered
        
        return normalized
    
    def draw_landmarks(self, frame, raw_landmarks):
        """
        Dibuja los landmarks en el frame
        
        Args:
            frame: Frame original
            raw_landmarks: Landmarks de MediaPipe
            
        Returns:
            frame con landmarks dibujados
        """
        self.mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=raw_landmarks,
            connections=self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
        )
        return frame
    
    def close(self):
        """Libera recursos"""
        self.face_mesh.close()
