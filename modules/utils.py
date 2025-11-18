"""
Utilidades y funciones auxiliares
"""

import numpy as np


class EMA:
    """Exponential Moving Average para suavizar valores"""
    
    def __init__(self, alpha=0.3):
        """
        Inicializa EMA
        
        Args:
            alpha: Factor de suavizado (0-1). Mayor = más peso a valores recientes
        """
        self.alpha = alpha
        self.value = None
    
    def update(self, new_value):
        """
        Actualiza el EMA con un nuevo valor
        
        Args:
            new_value: Nuevo valor a incorporar
            
        Returns:
            float: Valor suavizado
        """
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        
        return self.value
    
    def reset(self):
        """Reinicia el EMA"""
        self.value = None
    
    def get(self):
        """Obtiene el valor actual"""
        return self.value if self.value is not None else 0.0


def calculate_face_distance(bbox, frame_width):
    """
    Estima la distancia del rostro basándose en el tamaño del bbox
    
    Args:
        bbox: Bounding box (x, y, w, h)
        frame_width: Ancho del frame
        
    Returns:
        str: 'close', 'medium', 'far'
    """
    _, _, w, _ = bbox
    
    # Proporción del rostro respecto al ancho del frame
    face_ratio = w / frame_width
    
    if face_ratio > 0.4:
        return 'close'
    elif face_ratio > 0.2:
        return 'medium'
    else:
        return 'far'


def format_confidence(confidence):
    """
    Formatea la confianza como porcentaje
    
    Args:
        confidence: Valor entre 0 y 1
        
    Returns:
        str: Porcentaje formateado
    """
    return f"{confidence * 100:.1f}%"


def get_timestamp():
    """
    Obtiene el timestamp actual
    
    Returns:
        str: Timestamp formateado
    """
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def validate_image(frame):
    """
    Valida que una imagen sea válida
    
    Args:
        frame: Imagen a validar
        
    Returns:
        bool: True si es válida
    """
    if frame is None:
        return False
    
    if len(frame.shape) != 3:
        return False
    
    if frame.shape[2] != 3:
        return False
    
    return True
