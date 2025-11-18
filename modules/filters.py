"""
Módulo de filtros y mejoras de imagen
"""

import cv2
import numpy as np


def apply_gamma_correction(frame, gamma=1.5):
    """
    Aplica corrección gamma para mejorar brillo
    
    Args:
        frame: Imagen de entrada
        gamma: Factor de corrección (>1 aclara, <1 oscurece)
        
    Returns:
        Imagen con gamma corregida
    """
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 
                      for i in np.arange(0, 256)]).astype("uint8")
    
    return cv2.LUT(frame, table)


def apply_clahe(frame, clip_limit=2.0, tile_size=(8, 8)):
    """
    Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization)
    
    Args:
        frame: Imagen de entrada (BGR)
        clip_limit: Límite de contraste
        tile_size: Tamaño de las tiles
        
    Returns:
        Imagen con contraste mejorado
    """
    # Convertir a LAB
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Aplicar CLAHE al canal L
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l = clahe.apply(l)
    
    # Recombinar canales
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    return enhanced


def crop_and_zoom_face(frame, bbox, zoom_factor=1.5):
    """
    Recorta y hace zoom en el rostro detectado
    
    Args:
        frame: Imagen completa
        bbox: Bounding box (x, y, w, h)
        zoom_factor: Factor de zoom (1.0 = sin zoom)
        
    Returns:
        Región recortada y escalada
    """
    x, y, w, h = bbox
    
    # Expandir bbox según zoom_factor
    center_x = x + w // 2
    center_y = y + h // 2
    
    new_w = int(w * zoom_factor)
    new_h = int(h * zoom_factor)
    
    new_x = max(0, center_x - new_w // 2)
    new_y = max(0, center_y - new_h // 2)
    
    # Asegurar que no se sale de la imagen
    h_img, w_img = frame.shape[:2]
    new_x = min(new_x, w_img - new_w)
    new_y = min(new_y, h_img - new_h)
    
    # Recortar
    cropped = frame[new_y:new_y+new_h, new_x:new_x+new_w]
    
    return cropped


def enhance_frame(frame, improve_lighting=True, improve_contrast=True):
    """
    Aplica mejoras generales al frame
    
    Args:
        frame: Imagen de entrada
        improve_lighting: Si True aplica gamma correction
        improve_contrast: Si True aplica CLAHE
        
    Returns:
        Frame mejorado
    """
    enhanced = frame.copy()
    
    if improve_lighting:
        enhanced = apply_gamma_correction(enhanced, gamma=1.2)
    
    if improve_contrast:
        enhanced = apply_clahe(enhanced)
    
    return enhanced


def resize_frame(frame, resolution='720p'):
    """
    Cambia la resolución del frame
    
    Args:
        frame: Frame original
        resolution: '720p', '1080p', etc.
        
    Returns:
        Frame redimensionado
    """
    resolutions = {
        '480p': (640, 480),
        '720p': (1280, 720),
        '1080p': (1920, 1080)
    }
    
    if resolution in resolutions:
        width, height = resolutions[resolution]
        return cv2.resize(frame, (width, height))
    
    return frame
