"""
Módulo de reconocimiento facial basado en embeddings
"""

import numpy as np
from scipy.spatial.distance import euclidean, cosine
from pathlib import Path


class FaceRecognizer:
    """Clase para reconocer rostros mediante comparación de embeddings"""
    
    def __init__(self, threshold=0.6, use_cosine=True):
        """
        Inicializa el reconocedor
        
        Args:
            threshold: Umbral para determinar coincidencia
            use_cosine: Si True usa cosine similarity, sino euclidean distance
        """
        self.threshold = threshold
        self.use_cosine = use_cosine
        self.users_db = {}  # {user_id: {'name': str, 'embedding': np.array, 'date': str, 'image_path': str}}
    
    def create_embedding(self, landmarks):
        """
        Crea un embedding a partir de los landmarks normalizados
        
        Args:
            landmarks: Landmarks normalizados (468, 3)
            
        Returns:
            np.array: Vector de embedding
        """
        # Aplanar landmarks a un vector 1D
        embedding = landmarks.flatten()
        
        # Normalización L2
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def compare_embeddings(self, embedding1, embedding2):
        """
        Compara dos embeddings
        
        Args:
            embedding1: Primer embedding
            embedding2: Segundo embedding
            
        Returns:
            float: Similitud/distancia entre embeddings
        """
        if self.use_cosine:
            # Cosine similarity (1 = idénticos, 0 = diferentes)
            similarity = 1 - cosine(embedding1, embedding2)
            return similarity
        else:
            # Euclidean distance (0 = idénticos, mayor = diferentes)
            distance = euclidean(embedding1, embedding2)
            return 1 / (1 + distance)  # Convertir a similitud
    
    def recognize(self, embedding):
        """
        Reconoce un rostro comparando con la base de datos
        
        Args:
            embedding: Embedding del rostro a reconocer
            
        Returns:
            dict: {'user_id': str, 'name': str, 'confidence': float} o None
        """
        if not self.users_db:
            return None
        
        best_match = None
        best_confidence = 0
        
        for user_id, user_data in self.users_db.items():
            confidence = self.compare_embeddings(embedding, user_data['embedding'])
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_match = {
                    'user_id': user_id,
                    'name': user_data['name'],
                    'confidence': confidence,
                    'date': user_data.get('date', ''),
                    'image_path': user_data.get('image_path', '')
                }
        
        # Verificar si supera el threshold
        if best_match and best_confidence >= self.threshold:
            return best_match
        
        return None
    
    def add_user(self, user_id, name, embedding, date, image_path):
        """
        Agrega un nuevo usuario a la base de datos
        
        Args:
            user_id: ID único del usuario
            name: Nombre del usuario
            embedding: Embedding facial
            date: Fecha de registro
            image_path: Ruta de la imagen del usuario
        """
        self.users_db[user_id] = {
            'name': name,
            'embedding': embedding,
            'date': date,
            'image_path': image_path
        }
    
    def load_users(self, embeddings_dir):
        """
        Carga usuarios desde archivos .npy
        
        Args:
            embeddings_dir: Directorio con embeddings guardados
        """
        embeddings_path = Path(embeddings_dir)
        
        if not embeddings_path.exists():
            return
        
        for embedding_file in embeddings_path.glob('*.npy'):
            user_id = embedding_file.stem
            embedding = np.load(embedding_file)
            
            # Aquí se debería cargar metadata desde users.csv
            # Por ahora solo cargamos el embedding
            self.users_db[user_id] = {
                'name': user_id,
                'embedding': embedding,
                'date': '',
                'image_path': ''
            }
    
    def save_embedding(self, user_id, embedding, embeddings_dir):
        """
        Guarda un embedding en disco
        
        Args:
            user_id: ID del usuario
            embedding: Vector de embedding
            embeddings_dir: Directorio donde guardar
        """
        embeddings_path = Path(embeddings_dir)
        embeddings_path.mkdir(parents=True, exist_ok=True)
        
        file_path = embeddings_path / f"{user_id}.npy"
        np.save(file_path, embedding)
    
    def update_threshold(self, new_threshold):
        """Actualiza el umbral de reconocimiento"""
        self.threshold = new_threshold
