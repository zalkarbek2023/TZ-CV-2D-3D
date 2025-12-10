"""
Классификатор типов комнат на основе геометрических характеристик.

Определяет тип комнаты (спальня, ванная, кухня и т.д.)
на основе:
- Площади
- Соотношения сторон
- Количества дверей/окон
- Расположения относительно других комнат
"""

import numpy as np
import cv2
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class RoomType(Enum):
    """Типы комнат."""
    LIVING_ROOM = "living_room"     # Гостиная (самая большая)
    BEDROOM = "bedroom"             # Спальня (средний размер, прямоугольная)
    BATHROOM = "bathroom"           # Ванная (маленькая, квадратная)
    KITCHEN = "kitchen"             # Кухня (средняя, рядом с входом)
    HALLWAY = "hallway"             # Коридор (узкий, вытянутый)
    BALCONY = "balcony"             # Балкон (маленький, у внешней стены)
    STORAGE = "storage"             # Кладовая (очень маленькая)
    TOILET = "toilet"               # Туалет (очень маленький, квадратный)
    UNKNOWN = "unknown"             # Неизвестно


@dataclass
class RoomClassification:
    """Результат классификации комнаты."""
    room_type: RoomType
    confidence: float  # 0.0 - 1.0
    reasoning: str  # Объяснение классификации


@dataclass 
class RoomFeatures:
    """Геометрические характеристики комнаты."""
    area: float                     # Площадь в пикселях
    perimeter: float                # Периметр
    aspect_ratio: float             # Соотношение сторон
    compactness: float              # Компактность (4*pi*area/perimeter^2)
    solidity: float                 # Солидность (area/convex_hull_area)
    num_vertices: int               # Количество вершин
    is_rectangular: bool            # Прямоугольная форма
    normalized_area: float = 0.0    # Нормализованная площадь (относительно среднего)
    
    # Связи с другими элементами
    num_doors: int = 0              # Количество дверей
    num_windows: int = 0            # Количество окон
    is_corner: bool = False         # Угловая комната
    is_central: bool = False        # Центральная комната


class RoomClassifier:
    """
    Классификатор типов комнат.
    
    Использует эвристики на основе геометрических характеристик
    для определения вероятного назначения каждой комнаты.
    
    Example:
        >>> classifier = RoomClassifier()
        >>> rooms_with_types = classifier.classify(rooms, doors, windows, image_size)
    """
    
    def __init__(self):
        # Пороговые значения (в пикселях² для изображения ~1000x1000)
        # Будут масштабироваться относительно размера изображения
        self.thresholds = {
            'tiny_area': 3000,       # Очень маленькая (туалет, кладовка)
            'small_area': 10000,     # Маленькая (ванная)
            'medium_area': 30000,    # Средняя (спальня, кухня)
            'large_area': 50000,     # Большая (гостиная)
            
            'narrow_ratio': 2.5,     # Узкая (коридор)
            'square_threshold': 0.2, # Допуск для квадрата
            
            'compact_threshold': 0.7, # Компактная форма
        }
    
    def extract_features(
        self,
        room: Dict[str, Any],
        image_size: Tuple[int, int]
    ) -> RoomFeatures:
        """
        Извлечение геометрических характеристик комнаты.
        
        Args:
            room: Данные комнаты из JSON
            image_size: Размер изображения (width, height)
        
        Returns:
            Объект с характеристиками
        """
        polygon = room.get("polygon", [])
        area = room.get("area", room.get("area_pixels", 0))
        
        if len(polygon) < 3:
            return RoomFeatures(
                area=0, perimeter=0, aspect_ratio=1.0,
                compactness=0, solidity=0, num_vertices=0,
                is_rectangular=False
            )
        
        # Конвертируем в numpy массив для OpenCV
        pts = np.array(polygon, dtype=np.float32)
        
        # Периметр
        perimeter = cv2.arcLength(pts, True)
        
        # Bounding box и aspect ratio
        rect = cv2.minAreaRect(pts)
        width, height = rect[1]
        if width == 0 or height == 0:
            aspect_ratio = 1.0
        else:
            aspect_ratio = max(width, height) / min(width, height)
        
        # Компактность (isoperimetric quotient)
        if perimeter > 0:
            compactness = (4 * np.pi * area) / (perimeter ** 2)
        else:
            compactness = 0
        
        # Солидность
        hull = cv2.convexHull(pts.astype(np.int32))
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = area / hull_area
        else:
            solidity = 0
        
        # Количество вершин
        num_vertices = len(polygon)
        
        # Прямоугольность
        is_rectangular = num_vertices == 4 and solidity > 0.85
        
        # Нормализованная площадь
        image_area = image_size[0] * image_size[1]
        normalized_area = area / image_area if image_area > 0 else 0
        
        return RoomFeatures(
            area=area,
            perimeter=perimeter,
            aspect_ratio=aspect_ratio,
            compactness=compactness,
            solidity=solidity,
            num_vertices=num_vertices,
            is_rectangular=is_rectangular,
            normalized_area=normalized_area
        )
    
    def count_adjacent_features(
        self,
        room: Dict[str, Any],
        doors: List[Dict],
        windows: List[Dict],
        proximity_threshold: float = 30.0
    ) -> Tuple[int, int]:
        """
        Подсчет дверей и окон рядом с комнатой.
        
        Args:
            room: Данные комнаты
            doors: Список дверей
            windows: Список окон
            proximity_threshold: Порог близости в пикселях
        
        Returns:
            Кортеж (количество дверей, количество окон)
        """
        polygon = room.get("polygon", [])
        if len(polygon) < 3:
            return 0, 0
        
        pts = np.array(polygon, dtype=np.int32)
        
        num_doors = 0
        for door in doors:
            center = door.get("center", [0, 0])
            # Проверяем близость к контуру комнаты
            distance = cv2.pointPolygonTest(pts, tuple(center), True)
            if abs(distance) < proximity_threshold:
                num_doors += 1
        
        num_windows = 0
        for window in windows:
            center = window.get("center", [0, 0])
            distance = cv2.pointPolygonTest(pts, tuple(center), True)
            if abs(distance) < proximity_threshold:
                num_windows += 1
        
        return num_doors, num_windows
    
    def classify_single(
        self,
        features: RoomFeatures,
        all_areas: List[float]
    ) -> RoomClassification:
        """
        Классификация одной комнаты.
        
        Args:
            features: Характеристики комнаты
            all_areas: Площади всех комнат для сравнения
        
        Returns:
            Результат классификации
        """
        area = features.area
        aspect_ratio = features.aspect_ratio
        compactness = features.compactness
        num_doors = features.num_doors
        num_windows = features.num_windows
        
        # Расчет относительного размера
        if all_areas:
            avg_area = np.mean(all_areas)
            max_area = np.max(all_areas)
            relative_size = area / avg_area if avg_area > 0 else 1.0
            is_largest = (area == max_area)
        else:
            relative_size = 1.0
            is_largest = True
        
        # Эвристики классификации
        
        # 1. Коридор: узкий и вытянутый
        if aspect_ratio > self.thresholds['narrow_ratio'] and compactness < 0.5:
            return RoomClassification(
                room_type=RoomType.HALLWAY,
                confidence=min(0.9, aspect_ratio / 4),
                reasoning=f"Узкая форма (aspect_ratio={aspect_ratio:.1f})"
            )
        
        # 2. Самая большая комната - гостиная
        if is_largest and relative_size > 1.3:
            return RoomClassification(
                room_type=RoomType.LIVING_ROOM,
                confidence=0.8,
                reasoning=f"Самая большая комната ({area:.0f} px²)"
            )
        
        # 3. Очень маленькая и квадратная - туалет
        if area < self.thresholds['tiny_area'] and aspect_ratio < 1.5:
            return RoomClassification(
                room_type=RoomType.TOILET,
                confidence=0.7,
                reasoning=f"Очень маленькая квадратная ({area:.0f} px²)"
            )
        
        # 4. Маленькая и более вытянутая - кладовка
        if area < self.thresholds['tiny_area'] and aspect_ratio >= 1.5:
            return RoomClassification(
                room_type=RoomType.STORAGE,
                confidence=0.6,
                reasoning=f"Маленькая вытянутая ({area:.0f} px²)"
            )
        
        # 5. Небольшая комната - ванная
        if area < self.thresholds['small_area'] and aspect_ratio < 1.8:
            return RoomClassification(
                room_type=RoomType.BATHROOM,
                confidence=0.65,
                reasoning=f"Небольшая компактная комната ({area:.0f} px²)"
            )
        
        # 6. Средняя комната с окном - спальня
        if self.thresholds['small_area'] <= area <= self.thresholds['large_area']:
            if num_windows >= 1:
                return RoomClassification(
                    room_type=RoomType.BEDROOM,
                    confidence=0.6,
                    reasoning=f"Средняя комната с окном"
                )
            else:
                # Без окна - возможно кухня
                return RoomClassification(
                    room_type=RoomType.KITCHEN,
                    confidence=0.5,
                    reasoning=f"Средняя комната без окна"
                )
        
        # 7. Большая комната - гостиная
        if area > self.thresholds['large_area']:
            return RoomClassification(
                room_type=RoomType.LIVING_ROOM,
                confidence=0.7,
                reasoning=f"Большая комната ({area:.0f} px²)"
            )
        
        # По умолчанию
        return RoomClassification(
            room_type=RoomType.UNKNOWN,
            confidence=0.3,
            reasoning="Не удалось определить тип"
        )
    
    def classify(
        self,
        rooms: List[Dict[str, Any]],
        doors: List[Dict] = None,
        windows: List[Dict] = None,
        image_size: Tuple[int, int] = (1000, 1000)
    ) -> List[Dict[str, Any]]:
        """
        Классификация всех комнат.
        
        Args:
            rooms: Список комнат
            doors: Список дверей (опционально)
            windows: Список окон (опционально)
            image_size: Размер изображения
        
        Returns:
            Список комнат с добавленными полями room_type и confidence
        """
        doors = doors or []
        windows = windows or []
        
        # Извлекаем характеристики для всех комнат
        all_features = []
        all_areas = []
        
        for room in rooms:
            features = self.extract_features(room, image_size)
            
            # Добавляем информацию о дверях/окнах
            num_doors, num_windows = self.count_adjacent_features(
                room, doors, windows
            )
            features.num_doors = num_doors
            features.num_windows = num_windows
            
            all_features.append(features)
            all_areas.append(features.area)
        
        # Классифицируем каждую комнату
        result = []
        for room, features in zip(rooms, all_features):
            classification = self.classify_single(features, all_areas)
            
            # Копируем оригинальные данные и добавляем классификацию
            room_with_type = room.copy()
            room_with_type["room_type"] = classification.room_type.value
            room_with_type["classification_confidence"] = round(classification.confidence, 2)
            room_with_type["classification_reasoning"] = classification.reasoning
            
            # Добавляем геометрические характеристики
            room_with_type["geometry"] = {
                "aspect_ratio": round(features.aspect_ratio, 2),
                "compactness": round(features.compactness, 3),
                "solidity": round(features.solidity, 3),
                "num_vertices": features.num_vertices,
                "is_rectangular": features.is_rectangular,
                "adjacent_doors": features.num_doors,
                "adjacent_windows": features.num_windows
            }
            
            result.append(room_with_type)
        
        return result


# Русские названия для вывода
ROOM_TYPE_NAMES_RU = {
    RoomType.LIVING_ROOM: "Гостиная",
    RoomType.BEDROOM: "Спальня",
    RoomType.BATHROOM: "Ванная",
    RoomType.KITCHEN: "Кухня",
    RoomType.HALLWAY: "Коридор",
    RoomType.BALCONY: "Балкон",
    RoomType.STORAGE: "Кладовая",
    RoomType.TOILET: "Туалет",
    RoomType.UNKNOWN: "Неизвестно",
}


def get_room_name_ru(room_type: str) -> str:
    """Получить русское название типа комнаты."""
    try:
        rt = RoomType(room_type)
        return ROOM_TYPE_NAMES_RU.get(rt, room_type)
    except ValueError:
        return room_type
