"""
Модуль сегментации комнат на архитектурных планах.

Выделяет контуры комнат как замкнутые полигоны.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class Room:
    """Комната на плане."""
    id: str
    contour: np.ndarray  # Контур OpenCV
    polygon: List[List[int]] = field(default_factory=list)  # Упрощенный полигон
    area: float = 0.0  # Площадь в пикселях
    centroid: Tuple[int, int] = (0, 0)
    label: Optional[str] = None  # Название комнаты (если OCR)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "polygon": self.polygon,
            "area_pixels": round(self.area, 2),
            "centroid": list(self.centroid),
            "label": self.label
        }


@dataclass
class RoomSegmenterConfig:
    """Конфигурация сегментатора комнат."""
    
    # Параметры фильтрации
    min_room_area: int = 500  # Минимальная площадь комнаты в пикселях (ещё меньше)
    max_room_area: int = 300000  # Максимальная площадь (уменьшено чтобы исключить весь план)
    
    # Параметры аппроксимации
    approx_epsilon_ratio: float = 0.005  # Коэффициент аппроксимации контура (ещё точнее)
    
    # Морфология - минимальная чтобы сохранить разделение комнат
    fill_holes_kernel: int = 2  # Ядро для заполнения дыр
    close_gaps_kernel: int = 2  # Минимальное ядро
    
    # Фильтрация по форме
    min_vertices: int = 3  # Минимум вершин полигона (треугольники тоже)
    max_vertices: int = 50  # Максимум вершин (увеличено для сложных форм)
    min_solidity: float = 0.3  # Минимальная "солидность" (очень низкое для L/T-образных)


class RoomSegmenter:
    """
    Сегментатор комнат на архитектурных планах.
    
    Алгоритм:
    1. Инвертирование бинарного изображения (комнаты -> белые области)
    2. Морфологическое закрытие для соединения разрывов (двери)
    3. Поиск контуров
    4. Фильтрация по площади и форме
    5. Аппроксимация контуров до полигонов
    
    Example:
        >>> segmenter = RoomSegmenter()
        >>> rooms = segmenter.segment(binary_image)
    """
    
    def __init__(self, config: Optional[RoomSegmenterConfig] = None):
        """
        Инициализация сегментатора.
        
        Args:
            config: Конфигурация параметров
        """
        self.config = config or RoomSegmenterConfig()
        self._room_counter = 0
        logger.info("RoomSegmenter инициализирован")
    
    def reset_counter(self):
        """Сброс счетчика ID."""
        self._room_counter = 0
    
    def _generate_room_id(self) -> str:
        self._room_counter += 1
        return f"room{self._room_counter}"
    
    def prepare_image(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Подготовка изображения для сегментации комнат.
        
        Args:
            binary_image: Бинарное изображение (стены белые)
        
        Returns:
            Подготовленное изображение
        """
        # Инвертируем: комнаты станут белыми (пространство между стенами)
        inverted = cv2.bitwise_not(binary_image)
        
        # НЕ применяем closing чтобы сохранить дверные проемы как разделители
        # Только минимальное opening для удаления шума
        if self.config.fill_holes_kernel > 1:
            kernel_small = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,  # Эллипс лучше сохраняет форму
                (self.config.fill_holes_kernel, self.config.fill_holes_kernel)
            )
            cleaned = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel_small)
        else:
            cleaned = inverted
        
        return cleaned
    
    def find_contours(self, prepared_image: np.ndarray) -> List[np.ndarray]:
        """
        Поиск контуров комнат.
        
        Args:
            prepared_image: Подготовленное изображение
        
        Returns:
            Список контуров
        """
        # Используем RETR_CCOMP для получения иерархии контуров
        contours, hierarchy = cv2.findContours(
            prepared_image,
            cv2.RETR_CCOMP,  # Двухуровневая иерархия
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Фильтруем: берем только внутренние контуры (комнаты внутри внешних стен)
        filtered_contours = []
        if hierarchy is not None and len(contours) > 0:
            for i, contour in enumerate(contours):
                # hierarchy[0][i] = [next, prev, child, parent]
                # Если parent >= 0, это внутренний контур (комната)
                # Или если это внешний контур без родителя, но не самый большой
                area = cv2.contourArea(contour)
                if area > self.config.min_room_area and area < self.config.max_room_area:
                    filtered_contours.append(contour)
        
        logger.debug(f"Найдено {len(filtered_contours)} контуров комнат")
        return filtered_contours
    
    def filter_contours(self, contours: List[np.ndarray]) -> List[np.ndarray]:
        """
        Фильтрация контуров по площади и форме.
        
        Args:
            contours: Список контуров
        
        Returns:
            Отфильтрованный список контуров
        """
        filtered = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Фильтр по площади
            if area < self.config.min_room_area:
                continue
            if area > self.config.max_room_area:
                continue
            
            # Фильтр по "солидности"
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < self.config.min_solidity:
                    continue
            
            filtered.append(contour)
        
        logger.debug(f"После фильтрации: {len(filtered)} контуров")
        return filtered
    
    def approximate_contour(self, contour: np.ndarray) -> List[List[int]]:
        """
        Аппроксимация контура до полигона.
        
        Использует алгоритм Douglas-Peucker для уменьшения
        количества точек контура.
        
        Args:
            contour: Контур OpenCV
        
        Returns:
            Список точек полигона [[x1,y1], [x2,y2], ...]
        """
        perimeter = cv2.arcLength(contour, True)
        epsilon = self.config.approx_epsilon_ratio * perimeter
        
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Фильтруем по количеству вершин
        if len(approx) < self.config.min_vertices:
            return []
        if len(approx) > self.config.max_vertices:
            # Увеличиваем epsilon для большей упрощенности
            epsilon *= 2
            approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Конвертируем в список точек
        polygon = approx.reshape(-1, 2).tolist()
        
        # Преобразуем в int (важно для JSON сериализации)
        polygon = [[int(p[0]), int(p[1])] for p in polygon]
        
        return polygon
    
    def compute_centroid(self, contour: np.ndarray) -> Tuple[int, int]:
        """
        Вычисление центроида контура.
        
        Args:
            contour: Контур OpenCV
        
        Returns:
            Координаты центроида (x, y)
        """
        moments = cv2.moments(contour)
        
        if moments["m00"] == 0:
            # Fallback: центр bounding box
            x, y, w, h = cv2.boundingRect(contour)
            return (x + w // 2, y + h // 2)
        
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        
        return (cx, cy)
    
    def segment(self, binary_image: np.ndarray) -> List[Room]:
        """
        Полный пайплайн сегментации комнат.
        
        Args:
            binary_image: Бинарное изображение плана (стены белые)
        
        Returns:
            Список комнат
        """
        self.reset_counter()
        
        # 1. Подготовка изображения
        prepared = self.prepare_image(binary_image)
        
        # 2. Поиск контуров
        contours = self.find_contours(prepared)
        
        # 3. Фильтрация
        filtered = self.filter_contours(contours)
        
        # 4. Создание объектов Room
        rooms = []
        for contour in filtered:
            polygon = self.approximate_contour(contour)
            
            if not polygon:
                continue
            
            area = cv2.contourArea(contour)
            centroid = self.compute_centroid(contour)
            
            room = Room(
                id=self._generate_room_id(),
                contour=contour,
                polygon=polygon,
                area=area,
                centroid=centroid
            )
            rooms.append(room)
        
        logger.info(f"Сегментировано {len(rooms)} комнат")
        return rooms
    
    def to_json_format(self, rooms: List[Room]) -> List[Dict[str, Any]]:
        """
        Конвертация комнат в формат JSON.
        
        Args:
            rooms: Список комнат
        
        Returns:
            Список словарей в формате JSON
        """
        return [room.to_dict() for room in rooms]
    
    def visualize(
        self, 
        image: np.ndarray, 
        rooms: List[Room],
        colors: Optional[List[Tuple[int, int, int]]] = None
    ) -> np.ndarray:
        """
        Визуализация сегментированных комнат.
        
        Args:
            image: Оригинальное изображение (BGR)
            rooms: Список комнат
            colors: Список цветов для комнат. Если None, генерируются автоматически.
        
        Returns:
            Изображение с наложенными комнатами
        """
        result = image.copy()
        
        if colors is None:
            # Генерируем случайные цвета
            np.random.seed(42)
            colors = [
                tuple(np.random.randint(0, 255, 3).tolist())
                for _ in range(len(rooms))
            ]
        
        # Создаем overlay для полупрозрачной заливки
        overlay = result.copy()
        
        for i, room in enumerate(rooms):
            color = colors[i % len(colors)]
            
            # Заливка комнаты
            cv2.drawContours(overlay, [room.contour], -1, color, -1)
            
            # Контур комнаты
            cv2.drawContours(result, [room.contour], -1, color, 2)
            
            # Подпись
            cx, cy = room.centroid
            label = room.label or room.id
            cv2.putText(
                result, 
                label,
                (cx - 20, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )
        
        # Смешиваем overlay с оригиналом
        alpha = 0.3
        result = cv2.addWeighted(overlay, alpha, result, 1 - alpha, 0)
        
        return result
