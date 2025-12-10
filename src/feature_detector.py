"""
Модуль детекции архитектурных элементов: двери и окна.

Реализует простую детекцию дверей и окон на основе:
- Анализа разрывов в стенах
- Поиска характерных паттернов (дуги для дверей)
- Контурного анализа
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import logging
import math

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    """Ограничивающий прямоугольник."""
    x: int
    y: int
    width: int
    height: int
    
    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    def to_list(self) -> List[int]:
        return [self.x, self.y, self.width, self.height]
    
    def to_points(self) -> List[List[int]]:
        """Возвращает 4 угла прямоугольника."""
        return [
            [self.x, self.y],
            [self.x + self.width, self.y],
            [self.x + self.width, self.y + self.height],
            [self.x, self.y + self.height]
        ]


@dataclass 
class Door:
    """Дверь на плане."""
    id: str
    bbox: BoundingBox
    door_type: str = "swing"  # swing, sliding, double
    swing_angle: float = 90.0  # Угол открытия
    confidence: float = 0.5
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "door",
            "subtype": self.door_type,
            "bbox": self.bbox.to_list(),
            "center": list(self.bbox.center),
            "confidence": round(self.confidence, 2)
        }


@dataclass
class Window:
    """Окно на плане."""
    id: str
    bbox: BoundingBox
    window_type: str = "standard"  # standard, bay, corner
    confidence: float = 0.5
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "window",
            "subtype": self.window_type,
            "bbox": self.bbox.to_list(),
            "center": list(self.bbox.center),
            "confidence": round(self.confidence, 2)
        }


@dataclass
class FeatureDetectorConfig:
    """Конфигурация детектора элементов."""
    
    # Параметры для дверей
    door_min_width: int = 15
    door_max_width: int = 100
    door_min_height: int = 3
    door_max_height: int = 40
    door_arc_detection: bool = True
    
    # Параметры для окон - ужесточим, чтобы не было ложных срабатываний
    window_min_width: int = 40
    window_max_width: int = 150
    window_min_height: int = 3
    window_max_height: int = 15
    
    # Общие параметры
    min_gap_length: int = 20  # Минимальная длина разрыва в стене
    wall_thickness_estimate: int = 8  # Примерная толщина стены
    
    # Параметры Hough для дуг
    circle_min_radius: int = 15
    circle_max_radius: int = 60
    circle_param1: int = 50
    circle_param2: int = 25  # Уменьшено для лучшей детекции


class FeatureDetector:
    """
    Детектор архитектурных элементов (двери, окна).
    
    Методы детекции:
    1. Двери: поиск дуг (Hough Circles) + анализ разрывов в стенах
    2. Окна: поиск двойных параллельных линий в стенах
    
    Example:
        >>> detector = FeatureDetector()
        >>> doors, windows = detector.detect(binary_image, walls)
    """
    
    def __init__(self, config: Optional[FeatureDetectorConfig] = None):
        """
        Инициализация детектора.
        
        Args:
            config: Конфигурация параметров
        """
        self.config = config or FeatureDetectorConfig()
        self._door_counter = 0
        self._window_counter = 0
        logger.info("FeatureDetector инициализирован")
    
    def reset_counters(self):
        """Сброс счетчиков ID."""
        self._door_counter = 0
        self._window_counter = 0
    
    def _generate_door_id(self) -> str:
        self._door_counter += 1
        return f"d{self._door_counter}"
    
    def _generate_window_id(self) -> str:
        self._window_counter += 1
        return f"win{self._window_counter}"
    
    def detect_door_arcs(self, binary_image: np.ndarray) -> List[Tuple[int, int, int]]:
        """
        Детекция дуг дверей через Hough Circle Transform.
        
        На архитектурных планах двери часто обозначаются дугой,
        показывающей направление открытия.
        
        Args:
            binary_image: Бинарное изображение
        
        Returns:
            Список кругов (x, y, radius)
        """
        # Размытие для уменьшения шума
        blurred = cv2.GaussianBlur(binary_image, (9, 9), 2)
        
        # Детекция кругов (дуг)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=self.config.circle_param1,
            param2=self.config.circle_param2,
            minRadius=self.config.circle_min_radius,
            maxRadius=self.config.circle_max_radius
        )
        
        if circles is None:
            return []
        
        circles = np.uint16(np.around(circles))
        result = [(int(c[0]), int(c[1]), int(c[2])) for c in circles[0]]
        
        logger.debug(f"Обнаружено {len(result)} потенциальных дуг дверей")
        return result
    
    def detect_wall_gaps(
        self, 
        binary_image: np.ndarray,
        min_gap: Optional[int] = None
    ) -> List[BoundingBox]:
        """
        Детекция разрывов в стенах (потенциальные двери/окна).
        
        Ищет горизонтальные и вертикальные разрывы в бинарном изображении.
        
        Args:
            binary_image: Бинарное изображение
            min_gap: Минимальная длина разрыва
        
        Returns:
            Список ограничивающих прямоугольников для разрывов
        """
        min_gap = min_gap or self.config.min_gap_length
        
        # Инвертируем изображение (стены -> черные, фон -> белый)
        inverted = cv2.bitwise_not(binary_image)
        
        # Применяем морфологию для выделения горизонтальных разрывов
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_gap, 1))
        h_gaps = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, h_kernel)
        
        # Применяем морфологию для выделения вертикальных разрывов
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_gap))
        v_gaps = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, v_kernel)
        
        # Объединяем
        all_gaps = cv2.bitwise_or(h_gaps, v_gaps)
        
        # Находим контуры разрывов
        contours, _ = cv2.findContours(
            all_gaps,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        gaps = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Фильтруем по размеру
            if w >= min_gap or h >= min_gap:
                gaps.append(BoundingBox(x, y, w, h))
        
        logger.debug(f"Обнаружено {len(gaps)} разрывов в стенах")
        return gaps
    
    def classify_gap_as_door_or_window(
        self, 
        gap: BoundingBox,
        binary_image: np.ndarray,
        arcs: List[Tuple[int, int, int]]
    ) -> Tuple[Optional[str], float]:
        """
        Классификация разрыва как двери или окна.
        
        Args:
            gap: Ограничивающий прямоугольник разрыва
            binary_image: Бинарное изображение
            arcs: Список обнаруженных дуг (x, y, radius)
        
        Returns:
            Tuple из (тип: 'door'/'window'/None, уверенность)
        """
        # Проверяем наличие дуги рядом с разрывом (признак двери)
        gap_center = gap.center
        
        for arc_x, arc_y, arc_r in arcs:
            dist = math.sqrt((gap_center[0] - arc_x)**2 + (gap_center[1] - arc_y)**2)
            if dist <= arc_r + self.config.wall_thickness_estimate * 2:
                return ('door', 0.8)
        
        # Анализируем размеры разрыва
        aspect_ratio = gap.width / max(gap.height, 1)
        
        # Окна обычно более вытянутые и находятся на внешних стенах
        if self.config.window_min_width <= gap.width <= self.config.window_max_width:
            if aspect_ratio > 2:
                return ('window', 0.6)
        
        # Двери обычно более квадратные/высокие
        if self.config.door_min_width <= gap.width <= self.config.door_max_width:
            return ('door', 0.5)
        
        return (None, 0.0)
    
    def detect_doors(self, binary_image: np.ndarray) -> List[Door]:
        """
        Детекция дверей на плане.
        
        Методы:
        1. Поиск дуг (Hough Circles) - классическое обозначение двери
        2. Поиск разрывов в стенах определенного размера
        
        Args:
            binary_image: Бинарное изображение
        
        Returns:
            Список обнаруженных дверей
        """
        doors = []
        
        # Метод 1: Детекция дуг
        if self.config.door_arc_detection:
            arcs = self.detect_door_arcs(binary_image)
            
            for arc_x, arc_y, arc_r in arcs:
                bbox = BoundingBox(
                    x=max(0, arc_x - arc_r),
                    y=max(0, arc_y - arc_r),
                    width=arc_r * 2,
                    height=arc_r * 2
                )
                
                door = Door(
                    id=self._generate_door_id(),
                    bbox=bbox,
                    door_type="swing",
                    swing_angle=90.0,
                    confidence=0.8
                )
                doors.append(door)
        
        # Метод 2: Поиск разрывов в стенах (дверные проемы)
        gaps = self.detect_wall_gaps(binary_image)
        
        for gap in gaps:
            # Проверяем размер - подходит для двери?
            gap_size = max(gap.width, gap.height)
            gap_thickness = min(gap.width, gap.height)
            
            if (self.config.door_min_width <= gap_size <= self.config.door_max_width and
                gap_thickness <= self.config.wall_thickness_estimate * 2):
                
                # Проверяем, что это не уже найденная дверь с дугой
                is_duplicate = False
                for existing_door in doors:
                    dist = math.sqrt(
                        (gap.center[0] - existing_door.bbox.center[0])**2 +
                        (gap.center[1] - existing_door.bbox.center[1])**2
                    )
                    if dist < self.config.door_max_width:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    door = Door(
                        id=self._generate_door_id(),
                        bbox=gap,
                        door_type="opening",  # Простой проем без дуги
                        swing_angle=0,
                        confidence=0.6
                    )
                    doors.append(door)
        
        logger.info(f"Обнаружено {len(doors)} дверей")
        return doors
    
    def detect_windows(
        self, 
        binary_image: np.ndarray,
        walls: Optional[List[Any]] = None
    ) -> List[Window]:
        """
        Детекция окон на плане.
        
        Окна определяются как:
        1. Двойные параллельные линии в стене
        2. Разрывы определенной формы на внешних стенах
        
        Args:
            binary_image: Бинарное изображение
            walls: Список стен (опционально, для контекста)
        
        Returns:
            Список обнаруженных окон
        """
        windows = []
        
        # Ищем характерные паттерны окон (двойные линии)
        # Используем морфологические операции для поиска
        
        # Горизонтальные окна
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
        h_lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, h_kernel)
        
        # Вертикальные окна
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 30))
        v_lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, v_kernel)
        
        # Объединяем и ищем контуры
        combined = cv2.bitwise_or(h_lines, v_lines)
        
        # Находим контуры
        contours, _ = cv2.findContours(
            combined,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Фильтруем по размеру и соотношению сторон
            if not (self.config.window_min_width <= max(w, h) <= self.config.window_max_width):
                continue
            
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            if aspect_ratio < 3:  # Окна обычно вытянутые
                continue
            
            bbox = BoundingBox(x, y, w, h)
            
            window = Window(
                id=self._generate_window_id(),
                bbox=bbox,
                window_type="standard",
                confidence=0.6
            )
            windows.append(window)
        
        logger.info(f"Обнаружено {len(windows)} окон")
        return windows
    
    def detect(
        self, 
        binary_image: np.ndarray,
        walls: Optional[List[Any]] = None
    ) -> Tuple[List[Door], List[Window]]:
        """
        Полная детекция дверей и окон.
        
        Args:
            binary_image: Бинарное изображение плана
            walls: Список стен (опционально)
        
        Returns:
            Tuple из (список дверей, список окон)
        """
        self.reset_counters()
        
        doors = self.detect_doors(binary_image)
        windows = self.detect_windows(binary_image, walls)
        
        return doors, windows
    
    def to_json_format(
        self, 
        doors: List[Door], 
        windows: List[Window]
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Конвертация в формат JSON.
        
        Args:
            doors: Список дверей
            windows: Список окон
        
        Returns:
            Tuple из (список словарей дверей, список словарей окон)
        """
        doors_json = [door.to_dict() for door in doors]
        windows_json = [window.to_dict() for window in windows]
        
        return doors_json, windows_json
