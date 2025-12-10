"""
Модуль детекции стен на архитектурных планах.

Использует классические методы компьютерного зрения:
- Hough Transform для детекции линий
- Кластеризация для группировки параллельных линий
- Объединение коллинеарных сегментов
- Построение полилиний для L-образных стен
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from collections import defaultdict
import logging
import math

logger = logging.getLogger(__name__)


@dataclass
class Point:
    """2D точка с целочисленными координатами."""
    x: int
    y: int
    
    def to_tuple(self) -> Tuple[int, int]:
        return (self.x, self.y)
    
    def to_list(self) -> List[int]:
        return [self.x, self.y]
    
    def distance_to(self, other: 'Point') -> float:
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)


@dataclass
class Line:
    """Линейный сегмент, определяемый двумя точками."""
    start: Point
    end: Point
    thickness: int = 1
    
    @property
    def length(self) -> float:
        return self.start.distance_to(self.end)
    
    @property
    def angle(self) -> float:
        """Угол линии в градусах (-90 до 90)."""
        dx = self.end.x - self.start.x
        dy = self.end.y - self.start.y
        return math.degrees(math.atan2(dy, dx))
    
    @property
    def midpoint(self) -> Point:
        """Середина линии."""
        return Point(
            (self.start.x + self.end.x) // 2,
            (self.start.y + self.end.y) // 2
        )
    
    def to_points_list(self) -> List[List[int]]:
        return [self.start.to_list(), self.end.to_list()]
    
    @classmethod
    def from_hough(cls, line: np.ndarray, thickness: int = 1) -> 'Line':
        """Создание Line из результата HoughLinesP."""
        x1, y1, x2, y2 = line
        return cls(
            start=Point(int(x1), int(y1)),
            end=Point(int(x2), int(y2)),
            thickness=thickness
        )


@dataclass
class Wall:
    """Стена - может состоять из нескольких линейных сегментов."""
    id: str
    segments: List[Line] = field(default_factory=list)
    thickness: int = 1
    
    @property
    def points(self) -> List[List[int]]:
        """Все точки стены как список координат."""
        if not self.segments:
            return []
        
        # Для простой стены из одной линии
        if len(self.segments) == 1:
            return self.segments[0].to_points_list()
        
        # Для полилинии - собираем все уникальные точки
        points = []
        for i, seg in enumerate(self.segments):
            if i == 0:
                points.append(seg.start.to_list())
            points.append(seg.end.to_list())
        
        return points
    
    @property
    def total_length(self) -> float:
        return sum(seg.length for seg in self.segments)


@dataclass
class Polyline:
    """Полилиния - последовательность соединенных точек."""
    id: str
    points: List[Point] = field(default_factory=list)
    is_closed: bool = False
    
    def to_points_list(self) -> List[List[int]]:
        return [p.to_list() for p in self.points]
    
    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0
        total = 0
        for i in range(len(self.points) - 1):
            total += self.points[i].distance_to(self.points[i + 1])
        return total


@dataclass
class Corner:
    """Угол - точка соединения двух стен."""
    point: Point
    wall_ids: List[str] = field(default_factory=list)
    angle: float = 90.0  # Угол в градусах


@dataclass
class WallDetectorConfig:
    """Конфигурация детектора стен."""
    
    # Параметры Hough Transform
    hough_rho: float = 1.0  # Разрешение аккумулятора в пикселях
    hough_theta: float = np.pi / 180  # Разрешение угла в радианах
    hough_threshold: int = 20  # Минимальное количество голосов (ещё меньше)
    hough_min_line_length: int = 10  # Минимальная длина линии (ещё меньше)
    hough_max_line_gap: int = 20  # Максимальный разрыв между сегментами (больше для объединения)
    
    # Параметры фильтрации
    min_wall_length: int = 10  # Минимальная длина стены
    
    # Параметры кластеризации
    angle_threshold: float = 10.0  # Порог угла для параллельных линий (градусы)
    distance_threshold: float = 25.0  # Порог расстояния для близких линий
    
    # Параметры объединения
    merge_gap_threshold: float = 40.0  # Максимальный разрыв для объединения
    merge_angle_threshold: float = 8.0  # Порог угла для коллинеарности
    
    # Параметры толщины
    estimate_thickness: bool = True  # Оценивать ли толщину стен
    
    # Параметры для углов
    corner_distance_threshold: float = 25.0  # Расстояние для определения угла


class WallDetector:
    """
    Детектор стен на архитектурных планах.
    
    Алгоритм:
    1. Детекция линий через Hough Transform
    2. Фильтрация коротких линий (шум)
    3. Кластеризация параллельных близких линий (толстые стены)
    4. Объединение коллинеарных сегментов (прерывистые линии)
    5. Определение углов (L-образные соединения)
    6. Построение полилиний
    
    Example:
        >>> detector = WallDetector()
        >>> walls = detector.detect(binary_image)
        >>> json_walls = detector.to_json_format(walls)
    """
    
    def __init__(self, config: Optional[WallDetectorConfig] = None):
        """
        Инициализация детектора стен.
        
        Args:
            config: Конфигурация параметров. Если None, используются значения по умолчанию.
        """
        self.config = config or WallDetectorConfig()
        self._wall_counter = 0
        logger.info(f"WallDetector инициализирован")
    
    def _generate_wall_id(self) -> str:
        """Генерация уникального ID для стены."""
        self._wall_counter += 1
        return f"w{self._wall_counter}"
    
    def reset_counter(self):
        """Сброс счетчика ID."""
        self._wall_counter = 0
    
    def detect_lines(self, binary_image: np.ndarray) -> List[Line]:
        """
        Детекция линий на бинарном изображении.
        
        Использует комбинацию методов:
        1. Probabilistic Hough Line Transform
        2. Скелетонизация для тонких линий
        
        Args:
            binary_image: Бинарное изображение (результат предобработки)
        
        Returns:
            Список детектированных линий
        """
        # Метод 1: Применяем скелетонизацию для получения центральных линий стен
        # Это помогает избежать дублирования линий на толстых стенах
        skeleton = cv2.ximgproc.thinning(binary_image) if hasattr(cv2, 'ximgproc') else binary_image
        
        # Применяем детектор краев Canny
        edges = cv2.Canny(skeleton, 50, 150, apertureSize=3)
        
        # Детекция линий через Hough Transform
        lines = cv2.HoughLinesP(
            edges,
            rho=self.config.hough_rho,
            theta=self.config.hough_theta,
            threshold=self.config.hough_threshold,
            minLineLength=self.config.hough_min_line_length,
            maxLineGap=self.config.hough_max_line_gap
        )
        
        if lines is None:
            # Попробуем на оригинальном бинарном изображении
            edges_orig = cv2.Canny(binary_image, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(
                edges_orig,
                rho=self.config.hough_rho,
                theta=self.config.hough_theta,
                threshold=self.config.hough_threshold,
                minLineLength=self.config.hough_min_line_length,
                maxLineGap=self.config.hough_max_line_gap
            )
        
        if lines is None:
            logger.warning("Линии не обнаружены")
            return []
        
        detected_lines = []
        for line in lines:
            detected_lines.append(Line.from_hough(line[0]))
        
        logger.info(f"Обнаружено {len(detected_lines)} линий")
        return detected_lines
    
    def filter_short_lines(
        self, 
        lines: List[Line], 
        min_length: Optional[int] = None
    ) -> List[Line]:
        """
        Фильтрация коротких линий (шума).
        
        Args:
            lines: Список линий
            min_length: Минимальная длина. Если None, используется из конфига.
        
        Returns:
            Отфильтрованный список линий
        """
        min_length = min_length or self.config.min_wall_length
        
        filtered = [line for line in lines if line.length >= min_length]
        
        logger.debug(f"Отфильтровано {len(lines) - len(filtered)} коротких линий")
        return filtered
    
    def cluster_parallel_lines(self, lines: List[Line]) -> List[List[Line]]:
        """
        Кластеризация параллельных близких линий.
        
        Группирует линии, которые:
        1. Имеют схожий угол наклона
        2. Находятся близко друг к другу
        
        Это помогает объединить линии, представляющие одну толстую стену.
        
        Args:
            lines: Список линий
        
        Returns:
            Список кластеров (каждый кластер - список линий)
        """
        if not lines:
            return []
        
        clusters: List[List[Line]] = []
        used = set()
        
        for i, line1 in enumerate(lines):
            if i in used:
                continue
            
            cluster = [line1]
            used.add(i)
            
            for j, line2 in enumerate(lines):
                if j in used:
                    continue
                
                # Проверяем параллельность
                angle_diff = abs(line1.angle - line2.angle)
                if angle_diff > 90:
                    angle_diff = 180 - angle_diff
                
                if angle_diff > self.config.angle_threshold:
                    continue
                
                # Проверяем расстояние между линиями
                dist = self._perpendicular_distance(line1, line2)
                if dist <= self.config.distance_threshold:
                    cluster.append(line2)
                    used.add(j)
            
            clusters.append(cluster)
        
        logger.debug(f"Создано {len(clusters)} кластеров из {len(lines)} линий")
        return clusters
    
    def _perpendicular_distance(self, line1: Line, line2: Line) -> float:
        """
        Вычисление перпендикулярного расстояния между двумя линиями.
        
        Использует расстояние между серединами линий с учетом угла.
        """
        mid1 = line1.midpoint
        mid2 = line2.midpoint
        
        # Упрощенное вычисление через расстояние между серединами
        # с проекцией на перпендикуляр
        angle_rad = math.radians(line1.angle)
        
        dx = mid2.x - mid1.x
        dy = mid2.y - mid1.y
        
        # Перпендикулярное расстояние
        perp_dist = abs(dx * math.sin(angle_rad) - dy * math.cos(angle_rad))
        
        return perp_dist
    
    def merge_cluster(self, cluster: List[Line]) -> Line:
        """
        Объединение кластера параллельных линий в одну.
        
        Создает одну репрезентативную линию из кластера близких параллельных линий.
        
        Args:
            cluster: Кластер линий
        
        Returns:
            Объединенная линия
        """
        if len(cluster) == 1:
            return cluster[0]
        
        # Собираем все точки
        all_points = []
        for line in cluster:
            all_points.extend([
                (line.start.x, line.start.y),
                (line.end.x, line.end.y)
            ])
        
        # Средний угол кластера
        avg_angle = np.mean([line.angle for line in cluster])
        
        # Проецируем точки на направление линии
        angle_rad = math.radians(avg_angle)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        
        projections = []
        for px, py in all_points:
            proj = px * cos_a + py * sin_a
            projections.append((proj, px, py))
        
        # Находим крайние точки
        projections.sort(key=lambda x: x[0])
        
        _, x1, y1 = projections[0]
        _, x2, y2 = projections[-1]
        
        # Средняя толщина кластера (примерная оценка)
        avg_thickness = max(1, int(self._estimate_cluster_thickness(cluster)))
        
        return Line(
            start=Point(int(x1), int(y1)),
            end=Point(int(x2), int(y2)),
            thickness=avg_thickness
        )
    
    def _estimate_cluster_thickness(self, cluster: List[Line]) -> float:
        """Оценка толщины стены по кластеру линий."""
        if len(cluster) < 2:
            return 1.0
        
        # Оцениваем как расстояние между крайними линиями
        distances = []
        for i in range(len(cluster)):
            for j in range(i + 1, len(cluster)):
                dist = self._perpendicular_distance(cluster[i], cluster[j])
                distances.append(dist)
        
        return max(distances) if distances else 1.0
    
    def merge_collinear_segments(self, lines: List[Line]) -> List[Line]:
        """
        Объединение коллинеарных сегментов в одну линию.
        
        Объединяет линии, которые:
        1. Имеют очень близкий угол (почти параллельны)
        2. Лежат на одной прямой (малое перпендикулярное расстояние)
        3. Имеют малый разрыв между концами
        
        Args:
            lines: Список линий
        
        Returns:
            Список объединенных линий
        """
        if not lines:
            return []
        
        result = []
        used = set()
        
        # Сортируем по углу для эффективности
        sorted_lines = sorted(enumerate(lines), key=lambda x: x[1].angle)
        
        for i, (orig_idx, line1) in enumerate(sorted_lines):
            if orig_idx in used:
                continue
            
            merged = [line1]
            used.add(orig_idx)
            
            for j, (orig_idx2, line2) in enumerate(sorted_lines[i + 1:], i + 1):
                if orig_idx2 in used:
                    continue
                
                # Проверяем угол
                angle_diff = abs(line1.angle - line2.angle)
                if angle_diff > self.config.merge_angle_threshold:
                    continue
                
                # Проверяем коллинеарность и близость
                if self._are_collinear_and_close(line1, line2):
                    merged.append(line2)
                    used.add(orig_idx2)
            
            # Объединяем все коллинеарные сегменты
            if len(merged) > 1:
                merged_line = self._merge_segments(merged)
                result.append(merged_line)
            else:
                result.append(line1)
        
        logger.debug(f"После объединения коллинеарных: {len(lines)} -> {len(result)} линий")
        return result
    
    def _are_collinear_and_close(self, line1: Line, line2: Line) -> bool:
        """Проверка, являются ли линии коллинеарными и близкими."""
        # Проверка перпендикулярного расстояния
        perp_dist = self._perpendicular_distance(line1, line2)
        if perp_dist > self.config.distance_threshold:
            return False
        
        # Проверка расстояния между ближайшими концами
        min_gap = min(
            line1.start.distance_to(line2.start),
            line1.start.distance_to(line2.end),
            line1.end.distance_to(line2.start),
            line1.end.distance_to(line2.end)
        )
        
        return min_gap <= self.config.merge_gap_threshold
    
    def _merge_segments(self, lines: List[Line]) -> Line:
        """Объединение списка коллинеарных сегментов."""
        # Собираем все точки
        all_points = []
        for line in lines:
            all_points.append(line.start)
            all_points.append(line.end)
        
        # Находим две наиболее удаленные точки
        max_dist = 0
        best_pair = (all_points[0], all_points[1])
        
        for i, p1 in enumerate(all_points):
            for p2 in all_points[i + 1:]:
                dist = p1.distance_to(p2)
                if dist > max_dist:
                    max_dist = dist
                    best_pair = (p1, p2)
        
        avg_thickness = int(np.mean([line.thickness for line in lines]))
        
        return Line(
            start=best_pair[0],
            end=best_pair[1],
            thickness=avg_thickness
        )
    
    def detect_corners(self, lines: List[Line]) -> List[Corner]:
        """
        Обнаружение углов (L-образных соединений).
        
        Args:
            lines: Список линий (стен)
        
        Returns:
            Список обнаруженных углов
        """
        corners = []
        threshold = self.config.corner_distance_threshold
        
        for i, line1 in enumerate(lines):
            for j, line2 in enumerate(lines[i + 1:], i + 1):
                # Пропускаем почти параллельные линии
                angle_diff = abs(line1.angle - line2.angle)
                if angle_diff < 30 or (180 - angle_diff) < 30:
                    continue
                
                # Проверяем близость концов
                endpoints_pairs = [
                    (line1.start, line2.start),
                    (line1.start, line2.end),
                    (line1.end, line2.start),
                    (line1.end, line2.end)
                ]
                
                for p1, p2 in endpoints_pairs:
                    dist = p1.distance_to(p2)
                    if dist <= threshold:
                        # Нашли угол
                        corner_point = Point(
                            (p1.x + p2.x) // 2,
                            (p1.y + p2.y) // 2
                        )
                        corners.append(Corner(
                            point=corner_point,
                            wall_ids=[f"l{i}", f"l{j}"],
                            angle=abs(line1.angle - line2.angle)
                        ))
                        break
        
        logger.debug(f"Обнаружено {len(corners)} углов")
        return corners
    
    def build_polylines(
        self, 
        lines: List[Line], 
        corners: List[Corner]
    ) -> List[Polyline]:
        """
        Построение полилиний из линий и углов.
        
        Args:
            lines: Список линий
            corners: Список углов
        
        Returns:
            Список полилиний
        """
        if not corners:
            # Без углов каждая линия - отдельная полилиния
            polylines = []
            for i, line in enumerate(lines):
                polylines.append(Polyline(
                    id=f"p{i+1}",
                    points=[line.start, line.end]
                ))
            return polylines
        
        # Строим граф соединений
        # Упрощенная реализация - объединяем линии через углы
        polylines = []
        used_lines = set()
        
        for i, line in enumerate(lines):
            if i in used_lines:
                continue
            
            polyline_points = [line.start, line.end]
            used_lines.add(i)
            
            # Ищем соединения через углы
            changed = True
            while changed:
                changed = False
                for corner in corners:
                    corner_pt = corner.point
                    
                    # Проверяем, можно ли продолжить полилинию
                    start_dist = polyline_points[0].distance_to(corner_pt)
                    end_dist = polyline_points[-1].distance_to(corner_pt)
                    
                    if start_dist <= self.config.corner_distance_threshold:
                        # Ищем линию, соединенную с этим углом
                        for j, other_line in enumerate(lines):
                            if j in used_lines:
                                continue
                            
                            other_start_dist = other_line.start.distance_to(corner_pt)
                            other_end_dist = other_line.end.distance_to(corner_pt)
                            
                            if other_start_dist <= self.config.corner_distance_threshold:
                                polyline_points.insert(0, other_line.end)
                                used_lines.add(j)
                                changed = True
                                break
                            elif other_end_dist <= self.config.corner_distance_threshold:
                                polyline_points.insert(0, other_line.start)
                                used_lines.add(j)
                                changed = True
                                break
                    
                    if end_dist <= self.config.corner_distance_threshold:
                        for j, other_line in enumerate(lines):
                            if j in used_lines:
                                continue
                            
                            other_start_dist = other_line.start.distance_to(corner_pt)
                            other_end_dist = other_line.end.distance_to(corner_pt)
                            
                            if other_start_dist <= self.config.corner_distance_threshold:
                                polyline_points.append(other_line.end)
                                used_lines.add(j)
                                changed = True
                                break
                            elif other_end_dist <= self.config.corner_distance_threshold:
                                polyline_points.append(other_line.start)
                                used_lines.add(j)
                                changed = True
                                break
            
            polylines.append(Polyline(
                id=f"p{len(polylines)+1}",
                points=polyline_points
            ))
        
        return polylines
    
    def detect(self, binary_image: np.ndarray) -> List[Wall]:
        """
        Полный пайплайн детекции стен.
        
        Этапы:
        1. Детекция линий (Hough Transform)
        2. Фильтрация коротких линий
        3. Кластеризация параллельных линий
        4. Объединение кластеров
        5. Объединение коллинеарных сегментов
        6. Формирование стен
        
        Args:
            binary_image: Бинарное изображение плана
        
        Returns:
            Список обнаруженных стен
        """
        self.reset_counter()
        
        # 1. Детекция линий
        lines = self.detect_lines(binary_image)
        
        if not lines:
            logger.warning("Стены не обнаружены")
            return []
        
        # 2. Фильтрация
        filtered_lines = self.filter_short_lines(lines)
        
        # 3. Кластеризация параллельных линий
        clusters = self.cluster_parallel_lines(filtered_lines)
        
        # 4. Объединение кластеров
        merged_lines = [self.merge_cluster(cluster) for cluster in clusters]
        
        # 5. Объединение коллинеарных сегментов
        final_lines = self.merge_collinear_segments(merged_lines)
        
        # 6. Формирование стен
        walls = []
        for line in final_lines:
            wall = Wall(
                id=self._generate_wall_id(),
                segments=[line],
                thickness=line.thickness
            )
            walls.append(wall)
        
        logger.info(f"Обнаружено {len(walls)} стен")
        return walls
    
    def to_json_format(self, walls: List[Wall]) -> List[Dict[str, Any]]:
        """
        Конвертация стен в формат JSON.
        
        Args:
            walls: Список стен
        
        Returns:
            Список словарей в требуемом формате JSON
        """
        result = []
        
        for wall in walls:
            wall_dict = {
                "id": wall.id,
                "points": wall.points,
            }
            
            if wall.thickness > 1:
                wall_dict["thickness"] = wall.thickness
            
            result.append(wall_dict)
        
        return result
