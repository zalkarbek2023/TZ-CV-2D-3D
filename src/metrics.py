"""
Метрики качества для оценки результатов обработки.

Включает:
- Покрытие изображения стенами
- Валидность геометрии
- Оценка качества детекции
- Сравнение с ground truth (если доступен)
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional
import json


@dataclass
class DetectionMetrics:
    """Метрики качества детекции."""
    
    # Покрытие
    wall_coverage_percent: float = 0.0  # % пикселей стен покрытых детекцией
    room_coverage_percent: float = 0.0  # % площади покрытой комнатами
    
    # Плотность
    wall_density: float = 0.0  # Длина стен на 1000 пикселей
    feature_density: float = 0.0  # Количество features на комнату
    
    # Качество геометрии
    avg_wall_length: float = 0.0
    min_wall_length: float = 0.0
    max_wall_length: float = 0.0
    
    avg_room_area: float = 0.0
    min_room_area: float = 0.0
    max_room_area: float = 0.0
    
    # Согласованность
    rooms_with_doors: int = 0
    rooms_without_doors: int = 0
    isolated_walls_count: int = 0
    
    # Общая оценка качества (0-100)
    quality_score: float = 0.0
    quality_grade: str = "Unknown"
    
    # Предупреждения
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Конвертация в словарь."""
        return {
            "coverage": {
                "wall_coverage_percent": round(self.wall_coverage_percent, 2),
                "room_coverage_percent": round(self.room_coverage_percent, 2)
            },
            "density": {
                "wall_density": round(self.wall_density, 4),
                "feature_density": round(self.feature_density, 2)
            },
            "geometry": {
                "walls": {
                    "avg_length": round(self.avg_wall_length, 1),
                    "min_length": round(self.min_wall_length, 1),
                    "max_length": round(self.max_wall_length, 1)
                },
                "rooms": {
                    "avg_area": round(self.avg_room_area, 1),
                    "min_area": round(self.min_room_area, 1),
                    "max_area": round(self.max_room_area, 1)
                }
            },
            "consistency": {
                "rooms_with_doors": self.rooms_with_doors,
                "rooms_without_doors": self.rooms_without_doors,
                "isolated_walls": self.isolated_walls_count
            },
            "quality": {
                "score": round(self.quality_score, 1),
                "grade": self.quality_grade
            },
            "warnings": self.warnings
        }


class MetricsCalculator:
    """Калькулятор метрик качества."""
    
    def __init__(self):
        self.grade_thresholds = {
            90: "A (Отлично)",
            75: "B (Хорошо)",
            60: "C (Удовлетворительно)",
            40: "D (Плохо)",
            0: "F (Неудовлетворительно)"
        }
    
    def calculate(
        self,
        binary_image: np.ndarray,
        walls: List[Dict],
        doors: List[Dict],
        windows: List[Dict],
        rooms: List[Dict]
    ) -> DetectionMetrics:
        """
        Вычисление всех метрик качества.
        
        Args:
            binary_image: Бинаризованное изображение
            walls: Список стен
            doors: Список дверей
            windows: Список окон
            rooms: Список комнат
        
        Returns:
            Объект с метриками
        """
        metrics = DetectionMetrics()
        
        h, w = binary_image.shape[:2]
        total_pixels = h * w
        
        # 1. Покрытие стенами
        metrics.wall_coverage_percent = self._calculate_wall_coverage(
            binary_image, walls, h, w
        )
        
        # 2. Покрытие комнатами
        metrics.room_coverage_percent = self._calculate_room_coverage(
            rooms, total_pixels
        )
        
        # 3. Статистика длин стен
        wall_lengths = self._get_wall_lengths(walls)
        if wall_lengths:
            metrics.avg_wall_length = np.mean(wall_lengths)
            metrics.min_wall_length = np.min(wall_lengths)
            metrics.max_wall_length = np.max(wall_lengths)
            metrics.wall_density = sum(wall_lengths) / (total_pixels / 1000)
        
        # 4. Статистика площадей комнат
        room_areas = [r.get("area", 0) for r in rooms]
        if room_areas:
            metrics.avg_room_area = np.mean(room_areas)
            metrics.min_room_area = np.min(room_areas)
            metrics.max_room_area = np.max(room_areas)
        
        # 5. Плотность features
        total_features = len(doors) + len(windows)
        metrics.feature_density = total_features / max(len(rooms), 1)
        
        # 6. Проверка согласованности
        metrics.rooms_with_doors, metrics.rooms_without_doors = \
            self._check_room_door_consistency(rooms, doors)
        
        # 7. Предупреждения
        metrics.warnings = self._generate_warnings(
            walls, doors, windows, rooms, metrics
        )
        
        # 8. Общая оценка качества
        metrics.quality_score = self._calculate_quality_score(metrics, walls, rooms)
        metrics.quality_grade = self._get_grade(metrics.quality_score)
        
        return metrics
    
    def _calculate_wall_coverage(
        self,
        binary_image: np.ndarray,
        walls: List[Dict],
        h: int,
        w: int
    ) -> float:
        """Вычисление покрытия стен."""
        if not walls:
            return 0.0
        
        # Создаем маску детектированных стен
        detected_mask = np.zeros((h, w), dtype=np.uint8)
        
        for wall in walls:
            points = wall.get("points", [])
            if len(points) >= 2:
                for i in range(len(points) - 1):
                    pt1 = tuple(int(x) for x in points[i])
                    pt2 = tuple(int(x) for x in points[i + 1])
                    cv2.line(detected_mask, pt1, pt2, 255, 5)  # Толщина 5
        
        # Маска оригинальных стен (черные пиксели в бинарном)
        if len(binary_image.shape) == 3:
            gray = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = binary_image
        
        wall_mask = (gray < 128).astype(np.uint8) * 255
        
        # Считаем пересечение
        intersection = cv2.bitwise_and(detected_mask, wall_mask)
        
        wall_pixels = np.sum(wall_mask > 0)
        if wall_pixels == 0:
            return 0.0
        
        covered_pixels = np.sum(intersection > 0)
        return (covered_pixels / wall_pixels) * 100
    
    def _calculate_room_coverage(
        self,
        rooms: List[Dict],
        total_pixels: int
    ) -> float:
        """Вычисление покрытия комнатами."""
        total_area = sum(r.get("area", 0) for r in rooms)
        return (total_area / total_pixels) * 100
    
    def _get_wall_lengths(self, walls: List[Dict]) -> List[float]:
        """Получение длин всех стен."""
        lengths = []
        
        for wall in walls:
            points = wall.get("points", [])
            wall_length = 0.0
            
            for i in range(len(points) - 1):
                x1, y1 = points[i]
                x2, y2 = points[i + 1]
                segment_length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                wall_length += segment_length
            
            if wall_length > 0:
                lengths.append(wall_length)
        
        return lengths
    
    def _check_room_door_consistency(
        self,
        rooms: List[Dict],
        doors: List[Dict]
    ) -> Tuple[int, int]:
        """Проверка связи комнат и дверей."""
        rooms_with_doors = 0
        
        for room in rooms:
            polygon = room.get("polygon", [])
            if not polygon:
                continue
            
            # Проверяем, есть ли дверь рядом с комнатой
            room_has_door = False
            for door in doors:
                door_center = door.get("center", [0, 0])
                # Проверяем близость к контуру комнаты
                pts = np.array(polygon)
                distance = cv2.pointPolygonTest(pts, tuple(door_center), True)
                
                if abs(distance) < 30:  # Дверь рядом с границей комнаты
                    room_has_door = True
                    break
            
            if room_has_door:
                rooms_with_doors += 1
        
        return rooms_with_doors, len(rooms) - rooms_with_doors
    
    def _generate_warnings(
        self,
        walls: List[Dict],
        doors: List[Dict],
        windows: List[Dict],
        rooms: List[Dict],
        metrics: DetectionMetrics
    ) -> List[str]:
        """Генерация предупреждений о качестве."""
        warnings = []
        
        # Проверка количества элементов
        if len(walls) < 4:
            warnings.append("Обнаружено менее 4 стен - возможно неполная детекция")
        
        if len(rooms) == 0:
            warnings.append("Комнаты не обнаружены")
        elif len(rooms) == 1:
            warnings.append("Обнаружена только 1 комната - проверьте разделение")
        
        if len(doors) == 0:
            warnings.append("Двери не обнаружены")
        
        # Проверка покрытия
        if metrics.wall_coverage_percent < 30:
            warnings.append(f"Низкое покрытие стен: {metrics.wall_coverage_percent:.1f}%")
        
        if metrics.room_coverage_percent < 20:
            warnings.append(f"Низкое покрытие комнатами: {metrics.room_coverage_percent:.1f}%")
        
        # Проверка согласованности
        if metrics.rooms_without_doors > 0:
            warnings.append(
                f"{metrics.rooms_without_doors} комнат без обнаруженных дверей"
            )
        
        # Проверка геометрии
        if metrics.avg_wall_length < 20:
            warnings.append("Средняя длина стен слишком мала - возможна фрагментация")
        
        return warnings
    
    def _calculate_quality_score(
        self,
        metrics: DetectionMetrics,
        walls: List[Dict],
        rooms: List[Dict]
    ) -> float:
        """Вычисление общей оценки качества (0-100)."""
        score = 0.0
        
        # Баллы за количество стен (макс 20)
        wall_score = min(len(walls) / 10, 1.0) * 20
        score += wall_score
        
        # Баллы за количество комнат (макс 20)
        if len(rooms) >= 2:
            room_score = min(len(rooms) / 5, 1.0) * 20
        elif len(rooms) == 1:
            room_score = 10
        else:
            room_score = 0
        score += room_score
        
        # Баллы за покрытие стенами (макс 20)
        coverage_score = min(metrics.wall_coverage_percent / 50, 1.0) * 20
        score += coverage_score
        
        # Баллы за покрытие комнатами (макс 20)
        room_coverage_score = min(metrics.room_coverage_percent / 60, 1.0) * 20
        score += room_coverage_score
        
        # Баллы за отсутствие предупреждений (макс 20)
        warning_penalty = len(metrics.warnings) * 4
        warning_score = max(0, 20 - warning_penalty)
        score += warning_score
        
        return min(score, 100)
    
    def _get_grade(self, score: float) -> str:
        """Получение буквенной оценки."""
        for threshold, grade in sorted(self.grade_thresholds.items(), reverse=True):
            if score >= threshold:
                return grade
        return "F"
    
    def compare_with_ground_truth(
        self,
        detected: Dict[str, Any],
        ground_truth: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Сравнение с ground truth (если доступен).
        
        Args:
            detected: Результаты детекции
            ground_truth: Правильные данные
        
        Returns:
            Словарь с precision, recall, f1 для каждого типа
        """
        results = {}
        
        for element_type in ["walls", "doors", "windows", "rooms"]:
            detected_count = len(detected.get(element_type, []))
            gt_count = len(ground_truth.get(element_type, []))
            
            # Упрощенный расчет (без IoU)
            if gt_count == 0:
                precision = 1.0 if detected_count == 0 else 0.0
                recall = 1.0
            else:
                # Предполагаем, что все детекции правильные (для упрощения)
                true_positives = min(detected_count, gt_count)
                precision = true_positives / max(detected_count, 1)
                recall = true_positives / gt_count
            
            f1 = 2 * precision * recall / max(precision + recall, 0.001)
            
            results[element_type] = {
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3)
            }
        
        return results


def print_metrics_report(metrics: DetectionMetrics):
    """Печать отчета о метриках."""
    print("\n" + "=" * 60)
    print("📊 ОТЧЕТ О КАЧЕСТВЕ ДЕТЕКЦИИ")
    print("=" * 60)
    
    print(f"\n📈 Покрытие:")
    print(f"   Стены:   {metrics.wall_coverage_percent:6.1f}%")
    print(f"   Комнаты: {metrics.room_coverage_percent:6.1f}%")
    
    print(f"\n📐 Геометрия стен:")
    print(f"   Средняя длина: {metrics.avg_wall_length:6.1f} px")
    print(f"   Мин/Макс:      {metrics.min_wall_length:.0f} - {metrics.max_wall_length:.0f} px")
    
    print(f"\n🏠 Геометрия комнат:")
    print(f"   Средняя площадь: {metrics.avg_room_area:8.0f} px²")
    print(f"   Мин/Макс:        {metrics.min_room_area:.0f} - {metrics.max_room_area:.0f} px²")
    
    print(f"\n🚪 Согласованность:")
    print(f"   Комнаты с дверями:  {metrics.rooms_with_doors}")
    print(f"   Комнаты без дверей: {metrics.rooms_without_doors}")
    
    print(f"\n⭐ Общая оценка: {metrics.quality_score:.0f}/100 ({metrics.quality_grade})")
    
    if metrics.warnings:
        print(f"\n⚠️  Предупреждения:")
        for w in metrics.warnings:
            print(f"   - {w}")
    else:
        print(f"\n✅ Предупреждений нет")
    
    print("\n" + "=" * 60)
