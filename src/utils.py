"""
Вспомогательные утилиты для Floor Plan Parser.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import json
from pathlib import Path


from typing import Any

def ensure_int_coords(data: Any) -> Any:
    """
    Преобразует все координаты numpy.int* в стандартные int.
    
    Важно для JSON сериализации, т.к. json.dump не поддерживает numpy типы.
    
    Args:
        data: Данные для преобразования (словарь, список, или примитив)
    
    Returns:
        Данные с преобразованными типами
    """
    if isinstance(data, np.integer):
        return int(data)
    elif isinstance(data, np.floating):
        return float(data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, dict):
        return {k: ensure_int_coords(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [ensure_int_coords(item) for item in data]
    elif isinstance(data, tuple):
        return tuple(ensure_int_coords(item) for item in data)
    return data


def draw_lines_on_image(
    image: np.ndarray,
    lines: List[Tuple[int, int, int, int]],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Отрисовка линий на изображении.
    
    Args:
        image: Исходное изображение
        lines: Список линий в формате (x1, y1, x2, y2)
        color: Цвет линий (BGR)
        thickness: Толщина линий
    
    Returns:
        Изображение с отрисованными линиями
    """
    result = image.copy()
    
    if len(result.shape) == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    
    for line in lines:
        x1, y1, x2, y2 = line
        cv2.line(result, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    
    return result


def draw_polygons_on_image(
    image: np.ndarray,
    polygons: List[List[Tuple[int, int]]],
    colors: Optional[List[Tuple[int, int, int]]] = None,
    fill_alpha: float = 0.3,
    border_thickness: int = 2
) -> np.ndarray:
    """
    Отрисовка полигонов на изображении.
    
    Args:
        image: Исходное изображение
        polygons: Список полигонов (каждый - список точек)
        colors: Список цветов для каждого полигона
        fill_alpha: Прозрачность заливки
        border_thickness: Толщина границы
    
    Returns:
        Изображение с отрисованными полигонами
    """
    result = image.copy()
    
    if len(result.shape) == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    
    if colors is None:
        np.random.seed(42)
        colors = [
            tuple(np.random.randint(100, 255, 3).tolist())
            for _ in range(len(polygons))
        ]
    
    overlay = result.copy()
    
    for i, polygon in enumerate(polygons):
        pts = np.array(polygon, dtype=np.int32)
        color = colors[i % len(colors)]
        
        # Заливка
        cv2.fillPoly(overlay, [pts], color)
        
        # Граница
        cv2.polylines(result, [pts], True, color, border_thickness)
    
    result = cv2.addWeighted(overlay, fill_alpha, result, 1 - fill_alpha, 0)
    
    return result


def create_sample_floor_plan(
    width: int = 800,
    height: int = 600,
    wall_thickness: int = 3,
    output_path: Optional[str] = None
) -> np.ndarray:
    """
    Создание тестового изображения плана.
    
    Args:
        width: Ширина изображения
        height: Высота изображения
        wall_thickness: Толщина стен
        output_path: Путь для сохранения (опционально)
    
    Returns:
        Изображение плана
    """
    # Белый фон
    image = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Внешние стены
    margin = 50
    cv2.rectangle(
        image, 
        (margin, margin), 
        (width - margin, height - margin), 
        (0, 0, 0), 
        wall_thickness
    )
    
    # Внутренняя вертикальная стена
    cv2.line(
        image,
        (width // 2, margin),
        (width // 2, height - margin - 100),
        (0, 0, 0),
        wall_thickness
    )
    
    # Внутренняя горизонтальная стена
    cv2.line(
        image,
        (margin, height // 2),
        (width // 2 - 50, height // 2),
        (0, 0, 0),
        wall_thickness
    )
    
    # Проем двери (разрыв в стене)
    # Дверь на горизонтальной стене
    door_y = height // 2
    door_x = margin + 100
    cv2.line(image, (door_x, door_y - 2), (door_x + 60, door_y - 2), (255, 255, 255), wall_thickness + 2)
    cv2.line(image, (door_x, door_y), (door_x + 60, door_y), (255, 255, 255), wall_thickness + 2)
    cv2.line(image, (door_x, door_y + 2), (door_x + 60, door_y + 2), (255, 255, 255), wall_thickness + 2)
    
    # Дуга открытия двери
    cv2.ellipse(image, (door_x + 60, door_y), (50, 50), 0, 90, 180, (0, 0, 0), 1)
    
    # Окно на внешней стене (двойная линия)
    window_y = margin
    window_x = width // 4
    cv2.line(image, (window_x, window_y - 2), (window_x + 80, window_y - 2), (128, 128, 128), 1)
    cv2.line(image, (window_x, window_y + 2), (window_x + 80, window_y + 2), (128, 128, 128), 1)
    
    if output_path:
        cv2.imwrite(output_path, image)
    
    return image


def validate_json_output(json_path: str) -> Tuple[bool, List[str]]:
    """
    Валидация JSON файла результатов.
    
    Args:
        json_path: Путь к JSON файлу
    
    Returns:
        Tuple из (валидно, список ошибок)
    """
    errors = []
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"JSON parsing error: {e}"]
    except FileNotFoundError:
        return False, [f"File not found: {json_path}"]
    
    # Проверка структуры
    if "meta" not in data:
        errors.append("Missing 'meta' field")
    else:
        if "source" not in data["meta"]:
            errors.append("Missing 'meta.source' field")
        if "image_size" not in data["meta"]:
            errors.append("Missing 'meta.image_size' field")
    
    if "walls" not in data:
        errors.append("Missing 'walls' field")
    else:
        for i, wall in enumerate(data["walls"]):
            if "id" not in wall:
                errors.append(f"Wall {i}: missing 'id' field")
            if "points" not in wall:
                errors.append(f"Wall {i}: missing 'points' field")
            elif not isinstance(wall["points"], list):
                errors.append(f"Wall {i}: 'points' must be a list")
            elif len(wall["points"]) < 2:
                errors.append(f"Wall {i}: 'points' must have at least 2 points")
    
    return len(errors) == 0, errors


def calculate_total_wall_length(json_data: dict) -> float:
    """
    Вычисление общей длины стен из JSON результатов.
    
    Args:
        json_data: Данные из JSON файла
    
    Returns:
        Общая длина в пикселях
    """
    total = 0.0
    
    for wall in json_data.get("walls", []):
        points = wall.get("points", [])
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            total += length
    
    return total


def calculate_room_areas(json_data: dict) -> List[Tuple[str, float]]:
    """
    Вычисление площадей комнат из JSON результатов.
    
    Args:
        json_data: Данные из JSON файла
    
    Returns:
        Список кортежей (id комнаты, площадь в пикселях²)
    """
    areas = []
    
    for room in json_data.get("rooms", []):
        room_id = room.get("id", "unknown")
        polygon = room.get("polygon", [])
        
        if len(polygon) >= 3:
            # Формула площади полигона (Shoelace formula)
            n = len(polygon)
            area = 0.0
            for i in range(n):
                j = (i + 1) % n
                area += polygon[i][0] * polygon[j][1]
                area -= polygon[j][0] * polygon[i][1]
            area = abs(area) / 2.0
            areas.append((room_id, area))
    
    return areas
