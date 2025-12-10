"""
Экспортеры результатов в различные форматы.

Поддерживаемые форматы:
- JSON (стандартный вывод)
- SVG (векторная графика)
- GeoJSON (для GIS систем)
- DXF (для CAD, опционально)
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import xml.etree.ElementTree as ET
from xml.dom import minidom


@dataclass
class ExportConfig:
    """Конфигурация экспорта."""
    
    # Общие
    pretty_print: bool = True
    include_metadata: bool = True
    
    # SVG
    svg_stroke_width: float = 2.0
    svg_wall_color: str = "#2563eb"  # Blue
    svg_door_color: str = "#16a34a"  # Green
    svg_window_color: str = "#0891b2"  # Cyan
    svg_room_colors: List[str] = None
    svg_room_opacity: float = 0.3
    svg_show_labels: bool = True
    svg_scale: float = 1.0
    
    def __post_init__(self):
        if self.svg_room_colors is None:
            self.svg_room_colors = [
                "#fecaca",  # Light red
                "#bbf7d0",  # Light green
                "#bfdbfe",  # Light blue
                "#fef08a",  # Light yellow
                "#e9d5ff",  # Light purple
                "#fed7aa",  # Light orange
            ]


class JSONExporter:
    """Экспорт в JSON формат."""
    
    def __init__(self, config: Optional[ExportConfig] = None):
        self.config = config or ExportConfig()
    
    def export(
        self,
        data: Dict[str, Any],
        output_path: str
    ):
        """
        Экспорт данных в JSON файл.
        
        Args:
            data: Данные для экспорта
            output_path: Путь к выходному файлу
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        indent = 2 if self.config.pretty_print else None
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)


class GeoJSONExporter:
    """Экспорт в GeoJSON формат (для GIS систем)."""
    
    def __init__(self, config: Optional[ExportConfig] = None):
        self.config = config or ExportConfig()
    
    def export(
        self,
        data: Dict[str, Any],
        output_path: str,
        coordinate_system: str = "image"
    ):
        """
        Экспорт в GeoJSON формат.
        
        Args:
            data: Данные для экспорта
            output_path: Путь к выходному файлу
            coordinate_system: Система координат ("image" или "geographic")
        """
        features = []
        
        # Стены как LineString
        for wall in data.get("walls", []):
            points = wall.get("points", [])
            if len(points) >= 2:
                feature = {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": points
                    },
                    "properties": {
                        "id": wall.get("id"),
                        "type": "wall",
                        "length": wall.get("length"),
                        "confidence": wall.get("confidence", 1.0)
                    }
                }
                features.append(feature)
        
        # Комнаты как Polygon
        for room in data.get("rooms", []):
            polygon = room.get("polygon", [])
            if len(polygon) >= 3:
                # GeoJSON требует замкнутый полигон
                if polygon[0] != polygon[-1]:
                    polygon = polygon + [polygon[0]]
                
                feature = {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [polygon]
                    },
                    "properties": {
                        "id": room.get("id"),
                        "type": "room",
                        "label": room.get("label"),
                        "area": room.get("area"),
                        "room_type": room.get("room_type"),
                        "confidence": room.get("confidence", 1.0)
                    }
                }
                features.append(feature)
        
        # Двери как Point
        for door in data.get("doors", []):
            center = door.get("center", [0, 0])
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": center
                },
                "properties": {
                    "id": door.get("id"),
                    "type": "door",
                    "width": door.get("width"),
                    "direction": door.get("direction"),
                    "confidence": door.get("confidence", 1.0)
                }
            }
            features.append(feature)
        
        # Окна как Point
        for window in data.get("windows", []):
            center = window.get("center", [0, 0])
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": center
                },
                "properties": {
                    "id": window.get("id"),
                    "type": "window",
                    "width": window.get("width"),
                    "confidence": window.get("confidence", 1.0)
                }
            }
            features.append(feature)
        
        geojson = {
            "type": "FeatureCollection",
            "features": features,
            "crs": {
                "type": "name",
                "properties": {
                    "name": f"urn:ogc:def:crs:OGC:1.3:CRS:{coordinate_system}"
                }
            }
        }
        
        if self.config.include_metadata:
            geojson["properties"] = {
                "source": data.get("meta", {}).get("source"),
                "image_size": data.get("meta", {}).get("image_size"),
                "processing_time": data.get("meta", {}).get("processing_time_seconds")
            }
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        indent = 2 if self.config.pretty_print else None
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(geojson, f, indent=indent, ensure_ascii=False)


class SVGExporter:
    """Экспорт в SVG формат (векторная графика)."""
    
    def __init__(self, config: Optional[ExportConfig] = None):
        self.config = config or ExportConfig()
    
    def export(
        self,
        data: Dict[str, Any],
        output_path: str,
        background_image: Optional[str] = None
    ):
        """
        Экспорт в SVG формат.
        
        Args:
            data: Данные для экспорта
            output_path: Путь к выходному файлу
            background_image: Путь к фоновому изображению (опционально)
        """
        # Получаем размеры
        meta = data.get("meta", {})
        image_size = meta.get("image_size", [800, 600])
        width, height = image_size
        
        scale = self.config.svg_scale
        
        # Создаем SVG
        svg = ET.Element('svg', {
            'xmlns': 'http://www.w3.org/2000/svg',
            'xmlns:xlink': 'http://www.w3.org/1999/xlink',
            'width': str(int(width * scale)),
            'height': str(int(height * scale)),
            'viewBox': f'0 0 {width} {height}'
        })
        
        # Стили
        style = ET.SubElement(svg, 'style')
        style.text = f"""
            .wall {{ stroke: {self.config.svg_wall_color}; stroke-width: {self.config.svg_stroke_width}; fill: none; stroke-linecap: round; }}
            .door {{ stroke: {self.config.svg_door_color}; stroke-width: {self.config.svg_stroke_width * 1.5}; fill: none; }}
            .door-fill {{ fill: {self.config.svg_door_color}; fill-opacity: 0.2; stroke: {self.config.svg_door_color}; stroke-width: 1; }}
            .window {{ stroke: {self.config.svg_window_color}; stroke-width: {self.config.svg_stroke_width * 1.5}; fill: none; }}
            .window-fill {{ fill: {self.config.svg_window_color}; fill-opacity: 0.2; stroke: {self.config.svg_window_color}; stroke-width: 1; }}
            .room {{ fill-opacity: {self.config.svg_room_opacity}; stroke-width: 1; stroke-opacity: 0.5; }}
            .label {{ font-family: Arial, sans-serif; font-size: 12px; fill: #374151; text-anchor: middle; }}
        """
        
        # Метаданные
        if self.config.include_metadata:
            title = ET.SubElement(svg, 'title')
            title.text = f"Floor Plan - {meta.get('source', 'Unknown')}"
            
            desc = ET.SubElement(svg, 'desc')
            desc.text = f"Processed floor plan with {len(data.get('walls', []))} walls, " \
                       f"{len(data.get('doors', []))} doors, {len(data.get('windows', []))} windows, " \
                       f"{len(data.get('rooms', []))} rooms"
        
        # Фоновое изображение (опционально)
        if background_image:
            img = ET.SubElement(svg, 'image', {
                'xlink:href': background_image,
                'x': '0',
                'y': '0',
                'width': str(width),
                'height': str(height),
                'opacity': '0.3'
            })
        
        # Группа для комнат (под остальным)
        rooms_group = ET.SubElement(svg, 'g', {'id': 'rooms'})
        colors = self.config.svg_room_colors
        
        for i, room in enumerate(data.get("rooms", [])):
            polygon = room.get("polygon", [])
            if len(polygon) >= 3:
                points = " ".join(f"{p[0]},{p[1]}" for p in polygon)
                color = colors[i % len(colors)]
                
                poly = ET.SubElement(rooms_group, 'polygon', {
                    'class': 'room',
                    'points': points,
                    'fill': color,
                    'stroke': color,
                    'id': room.get("id", f"room-{i}")
                })
                
                # Подпись комнаты
                if self.config.svg_show_labels:
                    centroid = room.get("centroid", polygon[0])
                    label = room.get("label") or room.get("room_type") or f"Room {i+1}"
                    
                    text = ET.SubElement(rooms_group, 'text', {
                        'class': 'label',
                        'x': str(centroid[0]),
                        'y': str(centroid[1])
                    })
                    text.text = label
        
        # Группа для стен
        walls_group = ET.SubElement(svg, 'g', {'id': 'walls'})
        
        for wall in data.get("walls", []):
            points = wall.get("points", [])
            if len(points) >= 2:
                path_d = f"M {points[0][0]} {points[0][1]}"
                for p in points[1:]:
                    path_d += f" L {p[0]} {p[1]}"
                
                path = ET.SubElement(walls_group, 'path', {
                    'class': 'wall',
                    'd': path_d,
                    'id': wall.get("id", "")
                })
        
        # Группа для дверей
        doors_group = ET.SubElement(svg, 'g', {'id': 'doors'})
        
        for i, door in enumerate(data.get("doors", [])):
            bbox = door.get("bbox", [])
            if len(bbox) == 4:
                x, y, w, h = bbox
                
                rect = ET.SubElement(doors_group, 'rect', {
                    'class': 'door-fill',
                    'x': str(x),
                    'y': str(y),
                    'width': str(w),
                    'height': str(h),
                    'id': door.get("id", f"door-{i}")
                })
                
                # Подпись
                if self.config.svg_show_labels:
                    text = ET.SubElement(doors_group, 'text', {
                        'class': 'label',
                        'x': str(x + w / 2),
                        'y': str(y - 5)
                    })
                    text.text = "Door"
        
        # Группа для окон
        windows_group = ET.SubElement(svg, 'g', {'id': 'windows'})
        
        for i, window in enumerate(data.get("windows", [])):
            bbox = window.get("bbox", [])
            if len(bbox) == 4:
                x, y, w, h = bbox
                
                rect = ET.SubElement(windows_group, 'rect', {
                    'class': 'window-fill',
                    'x': str(x),
                    'y': str(y),
                    'width': str(w),
                    'height': str(h),
                    'id': window.get("id", f"window-{i}")
                })
                
                # Подпись
                if self.config.svg_show_labels:
                    text = ET.SubElement(windows_group, 'text', {
                        'class': 'label',
                        'x': str(x + w / 2),
                        'y': str(y - 5)
                    })
                    text.text = "Win"
        
        # Сохранение
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if self.config.pretty_print:
            xml_str = ET.tostring(svg, encoding='unicode')
            dom = minidom.parseString(xml_str)
            pretty_xml = dom.toprettyxml(indent="  ")
            # Убираем первую строку с XML declaration
            pretty_xml = '\n'.join(pretty_xml.split('\n')[1:])
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(pretty_xml)
        else:
            tree = ET.ElementTree(svg)
            tree.write(output_path, encoding='unicode', xml_declaration=False)


class MultiFormatExporter:
    """Универсальный экспортер для всех форматов."""
    
    def __init__(self, config: Optional[ExportConfig] = None):
        self.config = config or ExportConfig()
        
        self.exporters = {
            'json': JSONExporter(self.config),
            'geojson': GeoJSONExporter(self.config),
            'svg': SVGExporter(self.config),
        }
    
    def export(
        self,
        data: Dict[str, Any],
        output_path: str,
        formats: List[str] = None
    ) -> List[str]:
        """
        Экспорт в несколько форматов.
        
        Args:
            data: Данные для экспорта
            output_path: Базовый путь (без расширения)
            formats: Список форматов для экспорта
        
        Returns:
            Список созданных файлов
        """
        if formats is None:
            formats = ['json']
        
        output_path = Path(output_path)
        stem = output_path.stem
        parent = output_path.parent
        
        created_files = []
        
        for fmt in formats:
            if fmt not in self.exporters:
                print(f"Warning: Unknown format '{fmt}', skipping")
                continue
            
            ext = fmt if fmt != 'geojson' else 'geojson'
            file_path = parent / f"{stem}.{ext}"
            
            self.exporters[fmt].export(data, str(file_path))
            created_files.append(str(file_path))
        
        return created_files


# Пример использования
if __name__ == "__main__":
    # Тестовые данные
    test_data = {
        "meta": {
            "source": "test_plan.png",
            "image_size": [800, 600],
            "processing_time_seconds": 0.5
        },
        "walls": [
            {"id": "wall-1", "points": [[100, 100], [700, 100]], "length": 600},
            {"id": "wall-2", "points": [[700, 100], [700, 500]], "length": 400},
        ],
        "doors": [
            {"id": "door-1", "center": [400, 100], "bbox": [380, 90, 40, 20], "width": 40}
        ],
        "windows": [
            {"id": "window-1", "center": [200, 100], "bbox": [180, 90, 40, 20], "width": 40}
        ],
        "rooms": [
            {
                "id": "room-1",
                "polygon": [[100, 100], [400, 100], [400, 300], [100, 300]],
                "area": 60000,
                "centroid": [250, 200],
                "label": "Living Room"
            }
        ]
    }
    
    # Экспорт
    exporter = MultiFormatExporter()
    files = exporter.export(test_data, "test_output", formats=['json', 'svg', 'geojson'])
    print(f"Created files: {files}")
