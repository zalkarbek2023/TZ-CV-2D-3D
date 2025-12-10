#!/usr/bin/env python3
"""
Floor Plan Parser - CLI интерфейс.

Использование:
    python main.py process image1.png image2.png --output results/
    python main.py process ./plans/ --output results/ --visualize
    python main.py demo
    python main.py config --generate config.yaml

Примеры:
    # Обработка одного изображения
    python main.py process floor_plan.png -o output/

    # Обработка папки с изображениями
    python main.py process ./input_plans/ -o ./results/ -v

    # Запуск демо на примерах
    python main.py demo

    # Генерация конфигурационного файла
    python main.py config --generate my_config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Добавляем путь к модулям
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import FloorPlanPipeline, PipelineConfig


def get_image_files(input_path: str, extensions: tuple = ('.png', '.jpg', '.jpeg', '.bmp')) -> List[Path]:
    """
    Получение списка файлов изображений.
    
    Args:
        input_path: Путь к файлу или директории
        extensions: Допустимые расширения файлов
    
    Returns:
        Список путей к изображениям
    """
    path_obj = Path(input_path)
    
    if path_obj.is_file():
        if path_obj.suffix.lower() in extensions:
            return [path_obj]
        else:
            logger.warning(f"Файл {path_obj} имеет неподдерживаемое расширение")
            return []
    
    if path_obj.is_dir():
        files: List[Path] = []
        for ext in extensions:
            files.extend(path_obj.glob(f"*{ext}"))
            files.extend(path_obj.glob(f"*{ext.upper()}"))
        return sorted(files)
    
    logger.error(f"Путь не существует: {path_obj}")
    return []


def cmd_process(args):
    """Команда обработки изображений."""
    # Собираем все файлы изображений
    all_images: List[Path] = []
    
    for input_path in args.input:
        images = get_image_files(input_path)
        all_images.extend(images)
    
    if not all_images:
        logger.error("Не найдено изображений для обработки")
        logger.info("Подсказка: если имя файла содержит пробелы, заключите его в кавычки:")
        logger.info('  python main.py process "имя файла с пробелами.png" -o output/')
        sys.exit(1)
    
    logger.info(f"Найдено {len(all_images)} изображений для обработки")
    
    # Загрузка конфигурации
    config = None
    if args.config:
        try:
            config = PipelineConfig.from_yaml(args.config)
            logger.info(f"Загружена конфигурация из {args.config}")
        except Exception as e:
            logger.warning(f"Не удалось загрузить конфигурацию: {e}. Используются значения по умолчанию.")
    
    if config is None:
        config = PipelineConfig()
    
    # Переопределяем параметры из командной строки
    config.save_visualization = args.visualize
    
    # Опции метрик и форматов
    if hasattr(args, 'no_metrics') and args.no_metrics:
        config.calculate_metrics = False
    
    # Создание пайплайна
    pipeline = FloorPlanPipeline(config)
    
    # Создание выходной директории
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Обработка
    successful = 0
    failed = 0
    
    try:
        # Опциональный прогресс-бар
        try:
            from tqdm import tqdm
            images_iter = tqdm(all_images, desc="Обработка", unit="img")
        except ImportError:
            images_iter = all_images
            logger.info("Установите tqdm для отображения прогресса: pip install tqdm")
        
        for image_path in images_iter:
            try:
                result = pipeline.process_and_save(
                    str(image_path),
                    str(output_dir),
                    save_visualization=args.visualize
                )
                successful += 1
                
                if not hasattr(images_iter, '__iter__') or not hasattr(images_iter, 'set_postfix'):
                    # Базовая информация
                    info_msg = (
                        f"✓ {image_path.name}: "
                        f"{len(result.walls)} стен, "
                        f"{len(result.doors)} дверей, "
                        f"{len(result.windows)} окон, "
                        f"{len(result.rooms)} комнат"
                    )
                    logger.info(info_msg)
                    
                    # Показываем метрики качества если есть
                    if result.metrics and hasattr(args, 'show_metrics') and args.show_metrics:
                        quality = result.metrics.get("quality", {})
                        logger.info(
                            f"  📊 Качество: {quality.get('score', 0)}/100 ({quality.get('grade', 'N/A')})"
                        )
            except Exception as e:
                failed += 1
                logger.error(f"✗ Ошибка при обработке {image_path.name}: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
    
    except KeyboardInterrupt:
        logger.info("\nОбработка прервана пользователем")
    
    # Итоги
    print("\n" + "="*50)
    print(f"Обработка завершена:")
    print(f"  ✓ Успешно: {successful}")
    print(f"  ✗ Ошибок: {failed}")
    print(f"  Результаты: {output_dir.absolute()}")
    print("="*50)


def cmd_demo(args):
    """Команда запуска демонстрации."""
    print("\n" + "="*50)
    print("Floor Plan Parser - Демонстрация")
    print("="*50 + "\n")
    
    # Проверяем наличие примеров
    examples_dir = Path(__file__).parent / "examples"
    data_input_dir = Path(__file__).parent / "data" / "input"
    
    demo_images = []
    
    for check_dir in [examples_dir, data_input_dir]:
        if check_dir.exists():
            demo_images = get_image_files(str(check_dir))
            if demo_images:
                break
    
    if not demo_images:
        print("Демо-изображения не найдены.")
        print("\nДля запуска демо:")
        print("1. Создайте папку 'data/input/' или 'examples/'")
        print("2. Поместите туда изображения планов (PNG/JPG)")
        print("3. Запустите: python main.py demo")
        print("\nИли обработайте свои изображения:")
        print("  python main.py process your_image.png -o output/")
        return
    
    print(f"Найдено {len(demo_images)} демо-изображений\n")
    
    # Создаем пайплайн
    config = PipelineConfig(
        detect_walls=True,
        detect_doors=True,
        detect_windows=True,
        detect_rooms=True,
        save_visualization=True
    )
    pipeline = FloorPlanPipeline(config)
    
    # Выходная директория
    output_dir = Path(__file__).parent / "data" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Обработка
    for i, image_path in enumerate(demo_images[:5], 1):  # Максимум 5 изображений
        print(f"\n[{i}/{min(len(demo_images), 5)}] Обработка: {image_path.name}")
        print("-" * 40)
        
        try:
            result = pipeline.process_and_save(
                str(image_path),
                str(output_dir),
                save_visualization=True
            )
            
            print(f"  Размер изображения: {result.image_size[0]}x{result.image_size[1]}")
            print(f"  Время обработки: {result.processing_time:.2f} сек")
            print(f"  Обнаружено:")
            print(f"    - Стены: {len(result.walls)}")
            print(f"    - Двери: {len(result.doors)}")
            print(f"    - Окна: {len(result.windows)}")
            print(f"    - Комнаты: {len(result.rooms)}")
            
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")
    
    print("\n" + "="*50)
    print(f"Результаты сохранены в: {output_dir.absolute()}")
    print("="*50)


def cmd_config(args):
    """Команда работы с конфигурацией."""
    if args.generate:
        config = PipelineConfig()
        config.to_yaml(args.generate)
        print(f"Конфигурация сохранена в: {args.generate}")
        print("\nОтредактируйте файл для настройки параметров.")
        print("Затем используйте: python main.py process image.png -c config.yaml")
    else:
        print("Укажите --generate FILE для создания файла конфигурации")


def main():
    """Главная функция CLI."""
    parser = argparse.ArgumentParser(
        prog='floor_plan_parser',
        description='Извлечение геометрии из архитектурных планов',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--verbose', '-V',
        action='store_true',
        help='Подробный вывод (включая трейсбеки ошибок)'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Доступные команды')
    
    # Команда process
    process_parser = subparsers.add_parser(
        'process',
        help='Обработка изображений планов',
        description='Извлекает геометрию стен, дверей, окон и комнат из изображений'
    )
    process_parser.add_argument(
        'input',
        nargs='+',
        help='Путь к изображению или директории с изображениями'
    )
    process_parser.add_argument(
        '--output', '-o',
        default='./output',
        help='Директория для результатов (default: ./output)'
    )
    process_parser.add_argument(
        '--visualize', '-v',
        action='store_true',
        help='Сохранять визуализацию результатов'
    )
    process_parser.add_argument(
        '--config', '-c',
        help='Путь к YAML файлу конфигурации'
    )
    process_parser.add_argument(
        '--show-metrics', '-m',
        action='store_true',
        help='Показывать метрики качества в выводе'
    )
    process_parser.add_argument(
        '--no-metrics',
        action='store_true',
        help='Отключить расчет метрик качества'
    )
    process_parser.add_argument(
        '--format', '-f',
        nargs='+',
        default=['json'],
        choices=['json', 'svg', 'geojson'],
        help='Форматы экспорта (default: json)'
    )
    process_parser.set_defaults(func=cmd_process)
    
    # Команда demo
    demo_parser = subparsers.add_parser(
        'demo',
        help='Запуск демонстрации на примерах',
        description='Обрабатывает демо-изображения из папки examples/'
    )
    demo_parser.set_defaults(func=cmd_demo)
    
    # Команда config
    config_parser = subparsers.add_parser(
        'config',
        help='Управление конфигурацией',
        description='Создание и редактирование файлов конфигурации'
    )
    config_parser.add_argument(
        '--generate', '-g',
        metavar='FILE',
        help='Сгенерировать файл конфигурации по умолчанию'
    )
    config_parser.set_defaults(func=cmd_config)
    
    # Парсинг аргументов
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    
    # Выполнение команды
    args.func(args)


if __name__ == '__main__':
    main()
