#!/usr/bin/env python3
"""
Скрипт для проверки установки всех зависимостей проекта
"""

import sys
import importlib
import pkg_resources
from pathlib import Path

# Список обязательных пакетов и их минимальных версий
REQUIRED_PACKAGES = {
    'numpy': '1.24.0',
    'scipy': '1.11.0',
    'pandas': '2.0.0',
    'scikit-learn': '1.3.0',
    'matplotlib': '3.7.0',
    'seaborn': '0.12.0',
    'plotly': '5.18.0',
    'pywavelets': '1.5.0',
    'streamlit': '1.28.0',
    'pyyaml': '6.0',
    'openpyxl': '3.1.0',
    'statsmodels': '0.14.0',
    'plotly_express': '0.4.0',
    'streamlit_plotly_events': '0.0.4',
    'tqdm': '4.66.0',
    'python_dateutil': '2.8.2',
    'pillow': '10.0.0',
}

# Список опциональных пакетов (для расширенной функциональности)
OPTIONAL_PACKAGES = {
    'mne': '1.6.0',           # Для анализа ЭЭГ
    'neurokit2': '0.2.6',     # Для обработки физиологических сигналов
    'bokeh': '3.3.0',         # Альтернативная интерактивная визуализация
    'altair': '5.2.0',        # Декларативная визуализация
    'pydeck': '0.8.0',        # 3D визуализация
    'numba': '0.58.0',        # Ускорение вычислений
    'joblib': '1.3.0',        # Параллельные вычисления
    'reportlab': '4.0.0',     # Генерация PDF
    'python_docx': '1.1.0',   # Работа с Word
}

def print_colored(text, color_code):
    """Вывод цветного текста"""
    print(f"{color_code}{text}\033[0m")

def check_package(package_name, min_version=None):
    """Проверка установки пакета"""
    try:
        # Пытаемся импортировать
        module = importlib.import_module(package_name.replace('_', '-').split('-')[0])
        
        # Получаем версию
        version = getattr(module, '__version__', 'unknown')
        
        # Проверяем версию если указана минимальная
        if min_version and version != 'unknown':
            from pkg_resources import parse_version
            if parse_version(version) < parse_version(min_version):
                return False, version, f"Требуется версия {min_version}+, установлена {version}"
        
        return True, version, "OK"
        
    except ImportError:
        return False, None, "Не установлен"
    except Exception as e:
        return False, None, f"Ошибка: {str(e)}"

def check_python_version():
    """Проверка версии Python"""
    print_colored("\nПроверка версии Python:", "\033[96m")
    
    required = (3, 8)
    current = sys.version_info[:2]
    
    if current >= required:
        print_colored(f"  Успешно: Python {current[0]}.{current[1]}.{sys.version_info[2]} (требуется {required[0]}.{required[1]}+)", "\033[92m")
        return True
    else:
        print_colored(f"  Ошибка: Python {current[0]}.{current[1]}.{sys.version_info[2]} (требуется {required[0]}.{required[1]}+)", "\033[91m")
        return False

def check_required_packages():
    """Проверка обязательных пакетов"""
    print_colored("\nПроверка обязательных пакетов:", "\033[96m")
    
    results = []
    all_ok = True
    
    for package, min_version in REQUIRED_PACKAGES.items():
        installed, version, message = check_package(package, min_version)
        
        if installed:
            status = "Успешно"
            color = "\033[92m"
            if version == 'unknown':
                version_info = "версия неизвестна"
            else:
                version_info = f"v{version}"
        else:
            status = "Ошибка"
            color = "\033[91m"
            version_info = message
            all_ok = False
        
        results.append((package, status, version_info, color))
    
    # Вывод результатов
    max_name_len = max(len(pkg) for pkg, _, _, _ in results)
    
    for package, status, version_info, color in results:
        print(f"  {status}: {package.ljust(max_name_len)} : {color}{version_info}\033[0m")
    
    return all_ok

def check_optional_packages():
    """Проверка опциональных пакетов"""
    print_colored("\nПроверка опциональных пакетов:", "\033[96m")
    
    results = []
    installed_count = 0
    
    for package, min_version in OPTIONAL_PACKAGES.items():
        installed, version, message = check_package(package, min_version)
        
        if installed:
            status = "Установлен"
            color = "\033[92m"
            if version == 'unknown':
                version_info = "версия неизвестна"
            else:
                version_info = f"v{version}"
            installed_count += 1
        else:
            status = "Не установлен"
            color = "\033[93m"
            version_info = message
        
        results.append((package, status, version_info, color))
    
    # Вывод результатов
    if results:
        max_name_len = max(len(pkg) for pkg, _, _, _ in results)
        
        for package, status, version_info, color in results:
            print(f"  {status}: {package.ljust(max_name_len)} : {color}{version_info}\033[0m")
    
    return installed_count

def check_project_structure():
    """Проверка структуры проекта"""
    print_colored("\nПроверка структуры проекта:", "\033[96m")
    
    required_files = [
        "app.py",
        "main.py",
        "requirements.txt",
        "src/__init__.py",
        "src/preprocessing/__init__.py",
        "src/visualization/__init__.py",
        "data/raw/open_eyes/S001.csv",
        "data/raw/closed_eyes/S001.csv",
    ]
    
    optional_files = [
        "config/config.yaml",
        "notebooks/",
        "tests/",
        "run_app.bat",
        "run_app.sh",
    ]
    
    all_required_exist = True
    
    # Проверка обязательных файлов
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print_colored(f"  Успешно: {file_path}", "\033[92m")
        else:
            print_colored(f"  Ошибка: {file_path} - не найден", "\033[91m")
            all_required_exist = False
    
    # Проверка опциональных файлов
    print_colored("\nОпциональные файлы:", "\033[96m")
    for file_path in optional_files:
        path = Path(file_path)
        if path.exists():
            print_colored(f"  Найден: {file_path}", "\033[92m")
        else:
            print_colored(f"  Не найден: {file_path}", "\033[93m")
    
    return all_required_exist

def test_imports():
    """Тестовый импорт основных модулей"""
    print_colored("\nТестовый импорт модулей:", "\033[96m")
    
    test_modules = [
        ("numpy", "np"),
        ("pandas", "pd"),
        ("matplotlib.pyplot", "plt"),
        ("plotly.express", "px"),
        ("streamlit", "st"),
        ("sklearn", "sklearn"),
    ]
    
    all_imported = True
    
    for module_name, alias in test_modules:
        try:
            exec(f"import {module_name} as {alias}")
            print_colored(f"  Успешно: {module_name}", "\033[92m")
        except Exception as e:
            print_colored(f"  Ошибка: {module_name} - {e}", "\033[91m")
            all_imported = False
    
    return all_imported

def main():
    """Основная функция"""
    print_colored("\n" + "="*60, "\033[95m")
    print_colored("ПРОВЕРКА УСТАНОВКИ ПРОЕКТА АНАЛИЗА ЭЭГ", "\033[95m\033[1m")
    print_colored("="*60, "\033[95m")
    
    # Проверка версии Python
    python_ok = check_python_version()
    
    # Проверка обязательных пакетов
    packages_ok = check_required_packages()
    
    # Проверка опциональных пакетов
    optional_count = check_optional_packages()
    
    # Проверка структуры проекта
    structure_ok = check_project_structure()
    
    # Тестовый импорт
    imports_ok = test_imports()
    
    # Итоговая статистика
    print_colored("\n" + "="*60, "\033[94m")
    print_colored("ИТОГОВАЯ СТАТИСТИКА", "\033[94m\033[1m")
    print_colored("="*60, "\033[94m")
    
    total_required = len(REQUIRED_PACKAGES)
    total_optional = len(OPTIONAL_PACKAGES)
    
    print_colored(f"\nPython версия:       {"Успешно" if python_ok else "Требуется обновление"}", "\033[92m" if python_ok else "\033[91m")
    print_colored(f"Обязательные пакеты: {total_required} из {total_required} {"Успешно" if packages_ok else "Не все установлены"}", "\033[92m" if packages_ok else "\033[91m")
    print_colored(f"Опциональные пакеты: {optional_count} из {total_optional}", "\033[92m" if optional_count > 0 else "\033[93m")
    print_colored(f"Структура проекта:   {"Успешно" if structure_ok else "Неполная"}", "\033[92m" if structure_ok else "\033[93m")
    print_colored(f"Тестовый импорт:     {"Успешно" if imports_ok else "Ошибки"}", "\033[92m" if imports_ok else "\033[91m")
    
    # Общий результат
    print_colored("\n" + "="*60, "\033[92m" if (python_ok and packages_ok and imports_ok) else "\033[91m")
    
    if python_ok and packages_ok and imports_ok:
        print_colored("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ УСПЕШНО!", "\033[92m\033[1m")
        print_colored("\nПроект готов к использованию:", "\033[94m")
        print_colored("   streamlit run app.py", "\033[1m")
        return 0
    else:
        print_colored("НЕКОТОРЫЕ ПРОВЕРКИ НЕ ПРОЙДЕНЫ", "\033[91m\033[1m")
        print_colored("\nРекомендации:", "\033[93m")
        
        if not python_ok:
            print_colored("  • Установите Python 3.8 или выше", "\033[93m")
        if not packages_ok:
            print_colored("  • Установите недостающие пакеты: pip install -r requirements.txt", "\033[93m")
        if not imports_ok:
            print_colored("  • Проверьте установку проблемных пакетов", "\033[93m")
        
        return 1

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print_colored("\n\nПроверка прервана", "\033[93m")
        sys.exit(1)
    except Exception as e:
        print_colored(f"\nОшибка при проверке: {e}", "\033[91m")
        sys.exit(1)
