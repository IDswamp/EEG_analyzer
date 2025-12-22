"#!/usr/bin/env python3
\"\"\"
Скрипт для установки зависимостей проекта анализа ЭЭГ
\"\"\"

import subprocess
import sys
import os
from pathlib import Path

def print_colored(text, color_code):
    \"\"\"Вывод цветного текста\"\"\"
    print(f\"{color_code}{text}\\033[0m\")

def check_python_version():
    \"\"\"Проверка версии Python\"\"\"
    print_colored(\"\\nПроверка версии Python...\", \"\\033[96m\")
    
    required_version = (3, 8)
    current_version = sys.version_info[:2]
    
    if current_version >= required_version:
        print_colored(f\"Успешно: Python {current_version[0]}.{current_version[1]} удовлетворяет требованиям\", \"\\033[92m\")
        return True
    else:
        print_colored(f\"Ошибка: Требуется Python {required_version[0]}.{required_version[1]}+, текущая версия: {current_version[0]}.{current_version[1]}\", \"\\033[91m\")
        return False

def check_pip():
    \"\"\"Проверка наличия pip\"\"\"
    print_colored(\"\\nПроверка наличия pip...\", \"\\033[96m\")
    
    try:
        subprocess.run([sys.executable, \"-m\", \"pip\", \"--version\"], 
                      check=True, capture_output=True)
        print_colored(\"Успешно: pip установлен\", \"\\033[92m\")
        return True
    except subprocess.CalledProcessError:
        print_colored(\"Ошибка: pip не найден\", \"\\033[91m\")
        return False

def read_requirements():
    \"\"\"Чтение файла requirements.txt\"\"\"
    requirements_file = Path(\"requirements.txt\")
    
    if not requirements_file.exists():
        print_colored(f\"Ошибка: Файл {requirements_file} не найден\", \"\\033[91m\")
        return []
    
    with open(requirements_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Фильтруем комментарии и пустые строки
    requirements = []
    for line in lines:
        line = line.strip()
        if line and not line.startswith('#'):
            requirements.append(line)
    
    print_colored(f\"Успешно: Найдено {len(requirements)} зависимостей в requirements.txt\", \"\\033[92m\")
    return requirements

def check_installed_packages():
    \"\"\"Проверка установленных пакетов\"\"\"
    print_colored(\"\\nПроверка установленных пакетов...\", \"\\033[96m\")
    
    try:
        result = subprocess.run([sys.executable, \"-m\", \"pip\", \"list\", \"--format=freeze\"],
                              capture_output=True, text=True, check=True)
        installed_packages = {line.split('==')[0].lower(): line for line in result.stdout.split('\\n') if line}
        
        print_colored(f\"Успешно: Найдено {len(installed_packages)} установленных пакетов\", \"\\033[92m\")
        return installed_packages
    except subprocess.CalledProcessError as e:
        print_colored(f\"Ошибка при проверке пакетов: {e}\", \"\\033[91m\")
        return {}

def install_packages(requirements, installed_packages):
    \"\"\"Установка недостающих пакетов\"\"\"
    print_colored(\"\\nУстановка зависимостей...\", \"\\033[96m\")
    
    packages_to_install = []
    
    for req in requirements:
        # Извлекаем имя пакета (без версии)
        package_name = req.split('>=')[0].split('==')[0].strip().lower()
        
        if package_name not in installed_packages:
            packages_to_install.append(req)
            print_colored(f\"  Требуется установка: {package_name}\", \"\\033[93m\")
        else:
            print_colored(f\"  Уже установлен: {package_name}\", \"\\033[92m\")
    
    if not packages_to_install:
        print_colored(\"\\nВсе зависимости уже установлены!\", \"\\033[92m\")
        return True
    
    print_colored(f\"\\nУстановка {len(packages_to_install)} пакетов...\", \"\\033[94m\")
    
    try:
        # Устанавливаем все пакеты одной командой
        cmd = [sys.executable, \"-m\", \"pip\", \"install\", \"--upgrade\"] + packages_to_install
        
        print_colored(f\"\\nКоманда: {' '.join(cmd)}\", \"\\033[96m\")
        
        # Запускаем установку
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        print_colored(\"\\nВсе зависимости успешно установлены!\", \"\\033[92m\")
        return True
        
    except subprocess.CalledProcessError as e:
        print_colored(f\"\\nОшибка при установке пакетов:\", \"\\033[91m\")
        print_colored(f\"STDOUT: {e.stdout}\", \"\\033[93m\")
        print_colored(f\"STDERR: {e.stderr}\", \"\\033[91m\")
        
        # Попробуем установить по одному
        print_colored(\"\\nПопытка установки по одному пакету...\", \"\\033[93m\")
        
        success_count = 0
        for package in packages_to_install:
            try:
                subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"--upgrade\", package],
                             check=True, capture_output=True)
                print_colored(f\"  Установлен: {package}\", \"\\033[92m\")
                success_count += 1
            except subprocess.CalledProcessError as e2:
                print_colored(f\"  Ошибка установки: {package}\", \"\\033[91m\")
        
        if success_count == len(packages_to_install):
            print_colored(f\"\\nВсе пакеты установлены успешно!\", \"\\033[92m\")
            return True
        else:
            print_colored(f\"\\nУстановлено {success_count} из {len(packages_to_install)} пакетов\", \"\\033[93m\")
            return False

def create_virtual_env():
    \"\"\"Создание виртуального окружения\"\"\"
    print_colored(\"\\nСоздание виртуального окружения...\", \"\\033[96m\")
    
    venv_dir = \".venv\"
    
    if Path(venv_dir).exists():
        print_colored(f\"Виртуальное окружение '{venv_dir}' уже существует\", \"\\033[92m\")
        return True
    
    try:
        subprocess.run([sys.executable, \"-m\", \"venv\", venv_dir], check=True)
        print_colored(f\"Виртуальное окружение создано в '{venv_dir}'\", \"\\033[92m\")
        
        # Инструкции по активации
        print_colored(\"\\nИнструкции по активации:\", \"\\033[94m\")
        print_colored(\"  Windows (PowerShell):\", \"\\033[96m\")
        print_colored(f\"    .\\\\{venv_dir}\\\\Scripts\\\\Activate.ps1\", \"\\033[1m\")
        print_colored(\"  Windows (CMD):\", \"\\033[96m\")
        print_colored(f\"    {venv_dir}\\\\Scripts\\\\activate.bat\", \"\\033[1m\")
        print_colored(\"  Linux/Mac:\", \"\\033[96m\")
        print_colored(f\"    source {venv_dir}/bin/activate\", \"\\033[1m\")
        
        return True
    except subprocess.CalledProcessError as e:
        print_colored(f\"Ошибка при создании виртуального окружения: {e}\", \"\\033[91m\")
        return False

def main():
    \"\"\"Основная функция\"\"\"
    print_colored(\"\\n\" + \"=\"*60, \"\\033[95m\")
    print_colored(\"УСТАНОВЩИК ЗАВИСИМОСТЕЙ ДЛЯ ПРОЕКТА АНАЛИЗА ЭЭГ\", \"\\033[95m\\033[1m\")
    print_colored(\"=\"*60, \"\\033[95m\")
    
    # Проверка предварительных условий
    if not check_python_version():
        return False
    
    if not check_pip():
        return False
    
    # Чтение требований
    requirements = read_requirements()
    if not requirements:
        return False
    
    # Проверка установленных пакетов
    installed_packages = check_installed_packages()
    
    # Предложение создать виртуальное окружение
    print_colored(\"\\nСоздать виртуальное окружение? (рекомендуется) [y/N]: \", \"\\033[93m\")
    create_venv = input().strip().lower()
    
    if create_venv in ['y', 'yes', 'д', 'да']:
        if not create_virtual_env():
            print_colored(\"\\nПродолжаем без виртуального окружения\", \"\\033[93m\")
    else:
        print_colored(\"\\nПродолжаем без виртуального окружения\", \"\\033[93m\")
    
    # Установка пакетов
    if not install_packages(requirements, installed_packages):
        print_colored(\"\\nНекоторые пакеты не удалось установить\", \"\\033[93m\")
    
    # Финальное сообщение
    print_colored(\"\\n\" + \"=\"*60, \"\\033[92m\")
    print_colored(\"УСТАНОВКА ЗАВЕРШЕНА!\", \"\\033[92m\\033[1m\")
    print_colored(\"=\"*60, \"\\033[92m\")
    
    print_colored(\"\\nСледующие шаги:\", \"\\033[94m\")
    print_colored(\"1. Активируйте виртуальное окружение (если создавали)\", \"\\033[96m\")
    print_colored(\"2. Запустите веб-приложение:\", \"\\033[96m\")
    print_colored(\"   streamlit run app.py\", \"\\033[1m\")
    print_colored(\"3. Откройте браузер по адресу: http://localhost:8501\", \"\\033[96m\")
    print_colored(\"\\nДля проверки установки запустите:\", \"\\033[94m\")
    print_colored(\"   python -c \\\"import numpy, pandas, streamlit, plotly; print('Все библиотеки загружены')\\\"\", \"\\033[1m\")
    
    return True

if __name__ == \"__main__\":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print_colored(\"\\n\\nУстановка прервана пользователем\", \"\\033[93m\")
        sys.exit(1)
    except Exception as e:
        print_colored(f\"\\nНеожиданная ошибка: {e}\", \"\\033[91m\")
        sys.exit(1)"
