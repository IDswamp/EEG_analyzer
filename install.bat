@echo off
chcp 65001 >nul
echo.
echo ========================================
echo Установка зависимостей проекта ЭЭГ
echo ========================================
echo.

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Ошибка: Python не найден. Установите Python 3.8+
    pause
    exit /b 1
)

echo Успешно: Python обнаружен

REM Проверка pip
python -m pip --version >nul 2>&1
if errorlevel 1 (
    echo Ошибка: pip не найден. Установите pip
    pause
    exit /b 1
)

echo Успешно: pip обнаружен

echo.
echo Установка зависимостей из requirements.txt...
echo.

REM Установка пакетов
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo Предупреждение: Возникли ошибки при установке
    echo Попробуйте установить пакеты по одному:
    echo   python -m pip install numpy scipy pandas
    echo   python -m pip install matplotlib seaborn plotly
    echo   python -m pip install scikit-learn pywavelets
    echo   python -m pip install streamlit pyyaml openpyxl
    pause
    exit /b 1
)

echo.
echo ========================================
echo Установка завершена успешно!
echo ========================================
echo.
echo Следующие шаги:
echo 1. Запустите веб-приложение:
echo    streamlit run app.py
echo 2. Откройте браузер по адресу:
echo    http://localhost:8501
echo.
echo Для проверки установки:
echo    python check_installation.py
echo.
pause