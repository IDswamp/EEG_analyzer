@echo off
chcp 65001 >nul

echo.
echo ==========================================
echo ЗАПУСК ПРОЕКТА АНАЛИЗА ЭЭГ
echo ==========================================
echo.

REM Проверка виртуального окружения
if exist ".venv\Scripts\activate.bat" (
    echo Активация виртуального окружения...
    call ".venv\Scripts\activate.bat"
    echo Успешно: Виртуальное окружение активировано
) else (
    echo Предупреждение: Виртуальное окружение не найдено
    echo    Запуск в глобальном окружении...
)

echo.
echo Проверка установки...
python check_installation.py

if errorlevel 1 (
    echo.
    echo Предупреждение: Обнаружены проблемы с установкой
    set /p choice=Хотите установить зависимости? [Y/n]: 
    if /i "%choice%" neq "n" (
        echo.
        call install.bat
        if errorlevel 1 (
            echo Ошибка: Установка не удалась
            pause
            exit /b 1
        )
    ) else (
        echo Ошибка: Запуск невозможен без установленных зависимостей
        pause
        exit /b 1
    )
)

echo.
echo Запуск веб-приложения...
echo    Откройте браузер по адресу: http://localhost:8501
echo    Для остановки нажмите Ctrl+C в этом окне
echo.
echo ==========================================
echo ДОСТУПНЫЕ РЕЖИМЫ РАБОТЫ:
echo ==========================================
echo 1. Анализ данных - анализ одного канала
echo 2. Просмотр всех каналов - полная визуализация
echo 3. Интерактивный просмотр - с приближением/отдалением
echo 4. Теоретическая справка - документация и формулы
echo ==========================================
echo.

REM Запуск Streamlit
streamlit run app.py

if errorlevel 1 (
    echo.
    echo Ошибка при запуске Streamlit
    echo Попробуйте запустить вручную:
    echo   streamlit run app.py
    pause
    exit /b 1
)

pause