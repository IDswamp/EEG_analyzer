# 📋 Руководство по установке проекта анализа ЭЭГ

## 🚀 Быстрая установка

### Вариант 1: Автоматическая установка (рекомендуется)

#### Windows:
```bash
# Запустите установочный скрипт
install.bat
```

#### Linux/Mac:
```bash
# Сделайте скрипт исполняемым
chmod +x install_dependencies.py

# Запустите установку
python install_dependencies.py
```

### Вариант 2: Ручная установка

```bash
# 1. Установите Python 3.8 или выше
#    Скачайте с https://python.org

# 2. Установите pip (обычно идет с Python)
python -m ensurepip --upgrade

# 3. Установите зависимости
pip install -r requirements.txt

# Или установите основные пакеты по отдельности:
pip install numpy scipy pandas scikit-learn
pip install matplotlib seaborn plotly
pip install streamlit pywavelets pyyaml
```

## 🔧 Проверка установки

После установки выполните:
```bash
python check_installation.py
```

Скрипт проверит:
- Версию Python
- Установленные пакеты
- Структуру проекта
- Возможность импорта модулей

## 🌐 Запуск веб-приложения

```bash
# Основной способ
streamlit run app.py

# Альтернативные способы
python -m streamlit run app.py

# С указанием порта
streamlit run app.py --server.port 8501
```

После запуска откройте браузер и перейдите по адресу:
- **http://localhost:8501**
- **http://127.0.0.1:8501**

## 🐳 Создание виртуального окружения (рекомендуется)

### Windows:
```bash
# Создание виртуального окружения
python -m venv .venv

# Активация (PowerShell)
.venv\Scripts\Activate.ps1

# Активация (CMD)
.venv\Scripts\activate.bat
```

### Linux/Mac:
```bash
# Создание виртуального окружения
python3 -m venv .venv

# Активация
source .venv/bin/activate
```

После активации установите зависимости:
```bash
pip install -r requirements.txt
```

## 📦 Основные зависимости проекта

### Обязательные:
- **numpy, scipy, pandas** - научные вычисления
- **matplotlib, seaborn** - статическая визуализация
- **plotly** - интерактивная визуализация
- **streamlit** - веб-интерфейс
- **scikit-learn** - машинное обучение
- **pywavelets** - вейвлет-анализ

### Опциональные (для расширенной функциональности):
- **mne** - профессиональный анализ ЭЭГ
- **neurokit2** - обработка физиологических сигналов
- **bokeh, altair** - альтернативная визуализация
- **numba** - ускорение вычислений

## 🐛 Устранение проблем

### Проблема: "ModuleNotFoundError"
```bash
# Установите недостающий модуль
pip install имя_модуля

# Или обновите pip
python -m pip install --upgrade pip
```

### Проблема: Конфликт версий
```bash
# Создайте чистое виртуальное окружение
python -m venv clean_venv

# Активируйте и установите зависимости
clean_venv\Scripts\activate  # Windows
source clean_venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### Проблема: Низкая производительность
```bash
# Установите оптимизирующие библиотеки
pip install numba joblib

# Используйте более легковесные альтернативы
# вместо plotly можно использовать matplotlib + mpld3
```

## 🧪 Тестирование работы

1. **Проверка данных:**
   ```bash
   python -c "import pandas as pd; df = pd.read_csv('data/raw/open_eyes/S001.csv'); print(f'Данные: {df.shape[0]} строк, {df.shape[1]} колонок')"
   ```

2. **Тест визуализации:**
   ```bash
   python -c "import matplotlib.pyplot as plt; import numpy as np; plt.plot(np.random.randn(100)); plt.savefig('test_plot.png'); print('График создан')"
   ```

3. **Тест Streamlit:**
   ```bash
   streamlit hello
   ```

## 📁 Структура проекта после установки

```
eeg-cognitive-analysis/
├── .venv/                    # Виртуальное окружение (если создано)
├── src/                      # Исходный код
├── data/                     # Данные ЭЭГ
├── app.py                    # Веб-приложение
├── main.py                   # Основной скрипт
├── requirements.txt          # Зависимости
├── requirements_minimal.txt  # Минимальный набор
├── install_dependencies.py   # Скрипт установки
├── install.bat               # Установка для Windows
├── check_installation.py     # Проверка установки
└── INSTALLATION_GUIDE.md     # Это руководство
```

## 🔄 Обновление зависимостей

```bash
# Обновление всех пакетов
pip install --upgrade -r requirements.txt

# Обновление конкретного пакета
pip install --upgrade plotly

# Заморозка текущих версий
pip freeze > requirements_frozen.txt
```

## 🤝 Поддержка

Если возникли проблемы с установкой:

1. Проверьте версию Python: `python --version`
2. Проверьте установку pip: `pip --version`
3. Убедитесь, что у вас есть права на запись
4. Попробуйте установить пакеты по одному

Для получения помощи:
- Создайте issue в репозитории проекта
- Обратитесь к документации библиотек
- Проверьте логи ошибок

## ✅ Готовность к работе

После успешной установки вы должны:

1. ✅ Иметь Python 3.8+
2. ✅ Иметь все обязательные пакеты
3. ✅ Мочь запустить `streamlit run app.py`
4. ✅ Видеть веб-интерфейс в браузере
5. ✅ Загружать и анализировать данные ЭЭГ

Удачи в работе с проектом!
