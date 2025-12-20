"""
Пример использования системы анализа ЭЭГ
"""

from main import EEGCognitiveAnalysis
import os

def example_analysis():
    """
    Пример полного анализа ЭЭГ данных
    """
    print("=" * 60)
    print("ПРИМЕР ИСПОЛЬЗОВАНИЯ СИСТЕМЫ АНАЛИЗА ЭЭГ")
    print("=" * 60)
    
    # Инициализация анализатора
    analyzer = EEGCognitiveAnalysis(config_path="config/config.yaml")
    
    # Пути к файлам данных
    # Замените на реальные пути к вашим данным
    open_eyes_file = "closed_eyes.csv"  # Внимание: проверьте правильность путей
    closed_eyes_file = "closed_eyes.csv"
    
    # Проверка существования файлов
    if not os.path.exists(open_eyes_file):
        print(f"\n⚠ Файл {open_eyes_file} не найден.")
        print("Пожалуйста, укажите правильные пути к файлам данных.")
        return
    
    if not os.path.exists(closed_eyes_file):
        print(f"\n⚠ Файл {closed_eyes_file} не найден.")
        print("Пожалуйста, укажите правильные пути к файлам данных.")
        return
    
    try:
        # Выполнение анализа
        results = analyzer.analyze_subject(
            subject_id="S001",
            open_eyes_path=open_eyes_file,
            closed_eyes_path=closed_eyes_file,
            channel_idx=0,  # Анализ первого канала
            visualize=True  # Создание графиков
        )
        
        # Дополнительная обработка результатов
        print("\n" + "=" * 60)
        print("ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ")
        print("=" * 60)
        
        print(f"\nИспытуемый: {results['subject_id']}")
        
        # SSA результаты
        print("\nSSA Результаты:")
        print(f"  Альфа-ритм (открытые): {results['ssa']['open']['alpha_frequency']:.2f} Гц")
        print(f"  Альфа-ритм (закрытые): {results['ssa']['closed']['alpha_frequency']:.2f} Гц")
        
        # Когнитивные показатели
        indicators = results['cognitive_indicators']
        print("\nКогнитивные показатели:")
        print(f"  Частотное смещение: {indicators.get('frequency_shift', 'N/A'):.2f} Гц")
        print(f"  Отношение амплитуд: {indicators.get('amplitude_ratio', 'N/A'):.2f}x")
        print(f"  Статус: {'НОРМА' if indicators.get('is_normal') else 'ОТКЛОНЕНИЯ'}")
        
        # Сравнение методов
        comparison = results['comparison']
        print("\nСравнение методов:")
        print(f"  Более точный метод: {comparison['more_accurate'].upper()}")
        
    except Exception as e:
        print(f"\n❌ Ошибка при выполнении анализа: {e}")
        import traceback
        traceback.print_exc()


def example_custom_config():
    """
    Пример использования с пользовательской конфигурацией
    """
    print("\n" + "=" * 60)
    print("ПРИМЕР С ПОЛЬЗОВАТЕЛЬСКОЙ КОНФИГУРАЦИЕЙ")
    print("=" * 60)
    
    # Можно создать свой конфигурационный файл
    # или использовать существующий и изменить параметры программно
    
    analyzer = EEGCognitiveAnalysis(config_path="config/config.yaml")
    
    # Изменение параметров программно (если нужно)
    analyzer.ssa_analyzer.window_size = 150  # Увеличение размера окна
    analyzer.component_grouper.epsilon = 0.3  # Более строгая группировка
    
    print("Параметры изменены:")
    print(f"  Размер окна SSA: {analyzer.ssa_analyzer.window_size}")
    print(f"  Порог группировки: {analyzer.component_grouper.epsilon}")


if __name__ == "__main__":
    # Основной пример
    example_analysis()
    
    # Пример с пользовательской конфигурацией
    # example_custom_config()

