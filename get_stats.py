"""
Скрипт для реальной обработки данных и получения статистики
Запустите: python get_stats.py <путь_к_файлу> <тип_данных>
Пример: python get_stats.py "И. Тургенев отцы и дети.pdf" literary
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Добавляем путь к модулям rags
sys.path.insert(0, str(Path(__file__).parent))

import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import CSVLoader, JSONLoader, PyPDFLoader, TextLoader
from langchain_community.embeddings import OpenAIEmbeddings


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Подсчитать количество токенов в тексте"""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except Exception as e:
        print(f"Ошибка при подсчете токенов: {e}")
        # Примерная оценка: 1 токен ≈ 4 символа
        return len(text) // 4


def load_document(file_path: str) -> List[Any]:
    """Загрузить документ в зависимости от формата"""
    file_ext = Path(file_path).suffix.lower()

    print(f"Загрузка файла: {file_path}")
    print(f"Формат: {file_ext}")

    if file_ext == ".pdf":
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        print(f"Загружено страниц: {len(documents)}")
        return documents

    elif file_ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
        print(f"Загружено документов: {len(documents)}")
        return documents

    elif file_ext == ".csv":
        loader = CSVLoader(file_path, encoding="utf-8")
        documents = loader.load()
        print(f"Загружено записей: {len(documents)}")
        return documents

    elif file_ext == ".json":
        loader = JSONLoader(file_path, jq_schema=".", text_content=False)
        documents = loader.load()
        print(f"Загружено записей: {len(documents)}")
        return documents

    else:
        raise ValueError(f"Неподдерживаемый формат файла: {file_ext}")


def split_documents(documents: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Any]:
    """Разбить документы на фрагменты"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Создано фрагментов: {len(chunks)}")
    return chunks


def analyze_literary_work(file_path: str) -> Dict[str, Any]:
    """Анализ литературного произведения"""
    print("\n=== Анализ литературного произведения ===\n")

    # Загрузка документа
    documents = load_document(file_path)

    # Объединение текста
    full_text = "\n".join([doc.page_content for doc in documents])
    print(f"Общий объем текста: {len(full_text)} символов")

    # Подсчет токенов
    total_tokens = count_tokens(full_text)
    print(f"Всего токенов: {total_tokens:,}")

    # Разбиение на фрагменты
    chunks = split_documents(documents)

    # Подсчет глав/секций
    # Ищем паттерны типа "Глава 1", "ГЛАВА I", "Chapter 1" и т.д.
    import re

    chapter_patterns = [
        r"Глава\s+\d+",
        r"ГЛАВА\s+[IVX]+",
        r"Chapter\s+\d+",
        r"Часть\s+\d+",
        r"ЧАСТЬ\s+[IVX]+",
    ]

    chapters_found = []
    for pattern in chapter_patterns:
        chapters = re.findall(pattern, full_text, re.IGNORECASE)
        if chapters:
            chapters_found.extend(chapters)

    unique_chapters = list(set(chapters_found))
    num_chapters = (
        len(unique_chapters) if unique_chapters else len(documents)
    )  # Если нет явных глав, считаем по страницам

    print(f"Найдено глав/секций: {num_chapters}")
    if unique_chapters:
        print(f"Примеры: {unique_chapters[:5]}")

    # Извлечение персонажей (простой подход - ищем частые имена)
    # Это упрощенный подход, в реальности нужно использовать NER
    words = re.findall(r"\b[А-Я][а-я]+\b", full_text)
    from collections import Counter

    word_freq = Counter(words)

    # Фильтруем потенциальные имена персонажей
    potential_characters = []
    for word, freq in word_freq.most_common(50):
        if freq > 5 and len(word) > 2:  # Встречается более 5 раз и длиннее 2 символов
            potential_characters.append(word)

    print(f"\nПотенциальные персонажи (частые имена): {len(potential_characters)}")
    print(f"Примеры: {potential_characters[:10]}")

    # Количество связей (примерная оценка)
    # Для простоты: количество уникальных пар персонажей, упомянутых вместе
    # В реальности нужен более сложный анализ
    num_relationships = len(potential_characters) * (len(potential_characters) - 1) // 2
    print(f"Потенциальных связей между персонажами: ~{num_relationships}")

    return {
        "filename": Path(file_path).name,
        "type": "literary",
        "chapters": num_chapters,
        "characters": potential_characters[:10],  # Топ-10
        "relationships": num_relationships,
        "chunks": len(chunks),
        "total_tokens": total_tokens,
        "full_stats": {
            "total_characters": len(potential_characters),
            "total_pages": len(documents),
            "text_length": len(full_text),
        },
    }


def analyze_structured_data(file_path: str) -> Dict[str, Any]:
    """Анализ структурированных данных (CSV, JSON)"""
    print("\n=== Анализ структурированных данных ===\n")

    # Загрузка документа
    documents = load_document(file_path)

    # Подсчет записей
    num_records = len(documents)
    print(f"Количество записей: {num_records}")

    # Объединение текста
    full_text = "\n".join([doc.page_content for doc in documents])

    # Подсчет токенов
    total_tokens = count_tokens(full_text)
    print(f"Всего токенов: {total_tokens:,}")

    # Разбиение на фрагменты
    chunks = split_documents(documents)

    # Извлечение атрибутов (для CSV)
    file_ext = Path(file_path).suffix.lower()
    attributes = []

    if file_ext == ".csv":
        # Пытаемся извлечь заголовки
        import pandas as pd

        try:
            df = pd.read_csv(file_path, nrows=5)
            attributes = list(df.columns)
            print(f"Атрибуты: {attributes}")
        except Exception as e:
            print(f"Не удалось извлечь атрибуты: {e}")

    elif file_ext == ".json":
        # Пытаемся извлечь ключи
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    if isinstance(data[0], dict):
                        attributes = list(data[0].keys())
                        print(f"Атрибуты: {attributes}")
        except Exception as e:
            print(f"Не удалось извлечь атрибуты: {e}")

    # Подсчет категорий (примерная оценка)
    # В реальности нужен анализ уникальных значений
    num_categories = min(num_records // 10, 20)  # Примерная оценка

    return {
        "filename": Path(file_path).name,
        "type": "products",
        "records": num_records,
        "categories": num_categories,
        "attributes": attributes[:10] if attributes else ["Attribute 1", "Attribute 2"],
        "chunks": len(chunks),
        "total_tokens": total_tokens,
        "full_stats": {
            "text_length": len(full_text),
            "avg_chunk_size": len(full_text) // len(chunks) if chunks else 0,
        },
    }


def main():
    if len(sys.argv) < 3:
        print("Использование: python get_stats.py <путь_к_файлу> <тип_данных>")
        print("Типы данных: literary, products")
        print("Пример: python get_stats.py 'И. Тургенев отцы и дети.pdf' literary")
        sys.exit(1)

    file_path = sys.argv[1]
    data_type = sys.argv[2].lower()

    if not os.path.exists(file_path):
        print(f"Ошибка: Файл не найден: {file_path}")
        sys.exit(1)

    if data_type == "literary":
        stats = analyze_literary_work(file_path)
    elif data_type == "products":
        stats = analyze_structured_data(file_path)
    else:
        print(f"Ошибка: Неизвестный тип данных: {data_type}")
        print("Поддерживаемые типы: literary, products")
        sys.exit(1)

    # Вывод результатов
    print("\n" + "=" * 50)
    print("РЕЗУЛЬТАТЫ АНАЛИЗА")
    print("=" * 50)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # Сохранение в файл
    output_file = f"stats_{Path(file_path).stem}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nРезультаты сохранены в: {output_file}")
    print("\nТеперь можно обновить demo_app.py с этими данными!")


if __name__ == "__main__":
    main()
