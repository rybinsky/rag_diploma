#!/usr/bin/env python3
"""Временный скрипт для добавления отступов в demo_app.py"""

# Читаем файл
with open("demo_app.py", "r", encoding="utf-8") as f:
    lines = f.readlines()

# Находим строку с условием if config.get("qa_has_answers", False):
# и добавляем отступ ко всем последующим строкам до начала новой функции

new_lines = []
in_if_block = False
base_indent = "        "  # 8 пробелов (2 уровня отступа)

for i, line in enumerate(lines):
    # Проверяем, нашли ли мы строку с условием
    if 'if config.get("qa_has_answers", False):' in line:
        in_if_block = True
        new_lines.append(line)
        continue

    # Если мы внутри блока if
    if in_if_block:
        # Проверяем, не является ли строка началом новой функции
        stripped = line.lstrip()

        # Если строка начинается с 'def ', значит это начало новой функции - выходим из блока
        if stripped.startswith("def "):
            in_if_block = False
            new_lines.append(line)
            continue

        # Если строка начинается с '@', значит это декоратор перед новой функцией - выходим
        if stripped.startswith("@"):
            in_if_block = False
            new_lines.append(line)
            continue

        # Если строка не пустая, добавляем отступ
        if line.strip():  # не пустая строка
            # Проверяем текущий отступ строки
            current_indent = len(line) - len(line.lstrip())
            # Добавляем 4 пробела к текущему отступу
            new_lines.append("    " + line)
        else:  # пустая строка
            new_lines.append(line)
    else:
        new_lines.append(line)

# Записываем обратно
with open("demo_app.py", "w", encoding="utf-8") as f:
    f.writelines(new_lines)

print("Отступы успешно добавлены!")
