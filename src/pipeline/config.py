"""Конфигурация нового пайплайна checkpoint-3.1.

Не влияет на исторический checkpoint-2: там используется собственный
RESERVE_RUB = 25000 в src/catalog/retrieve.py.
"""

# Учебный резерв на остальные компоненты системного блока
# (корпус, охлаждение, накопитель, блок питания, память и т.п.).
# Применяется только к бюджету на полный системный блок в новом пайплайне.
RESERVE_RUB = 15000

PIPELINE_VERSION = "checkpoint-3.2"
PROFILE_VERSION = "v2"
MAX_RESULTS = 3
MAX_BUDGET_RUB = 100_000_000
MAX_MODEL_NAME_CHARS = 120
