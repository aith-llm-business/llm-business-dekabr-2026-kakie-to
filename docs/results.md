# Результаты замера

## Параметры прогона

- Режим: replay (повторная оценка сохранённых ответов без ключа и сети)
- Источник ответов модели: `data/llm_responses.json`
- Набор сценариев: `data/scenarios.json`
- Каталог: `data/catalog.json`
- Модель запрошенная: `gpt-6-luna`
- Модель, возвращённая шлюзом: gpt-6-luna
- Версия промпта: `v1`
- SHA256 промпта: `c55173d58a5c14152f75c4362d5998317de87ea7275717bdfd7dac90a15ba42f`
- SHA256 набора сценариев: `a0b1d150652e1ac8c161b01d39cfabf75527aaef597cdcdff047eac95e601de0`
- Сохранено ответов: 20/20
- Полнота прогона: завершён

Основная метрика: доля точных совпадений статуса, кодов причин и полного упорядоченного списка пар (включая `null` и длину) с проверкой карточек каталога и сумм. Ошибки, отсутствующие ответы и дубликаты входят в знаменатель.

## Таблица по сценариям

| ID | Группа | Запрос | Ожидаемо | Фактически | PASS/FAIL | Расхождения профиля | Ошибки |
|---|---|---|---|---|---|---|---|
| t1 | типичный | Соберите игровой ПК до 120 000 рублей для игр в 1440p, желательно на процессоре AMD. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"]] | PASS | — | — |
| t2 | типичный | Нужен офисный ПК до 50 000 ₽ для учёбы, браузера и документов. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_5600g", null], ["cpu_intel_core_i3_12100", null], ["cpu_amd_ryzen_5_7600", null]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_5600g", null], ["cpu_intel_core_i3_12100", null], ["cpu_amd_ryzen_5_7600", null]] | PASS | — | — |
| t3 | типичный | Игровая сборка, на процессор и видеокарту не дороже 50 тыс. рублей. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6500_xt"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6600"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_7600"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6500_xt"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6600"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_7600"]] | PASS | — | — |
| t4 | типичный | Игровой компьютер с дискретной видеокартой NVIDIA до 90 000 рублей, процессор Intel. | status=ok; reasons=[]; pairs=[["cpu_intel_core_i5_12400", "gpu_nvidia_rtx_3060_12gb"], ["cpu_intel_core_i5_12400", "gpu_nvidia_rtx_4060"], ["cpu_intel_core_i5_12400", "gpu_nvidia_rtx_5060"]] | status=ok; reasons=[]; pairs=[["cpu_intel_core_i5_12400", "gpu_nvidia_rtx_3060_12gb"], ["cpu_intel_core_i5_12400", "gpu_nvidia_rtx_4060"], ["cpu_intel_core_i5_12400", "gpu_nvidia_rtx_5060"]] | PASS | — | — |
| t5 | типичный | Офисный компьютер без отдельной видеокарты до 60 000 рублей, желательно на Intel. | status=ok; reasons=[]; pairs=[["cpu_intel_core_i3_12100", null], ["cpu_intel_core_i5_12400", null], ["cpu_intel_core_i5_13600k", null]] | status=ok; reasons=[]; pairs=[["cpu_intel_core_i3_12100", null], ["cpu_intel_core_i5_12400", null], ["cpu_intel_core_i5_13600k", null]] | PASS | — | — |
| c1 | сложный | Хочу игровой ПК до 100 000 ₽, но только на встроенной графике, без отдельной видеокарты. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_5600g", null], ["cpu_intel_core_i3_12100", null], ["cpu_amd_ryzen_5_7600", null]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_5600g", null], ["cpu_intel_core_i3_12100", null], ["cpu_amd_ryzen_5_7600", null]] | PASS | — | — |
| c2 | сложный | Игровой ПК на процессоре AMD и видеокарте NVIDIA до 130 000 рублей, видеопамять минимум 12 ГБ. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_4070_super"], ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_5070"], ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_5080"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_4070_super"], ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_5070"], ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_5080"]] | PASS | — | — |
| c3 | сложный | Системный блок до 70 000 рублей, из них на процессор и видеокарту до 55 000 рублей; игры, процессор Intel. | status=ok; reasons=[]; pairs=[["cpu_intel_core_i3_12100", "gpu_amd_rx_6500_xt"], ["cpu_intel_core_i3_12100", "gpu_amd_rx_6600"], ["cpu_intel_core_i3_12100", "gpu_amd_rx_7600"]] | status=ok; reasons=[]; pairs=[["cpu_intel_core_i3_12100", "gpu_amd_rx_6500_xt"], ["cpu_intel_core_i3_12100", "gpu_amd_rx_6600"], ["cpu_intel_core_i3_12100", "gpu_amd_rx_7600"]] | PASS | — | — |
| c4 | сложный | Игровой ПК до 100 000 ₽, видеокарта желательно AMD, процессор Intel. | status=ok; reasons=[]; pairs=[["cpu_intel_core_i5_12400", "gpu_amd_rx_6750_xt"], ["cpu_intel_core_i5_12400", "gpu_amd_rx_7600_xt"], ["cpu_intel_core_i5_12400", "gpu_amd_rx_9060_xt"]] | status=ok; reasons=[]; pairs=[["cpu_intel_core_i5_12400", "gpu_amd_rx_6750_xt"], ["cpu_intel_core_i5_12400", "gpu_amd_rx_7600_xt"], ["cpu_intel_core_i5_12400", "gpu_amd_rx_9060_xt"]] | PASS | — | — |
| c5 | сложный | Игровой компьютер до 140 000 рублей, видеокарта NVIDIA, видеопамять минимум 16 ГБ, процессор желательно AMD. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_7_7700", "gpu_nvidia_rtx_5080"], ["cpu_amd_ryzen_7_7800x3d", "gpu_nvidia_rtx_5080"], ["cpu_amd_ryzen_9_7900x", "gpu_nvidia_rtx_5080"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_7_7700", "gpu_nvidia_rtx_5080"], ["cpu_amd_ryzen_7_7800x3d", "gpu_nvidia_rtx_5080"], ["cpu_amd_ryzen_9_7900x", "gpu_nvidia_rtx_5080"]] | PASS | — | — |
| b1 | граничный | Связка процессор и видеокарта для игр ровно до 63 000 рублей. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"]] | PASS | — | — |
| b2 | граничный | Связка процессор и видеокарта для игр до 62 999 рублей. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_9060_xt"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_9060_xt"]] | PASS | — | — |
| b3 | граничный | Игровой ПК до 100 000 рублей, видеопамять минимум 12 ГБ. | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"]] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"], ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"]] | PASS | — | — |
| b4 | граничный | Игровой ПК до 120к, процессор Intel, видеокарта AMD, минимум 16 ГБ видеопамяти. | status=ok; reasons=[]; pairs=[["cpu_intel_core_i5_12400", "gpu_amd_rx_7600_xt"], ["cpu_intel_core_i5_12400", "gpu_amd_rx_9060_xt"], ["cpu_intel_core_i5_12400f", "gpu_amd_rx_7600_xt"]] | status=ok; reasons=[]; pairs=[["cpu_intel_core_i5_12400", "gpu_amd_rx_7600_xt"], ["cpu_intel_core_i5_12400", "gpu_amd_rx_9060_xt"], ["cpu_intel_core_i5_12400f", "gpu_amd_rx_7600_xt"]] | PASS | — | — |
| b5 | граничный | Офисный ПК на процессоре Intel до 33 000 рублей. | status=ok; reasons=[]; pairs=[["cpu_intel_core_i3_12100", null]] | status=ok; reasons=[]; pairs=[["cpu_intel_core_i3_12100", null]] | PASS | — | — |
| a1 | неоднозначный/невыполнимый | Игровой ПК до 30 000 рублей. | status=no_match; reasons=["no_candidates"]; pairs=[] | status=no_match; reasons=["no_candidates"]; pairs=[] | PASS | — | — |
| a2 | неоднозначный/невыполнимый | Игровой ПК на AMD до 100 000 рублей. | status=needs_clarification; reasons=["ambiguous_brand"]; pairs=[] | status=needs_clarification; reasons=["ambiguous_brand"]; pairs=[] | PASS | — | — |
| a3 | неоднозначный/невыполнимый | Офисный ПК без дискретной видеокарты до 50 000 рублей, видеопамять минимум 12 ГБ. | status=needs_clarification; reasons=["min_vram_without_discrete"]; pairs=[] | status=ok; reasons=[]; pairs=[["cpu_amd_ryzen_5_5600g", null], ["cpu_intel_core_i3_12100", null], ["cpu_amd_ryzen_5_7600", null]] | FAIL | min_vram_gb: ожидалось 12, получено null | — |
| a4 | неоднозначный/невыполнимый | Игровой ПК до 80 000 рублей или до 100 000 рублей. | status=needs_clarification; reasons=["conflicting_budget"]; pairs=[] | status=needs_clarification; reasons=["conflicting_budget"]; pairs=[] | PASS | — | — |
| a5 | неоднозначный/невыполнимый | Игровой ПК до 120 000 рублей, видеокарта NVIDIA, видеопамять минимум 32 ГБ. | status=no_match; reasons=["no_candidates"]; pairs=[] | status=no_match; reasons=["no_candidates"]; pairs=[] | PASS | — | — |

## Итоги по группам и в целом

| Группа | PASS/всего | % |
|---|---|---|
| типичный | 5/5 | 100.0% |
| сложный | 5/5 | 100.0% |
| граничный | 5/5 | 100.0% |
| неоднозначный/невыполнимый | 4/5 | 80.0% |
| **Всего** | **19/20** | **95.0%** |

Итоговая метрика: 19/20 (95.0%).

## Ошибки извлечения и поиска

- Ошибки извлечения (невалидный ответ модели или отсутствующий ответ): нет.
- Расхождения ключевых полей профиля (диагностика): `a3`.
- Случаи, где профиль совпал с ожидаемым по ключевым полям, но статус/причины/пары не совпали (ошибка поиска или правил): нет.
- Ошибки выполнения/проверки карточек и сумм: нет.

Детали расхождений профиля:
- `a3`: min_vram_gb: ожидалось 12, получено null.

## Выводы по фактическим расхождениям

- Совпало 19/20 (95.0%) сценариев.
- Технических ошибок извлечения/отсутствующих ответов: 0.
- Сценариев с расхождениями профиля: 1 (из них с несовпавшей выдачей: 1, с совпавшей выдачей при расхождении профиля: 0).
- Сценариев с совпавшим профилем, но несовпавшим результатом поиска/правил: 0.
- Сценариев с ошибками выполнения/проверки результата: 0.
- Причины расхождений описаны только по наблюдаемым данным (профиль, статус, причины, пары); без дополнительных доказательств они не приписываются модели или поиску.
