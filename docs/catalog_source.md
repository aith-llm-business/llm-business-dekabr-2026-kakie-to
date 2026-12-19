# Источник и подготовка тестового каталога

## Источник

Тестовый каталог `data/catalog.json` подготовлен из открытого набора **docyx/pc-part-dataset**:

- репозиторий: <https://github.com/docyx/pc-part-dataset>
- описание схемы: <https://github.com/docyx/pc-part-dataset/blob/main/API.md>
- лицензия: MIT (полный текст приложен в `data/LICENSE-pc-part-dataset.txt`)
- ревизия `main` на момент загрузки: `c52a04ca9465c83997ed335f7767b09a2005dd26`
- исходные файлы (скачаны во временную папку и не включены в репозиторий):
  - <https://raw.githubusercontent.com/docyx/pc-part-dataset/main/data/csv/cpu.csv> — SHA256 `6ab9ff7d48849d132daad16e3a8bcec0d3d960ed14fdd5de56c651dbe9e95e39`
  - <https://raw.githubusercontent.com/docyx/pc-part-dataset/main/data/csv/video-card.csv> — SHA256 `0467aefa6fbdcf9c191b57e3ae1d564081d6db916ce4f3efda200d63321e6ff5`

Резервный путь `data/json/cpu.json` и `data/json/video-card.json` не потребовался: CSV-файлы доступны и проверены по заголовкам и выборочным строкам скриптом. Реальные цены из источника не переносились.

## Отбор

Отобраны настольные процессоры AMD/Intel и видеокарты Radeon/GeForce нескольких ценовых уровней:

- **18 CPU**: 11 с подтверждённой встроенной графикой и 7 без встроенной графики; AMD и Intel представлены.
- **18 GPU**: 9 NVIDIA GeForce и 9 AMD Radeon; для каждой позиции указаны производитель чипа (`vendor`) и сборщик платы (`board_partner`).
- Исключены повторяющиеся записи моделей (например, повторяющиеся строки `AMD Ryzen 7 7800X3D` с разными ценами), серверные/мобильные и неоднозначные позиции. Для видеокарт выбирались строки с явно указанным объёмом памяти, совпадающим с выбранным чипсетом.
- Поле `graphics` источника учитывалось буквально: пустая строка означает отсутствие подтверждённой встроенной графики и в каталоге преобразована в `null`; неизвестное поле не считается доказательством наличия графики.
- Для строк AMD с обобщённым значением `Radeon` (Ryzen 5 7600, Ryzen 7 7700, Ryzen 7 7800X3D, Ryzen 9 7900X) наличие и модель встроенной графики сверены со спецификациями производителя: AMD Radeon Graphics (2 CU). Ссылки на страницы AMD:
  - <https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-5-7600.html>
  - <https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-7-7700.html>
  - <https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-7-7800x3d.html>
  - <https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-9-7900x.html>
  - <https://www.amd.com/en/products/processors/desktops/ryzen/8000-series/amd-ryzen-5-8600g.html>
- Названия видеокарт приведены как реальное розничное имя: `name` сборщика из CSV дополнено чипсетом и, где нужно, объёмом памяти, так как в исходных строках название платы часто не содержит модель чипа (например, `ASRock Challenger OC` + `Radeon RX 9060 XT` + 16 ГБ).

## Учебные классы и цены (зафиксированы до разметки сценариев)

Цены — целые учебные рубли, единые для класса. Это допущение демонстрации, а не рыночная оценка и не бенчмарк.

| Категория | Класс 1 | Класс 2 | Класс 3 |
|---|---|---|---|
| CPU (`cpu_class`) | 8 000 ₽ | 18 000 ₽ | 32 000 ₽ |
| GPU (`gpu_class`) | 25 000 ₽ | 45 000 ₽ | 80 000 ₽ |

Назначение классов по семействам/уровню моделей:

- **CPU класс 1**: Ryzen 3 4100, Ryzen 5 5500, Ryzen 5 5600, Ryzen 5 5600G, Core i3-12100, Core i3-12100F.
- **CPU класс 2**: Ryzen 5 7500F, Ryzen 5 7600, Ryzen 5 8600G, Ryzen 7 5700X, Core i5-12400, Core i5-12400F, Core i5-13600K.
- **CPU класс 3**: Ryzen 7 7700, Ryzen 7 7800X3D, Ryzen 9 7900X, Core i7-14700K, Core i9-12900K.
- **GPU класс 1**: GTX 1650 G6, GTX 1660 SUPER, RTX 3050 8GB, Radeon RX 6500 XT, Radeon RX 6600, Radeon RX 7600.
- **GPU класс 2**: RTX 3060 12GB, RTX 4060, RTX 5060, Radeon RX 6750 XT, Radeon RX 7600 XT, Radeon RX 9060 XT.
- **GPU класс 3**: RTX 4070 SUPER, RTX 5070, RTX 5080, Radeon RX 7800 XT, Radeon RX 7900 XTX, Radeon RX 9070 XT.

Класс CPU не является оценкой быстродействия встроенной графики. Класс GPU не является результатом бенчмарка.

## Преобразование строк

Для каждого CPU сохранены: стабильный `id`, `category="cpu"`, `name`, `vendor`, учебная `price_rub`, `core_count`, `graphics` (название или `null`), `cpu_class`.

Для каждого GPU сохранены: стабильный `id`, `category="gpu"`, `name`, `vendor` (производитель чипа), `board_partner` (сборщик платы), учебная `price_rub`, `chipset`, `memory_gb`, `gpu_class`.

## Полный список соответствия источнику

| id | Исходная строка / чипсет | memory_gb / core_count |
|---|---|---|
| cpu_amd_ryzen_3_4100 | AMD Ryzen 3 4100 | 4 ядра |
| cpu_amd_ryzen_5_5500 | AMD Ryzen 5 5500 | 6 ядер |
| cpu_amd_ryzen_5_5600 | AMD Ryzen 5 5600 | 6 ядер |
| cpu_amd_ryzen_5_5600g | AMD Ryzen 5 5600G | 6 ядер |
| cpu_amd_ryzen_5_7500f | AMD Ryzen 5 7500F | 6 ядер |
| cpu_amd_ryzen_5_7600 | AMD Ryzen 5 7600 | 6 ядер |
| cpu_amd_ryzen_5_8600g | AMD Ryzen 5 8600G | 6 ядер |
| cpu_amd_ryzen_7_5700x | AMD Ryzen 7 5700X | 8 ядер |
| cpu_amd_ryzen_7_7700 | AMD Ryzen 7 7700 | 8 ядер |
| cpu_amd_ryzen_7_7800x3d | AMD Ryzen 7 7800X3D | 8 ядер |
| cpu_amd_ryzen_9_7900x | AMD Ryzen 9 7900X | 12 ядер |
| cpu_intel_core_i3_12100 | Intel Core i3-12100 | 4 ядра |
| cpu_intel_core_i3_12100f | Intel Core i3-12100F | 4 ядра |
| cpu_intel_core_i5_12400 | Intel Core i5-12400 | 6 ядер |
| cpu_intel_core_i5_12400f | Intel Core i5-12400F | 6 ядер |
| cpu_intel_core_i5_13600k | Intel Core i5-13600K | 14 ядер |
| cpu_intel_core_i7_14700k | Intel Core i7-14700K | 20 ядер |
| cpu_intel_core_i9_12900k | Intel Core i9-12900K | 16 ядер |
| gpu_nvidia_gtx_1650 | MSI Ventus XS OCV1 / GeForce GTX 1650 G6 | 4 ГБ |
| gpu_nvidia_gtx_1660_super | Asus TUF GAMING OC / GeForce GTX 1660 SUPER | 6 ГБ |
| gpu_nvidia_rtx_3050_8gb | MSI VENTUS 2X XS OC / GeForce RTX 3050 8GB | 8 ГБ |
| gpu_nvidia_rtx_3060_12gb | MSI GeForce RTX 3060 Ventus 2X 12G / GeForce RTX 3060 12GB | 12 ГБ |
| gpu_nvidia_rtx_4060 | Asus DUAL OC V2 / GeForce RTX 4060 | 8 ГБ |
| gpu_nvidia_rtx_5060 | Gigabyte WINDFORCE OC / GeForce RTX 5060 | 8 ГБ |
| gpu_nvidia_rtx_4070_super | PNY VERTO OC / GeForce RTX 4070 SUPER | 12 ГБ |
| gpu_nvidia_rtx_5070 | PNY OC / GeForce RTX 5070 | 12 ГБ |
| gpu_nvidia_rtx_5080 | NVIDIA Founders Edition / GeForce RTX 5080 | 16 ГБ |
| gpu_amd_rx_6500_xt | PowerColor Fighter OC / Radeon RX 6500 XT | 4 ГБ |
| gpu_amd_rx_6600 | ASRock Challenger D / Radeon RX 6600 | 8 ГБ |
| gpu_amd_rx_7600 | XFX Speedster SWFT 210 Core / Radeon RX 7600 | 8 ГБ |
| gpu_amd_rx_6750_xt | XFX Speedster QICK 319 Core / Radeon RX 6750 XT | 12 ГБ |
| gpu_amd_rx_7600_xt | Gigabyte GAMING OC / Radeon RX 7600 XT | 16 ГБ |
| gpu_amd_rx_9060_xt | ASRock Challenger OC / Radeon RX 9060 XT | 16 ГБ |
| gpu_amd_rx_7800_xt | Gigabyte GAMING OC / Radeon RX 7800 XT | 16 ГБ |
| gpu_amd_rx_7900_xtx | ASRock Phantom Gaming OC / Radeon RX 7900 XTX | 24 ГБ |
| gpu_amd_rx_9070_xt | Gigabyte GAMING OC / Radeon RX 9070 XT | 16 ГБ |
