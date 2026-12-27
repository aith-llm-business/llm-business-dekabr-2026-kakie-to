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
- **20 материнских плат** (добавлены в checkpoint-3.1): 6 AM4 (B450/B550/X570), 7 AM5 (B650/B650E/X670E), 7 LGA1700 (H610/B760/Z790); производители ASRock, ASUS, Gigabyte и MSI. Источник характеристик и поддержки CPU — официальные страницы производителей и CPU Support List (см. раздел ниже), не датасет docyx.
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

Для каждого CPU сохранены: стабильный `id`, `category="cpu"`, `name`, `vendor`, учебная `price_rub`, `core_count`, `graphics` (название или `null`), `cpu_class`, а с checkpoint-3.1 также `socket`, `family` и `memory_types` (список поддерживаемых типов памяти).

Для каждого GPU сохранены: стабильный `id`, `category="gpu"`, `name`, `vendor` (производитель чипа), `board_partner` (сборщик платы), учебная `price_rub`, `chipset`, `memory_gb`, `gpu_class`.

### Расширение checkpoint-3.1: процессоры и материнские платы

Каталог расширен с 36 до **56 позиций**: 18 CPU и 18 GPU сохранены без изменений цен/классов и дополнены полями `socket`, `family`, `memory_types`; добавлены **20 материнских плат** (6 AM4, 7 AM5, 7 LGA1700) разных производителей и ценовых уровней.

Сокет, семейство и поддерживаемые типы памяти процессоров:

- **AM4 / DDR4**: Ryzen 3 4100, Ryzen 5 5500, Ryzen 5 5600, Ryzen 5 5600G, Ryzen 7 5700X.
- **AM5 / DDR5**: Ryzen 5 7500F, Ryzen 5 7600, Ryzen 5 8600G, Ryzen 7 7700, Ryzen 7 7800X3D, Ryzen 9 7900X.
- **LGA1700 / DDR4 и DDR5**: Core i3-12100, Core i3-12100F, Core i5-12400, Core i5-12400F, Core i5-13600K, Core i7-14700K, Core i9-12900K.

Для материнских плат в карточке хранятся: `id`, `category="motherboard"`, `name`, `vendor`, учебная `price_rub`, `socket`, `chipset`, `memory_type` (`DDR4` или `DDR5`), `form_factor` (`ATX`, `Micro-ATX`, `Mini-ITX`), `cpu_support` — список записей `{cpu_id, status, min_bios_version, note}`.

Характеристики плат (сокет, чипсет, тип памяти, форм-фактор) взяты с официальных страниц спецификаций производителей. Поддержка процессоров задана по официальным CPU Support List производителей и сериям чипсетов; статусы:

- `supported` — процессор заявлен производителем для платы; установленная версия BIOS не проверялась, а отдельное требование к версии BIOS в известных данных не подтверждено (это не обещание работы на любой версии BIOS);
- `bios_update_required` — процессор заявлен платой, но по CPU Support List может требоваться обновление BIOS. Если официальная минимальная версия подтверждена, она указана в `min_bios_version` и в примечании; если версия не подтверждена, `min_bios_version = null`, и обновление BIOS не объявляется безусловно обязательным — установленная версия неизвестна, возможно, она уже поддерживает процессор;
- `unsupported` — процессор не поддерживается (в текущем каталоге таких записей нет; статус предусмотрен схемой и валидацией).

Официальные источники (страницы модели и CPU Support List; региональные зеркала/ревизии плат могут отличаться):

| Плата | Спецификация | CPU Support List |
|---|---|---|
| ASRock B450M-HDV R4.0 | <https://www.asrock.com/mb/AMD/B450M-HDV%20R4.0/index.asp> | <https://www.asrock.com/mb/AMD/B450M-HDV%20R4.0/index.asp#CPU> |
| MSI B450 TOMAHAWK MAX | <https://www.msi.com/Motherboard/B450-TOMAHAWK-MAX> | <https://www.msi.com/Motherboard/B450-TOMAHAWK-MAX/support#cpu> |
| Gigabyte B550M DS3H | <https://www.gigabyte.com/Motherboard/B550M-DS3H-rev-1x> | <https://www.gigabyte.com/Motherboard/B550M-DS3H-rev-1x#support-cpu> |
| ASUS PRIME B550M-K | <https://www.asus.com/motherboards-components/motherboards/prime/prime-b550m-k/> | <https://www.asus.com/motherboards-components/motherboards/prime/prime-b550m-k/helpdesk_cpu/> |
| ASUS TUF GAMING B550-PLUS | <https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b550-plus/> | <https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b550-plus/helpdesk_cpu/> |
| MSI MAG X570S TOMAHAWK MAX WIFI | <https://www.msi.com/Motherboard/MAG-X570S-TOMAHAWK-MAX-WIFI> | <https://www.msi.com/Motherboard/MAG-X570S-TOMAHAWK-MAX-WIFI/support#cpu> |
| ASRock B650M-HDV/M.2 | <https://www.asrock.com/mb/AMD/B650M-HDVM.2/index.asp> | <https://www.asrock.com/mb/AMD/B650M-HDVM.2/index.asp#CPU> |
| MSI PRO B650M-P | <https://www.msi.com/Motherboard/PRO-B650M-P> | <https://www.msi.com/Motherboard/PRO-B650M-P/support#cpu> |
| ASUS PRIME B650-PLUS | <https://www.asus.com/motherboards-components/motherboards/prime/prime-b650-plus/> | <https://www.asus.com/motherboards-components/motherboards/prime/prime-b650-plus/helpdesk_cpu/> |
| Gigabyte B650 EAGLE AX | <https://www.gigabyte.com/Motherboard/B650-EAGLE-AX> | <https://www.gigabyte.com/Motherboard/B650-EAGLE-AX#support-cpu> |
| ASUS TUF GAMING B650-PLUS WIFI | <https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b650-plus-wifi/> | <https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b650-plus-wifi/helpdesk_cpu/> |
| ASUS ROG STRIX B650E-F GAMING WIFI | <https://www.asus.com/motherboards-components/motherboards/rog-strix/rog-strix-b650e-f-gaming-wifi/> | <https://www.asus.com/motherboards-components/motherboards/rog-strix/rog-strix-b650e-f-gaming-wifi/helpdesk_cpu/> |
| MSI MAG X670E TOMAHAWK WIFI | <https://www.msi.com/Motherboard/MAG-X670E-TOMAHAWK-WIFI> | <https://www.msi.com/Motherboard/MAG-X670E-TOMAHAWK-WIFI/support#cpu> |
| MSI PRO H610M-E DDR4 | <https://www.msi.com/Motherboard/PRO-H610M-E-DDR4> | <https://www.msi.com/Motherboard/PRO-H610M-E-DDR4/support#cpu> |
| ASRock B760M Pro RS/D4 | <https://www.asrock.com/mb/Intel/B760M%20Pro%20RSD4/index.asp> | <https://www.asrock.com/mb/Intel/B760M%20Pro%20RSD4/index.asp#CPU> |
| Gigabyte B760M DS3H DDR4 | <https://www.gigabyte.com/Motherboard/B760M-DS3H-DDR4-rev-1x> | <https://www.gigabyte.com/Motherboard/B760M-DS3H-DDR4-rev-1x#support-cpu> |
| ASUS TUF GAMING B760-PLUS WIFI D4 | <https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b760-plus-wifi-d4/> | <https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b760-plus-wifi-d4/helpdesk_cpu/> |
| ASUS PRIME B760-PLUS | <https://www.asus.com/motherboards-components/motherboards/prime/prime-b760-plus/> | <https://www.asus.com/motherboards-components/motherboards/prime/prime-b760-plus/helpdesk_cpu/> |
| MSI PRO Z790-P WIFI | <https://www.msi.com/Motherboard/PRO-Z790-P-WIFI> | <https://www.msi.com/Motherboard/PRO-Z790-P-WIFI/support#cpu> |
| Gigabyte Z790 AORUS ELITE AX | <https://www.gigabyte.com/Motherboard/Z790-AORUS-ELITE-AX-rev-1x> | <https://www.gigabyte.com/Motherboard/Z790-AORUS-ELITE-AX-rev-1x#support-cpu> |

Учебные цены и сводка по платам:

| id | Плата | Производитель | Цена, ₽ | Сокет | Чипсет | Память | Форм-фактор | Поддержка CPU |
|---|---|---|---:|---|---|---|---|---|
| mb_asrock_b450m_hdv_r4 | ASRock B450M-HDV R4.0 | ASRock | 7 500 | AM4 | B450 | DDR4 | Micro-ATX | все AM4 из каталога: `bios_update_required` (версия не подтверждена) |
| mb_msi_b450_tomahawk_max | MSI B450 TOMAHAWK MAX | MSI | 9 500 | AM4 | B450 | DDR4 | ATX | все AM4 из каталога: `bios_update_required` (версия не подтверждена) |
| mb_gigabyte_b550m_ds3h | Gigabyte B550M DS3H | Gigabyte | 11 000 | AM4 | B550 | DDR4 | Micro-ATX | все AM4 из каталога: `supported` |
| mb_asus_prime_b550m_k | ASUS PRIME B550M-K | ASUS | 12 000 | AM4 | B550 | DDR4 | Micro-ATX | все AM4 из каталога: `supported` |
| mb_asus_tuf_b550_plus | ASUS TUF GAMING B550-PLUS | ASUS | 16 000 | AM4 | B550 | DDR4 | ATX | все AM4 из каталога: `supported` |
| mb_msi_mag_x570s_tomahawk_wifi | MSI MAG X570S TOMAHAWK MAX WIFI | MSI | 24 000 | AM4 | X570 | DDR4 | ATX | все AM4 из каталога: `supported` |
| mb_asrock_b650m_hdv_m2 | ASRock B650M-HDV/M.2 | ASRock | 11 000 | AM5 | B650 | DDR5 | Micro-ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required` (версия не подтверждена) |
| mb_msi_pro_b650m_p | MSI PRO B650M-P | MSI | 12 000 | AM5 | B650 | DDR5 | Micro-ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required` (версия не подтверждена) |
| mb_asus_prime_b650_plus | ASUS PRIME B650-PLUS | ASUS | 15 500 | AM5 | B650 | DDR5 | ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required`, подтверждённый минимум BIOS **1807** |
| mb_gigabyte_b650_eagle_ax | Gigabyte B650 EAGLE AX | Gigabyte | 16 000 | AM5 | B650 | DDR5 | ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required` (версия не подтверждена) |
| mb_asus_tuf_b650_plus_wifi | ASUS TUF GAMING B650-PLUS WIFI | ASUS | 18 000 | AM5 | B650 | DDR5 | ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required` (версия не подтверждена) |
| mb_asus_rog_strix_b650e_f_gaming_wifi | ASUS ROG STRIX B650E-F GAMING WIFI | ASUS | 26 000 | AM5 | B650E | DDR5 | ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required` (версия не подтверждена) |
| mb_msi_mag_x670e_tomahawk_wifi | MSI MAG X670E TOMAHAWK WIFI | MSI | 34 000 | AM5 | X670E | DDR5 | ATX | Ryzen 7000: `supported`; Ryzen 5 8600G: `bios_update_required` (версия не подтверждена) |
| mb_msi_pro_h610m_e_ddr4 | MSI PRO H610M-E DDR4 | MSI | 7 000 | LGA1700 | H610 | DDR4 | Micro-ATX | 12th gen: `supported`; 13th/14th gen: `bios_update_required` (версия не подтверждена) |
| mb_asrock_b760m_pro_rs_d4 | ASRock B760M Pro RS/D4 | ASRock | 13 500 | LGA1700 | B760 | DDR4 | Micro-ATX | 12th/13th gen: `supported`; 14700K: `bios_update_required` (версия не подтверждена) |
| mb_gigabyte_b760m_ds3h_ddr4 | Gigabyte B760M DS3H DDR4 | Gigabyte | 12 000 | LGA1700 | B760 | DDR4 | Micro-ATX | 12th/13th gen: `supported`; 14700K: `bios_update_required` (версия не подтверждена) |
| mb_asus_tuf_b760_plus_wifi_d4 | ASUS TUF GAMING B760-PLUS WIFI D4 | ASUS | 17 000 | LGA1700 | B760 | DDR4 | ATX | 12th/13th gen: `supported`; 14700K: `bios_update_required` (версия не подтверждена) |
| mb_asus_prime_b760_plus | ASUS PRIME B760-PLUS | ASUS | 16 000 | LGA1700 | B760 | DDR5 | ATX | 12th/13th gen: `supported`; 14700K: `bios_update_required` (версия не подтверждена) |
| mb_msi_pro_z790_p_wifi | MSI PRO Z790-P WIFI | MSI | 22 000 | LGA1700 | Z790 | DDR5 | ATX | 12th/13th gen: `supported`; 14700K: `bios_update_required` (версия не подтверждена) |
| mb_gigabyte_z790_aorus_elite_ax | Gigabyte Z790 AORUS ELITE AX | Gigabyte | 28 000 | LGA1700 | Z790 | DDR5 | ATX | 12th/13th gen: `supported`; 14700K: `bios_update_required` (версия не подтверждена) |

### BIOS: подтверждённые данные, учебные допущения и неизвестные значения

Данные о BIOS в каталоге разделены на три категории:

- **Подтверждено официальным CPU Support List:** для пары **ASUS PRIME B650-PLUS + AMD Ryzen 5 8600G** официальная страница ASUS указывает минимальную версию BIOS **1807** — <https://www.asus.com/motherboards-components/motherboards/prime/prime-b650-plus/helpdesk_cpu/>. В каталоге у `mb_asus_prime_b650_plus` для `cpu_amd_ryzen_5_8600g` задано `status="bios_update_required"`, `min_bios_version="1807"`. Программная проверка для этой пары выдаёт `requires_check` и предупреждение `bios_version_required` с версией 1807; это означает «нужна версия не ниже 1807», а не безусловное «обновление обязательно»: установленная версия BIOS неизвестна и не проверялась. Если она уже 1807 или новее, обновление не требуется.
- **Учебное допущение без подтверждённой версии:** для остальных записей `bios_update_required` (включая B450-платы, остальные AM5-платы с Ryzen 5 8600G, H610 с 13th/14th gen, B760/Z790 с 14700K) минимальная версия BIOS не подтверждена: `min_bios_version = null`, в `note` указано, что поддержка заявлена при обновлении BIOS и установленная версия не проверялась. Проверка выдаёт `requires_check` и предупреждение `bios_version_unknown`; формулировка «обновление BIOS обязательно» без оговорки об установленной версии не используется. Эти статусы — консервативное учебное допущение для демонстрации, а не точные требования производителя.
- **Неизвестно / не проверялось:** для статуса `supported` в `note` указано, что поддержка заявлена производителем и соответствует сокету и серии чипсета, а конкретная установленная версия BIOS не проверялась. Наличие видеовыходов у материнских плат, длина/высота комплектующих, слоты M.2/SATA, разъёмы питания и другие характеристики, не используемые правилами, в каталог не добавлялись.

Дополнительно:

- Версии BIOS для комбинаций, не указанных выше, не придумывались: если официальная минимальная версия не подтверждена, в каталоге остаётся `null`, а не предполагаемое число.
- Учебные цены плат (7 000–34 000 ₽) — демонстрационные, не рыночные; они не взяты из CPU Support List и не являются реальными ценами магазина.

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
