# Dataset Sources & License Log (Mục 3.5.1 - TinyML Audio)

Tất cả dữ liệu trong `dataset_tinyml/raw_downloads/` đều là **âm thanh thu âm thật 100%** (không sử dụng âm thanh tổng hợp giả lập). Mọi file đều được kiểm duyệt kỹ thuật bằng `soundfile`: giải mã hợp lệ, thời lượng >= 1.0s, RMS >= 0.005, không clipping toàn đoạn.

## 1. Bảng thống kê nguồn dữ liệu & bản quyền

| Nhãn (Class) | Nguồn dữ liệu (Dataset) | Số file gốc hợp lệ | Mô tả âm thanh | License | Đường dẫn nguồn |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `smoke_alarm` | ESC-50 | **63** | Còi báo động, chuông báo (`siren`, `clock_alarm`) | CC-BY-NC-3.0 | https://github.com/karolpiczak/ESC-50 |
| `smoke_alarm` | FSD50K-dev | **8** | Còi báo cháy, còi báo khói, tín hiệu cảnh báo (`Alarm`, `Siren`) | CC-BY-4.0 / CC0 (Freesound) | https://huggingface.co/datasets/Fhrozen/FSD50k |
| `smoke_alarm` | FSD50K-eval | **6** | Còi báo cháy, còi báo khói (`Alarm`, `Siren`) | CC-BY-4.0 / CC0 (Freesound) | https://huggingface.co/datasets/Fhrozen/FSD50k |
| `gas_hissing` | FSD50K-dev | **32** | Tiếng xì khí nén, rò rỉ hơi/gas, van áp suất (`Hiss`, `Steam`) | CC-BY-4.0 / CC0 (Freesound) | https://huggingface.co/datasets/Fhrozen/FSD50k |
| `gas_hissing` | FSD50K-eval | **2** | Tiếng xì khí, hơi nước áp suất (`Hiss`, `Steam`) | CC-BY-4.0 / CC0 (Freesound) | https://huggingface.co/datasets/Fhrozen/FSD50k |
| `normal` | ESC-50 | **76** | Sinh hoạt bếp & phòng trọ (`pouring_water`, `crackling_fire`, `water_drops`, `footsteps`, `coughing`, `laughing`, `washing_machine`, `vacuum_cleaner`, `clock_tick`, `door_wood_knock`, `keyboard_typing`) | CC-BY-NC-3.0 | https://github.com/karolpiczak/ESC-50 |
| `normal` | FSD50K-dev | **48** | Hard negatives nhà bếp (`Frying_(food)`, `Boiling`, `Dishes_and_pots_and_pans`, `Water_tap_and_faucet`, `Mechanical_fan`) | CC-BY-4.0 / CC0 (Freesound) | https://huggingface.co/datasets/Fhrozen/FSD50k |
| `normal` | FSD50K-eval | **17** | Hard negatives nhà bếp (`Frying_(food)`, `Boiling`, `Dishes_and_pots_and_pans`, `Water_tap_and_faucet`) | CC-BY-4.0 / CC0 (Freesound) | https://huggingface.co/datasets/Fhrozen/FSD50k |
| `normal` | FSDD (Speech) | **30** | Giọng nói người thật ghép nối 2.0-3.0s từ cụm từ rời rạc (6 người nói) | CC-BY-SA-4.0 | https://github.com/Jakobovski/free-spoken-digit-dataset |

## 2. Tổng hợp số lượng file gốc theo nhãn

| Nhãn | Tổng số file gốc đạt chuẩn | File hỏng/rác bị loại |
| :--- | :---: | :---: |
| `smoke_alarm` | **77** | 0 |
| `gas_hissing` | **34** | 0 |
| `normal` | **171** | 0 |
| **Tổng cộng** | **282** | **0** |

## 3. Chi tiết các file vừa tải bổ sung trong đợt nâng cấp

- Tổng số file mới hợp lệ được tải bổ sung: **87** file.

| File lưu cục bộ | Nhãn | Nguồn | Nhãn gốc / Chủ đề | License |
| :--- | :--- | :--- | :--- | :--- |
| `FSD50K-dev_155516.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_254205.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_330377.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/licenses/by-nc/3.0/ |
| `FSD50K-dev_382718.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_390381.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_399548.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/licenses/by-nc/3.0/ |
| `FSD50K-dev_404533.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_425046.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_50620.wav` | `gas_hissing` | FSD50K-dev | Hiss | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_14880.wav` | `normal` | FSD50K-dev | Fill_(with_liquid),Sink_(filling_or_washing),Water_tap_and_faucet,Gurgling,Liquid,Domestic_sounds_and_home_sounds,Water | http://creativecommons.org/licenses/by-nc/3.0/ |
| `FSD50K-dev_15287.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_15292.wav` | `normal` | FSD50K-dev | Frying_(food),Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_16584.wav` | `normal` | FSD50K-dev | Boiling,Liquid | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_17301.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_17434.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17436.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17437.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17438.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17439.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17440.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17441.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17442.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17443.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17444.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_17445.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_18044.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_19427.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_19841.wav` | `normal` | FSD50K-dev | Boiling,Liquid | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_19842.wav` | `normal` | FSD50K-dev | Boiling,Liquid | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_19843.wav` | `normal` | FSD50K-dev | Boiling,Liquid | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_19845.wav` | `normal` | FSD50K-dev | Boiling,Liquid | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_20148.wav` | `normal` | FSD50K-dev | Sink_(filling_or_washing),Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_21069.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_21070.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_21198.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_21888.wav` | `normal` | FSD50K-dev | Drip,Sink_(filling_or_washing),Water_tap_and_faucet,Liquid,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_21889.wav` | `normal` | FSD50K-dev | Sink_(filling_or_washing),Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_23756.wav` | `normal` | FSD50K-dev | Mechanical_fan,Mechanisms | http://creativecommons.org/licenses/by-nc/3.0/ |
| `FSD50K-dev_24253.wav` | `normal` | FSD50K-dev | Frying_(food),Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_24254.wav` | `normal` | FSD50K-dev | Frying_(food),Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_26345.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_28338.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_3203.wav` | `normal` | FSD50K-dev | Frying_(food),Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_32870.wav` | `normal` | FSD50K-dev | Sink_(filling_or_washing),Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by-nc/3.0/ |
| `FSD50K-dev_32920.wav` | `normal` | FSD50K-dev | Sink_(filling_or_washing),Water_tap_and_faucet,Water,Domestic_sounds_and_home_sounds | http://creativecommons.org/publicdomain/zero/1.0/ |
| `FSD50K-dev_34780.wav` | `normal` | FSD50K-dev | Sink_(filling_or_washing),Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_34859.wav` | `normal` | FSD50K-dev | Knock,Sink_(filling_or_washing),Water_tap_and_faucet,Domestic_sounds_and_home_sounds,Door | http://creativecommons.org/licenses/sampling+/1.0/ |
| `FSD50K-dev_35872.wav` | `normal` | FSD50K-dev | Frying_(food),Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by-nc/3.0/ |
| `FSD50K-dev_36552.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_36553.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_36554.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Water,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_36555.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_36556.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_36557.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Water,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_41634.wav` | `normal` | FSD50K-dev | Trickle_and_dribble,Water_tap_and_faucet,Pour,Liquid,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_589.wav` | `normal` | FSD50K-dev | Sink_(filling_or_washing),Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSD50K-dev_591.wav` | `normal` | FSD50K-dev | Water_tap_and_faucet,Domestic_sounds_and_home_sounds | http://creativecommons.org/licenses/by/3.0/ |
| `FSDD_speech_george_00.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_george_06.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_george_12.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_george_18.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_george_24.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_jackson_01.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_jackson_07.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_jackson_13.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_jackson_19.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_jackson_25.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_lucas_02.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_lucas_08.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_lucas_14.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_lucas_20.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_lucas_26.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_nicolas_03.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_nicolas_09.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_nicolas_15.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_nicolas_21.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_nicolas_27.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_theo_04.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_theo_10.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_theo_16.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_theo_22.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_theo_28.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_yweweler_05.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_yweweler_11.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_yweweler_17.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_yweweler_23.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
| `FSDD_speech_yweweler_29.wav` | `normal` | FSDD | human_speech | CC-BY-SA-4.0 (Jakobovski/FSDD) |
