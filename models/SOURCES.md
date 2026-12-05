# Источники весов

Предобученные веса с Hugging Face (п. 4.3 — указать источники и лицензии).

| Файл | Источник | Лицензия |
|------|----------|----------|
| `dtp.hf.pt` / `dtp.pt` | [Enos-123/traffic-accident-detection-yolo11x](https://huggingface.co/Enos-123/traffic-accident-detection-yolo11x) `weights/epoch61.pt` | **MIT** · факт ДТП |
| `dtp_effects.hf.pt` / `dtp_effects.pt` | [Enos-123/accident-evaluator-yolov8x](https://huggingface.co/Enos-123/accident-evaluator-yolov8x) `weights/epoch90.pt` | **MIT** · огонь / дым / тяжесть / injury |
| `road_crack.hf.pt` / `road_crack.pt` | [vinothvikas1987/pothole-detection-yolov8](https://huggingface.co/vinothvikas1987/pothole-detection-yolov8) `best.pt` | **Apache-2.0** · трещины / ямы |
| `fight.hf.pt` / `fight.pt` | [AyushYele/Sentinel_Ai](https://huggingface.co/AyushYele/Sentinel_Ai) | **см. карточку HF** · драка / violence |

Переустановить:

```bash
python fixtures/requests/_swap_crack_model.py
python fixtures/requests/_fetch_dtp_effects.py
python fixtures/requests/_fetch_fight_model.py
```

Классы в рантайме: `accident`/`Accident`→`dtp`; `fire`/`smoke`; crack names→`road_crack`; `Pothole`/`Other`→`road_damage`; `fight`/`violence`/`weapon`→`fight`.

Дообучение через UI не используется — только HF-веса.
