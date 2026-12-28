# JQ_C13SiPSMT2Inspection

每張影像只檢查一個元件。模型在模組載入時初始化，裁切結果直接在記憶體中傳給 AnomalyDINO。

## 部署

1. 從專案根目錄執行 `uv sync --locked --no-dev --extra dino`。本模組使用 anomalib 2.5.0。請先在部署帳號下確認 DINOv2 編碼器權重可載入，首次使用可能需要連網下載。
2. 修改本目錄的 [configs.json](configs.json)。模型相對路徑以本目錄為基準。只使用可信任的模型檔案，Lightning checkpoint 會還原 Python 物件。
3. 將 Ultralytics 物件偵測權重放在 `models/best.pt`。請使用框住整顆元件的模型，裁切範圍應與訓練 AnomalyDINO 時一致。
4. 依下表設定 `anomaly_model_path`，並將 `pkg_type`、`ai_defect` 範例改為現場 XML 的 PartNo、MachineDefect 清單。同一模組中的所有料號共用一組異常模型。
5. 在 `amr-main/configs.json` 的 `site_info.modules` 新增以下項目，路徑請換成實際位置。AMR 只執行第一個符合料號及缺陷的模組，請確認順序。
6. 從專案根目錄執行 `amr-main\amr_main.bat dino`。若使用 pip，請在專案根目錄執行 `python -m pip install ".[dino]"` 並依部署環境選用對應的 Torch 套件庫。

```json
"JQ_C13SiPSMT2Inspection": "D:/AMR/amr-main/modules/JQ_C13SiPSMT2Inspection/JQ_C13SiPSMT2Inspection.py"
```

| anomaly_model_path | 推論方式 |
| --- | --- |
| `models/R0603` | 使用 `anomaly-detection/examples/aoi_dino.py` 輸出的 `bank.pt` 與 `config.json`。依 encoder、size 載入模型並等比例補邊、做 ImageNet 正規化。原始分數大於 threshold 才判 NG。 |
| `models/model.ckpt` | 使用 anomalib AnomalyDINO Lightning checkpoint 內建的前後處理及二元 pred_label，需已完成門檻校準。 |

## 影像與中心設定

- `view` 預設為 `top`（PicPath1），也可設成 `side`（PicPath2）。缺少指定視角時沿用 AMR 的 AI_NC 處理。
- `confidence` 預設 0.25。`target_classes` 預設 null，接受所有類別。若 YOLO 也偵測其他物件，請填入元件類別 ID，例如 `[0, 2]`。
- `center_tolerance` 為水平、垂直各自允許的最大偏移比例，範圍 0 到 0.5。`[0.10, 0.10]` 在 1000 × 600 的影像中，接受框中心 x 在 400 至 600、y 在 240 至 360 的物件，含邊界。
- 多個合格框依寬高正規化後的中心距離選最近者，同距離優先選信心較高者。裁切範圍限制在原圖內，座標向外取整。

無符合類別及信心的框時回傳 NG / Missing，有框但無合格中心框時回傳 NG / OffCenter。兩者都跳過異常推論。其餘回傳 NG / Anomaly 或 OK / OK。開啟 AMR debug_mode 可查看裁切座標及分數。上線前請用現場 OK、NG、偏移及空圖樣本檢查結果。
