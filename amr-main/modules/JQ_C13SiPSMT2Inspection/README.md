# JQ_C13SiPSMT2Inspection

AMR 從 XML 的 `CompName` 移除最後一段小板號，例如 `J3901_4` 會傳入 `J3901`，`NE_GND_SPRING_7` 會傳入 `NE_GND_SPRING`。本模組依元件名完整比對，再依 MachineDefect 篩選，不限制 PartNo。不符合條件的元件會交由後續模組判斷，若無模組接手則保留 AI_NC。

| 元件名（已移除小板號） | YOLO 類別 | AnomalyDINO 模型 |
| --- | --- | --- |
| J3901、J3902、J390X | J390X | J390X |
| J3900 | J3900 | J3900 |
| J5000_RF、J5000 | J5000 | J5000 |
| J5001_RF、J5001 | J5001 | J5001 |
| NE_GND_SPRING、NE | NE | NE |
| NW_GND_SPRING、NW | NW | NW |
| U3300 | 跳過偵測、中心判斷與裁切 | U3300 全圖 |

`components` 的鍵是模型名，`aliases` 可增加其他 XML 元件名。J390X 僅接受表中列出的名稱。現行設定每張圖只跑一個模型，U3300 不會觸發 NW。

## 部署

1. 從專案根目錄執行 `uv sync --locked --no-dev --extra dino`。本模組使用 anomalib 2.5.0。請先在部署帳號下確認 DINOv2 編碼器權重可載入，首次使用可能需要連網下載。
2. 修改本目錄的 [configs.json](configs.json)。模型相對路徑以本目錄為基準。只使用可信任的模型檔案，Lightning checkpoint 會還原 Python 物件。
3. 將 Ultralytics 物件偵測權重放在 `models/best.pt`。請使用框住整顆元件的模型，裁切範圍應與訓練 AnomalyDINO 時一致。
4. 將七組模型分別放在 `models/anomalydino/<模型名>/`。模組啟動時載入各組的記憶庫與門檻，首次需要裁切時才載入共用的 YOLO。模型目錄已由 Git 忽略，部署時需另外複製。
5. 在 `amr-main/configs.json` 的 `site_info.modules` 新增以下項目，路徑請換成實際位置。AMR 只執行第一個符合條件的模組，請確認順序。
6. 從專案根目錄執行 `amr-main\amr_main.bat dino`。若使用 pip，請在專案根目錄執行 `python -m pip install ".[dino]"` 並依部署環境選用對應的 Torch 套件庫。

```json
"JQ_C13SiPSMT2Inspection": "D:/AMR/amr-main/modules/JQ_C13SiPSMT2Inspection/JQ_C13SiPSMT2Inspection.py"
```

| anomaly_model_path | 推論方式 |
| --- | --- |
| `models/anomalydino/J390X` | 使用 `anomaly-detection/examples/aoi_dino.py` 輸出的 `bank.pt` 與 `config.json`。依 encoder、size 載入模型並等比例補邊、做 ImageNet 正規化。原始分數大於 threshold 才判 NG。 |
| `models/model.ckpt` | 使用 anomalib AnomalyDINO Lightning checkpoint 內建的前後處理及二元 pred_label，需已完成門檻校準。 |

## MachineDefect 篩選

在本模組的 `configs.json` 設定要推論的類別，重新啟動 AMR 後生效。

```json
{
    "ai_defect": ["*"],
    "exclude_machine_defects": ["Polarity", "Wrong_Part"]
}
```

`["*"]` 包含所有類別及未來的新類別。排除清單優先，名稱忽略大小寫，空白視同底線，因此 `Wrong Part` 也會略過。若只想推論指定類別，可將 `ai_defect` 改成以下清單，空清單則全部略過。

```json
"ai_defect": ["Bridge", "Broken", "Flipover", "General", "Missing", "No Solder", "Particle", "Shift"]
```

## 影像與中心設定

- `view` 選擇光源。模組會同時檢查同一個 Image 的 PicPath1 和 PicPath2，依副檔名前的 `_top` 或 `_side` 選圖，忽略大小寫與欄位順序。例如 `view` 設為 `side` 時會選用 `J3901_4_side.jpg`。找不到指定尾碼或有兩個不同的符合路徑時會記錄警告並保留 AI_NC。
- `rotate_clockwise` 指定順時針旋轉角度，可填 0、90、180 或 270。此設定檔使用 top 光及 90 度，校正 AOI 向左旋轉 90 度的影像。填 0 或省略欄位即可停用旋轉。設定修改後請重新啟動 AMR。
- 旋轉只作用於記憶體中的影像，在 YOLO 定位前執行，U3300 也會使用校正後的全圖。DEBUG 的 Input 紀錄包含選取路徑、光源、角度與前後尺寸，裁切座標以旋轉後的影像為準。
- `confidence` 預設 0.25。每次只偵測該元件的 `yolo_class`，從 YOLO 權重內的類別名稱取得 ID。設為 null 表示使用原圖。權重缺少指定類別時會報錯，避免誤判為缺件。
- `center_tolerance` 為水平、垂直各自允許的最大偏移比例，範圍 0 到 0.5。`[0.10, 0.10]` 在 1000 × 600 的影像中，接受框中心 x 在 400 至 600、y 在 240 至 360 的物件，含邊界。
- 多個合格框依寬高正規化後的中心距離選最近者，同距離優先選信心較高者。裁切範圍限制在原圖內，座標向外取整。

無符合類別及信心的框時回傳 NG / Missing，有框但無合格中心框時回傳 NG / OffCenter。兩者都跳過異常推論。其餘回傳 NG / Anomaly 或 OK / OK。開啟 AMR debug_mode 可查看裁切座標及分數。上線前請用現場 OK、NG、偏移及空圖樣本檢查結果。
