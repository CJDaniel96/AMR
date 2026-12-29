# AMR

## Windows 11 x64 部署

使用 Python 3.12、uv、支援 CUDA 的 NVIDIA GPU 和相容的 NVIDIA 驅動程式。
在專案根目錄開啟 PowerShell，執行以下指令。最後一行會在 GPU 上執行張量運算，若 CUDA 無法使用就會報錯。

```powershell
nvidia-smi
uv sync --locked --no-dev
uv run --no-sync python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())"
```

Windows 預期顯示 Torch 2.11.0+cu128、TorchVision 0.26.0+cu128、CUDA 12.8、顯卡名稱及 1.0。
uv 只對 Windows 的 torch 和 torchvision 使用 [PyTorch CUDA 12.8 套件庫](https://pytorch.org/get-started/previous-versions/)。其他平台沿用 PyPI。

若只需用 pip 安裝執行環境，可在獨立的 Python 3.12 虛擬環境執行 `python -m pip install -r requirement.txt`。
若要註冊 `aoi-normalizer`，再執行 `python -m pip install --no-deps .`。專案內的批次檔使用 uv。

## 啟動前設定

- `amr-main/configs.json` 內的 `folder_path` 和 `site_info.modules` 是範例。請改成現場資料夾與實際模組的完整路徑，移除未部署的模組項目，再執行 `amr-main\amr_main.bat`。
- `amr-main/modules` 的 ZJ_IC 和 ZJ_ChipRC 是範例。新增 YOLO 模組統一使用 `from ultralytics import YOLO` 和 `model.predict(...)`。參考 [Ultralytics 偵測結果格式](https://docs.ultralytics.com/modes/predict/)。
- ZJ_ChipRC 需自行提供相容的 Ultralytics 偵測權重，預設位置為 `amr-main/modules/ZJ_ChipRC/models/best.pt`。可在模組的 `configs.json` 修改 `yolo_model_path`。請確認類別名稱與範例的判定規則相符。
- [JQ_C13SiPSMT2Inspection 部署說明](amr-main/modules/JQ_C13SiPSMT2Inspection/README.md) 適用於先以 YOLO 定位中心元件、裁切後再做異常檢測的流程。啟用時請執行 `amr-main\amr_main.bat dino`。
- XML 正規化使用 `NormalizationForDB/start.bat`。啟動前可執行 `uv run --no-sync aoi-normalizer --config NormalizationForDB/config/zj_z36_holly.json --check-config` 檢查設定。

## 更新依賴

修改 `pyproject.toml` 後，在根目錄執行以下 PowerShell 指令。匯出時需保留第一行的 CUDA 套件來源。

```powershell
uv lock
$packages = uv export --locked --no-dev --no-emit-project --no-hashes --no-annotate
if ($LASTEXITCODE -eq 0) {
    @('--extra-index-url https://download.pytorch.org/whl/cu128') + $packages | Set-Content -Encoding ascii requirement.txt
}
uv run --locked python -m pytest -q
```

## 三個資料夾的串接方式

確認三份設定檔的路徑後，可依序雙擊 NormalizationForDB、amr-main、ARS2AMR 各自的 `start.bat`，先啟動下游監控。每個視窗可用 Ctrl+C 停止。AMR 的 `start.bat` 會安裝 AnomalyDINO 選用依賴，載入哪些模組仍由 `configs.json` 決定。若只要掃描一次，請在專案根目錄執行 `.\ARS2AMR\start.bat --once`。

| 階段 | 入口 | 輸入與輸出 |
| --- | --- | --- |
| ARS2AMR | `ARS2AMR\start.bat` | 掃描當日日期目錄，先複製影像到 `folder_sfcTemp`，再發布 XML 到 `folder_AMR`。成功後會刪除來源 XML。 |
| amr-main | `amr-main\start.bat` | `input_xml_folder` 對應上游的 `folder_AMR`，`sfctemp_folder` 對應 `folder_sfcTemp`。推論後在 `output_xml_folder` 發布 XML，寫入元件及面板訊號檔，再刪除輸入 XML。 |
| NormalizationForDB | `NormalizationForDB\start.bat` | 若要處理推論結果，將 `paths.input` 指向上一步的 `output_xml_folder`。成功後會歸檔 XML，並輸出 OK／NG CSV。 |

根目錄的 `main.py` 只是範例。三個階段各自啟動，部署前請核對各自設定檔的路徑。AMR 啟動時會載入所有設定的模型，任一載入失敗會停止啟動。執行中更新模型失敗會保留前一版。

### AMR 判定與錯誤處理

- 輸入檔名採 `YYYYMMDDHHMMSS_<條碼>_T.xml` 或 `_B.xml`，條碼可包含底線和連字號。
- 每個元件輸出一個結果。多張影像中只要一張 NG，元件就判 NG，缺陷代碼取 XML 順序中第一個 NG。Window 只比對非空、完整相符的影像路徑。
- 模組以 `required_views` 宣告必要視角。預設需要 top 和 side，ZJ_ChipRC 只需 side。缺少必要視角的參照、沒有影像或無匹配模型時，標記為 `NG / AI_NC` 且 `is_covered=False`。正規化仍會將沒有影像的 FAIL 元件視作資料錯誤。
- 若推論或寫檔發生例外，AMR 保留輸入 XML、記錄錯誤並繼續處理下一件。排除問題後可重啟 AMR 重掃，重跑前先核對已發布的 XML 與訊號檔。不同資料夾間的寫入沒有共同交易機制。
- 選用的 `mail.py` 需要設定環境變數 `AMR_MAIL_URL` 和 `AMR_MAIL_TOKEN`，僅在呼叫 `send_email` 時送出。請使用 HTTPS 端點。

執行 `uv run --locked python -m pytest -q` 可測試三個階段。整合測試使用暫存目錄與模擬模型，不連接現場設備。
