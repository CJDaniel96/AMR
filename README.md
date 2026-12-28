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
