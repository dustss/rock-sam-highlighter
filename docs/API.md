# 本机点选接口

先按 [README](../README.md) 启动服务。可在 [Swagger UI](http://127.0.0.1:8000/docs) 查看完整参数。以下步骤只需要 MobileSAM。

1. 通过 `POST /api/v1/upload` 上传 `multipart/form-data`，图片字段为 `file`。保留返回的 `name`、`width` 和 `height`。
2. 用 `GET /api/v1/prepare_status/{name}` 确认图片已经准备好。若 `click` 返回 HTTP 425，稍等并重新检查准备状态。
3. 给 `POST /api/v1/click` 发送 JSON，包含 `name`、`x`、`y`、`mode`。坐标相对于上传接口返回的尺寸，左上角为原点。`positive` 会新增或切换选区，`negative` 从已选区域擦除重叠部分。
4. 用 `GET /api/v1/highlight/{name}` 获取 PNG，或在客户端解码 `selected_mask_rle`。重置时通过 `POST /api/v1/reset_selection` 发送只含 `name` 的 JSON。

## 本地示例

用项目根目录中的一张墙照，试着点亮第一颗粉点。下例假设服务在本机运行，模型已经下载。

```python
from pathlib import Path
import time
import requests

base = "http://127.0.0.1:8000/api/v1"
with Path("data/images/demo2_before_process.webp").open("rb") as photo:
    uploaded = requests.post(f"{base}/upload", files={"file": photo}, timeout=60)
uploaded.raise_for_status()
name = uploaded.json()["name"]
point = {"name": name, "x": 685, "y": 630, "mode": "positive"}
for _ in range(20):
    result = requests.post(f"{base}/click", json=point, timeout=60)
    if result.status_code != 425:
        break
    time.sleep(1)
result.raise_for_status()
print(result.json()["selected_count"])
image = requests.get(f"{base}/highlight/{name}", timeout=30)
image.raise_for_status()
Path("highlight.png").write_bytes(image.content)
```

默认设置适合单机使用。选区跟随图片名称保存在当前进程中，请使用一个 worker。未配置调用密钥时只监听本机地址。若要集成其他系统，请在自己的后端做鉴权和访问限制，配置 `ROCKSAM_PARTNER_KEYS_JSON` 中每条记录的 `partner_id`、`name` 和 `key`，并用请求头 `X-Rocksam-Api-Key` 传入。不要把调用密钥写入网页。`ROCKSAM_PUBLIC_UI=0` 可关闭浏览器工作台。管理员登录默认关闭。
