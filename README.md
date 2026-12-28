# Rock SAM · 岩点高亮工具

给朋友发一张岩壁照，怎么讲清楚「左边那颗粉点」是哪一颗？用鼠标点选你想标的岩点，工具会沿边缘保留原色，把其余部分压暗。点完就能下载一张线路图。

**[先在浏览器里点几颗试试](https://dustss.github.io/panyanme-community/)**　·　[社区完整源码](https://github.com/dustss/panyanme-community)　·　[分享效果或反馈误选](https://github.com/dustss/rock-sam-highlighter/issues/new/choose)

[![岩点高亮演示，左侧逐个点选，右侧逐个点亮。黑色路线带白色轮廓。](docs/hold-demo.gif)](https://dustss.github.io/panyanme-community/)

动图来自攀岩么社区编辑器的合成代码，演示页可切换粉线、绿线、黑线和爱心线。演示只加载预先算好的选区。下面的独立工具能对你自己的照片逐点推理，带中英文界面，不需要社区账号和数据库。黑线外描边属于[社区版合成器](https://github.com/dustss/panyanme-community/blob/main/frontend/src/utils/rocksamHighlightComposite.ts)的显示功能。

## 试一张自己的照片

准备 Python 3.11 或 3.12、Git、Bash 和 curl。在 macOS、Linux 或 WSL 的终端执行以下命令。

```bash
git clone https://github.com/dustss/rock-sam-highlighter.git
cd rock-sam-highlighter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/download_models.sh
ROCKSAM_VISION_PRELOAD=0 python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

打开[本地工作台](http://127.0.0.1:8000/)。第一次下载依赖和 MobileSAM 权重需要联网。上面的选项跳过 CLIP 预热，单纯点选岩点可以直接使用。

1. 点击「选择图片」或拖入一张墙照。也可以用[这张粉线示例](data/images/demo2_before_process.webp)。
2. 在「正点模式」点击目标岩点中间，依次加入更多岩点。按颜色挑线的决定由你来做，不会因为同色就自动选中整面墙。
3. 如果选错一整颗，再点一次即可取消。想去掉粘连的区域，切到「负点模式（删除）」再点误选处。
4. 对照原图检查小脚点和边缘，点击「下载处理结果」保存 PNG，发给同伴讨论下一次怎么爬。

程序把上传图片存到运行它的机器上的 `data/images/`。这是单机工具，请保持监听本机回环地址。别把上传目录、管理员配置、模型缓存或真实用户照片提交到 GitHub。

## 开发者入口

| 文件 | 可以改什么 |
| --- | --- |
| [app/server.py](app/server.py) | 图片准备、点选、擦除、返回选区 |
| [rocksam/segment.py](rocksam/segment.py) | MobileSAM 或 SAM 的提示点推理 |
| [app/static/index.html](app/static/index.html) | 原图与处理结果对照、PNG 下载 |
| [rocksam/pipeline.py](rocksam/pipeline.py) | 独立的颜色匹配实验，和工作台的逐点操作分开 |

欢迎把效果图分享给岩友、给岩馆做线路图、Fork 后接入自己的工具。碰到选区粘连或小点漏选，可以带一张有权公开的局部图和点选位置[提交反馈](https://github.com/dustss/rock-sam-highlighter/issues/new/choose)。分享前请去掉路人和定位信息。

原创代码采用 [MIT](LICENSE)。第三方依赖、权重及示范照片的说明见 [NOTICE.md](NOTICE.md)。

*Run interactive climbing hold segmentation locally with MobileSAM. Select holds, correct mistakes and export a route image. [Try the sample walls](https://dustss.github.io/panyanme-community/).*

[参与贡献](CONTRIBUTING.md) · [许可与模型来源](NOTICE.md)

[本地 API 示例](docs/API.md)
