# 在松果 CAM 上体验焊点领航

[首页](../README.md) · [板端目录](../firmware/solder_pilot) · [示例工程](../examples/PCB3.spcb)

1. 使用有 MaixPy 的 MaixCAM2，准备 Python 3、OpenCV、NumPy，云端实时对话还需要支持 websockets.sync.client 的 websockets 版本。确认系统提供 /maixapp/share/font/SourceHanSansCN-Regular.otf 中文字体。关闭其他占用摄像头的应用。
2. 下载 [板端文件包](../firmware/SolderPilot-board.zip)，解压后将 solder_pilot 文件夹复制到设备 /maixapp/apps/ 下。已有同名程序时请先备份。确认 main.py 和 app.yaml 直接位于 /maixapp/apps/solder_pilot/，从应用列表启动或在该目录执行 python3 main.py。
3. 首次使用可先体验内置工程。要加载示例或自己的上位机工程，先退出应用，备份已有配置，将 .spcb 文件作为 JSON 复制到 /maixapp/solder_pilot_data/current.json，目录不存在时先创建。重新启动应用。示例仅适用于对应 PCB3 布局。
4. 固定摄像头，保持整块 PCB 边缘可见，点选目标并核对方向和预览，再开始贴装。若发生遮挡、漂移或误匹配，请重新定位。请勿仅依靠红框判断焊点和极性。
5. 可选云端功能需要联网并由用户在设备私有目录 /maixapp/solder_pilot_data/private/ 配置自己的 map.key 文件，限制为仅运行用户可读。请勿将文件放在源码目录。参见 [模型接入](MiniCPM.md)。

本包为应用源码目录压缩包，不含固件、模型权重、可选的预录音频库、工程专属网表及系统字体，也不包含桌面端调试服务。板端版本见 app.yaml。
