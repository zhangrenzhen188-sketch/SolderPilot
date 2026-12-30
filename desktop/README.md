[下载 Windows x64 Release 压缩包](https://raw.githubusercontent.com/zhangrenzhen188-sketch/SolderPilot/main/desktop/SolderPilotStudio-Windows-x64.zip) · [板端导入说明](../docs/QuickStart.md)

# SolderPilot Studio · Windows x64 离线工程编辑版

使用 Qt 6.8.3 Release 构建。解压整个文件夹，保留 bin 内的运行库和插件，双击 bin/SolderPilotStudio.exe。可打开随包的 PCB3.spcb 示例，或导入嘉立创 BOM 与 CPL 文件所在的目录，预览元件并保存工程。请核对板面、位号与板框尺寸。

本版本仅提供本地工程编辑。演示视频中的在线下发、AI 授权管理、视觉及语音调试、EDA 投屏属于联机开发版。要在板端加载工程，请退出板端应用，先备份原工程，再将保存的 .spcb 文件复制为 /maixapp/solder_pilot_data/current.json，重新启动应用。

桌面端自研源码未公开。Qt 运行库通过动态链接加载，随附的 Qt 官方 QML 模块是运行时依赖。第三方组件的许可见 licenses 目录。可替换动态库，允许为调试库修改进行逆向工程。Qt 对应源码见 https://download.qt.io/archive/qt/6.8/6.8.3/single/ 。

SHA-256  3a63f9fb4ff5c8a472efc6afe72805b94b2b07a5f39589a34262b6e36b0de063
