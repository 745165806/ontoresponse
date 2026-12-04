# 原文与 MOS 评分工具

Zhou 等使用 Yang 等的多骨干自然度预测方案。两篇原文已下载到 tools/。京都大学给出的 KyotoMOS 仓库地址在本次访问中返回 404；公开检索到的 KyotoMOS2 仓库说明称代码和模型待发布。未取得可确认的七个 MOS 子模型、相应融合器及七个真假检测器的完整发布权重。[MOS-FAD 论文](https://www.sap.ist.i.kyoto-u.ac.jp/lab/bib/intl/ZHO-ICASSP24.pdf) · [Yang 等论文](https://www.isca-archive.org/interspeech_2022/yang22o_interspeech.html) · [KyotoMOS 作者入口](https://repository.kulib.kyoto-u.ac.jp/items/fbb15399-0795-4df5-82db-7133856c6bf4?locale=en)

| 工具 | 落盘文件及实测状态 |
| --- | --- |
| NISQA-TTS | 上一轮已部署的模型。全量试验锁定此模型作为自然度条件。两个 GPU 进程分别用 8 条真实音频对照作者的 librosa 前向，单条最大绝对偏差为 0.00001050 MOS。 |
| LDNet，原文参考文献 29 | 已部署作者的 BVCC checkpoint model-27000.pt，严格匹配全部参数。CPU 上按 mean-listener 模式逐条运行了三条 ASVspoof2019 开发录音。[作者代码](https://github.com/unilight/LDNet) · [逐条输出](ldnet-verification.csv) |
| MOSNet，原文参考文献 27 | 已下载作者实现及 CNN、BLSTM、CNN-BLSTM 三个 HDF5 权重。已在 CPU 上用作者默认 CNN-BLSTM 对同三条开发录音实际推断。模型训练使用 VCC2018 听评数据。[作者代码及说明](https://github.com/lochenchou/MOSNet) · [逐条输出](mosnet-verification.csv) |
| Cooper SSL-MOS，原文参考文献 30 | 已下载作者代码和官方 fairseq 基础权重。作者的 BVCC 微调权重由 Zenodo 托管。本机访问文件链接和 API 均返回 HTTP 403，响应说明该网络的下载流量受限。仅有骨干无法运行这份 MOS 模型。[作者代码](https://github.com/nii-yamagishilab/mos-finetune-ssl) · [监督权重](https://zenodo.org/records/6785056) |

LDNet 及 MOSNet 的输出用于验证工具部署。锁定分数融合的条件变量始终为 NISQA-TTS。工具产生的数字是模型预测的自然度；检查三个文件可验证权重与前向能工作，无法估计与人工听评分数的相关性。

VoiceMOS 2022 main 公布了听评分数与官方划分。作者说明公开压缩包省略受再分发限制的 Blizzard 录音，并提供另行获取和预处理的脚本。当前环境访问 Zenodo 的 main 文件也返回 403。[官方数据记录](https://zenodo.org/records/10691660)
