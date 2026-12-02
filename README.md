# LibreChat 流式输出实验

同一段回答，如果等两秒才出现第一个字，再以每秒约十五个字的节奏展开，读起来会有什么不同？这个实验用 Python 代理接收模型的流式响应，把返回的文本拆成小块，再按设定节奏交给 LibreChat。

```text
浏览器 → LibreChat（Docker）→ stream-throttler 容器 → 并行智算云 API
浏览器 ← LibreChat          ← 延迟、拆块、限速     ← SSE 文本流
```

## SRT 预实验平台

当前仓库面向 SRT 预实验平台：一台服务器跑完整套 LibreChat + 流控代理，受试者使用后台创建的独立账号登录，所有调用按用户 ID 分别记入实验日志。

- **[部署说明（简明版）](./srt/部署说明-简明版.md)**：8 步完成搭建，日常操作速查。
- **[部署说明（详细版）](./srt/部署说明-详细版.md)**：原理、日志字段、实验设计建议、12 条踩坑实录。
- **[使用手册](./srt/使用手册.md)**：面向受试者与实验者的完整操作指引——建设成果、账号表（含 user_id 归因标识）、A/B 组参数切换、CSV/MongoDB 日志调取、故障处理。

## 仓库内容

| 文件 | 说明 |
| --- | --- |
| `stream-throttler/throttler.py` | 流控代理（纯标准库）。解析并节流 `delta.content` 与思维链模型的 `delta.reasoning_content`，按请求头 `X-LibreChat-User-ID` 归因，写 `call_log.csv` |
| `stream-throttler/config.json` | 节流参数：首字延迟、限速、抖动等；含 NVIDIA 复杂度量表双轨打分（LLM + 官方原模型）开关与模型配置 |
| `complexity-nemo/` | NVIDIA 原模型推理服务（CPU）：官方 DeBERTa 分类器独立运行，提问先翻译成英文再评定 |
| `librechat.yaml.example` | LibreChat 自定义端点模板。含 `{{LIBRECHAT_USER_ID}}` 请求头注入与模型列表 |
| `docker-compose.override.yml.example` | Compose 覆盖模板：注册 stream-throttler 容器、端口仅绑本机、清空代理环境变量 |

## 快速开始（概要）

在 LibreChat 部署目录放置上述模板与 `.env`（填 `PARATERA_API_KEY`，设 `ALLOW_REGISTRATION=false`），然后：

```powershell
docker compose up -d
echo Y | docker compose exec -T api node config/create-user.js 邮箱 姓名 用户名 密码
```

打开 http://localhost:3080 发送测试消息，回复应延迟约两秒出首字、按约 15 字/秒展开。日志见部署目录 `stream-throttler/call_log.csv`。

完整步骤、参数说明与故障排查见上方两份部署说明。已有实验使用过并行智算云的 `DeepSeek-V4.1-Flash` 与 `Kimi-K3.1-Pro`；模型能否使用取决于服务方和账户权限，以 `GET /v1/models` 返回为准（模型名区分大小写）。

[LibreChat 上游项目](https://github.com/LibreChat-AI/LibreChat)
