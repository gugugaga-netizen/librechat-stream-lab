# LibreChat 流式输出实验

同一段回答，如果等两秒才出现第一个字，再以每秒约十五个字的节奏展开，读起来会有什么不同？这个实验用 Python 代理接收模型的流式响应，把返回的文本拆成小块，再按设定节奏交给 LibreChat。

```text
浏览器 → LibreChat（Docker Desktop）→ 本机 Python 代理 → 并行智算云 API
浏览器 ← LibreChat                 ← 延迟、拆块、限速 ← SSE 文本流
```

仓库提供代理源码、实验参数和 LibreChat 配置模板。已有实验使用过并行智算云的 `Kimi-K3.1-Pro`。其他模型能否使用取决于模型服务和账户权限。代理面向 OpenAI 兼容的 Chat Completions 文本流，节流对象为首个候选回答的 `delta.content` 字符串。

## 启动一次实验

以下步骤适用于 Windows、Docker Desktop、Git 和 Python 3。代理只用 Python 标准库。请先从本页的 **Code** 菜单复制仓库地址，用 Git 克隆本仓库，然后在克隆目录打开 PowerShell。

**1. 准备 LibreChat。** 已部署 LibreChat 的读者可使用现有部署，先比对模板，手动合并自定义端点与 Compose 配置，保留已有的密钥和配置。全新部署可在本仓库旁边建立独立目录：

```powershell
$lab = (Get-Location).Path
$deployment = Join-Path (Split-Path $lab -Parent) 'LibreChat'
git clone https://github.com/LibreChat-AI/LibreChat.git $deployment
git -C $deployment checkout --detach 4700c44eb77c142b4f9f8b87476924f22890eb39
Copy-Item (Join-Path $deployment '.env.example') (Join-Path $deployment '.env')
Copy-Item (Join-Path $lab 'librechat.yaml.example') (Join-Path $deployment 'librechat.yaml')
Copy-Item (Join-Path $lab 'docker-compose.override.yml.example') (Join-Path $deployment 'docker-compose.override.yml')
```

这组命令供新目录首次初始化使用。所列提交是原实验采用的 LibreChat 源码版本。上游 Compose 的部分镜像使用 `latest` 标签，重新拉取时实际运行的镜像版本可能变化。[对应的上游 Compose 文件](https://github.com/LibreChat-AI/LibreChat/blob/4700c44eb77c142b4f9f8b87476924f22890eb39/docker-compose.yml)

**2. 配置本地环境。** 在部署目录的 `.env` 中为 `MEILI_MASTER_KEY` 和 `ADMIN_PANEL_SESSION_SECRET` 分别填写一个随机值。可在自己的终端分别运行一次 `python -c "import secrets; print(secrets.token_hex(32))"` 生成。其余加密和会话密钥遵循上游模板说明。Windows Docker Desktop 原实验使用 `UID=0`、`GID=0`。请将实际凭据和实验日志保存在自己的机器上。

**3. 启动代理。** 在本仓库的 PowerShell 窗口运行以下命令，并保留窗口。程序从工作目录读取配置，并在同一目录写日志。

```powershell
Set-Location (Join-Path $lab 'stream-throttler')
python throttler.py
```

**4. 启动页面。** 打开 Docker Desktop。另开一个 PowerShell 窗口，在上面的 **LibreChat 部署目录** 运行：

```powershell
docker compose up -d
docker compose ps
```

在浏览器打开 LibreChat 并登录。在新对话顶部打开模型选择器，通过 **Paratera** 的密钥设置输入自己的 API 密钥，再选择账户可用的聊天模型。模板启用模型列表拉取，并将 `Kimi-K3.1-Pro` 列为默认项，实际可用性由服务方和账户权限决定。发送一句测试问题，例如“请用三句话介绍流式输出”。代理窗口应显示处理过程，结束后可在 `stream-throttler/call_log.csv` 检查记录。[打开本机 LibreChat](http://localhost:3080)

LibreChat 容器通过 `host.docker.internal:8001/v1` 访问代理，代理再把请求路径接到 `https://llmapi.paratera.com` 后面。模板已在 LibreChat 一侧包含 `/v1`，重复添加会产生错误路径。访问失败时，请先确认代理窗口仍在运行，并检查容器能否访问宿主机端口。代理默认只监听 `127.0.0.1`，容器访问这个宿主机服务的能力取决于 Docker 的网络环境。代理会转发模型密钥，只适合可信的本机实验环境。

## 调节输出节奏

编辑 [stream-throttler/config.json](stream-throttler/config.json)，在代理窗口按 Ctrl+C 停止后重新启动即可。保持 LibreChat 容器运行。

| 参数 | 示例值 | 影响 |
| --- | --- | --- |
| `first_token_delay` | `2.0` | 放行文本前附加的等待时间，单位为秒 |
| `chars_per_second` | `15` | 按字符数计算各块的基础等待时间。设为 0 停用限速和抖动 |
| `jitter` | `0.3` | 各块基础等待时间上叠加的均匀随机偏移，范围为 ±0.3 秒。最终等待时间最低为 0 |
| `chunk_mode` | `"char"` | `char` 按字符拆分，`word` 按非空白文本和尾随空白分组。连续中文可能整段构成一块 |
| `stream_timeout` | `300` | 与上游通信的超时时间，单位为秒 |

要观察限速的效果，可以先固定提示词和模型，将抖动设为 0，再比较 10 字符/秒与 30 字符/秒。这里的字符数与模型 token 数是两种计量单位。LibreChat 的文字淡入设置也会影响录屏看到的节奏，两组实验应保持同一设置。

## 怎样读调用记录

`call_log.csv` 记录模型名、时间戳、是否流式、耗时、token 用量及状态。目标速度、设定等待时间和抖动幅度记录在配置文件中。比较多组实验时，请另外保存每组使用的配置。

- **首段延迟。** 当前实现会积累连续的文本增量，遇到非文本事件或流结束时，再分块放行。每批文本放行前都会应用设定的等待。`first_token_latency` 从代理读到第一段文本计到首批文本发完，包含该批的等待和节流。要测“点发送到屏幕出现首字”，需另在浏览器侧计时。
- **总耗时。** 对流式调用，`total_duration` 以代理开始处理请求为起点，以代理向下游发完结束事件为终点。它包含代理节流耗时，未计入后续用量补查或浏览器渲染时间。
- **Token 用量。** 代理优先读取上游 `usage`。缺少用量时，原实验实现会再次提交同一模型和消息，限制新回答最多生成 1 个 token。服务商可能对这个额外请求计费。补查的输出和总 token 数属于第二个请求，不能据此还原第一次回答的输出量。代码会在 `finish_reason` 处提前结束读取，可能错过随后的用量事件。补查路径还省略了 `/v1`，只接受带此前缀的上游会返回错误。空字段表示没有取得对应数据。
- **状态。** `ok` 表示代理完成了相应的记录分支。遇到连接失败、断开或超时时，CSV 可能缺行，可结合代理终端核对。

## 更新仓库

日常修改在本仓库进行。从克隆目录启动代理，就能直接运行当前工作副本。若修改端点或 Compose 模板，将相应改动同步到 LibreChat 部署目录并重新执行 `docker compose up -d`。复制的模板与运行时文件是两份独立文件。

更新后，回到本仓库根目录检查差异，只暂存本次准备公开的文件。例如修改实验参数后：

```powershell
git status --short
git diff -- stream-throttler/config.json
git add -- stream-throttler/config.json
git diff --cached
git commit -m "调整流式输出实验参数"
git push
```

仓库用 `.gitignore` 指定可公开的文件清单。如需新增脚本或实验说明，请先核对内容，把新文件的相对路径加入清单，再一起提交。实际的 `.env`、调用日志、上传文件、数据库和聊天记录均保留在运行环境中。[LibreChat 上游项目](https://github.com/LibreChat-AI/LibreChat)
