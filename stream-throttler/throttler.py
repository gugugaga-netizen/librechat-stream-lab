#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LibreChat 流式输出调速代理 (Stream Throttler) — 服务器部署版
================================================
作用：拦在 LibreChat 和上游模型 API 之间，对 SSE 流式输出做"节奏控制"，
用于研究/测试流式输出机制（首字延迟、整体限速、随机抖动）。

服务器部署版以容器方式运行（compose 服务名 stream-throttler）：
- 监听 0.0.0.0，供同一 compose 网络内的 LibreChat 容器访问
- 记录 X-LibreChat-User-ID 请求头（librechat.yaml headers 模板注入），
  用于区分不同受试者的调用记录

用法：
    python throttler.py

参数（在 config.json 里改）：
    listen_host / listen_port : 监听地址（容器内用 0.0.0.0）
    upstream_url              : 上游 OpenAI 兼容 API 地址（不带 /v1 后缀）
    first_token_delay         : 首字延迟（秒），收到第一个 token 后先憋住这么久再放
    chars_per_second          : 输出限速（字/秒），0 表示不限速
    jitter                    : 随机抖动（秒），在每块输出的间隔上叠加 ±jitter 的随机值
    chunk_mode                : "char" 按字符 / "word" 按词块 放行
    stream_timeout            : 上游流读取超时（秒）
"""

import csv
import json
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONFIG_PATH = "config.json"
LOG_CSV_PATH = "call_log.csv"
LOG_LOCK = threading.Lock()

DEFAULT_CONFIG = {
    "listen_host": "127.0.0.1",
    "listen_port": 8001,
    "upstream_url": "https://llmapi.paratera.com",
    "first_token_delay": 2.0,
    "chars_per_second": 15,
    "jitter": 0.3,
    "chunk_mode": "char",
    "stream_timeout": 300,
}


def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        merged = {**DEFAULT_CONFIG, **cfg}
        return merged
    except FileNotFoundError:
        return dict(DEFAULT_CONFIG)


CONFIG = load_config()

# 允许 SSL 自签名（一般上游是正规 HTTPS，不需要，但保留以防万一）
SSL_CTX = ssl.create_default_context()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------
# 调用指标记录（写入 call_log.csv）
# ---------------------------------------------------------------
CSV_FIELDS = [
    "timestamp",        # 时间戳
    "user_id",          # LibreChat 用户 ID（来自 X-LibreChat-User-ID 请求头，用于区分受试者）
    "model",            # 模型名
    "streaming",        # 是否流式输出
    "first_token_latency",  # 首字延迟（实测，秒）
    "total_duration",   # 总响应时间（秒）
    "prompt_tokens",    # 输入 token 数
    "completion_tokens",# 输出 token 数
    "total_tokens",     # 总 token 数
    "status",           # 结果状态
]


def _ensure_csv_header():
    """如果 CSV 文件不存在或为空，写入表头。"""
    if not os.path.exists(LOG_CSV_PATH) or os.path.getsize(LOG_CSV_PATH) == 0:
        with open(LOG_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()


def record_call(metrics: dict):
    """把一次调用指标追加写入 CSV（线程安全）。"""
    _ensure_csv_header()
    row = {k: metrics.get(k, "") for k in CSV_FIELDS}
    with LOG_LOCK:
        with open(LOG_CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow(row)


def extract_usage(obj: dict):
    """从 OpenAI 兼容响应对象里提取 token 数。返回 (prompt, completion, total)。"""
    usage = obj.get("usage") or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    # 部分实现可能用别的字段名
    if prompt is None:
        prompt = usage.get("input_tokens")
    if completion is None:
        completion = usage.get("output_tokens")
    if total is None:
        total = usage.get("total_tokens")
    return prompt, completion, total


def extract_model_from_body(body: bytes) -> str:
    """从请求体里解析模型名。"""
    try:
        obj = json.loads(body.decode("utf-8"))
        return obj.get("model", "")
    except Exception:
        return ""


# ---------------------------------------------------------------
# SSE 解析：从字节流里切出完整的事件行
# ---------------------------------------------------------------
class SSEParser:
    """增量解析 text/event-stream，按行 yield 出 (event, data) 行。"""

    def __init__(self):
        self.buffer = b""

    def feed(self, chunk: bytes):
        self.buffer += chunk
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            yield line


def extract_delta_text(data_line: str):
    """从 OpenAI 兼容 SSE 的 data 行里提取增量文本。

    返回 (kind, text)：kind ∈ {"content", "reasoning", ""}。
    兼容思维链模型（DeepSeek/Qwen 等）：正文在 delta.content，
    思考过程在 delta.reasoning_content / delta.reasoning。
    """
    line = data_line.strip()
    if not line.startswith("data:"):
        return "", ""
    payload = line[5:].strip()
    if payload in ("", "[DONE]"):
        return "", ""
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return "", ""
    # OpenAI 兼容流式结构：choices[0].delta.content
    choices = obj.get("choices") or []
    if not choices:
        return "", ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if isinstance(content, str) and content:
        return "content", content
    # 思维链模型：思考文本在 reasoning_content（或 reasoning）字段
    reasoning = delta.get("reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = delta.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        return "reasoning", reasoning
    return "", ""


def split_chunks(text: str, mode: str):
    """把一段文本按指定模式切成若干小块。"""
    if mode == "char":
        # 按字符切（每个字符一块，最平滑，但块数多）
        return list(text)
    elif mode == "word":
        # 按"词+后随空白"切，模拟按词输出
        return re.findall(r"\S+\s*", text)
    else:
        return [text]


# ---------------------------------------------------------------
# HTTP 处理器
# ---------------------------------------------------------------
class ThrottleHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # 关闭默认访问日志，用我们自己的

    def _send_headers_common(self, status=200, ctype="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")

    def do_OPTIONS(self):
        self._send_headers_common(204, "text/plain")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        # /v1/models 等只读请求，直接透传（非流式）
        self._proxy(self._read_body())

    def do_POST(self):
        body = self._read_body()
        self._proxy(body)

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            return self.rfile.read(length)
        return b""

    def _proxy(self, body: bytes):
        path = self.path
        upstream = CONFIG["upstream_url"].rstrip("/") + path

        # 记录调用开始时间、模型名和用户身份
        t_start = time.time()
        model_name = extract_model_from_body(body) if body else ""
        # X-LibreChat-User-ID 由 LibreChat 按已登录用户注入（librechat.yaml headers 模板）
        user_id = self.headers.get("X-LibreChat-User-ID", "")

        # 对 chat/completions 请求，注入 stream_options 让上游返回 usage（token 统计）
        if path.endswith("/chat/completions") and body:
            try:
                req_obj = json.loads(body.decode("utf-8"))
                # 如果原本就请求流式，强制带上 include_usage（覆盖已有值，确保生效）
                if req_obj.get("stream"):
                    req_obj["stream_options"] = {"include_usage": True}
                    body = json.dumps(req_obj).encode("utf-8")
                    log(f"已注入 stream_options.include_usage=true (stream={req_obj.get('stream')})")
                else:
                    log(f"非流式请求 (stream={req_obj.get('stream')})")
            except Exception:
                pass

        # 透传请求头（只保留必要的）
        req_headers = {}
        for key in ("Authorization", "Content-Type", "Accept", "User-Agent"):
            v = self.headers.get(key)
            if v:
                req_headers[key] = v
        req_headers.setdefault("Accept", "*/*")

        req = urllib.request.Request(upstream, data=body, headers=req_headers, method=self.command)

        try:
            resp = urllib.request.urlopen(req, timeout=CONFIG["stream_timeout"], context=SSL_CTX)
        except urllib.error.HTTPError as e:
            err_body = e.read()
            log(f"上游返回错误 {e.code}: {err_body[:200]}")
            # 记录失败的调用
            if path.endswith("/chat/completions"):
                record_call({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "user_id": user_id,
                    "model": model_name,
                    "streaming": "",
                    "first_token_latency": "",
                    "total_duration": round(time.time() - t_start, 3),
                    "prompt_tokens": "",
                    "completion_tokens": "",
                    "total_tokens": "",
                    "status": f"error_{e.code}",
                })
            self._send_headers_common(e.code)
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
            return
        except Exception as e:
            log(f"连接上游失败: {e}")
            self._send_headers_common(502)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        ctype = resp.headers.get("Content-Type", "")

        # 非流式：直接透传 + 采集 token
        if "text/event-stream" not in ctype:
            data = resp.read()
            # 解析非流式响应里的 usage
            p_tok = c_tok = t_tok = ""
            if path.endswith("/chat/completions"):
                try:
                    resp_obj = json.loads(data.decode("utf-8"))
                    p_tok, c_tok, t_tok = extract_usage(resp_obj)
                except Exception:
                    pass
                record_call({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "user_id": user_id,
                    "model": model_name,
                    "streaming": "false",
                    "first_token_latency": "",
                    "total_duration": round(time.time() - t_start, 3),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                    "status": "ok",
                })
            self._send_headers_common(resp.status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # 流式：进入节流转发
        log(f"收到流式响应，开始节流（首字延迟 {CONFIG['first_token_delay']}s，"
            f"限速 {CONFIG['chars_per_second']}字/s，抖动 ±{CONFIG['jitter']}s）")

        self.send_response(resp.status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        try:
            self._stream_throttled(resp, t_start, model_name, body, user_id)
        except (BrokenPipeError, ConnectionResetError):
            log("客户端断开连接")
        except Exception as e:
            log(f"流式转发异常: {e}")
        finally:
            resp.close()

    def _stream_throttled(self, resp, t_start, model_name, body=b"", user_id=""):
        parser = SSEParser()
        first_token_delay = CONFIG["first_token_delay"]
        chars_per_second = CONFIG["chars_per_second"]
        jitter = CONFIG["jitter"]
        chunk_mode = CONFIG["chunk_mode"]

        # 指标采集
        first_token_at = None     # 上游发出第一个 token 的时间
        emitted_chars = 0         # 实际流出客户端的字符总数（正文+思维链）
        p_tok = c_tok = t_tok = None
        done = False              # 是否已收到 [DONE] 或 finish_reason

        # 逐字节读上游，攒成一个 SSE 事件行再处理
        pending_text = []  # 待放行的 [(kind, text), ...]

        while True:
            chunk = resp.read(64)
            if not chunk:
                # 上游关闭了连接
                break

            for raw_line in parser.feed(chunk):
                try:
                    line = raw_line.decode("utf-8", errors="replace")
                except Exception:
                    continue

                stripped = line.strip()
                # 空行：一个 SSE 事件的分隔，直接跳过（事件已经在 data 行处理了）
                if stripped == "":
                    continue

                # 检测 [DONE] 结束标记
                if stripped.startswith("data:"):
                    payload = stripped[5:].strip()
                    if payload == "[DONE]":
                        done = True
                        break
                    # 解析 usage（通常在最后一个带 usage 的 data 事件里）
                    if payload:
                        try:
                            obj = json.loads(payload)
                            pu, cu, tu = extract_usage(obj)
                            if pu is not None:
                                p_tok, c_tok, t_tok = pu, cu, tu
                            # 检测 finish_reason 作为结束信号（部分上游不发 [DONE]）
                            choices = obj.get("choices") or []
                            if choices:
                                fr = choices[0].get("finish_reason")
                                if fr:
                                    done = True
                        except Exception:
                            pass

                delta_kind, delta_text = extract_delta_text(line)

                # 记录上游第一个 token 到达时间
                if delta_text and first_token_at is None:
                    first_token_at = time.time()

                # 携带内容：累积，等待后续统一节流放行
                if delta_text:
                    emitted_chars += len(delta_text)
                    # 思维链与正文分属不同字段，切换时先 flush，避免混流
                    if pending_text and pending_text[0][0] != delta_kind:
                        self._emit_pending(pending_text, chars_per_second,
                                           jitter, chunk_mode)
                        pending_text = []
                    pending_text.append((delta_kind, delta_text))
                else:
                    # 无内容行（role 等）：先 flush 累积文本，再放行本行
                    if pending_text:
                        self._emit_pending(pending_text, chars_per_second,
                                           jitter, chunk_mode)
                        pending_text = []
                    self.wfile.write((line + "\n\n").encode("utf-8"))
                    self.wfile.flush()

            # 收到结束信号，退出读取循环
            if done:
                break

        # flush 剩余累积文本
        if pending_text:
            self._emit_pending(pending_text, chars_per_second, jitter, chunk_mode)

        # 发送结束标记
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

        # 写入调用指标
        # 首字延迟 = 用户实际看到第一个字的时刻 - 请求到达时刻
        # （由 _emit_pending 在首次向客户端写出时记录到 self._first_emit_ts）
        t_end = time.time()
        first_token_latency = ""
        if getattr(self, "_first_emit_ts", None) is not None:
            first_token_latency = round(self._first_emit_ts - t_start, 3)

        # 兜底：如果流式响应里没抓到 usage，发一个非流式请求查询 token 数
        if p_tok is None and body:
            p_tok, c_tok, t_tok = self._fetch_usage_nonstream(body)
            # 兜底请求 max_tokens=1 时 completion 恒为 1，不真实；
            # 用实际流出的字符数估算 completion tokens（中文约 0.6 token/字）
            if c_tok is not None:
                c_tok = max(1, round(emitted_chars * 0.6))
                t_tok = (p_tok if p_tok is not None else 0) + c_tok

        record_call({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": user_id,
            "model": model_name,
            "streaming": "true",
            "first_token_latency": first_token_latency,
            "total_duration": round(t_end - t_start, 3),
            "prompt_tokens": p_tok if p_tok is not None else "",
            "completion_tokens": c_tok if c_tok is not None else "",
            "total_tokens": t_tok if t_tok is not None else "",
            "status": "ok",
        })
        log(f"调用记录已写入: 用户={user_id or '(未知)'} 模型={model_name} 流式=true 首字延迟={first_token_latency}s "
            f"总耗时={round(t_end - t_start, 3)}s tokens=({p_tok}/{c_tok})")

    def _fetch_usage_nonstream(self, body: bytes):
        """流式响应没返回 usage 时，补发一个非流式请求（max_tokens=1）查询 token 数。

        返回 (prompt_tokens, completion_tokens, total_tokens)，失败返回 (None, None, None)。
        """
        try:
            req_obj = json.loads(body.decode("utf-8"))
            # 复用原请求的 model/messages，但改成非流式 + 最小输出
            query_obj = {
                "model": req_obj.get("model"),
                "messages": req_obj.get("messages", []),
                "stream": False,
                "max_tokens": 1,
            }
            query_body = json.dumps(query_obj).encode("utf-8")

            upstream = CONFIG["upstream_url"].rstrip("/") + "/chat/completions"
            # 复用 Authorization 头
            auth = self.headers.get("Authorization")
            req_headers = {"Content-Type": "application/json", "Accept": "*/*"}
            if auth:
                req_headers["Authorization"] = auth

            req = urllib.request.Request(upstream, data=query_body, headers=req_headers, method="POST")
            resp = urllib.request.urlopen(req, timeout=30, context=SSL_CTX)
            data = resp.read()
            obj = json.loads(data.decode("utf-8"))
            p, c, t = extract_usage(obj)
            if p is not None:
                log(f"兜底查询 usage 成功: ({p}/{c}/{t})")
            return p, c, t
        except Exception as e:
            log(f"兜底查询 usage 失败: {e}")
            return None, None, None

    def _emit_pending(self, items, cps, jitter, mode):
        """把累积的文本 [(kind, text), ...]，按限速+抖动逐块放行。

        kind 决定重组 SSE 时写入的字段：content（正文）/ reasoning_content（思维链）。
        首次向客户端写出时记录 self._first_emit_ts，用于计算实测首字延迟。
        """
        if not items:
            return
        kind = items[0][0]
        full = "".join(t for _, t in items)
        chunks = split_chunks(full, mode)
        first = True
        # reasoning_content 对应 delta 字段名；content 保持原字段
        delta_field = "reasoning_content" if kind == "reasoning" else "content"

        for c in chunks:
            # 首字延迟：第一个字符/块放行前，额外等待
            if first:
                delay = CONFIG["first_token_delay"]
                if delay > 0:
                    time.sleep(delay)
                first = False

            # 构造一个 SSE data 事件（按文本类型保留原字段结构）
            payload = json.dumps({
                "choices": [{"delta": {delta_field: c}, "index": 0, "finish_reason": None}]
            }, ensure_ascii=False)
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()
            # 实测首字延迟：记录第一个块真正写到客户端的时刻
            if getattr(self, "_first_emit_ts", None) is None:
                self._first_emit_ts = time.time()

            # 限速 + 抖动
            if cps > 0:
                per_char = 1.0 / cps
                # 按块长度计算该块应占用的时间
                base = per_char * max(1, len(c))
                if jitter > 0:
                    base += random.uniform(-jitter, jitter)
                base = max(0.0, base)
                if base > 0:
                    time.sleep(base)


def main():
    cfg = load_config()
    global CONFIG
    CONFIG = cfg

    host = cfg["listen_host"]
    port = cfg["listen_port"]

    server = ThreadingHTTPServer((host, port), ThrottleHandler)
    log(f"流控代理已启动: http://{host}:{port}")
    log(f"上游: {cfg['upstream_url']}")
    log(f"参数: 首字延迟={cfg['first_token_delay']}s | 限速={cfg['chars_per_second']}字/s | 抖动=±{cfg['jitter']}s")
    log("按 Ctrl+C 退出")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("已停止")
        server.shutdown()


if __name__ == "__main__":
    main()
