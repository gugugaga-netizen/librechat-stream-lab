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
    jitter                    : 相对抖动比例（0.3 = 块间隔在 ±30% 内随机波动，平均速度不变）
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
    # NVIDIA NemoCurator Prompt Task & Complexity Classifier 量表（LLM 打分实现）
    "complexity": {
        "enabled": True,        # 每条 chat 请求自动计算复杂度并写入 CSV
        "model": "DeepSeek-V4.1-Flash",  # 用来执行量表打分的模型
        "timeout": 60,          # 打分请求超时（秒）
        "max_prompt_chars": 6000,  # 参与打分的用户提问最大长度（超出截断）
    },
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
    # ---- NVIDIA prompt-task-and-complexity-classifier 量表字段 ----
    "task_type",            # 任务类型（11 类之一）
    "complexity_overall",   # 总体复杂度（加权分，公式见 classify_complexity）
    "creativity",           # 创造力 0-1
    "reasoning",            # 推理 0-1
    "constraints",          # 约束 0-1
    "domain_knowledge",     # 领域知识 0-1
    "contextual_knowledge", # 情境知识 0-1
    "few_shots",            # 提示词内示例数量 0-n
    # ---- NVIDIA 原模型（翻译成英文后经 DeBERTa 分类器）量表字段 ----
    "nemo_task_type",            # 原模型任务类型
    "nemo_complexity_overall",   # 原模型总体复杂度
    "nemo_creativity",           # 原模型创造力 0-1
    "nemo_reasoning",            # 原模型推理 0-1
    "nemo_constraints",          # 原模型约束 0-1
    "nemo_domain_knowledge",     # 原模型领域知识 0-1
    "nemo_contextual_knowledge", # 原模型情境知识 0-1
    "nemo_few_shots",            # 原模型示例数量 0-5
]

COMPLEXITY_FIELDS = [
    "task_type", "complexity_overall", "creativity", "reasoning",
    "constraints", "domain_knowledge", "contextual_knowledge", "few_shots",
]

NEMO_FIELDS = [
    "nemo_task_type", "nemo_complexity_overall", "nemo_creativity", "nemo_reasoning",
    "nemo_constraints", "nemo_domain_knowledge", "nemo_contextual_knowledge", "nemo_few_shots",
]


def _ensure_csv_header():
    """确保 CSV 存在且表头与当前字段一致；旧表头自动升级（旧行补空列）。"""
    if not os.path.exists(LOG_CSV_PATH) or os.path.getsize(LOG_CSV_PATH) == 0:
        with open(LOG_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
        return
    with open(LOG_CSV_PATH, "r", newline="", encoding="utf-8-sig") as f:
        lines = [ln.rstrip("\r\n") for ln in f.readlines()]
    if not lines or lines[0] == ",".join(CSV_FIELDS):
        return
    # 表头不匹配（旧版本）：保留旧数据，行尾补空列对齐新字段数
    old_cols = len(lines[0].split(",")) if lines[0] else 0
    pad = max(0, len(CSV_FIELDS) - old_cols)
    with open(LOG_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for ln in lines[1:]:
            if ln.strip():
                f.write(ln + "," * pad + "\r\n")
    log(f"CSV 表头已升级: {old_cols} 列 -> {len(CSV_FIELDS)} 列（旧行保留并补空列）")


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


def extract_last_user_prompt(body: bytes) -> str:
    """从 chat/completions 请求体里提取最后一条用户消息文本（作为量表评分对象）。"""
    try:
        obj = json.loads(body.decode("utf-8"))
        messages = obj.get("messages") or []
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):  # 多模态结构
                    parts = [p.get("text", "") for p in content
                             if isinstance(p, dict) and isinstance(p.get("text"), str)]
                    return "\n".join(parts)
                return ""
        return ""
    except Exception:
        return ""


# ---------------------------------------------------------------
# NVIDIA NemoCurator Prompt Task & Complexity Classifier 量表
# （原版为英文 DeBERTa 模型；此处以 LLM 按同一量表打分，支持中文）
# 任务类型 11 类；复杂度 6 维；总复杂度 = 0.35*创造力 + 0.25*推理
#   + 0.15*约束 + 0.15*领域知识 + 0.05*情境知识 + 0.05*示例数
# ---------------------------------------------------------------
CLASSIFIER_PROMPT = """你是 NVIDIA NeMo Curator "Prompt Task and Complexity Classifier" 评价量表的评分器。请严格按照以下量表对给定的用户提示词（prompt）评分。

【任务类型】从以下 11 类中选 1 个（使用英文原名）：
- Open QA：答案基于一般知识/常识的开放式问题
- Closed QA：答案基于提示词内提供的文本或数据的问题
- Summarization：总结归纳
- Text Generation：文本创作/生成
- Code Generation：代码生成
- Chatbot：日常寒暄、闲聊、简单对话
- Classification：分类、判断、识别
- Rewrite：改写、润色、翻译、格式转换
- Brainstorming：头脑风暴、列举多种想法
- Extraction：从文本中抽取结构化信息
- Other：以上都不符合

【复杂度维度】每个维度 0-1 分（可有小数），按定义独立打分：
- creativity：回答该提示词所需的创造力水平（0=几乎不需创造，1=高度原创创作）
- reasoning：回答所需的逻辑推理与认知努力（0=直接检索式回答，1=多步严密推理）
- contextual_knowledge：需要提示词之外的背景信息程度（0=自含，1=需大量外部背景）
- domain_knowledge：需要特定领域专业知识的程度（0=常识即可，1=深度专业）
- constraints：提示词明确给出的约束/条件数量（0=无约束，1=约束繁多且严格）
- number_of_few_shots：提示词中给出的示例个数（非负整数，无示例为 0）

【打分要求】
- 客观、保守、可复现：同一提示词多次评分结果应一致。
- 只依据提示词本身，不臆测未知信息。
- 评分对象可能为中文或其他语言，量表语义不受语言影响。

【输出】只输出一个 JSON 对象，不要任何其他文字：
{"task_type":"<上述11类之一>","creativity":0.000,"reasoning":0.000,"constraints":0.000,"domain_knowledge":0.000,"contextual_knowledge":0.000,"number_of_few_shots":0}"""


TASK_TYPES = {
    "Open QA", "Closed QA", "Summarization", "Text Generation",
    "Code Generation", "Chatbot", "Classification", "Rewrite",
    "Brainstorming", "Extraction", "Other",
}


def classify_complexity(prompt_text: str, auth_header: str):
    """用 LLM 按 NVIDIA prompt-task-and-complexity 量表给提问打分。

    返回 dict（含 COMPLEXITY_FIELDS 全部字段），失败返回 {}。
    总体复杂度按 NVIDIA 官方权重公式计算。
    """
    cfg = CONFIG.get("complexity") or {}
    if not cfg.get("enabled") or not prompt_text.strip():
        return {}
    try:
        max_chars = int(cfg.get("max_prompt_chars", 6000))
        prompt = prompt_text[:max_chars]
        body = json.dumps({
            "model": cfg.get("model", "DeepSeek-V4.1-Flash"),
            "messages": [
                {"role": "system", "content": CLASSIFIER_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "temperature": 0,
            # 思维链模型会先消耗大量 token 思考，预算不足时正文为空
            "max_tokens": int(cfg.get("max_tokens", 1500)),
        }).encode("utf-8")
        upstream = CONFIG["upstream_url"].rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "*/*"}
        if auth_header:
            headers["Authorization"] = auth_header
        req = urllib.request.Request(upstream, data=body, headers=headers, method="POST")
        resp = urllib.request.urlopen(req, timeout=int(cfg.get("timeout", 60)), context=SSL_CTX)
        obj = json.loads(resp.read().decode("utf-8"))
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        # 优先正文；思维链模型的正文可能为空（预算耗尽），回退取思考内容
        text = msg.get("content") or msg.get("reasoning_content") or ""
        # 容错解析：截取第一个 {...} JSON 对象
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            log(f"复杂度打分失败: 响应中无 JSON ({text[:80]!r})")
            return {}
        data = json.loads(m.group(0))

        def _score(key):
            try:
                v = float(data.get(key, 0))
                return round(min(max(v, 0.0), 1.0), 3)
            except (TypeError, ValueError):
                return 0.0

        creativity = _score("creativity")
        reasoning = _score("reasoning")
        constraints = _score("constraints")
        domain_k = _score("domain_knowledge")
        contextual_k = _score("contextual_knowledge")
        try:
            few_shots = max(0, int(float(data.get("number_of_few_shots", 0))))
        except (TypeError, ValueError):
            few_shots = 0
        task_type = data.get("task_type")
        if task_type not in TASK_TYPES:
            task_type = "Other"
        # NVIDIA 官方加权公式
        overall = round(
            0.35 * creativity + 0.25 * reasoning + 0.15 * constraints
            + 0.15 * domain_k + 0.05 * contextual_k + 0.05 * few_shots, 3)
        log(f"复杂度打分完成: 任务={task_type} 总分={overall} "
            f"(创造力{creativity} 推理{reasoning} 约束{constraints} "
            f"领域{domain_k} 情境{contextual_k} 示例{few_shots})")
        return {
            "task_type": task_type,
            "complexity_overall": overall,
            "creativity": creativity,
            "reasoning": reasoning,
            "constraints": constraints,
            "domain_knowledge": domain_k,
            "contextual_knowledge": contextual_k,
            "few_shots": few_shots,
        }
    except Exception as e:
        log(f"复杂度打分异常: {e}")
        return {}


# ---------------------------------------------------------------
# 复杂度评定第 2 轨：NVIDIA 原模型（nvidia/prompt-task-and-complexity-classifier）
# 原模型只接受英文、纯文本：先把评定文本用 LLM 翻译成英文，
# 再调用 complexity-nemo 容器里的原模型推理服务。
# ---------------------------------------------------------------
TRANSLATE_PROMPT = ("Translate the following user prompt into English, preserving its full "
                    "meaning, tone and any embedded constraints. If it is already entirely in "
                    "English, return it unchanged. Output ONLY the translated text, with no "
                    "explanations, quotes or extra formatting.\n\n---\n\n")


def translate_to_english(text: str, auth_header: str) -> str:
    """把评定文本译成英文（供 NVIDIA 原模型使用）。失败返回空串。"""
    cfg = (CONFIG.get("complexity") or {}).get("nemo") or {}
    try:
        body = json.dumps({
            "model": cfg.get("translate_model", "DeepSeek-V4.1-Flash"),
            "messages": [{"role": "user", "content": TRANSLATE_PROMPT + text}],
            "stream": False,
            "temperature": 0,
            "max_tokens": int(cfg.get("translate_max_tokens", 3000)),
        }).encode("utf-8")
        upstream = CONFIG["upstream_url"].rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "*/*"}
        if auth_header:
            headers["Authorization"] = auth_header
        req = urllib.request.Request(upstream, data=body, headers=headers, method="POST")
        resp = urllib.request.urlopen(req, timeout=int(cfg.get("translate_timeout", 60)), context=SSL_CTX)
        obj = json.loads(resp.read().decode("utf-8"))
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        out = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        # 去掉模型可能自作主张加的引号包裹
        if len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'":
            out = out[1:-1].strip()
        return out
    except Exception as e:
        log(f"复杂度评定翻译失败: {e}")
        return ""


def classify_nemo(prompt_text: str, auth_header: str) -> dict:
    """调用 NVIDIA 原模型（经 complexity-nemo 容器）给提问打分。

    流程：截断 → LLM 翻译成英文 → POST /classify。
    返回 dict（NEMO_FIELDS 全部字段），失败/未启用返回 {}。
    """
    cfg = (CONFIG.get("complexity") or {}).get("nemo") or {}
    if not cfg.get("enabled") or not prompt_text.strip():
        return {}
    try:
        source = prompt_text[: int(cfg.get("max_source_chars", 6000))]
        english = translate_to_english(source, auth_header)
        if not english.strip():
            log("NEMO 原模型打分跳过: 翻译结果为空")
            return {}
        req = urllib.request.Request(
            (cfg.get("url", "http://complexity-nemo:8002")).rstrip("/") + "/classify",
            data=json.dumps({"text": english}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        resp = urllib.request.urlopen(req, timeout=int(cfg.get("timeout", 90)))
        obj = json.loads(resp.read().decode("utf-8"))
        out = {
            "nemo_task_type": obj.get("task_type", ""),
            "nemo_complexity_overall": obj.get("complexity_overall", ""),
            "nemo_creativity": obj.get("creativity", ""),
            "nemo_reasoning": obj.get("reasoning", ""),
            "nemo_constraints": obj.get("constraints", ""),
            "nemo_domain_knowledge": obj.get("domain_knowledge", ""),
            "nemo_contextual_knowledge": obj.get("contextual_knowledge", ""),
            "nemo_few_shots": obj.get("few_shots", ""),
        }
        log(f"NEMO 原模型打分完成: 任务={out['nemo_task_type']} 总分={out['nemo_complexity_overall']} "
            f"(创造力{out['nemo_creativity']} 推理{out['nemo_reasoning']} 约束{out['nemo_constraints']} "
            f"领域{out['nemo_domain_knowledge']} 情境{out['nemo_contextual_knowledge']} "
            f"示例{out['nemo_few_shots']})")
        return out
    except Exception as e:
        log(f"NEMO 原模型打分异常: {e}")
        return {}


def gather_complexity(body: bytes, auth_header: str) -> dict:
    """双轨复杂度评定：LLM 量表打分 + NVIDIA 原模型（翻译后）打分。

    评定对象 = 最后一条用户消息的全部文本（打字内容 + 请求体内联的文档文字；
    图片附件在请求里只有 URL，原模型无法评定）。
    两轨并行执行以缩短总耗时；任一轨失败留空，不影响另一轨与基础指标。
    """
    text = extract_last_user_prompt(body)
    llm_res, nemo_res = {}, {}
    if not text.strip():
        return {}

    def _run_llm():
        llm_res.update(classify_complexity(text, auth_header))

    def _run_nemo():
        nemo_res.update(classify_nemo(text, auth_header))

    t1 = threading.Thread(target=_run_llm)
    t2 = threading.Thread(target=_run_nemo)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    result = {}
    result.update(llm_res)
    result.update(nemo_res)
    return result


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
            # 记录失败的调用（含复杂度打分）
            if path.endswith("/chat/completions"):
                cx = gather_complexity(
                    body, self.headers.get("Authorization"))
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
                    **cx,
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
                    **gather_complexity(
                        body, self.headers.get("Authorization")),
                })
            self._send_headers_common(resp.status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # 流式：进入节流转发
        log(f"收到流式响应，开始节流（首字延迟 {CONFIG['first_token_delay']}s，"
            f"限速 {CONFIG['chars_per_second']}字/s，抖动 ±{CONFIG['jitter']*100:.0f}%间隔）")

        self.send_response(resp.status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        try:
            self._stream_throttled(resp, t_start, model_name, body, user_id)
        except (BrokenPipeError, ConnectionResetError):
            log("客户端断开连接（外层捕获）")
            self._record_stream_fallback(user_id, model_name, t_start, body, "aborted")
        except Exception as e:
            log(f"流式转发异常: {e}")
            self._record_stream_fallback(user_id, model_name, t_start, body, "exception")
        finally:
            resp.close()

    def _record_stream_fallback(self, user_id, model_name, t_start, body, status):
        """流式转发中途失败但内层未落行时的兜底记录，避免数据整行缺失。"""
        if getattr(self, "_stream_recorded", False):
            return
        self._stream_recorded = True
        first_token_latency = ""
        if getattr(self, "_first_emit_ts", None) is not None:
            first_token_latency = round(self._first_emit_ts - t_start, 3)
        written = getattr(self, "_written_chars", 0)
        record_call({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": user_id,
            "model": model_name,
            "streaming": "true",
            "first_token_latency": first_token_latency,
            "total_duration": round(time.time() - t_start, 3),
            "prompt_tokens": "",
            "completion_tokens": max(1, round(written * 0.6)) if written else "",
            "total_tokens": max(1, round(written * 0.6)) if written else "",
            "status": status,
            **gather_complexity(
                body, self.headers.get("Authorization")),
        })
        log(f"兜底调用记录已写入: 用户={user_id or '(未知)'} 模型={model_name} 状态={status}")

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
        aborted = False    # 受试者是否中途断开（刷新/放弃/关页）

        try:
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
        except (BrokenPipeError, ConnectionResetError):
            # 受试者中途断开：停止读写，按 aborted 落行，保住已采集的指标
            aborted = True
            log("客户端断开连接：本条调用按 status=aborted 记录")

        # 写入调用指标
        # 首字延迟 = 用户实际看到第一个字的时刻 - 请求到达时刻
        # （由 _emit_pending 在首次向客户端写出时记录到 self._first_emit_ts）
        t_end = time.time()
        first_token_latency = ""
        if getattr(self, "_first_emit_ts", None) is not None:
            first_token_latency = round(self._first_emit_ts - t_start, 3)

        # 兜底：流里没抓到 usage 时补查 prompt tokens（断开的请求不查，上游流已不可靠）
        if p_tok is None and body and not aborted:
            p_tok, c_tok, t_tok = self._fetch_usage_nonstream(body)
        # completion tokens 统一按实际写到客户端的字符数估算（中文约 0.6 token/字）；
        # 兜底请求 max_tokens=1 的 completion 恒为 1，不可信
        written = getattr(self, "_written_chars", 0) or emitted_chars
        if written:
            c_tok = max(1, round(written * 0.6))
            t_tok = (p_tok if p_tok is not None else 0) + c_tok

        self._stream_recorded = True  # 防止外层兜底重复落行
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
            "status": "aborted" if aborted else "ok",
            # NVIDIA 量表复杂度打分（在回复完成后进行，不影响受试者体验）
            **gather_complexity(
                body, self.headers.get("Authorization")),
        })
        log(f"调用记录已写入: 用户={user_id or '(未知)'} 模型={model_name} 流式=true "
            f"状态={'aborted(受试者中途断开)' if aborted else 'ok'} "
            f"首字延迟={first_token_latency}s 总耗时={round(t_end - t_start, 3)}s tokens=({p_tok}/{c_tok})")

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
            # 累计实际写到客户端的字符数（aborted 行的 token 估算用）
            self._written_chars = getattr(self, "_written_chars", 0) + len(c)

            # 限速 + 抖动
            # jitter 为相对抖动比例：块间隔在 ±jitter×基础间隔 内波动，
            # 平均速度仍精确等于 cps。（旧实现把 ±jitter 秒绝对值叠加在间隔上，
            # cps 较高时基础间隔远小于 jitter，实际速度被拖慢数倍，已修正）
            if cps > 0:
                per_char = 1.0 / cps
                # 按块长度计算该块应占用的时间
                base = per_char * max(1, len(c))
                if jitter > 0:
                    base *= 1.0 + random.uniform(-jitter, jitter)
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
    log(f"参数: 首字延迟={cfg['first_token_delay']}s | 限速={cfg['chars_per_second']}字/s | 抖动=±{cfg['jitter']*100:.0f}%间隔")
    log("按 Ctrl+C 退出")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("已停止")
        server.shutdown()


if __name__ == "__main__":
    main()
