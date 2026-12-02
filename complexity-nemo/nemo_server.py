# -*- coding: utf-8 -*-
"""NVIDIA prompt-task-and-complexity-classifier 原模型推理服务（CPU 独立运行）。

忠实复刻 NeMo Curator 官方推理逻辑（nemo_curator/stages/text/classifiers/
prompt_task_complexity.py），去掉 GPU/分布式依赖，可在无 NVIDIA 显卡的机器上运行。

- 首次启动自动从 HF_ENDPOINT（默认 hf-mirror，国内可达）下载：
  microsoft/DeBERTa-v3-base（骨架，约 740MB）
  + nvidia/prompt-task-and-complexity-classifier（735MB），缓存到 /work/hf-cache
- 接口：POST /classify {"text": "<英文提示>"} → 量表分数
        GET /health → {"ok": true}

输出字段（与 call_log.csv 的 nemo_* 列对应）：
  task_type, complexity_overall, creativity, reasoning, constraints,
  domain_knowledge, contextual_knowledge, few_shots, task_type_prob
"""
import json
import threading

import numpy as np
import torch
from huggingface_hub import PyTorchModelHubMixin
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from torch import nn
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "nvidia/prompt-task-and-complexity-classifier"
LISTEN_PORT = 8002
MAX_LEN = 512  # DeBERTa 默认上下文

# 与官方实现保持一致的字段顺序
OUTPUT_FIELDS = [
    "prompt_complexity_score",
    "task_type_1",
    "task_type_2",
    "task_type_prob",
    "creativity_scope",
    "reasoning",
    "contextual_knowledge",
    "number_of_few_shots",
    "domain_knowledge",
    "no_label_reason",
    "constraint_ct",
]

# ---------------- 以下类定义忠实复制自 NeMo Curator 官方源码 ----------------


class MeanPooling(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)

        sum_mask = input_mask_expanded.sum(1)
        sum_mask = torch.clamp(sum_mask, min=1e-9)

        return sum_embeddings / sum_mask


class MulticlassHead(nn.Module):
    def __init__(self, input_size: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_size, num_classes)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CustomDeberta(nn.Module, PyTorchModelHubMixin):
    def __init__(self, config: dict):
        super().__init__()

        self.backbone = AutoModel.from_pretrained(config["base_model"])
        self.target_sizes = config["target_sizes"].values()

        self.task_type_map = config["task_type_map"]
        self.weights_map = config["weights_map"]
        self.divisor_map = config["divisor_map"]

        self.heads = [MulticlassHead(self.backbone.config.hidden_size, sz) for sz in self.target_sizes]

        for i, head in enumerate(self.heads):
            self.add_module(f"head_{i}", head)

        self.pool = MeanPooling()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def compute_results(self, preds: torch.Tensor, target: str, decimal: int = 4):
        if target == "task_type":
            top2_indices = torch.topk(preds, k=2, dim=1).indices
            softmax_probs = torch.softmax(preds, dim=1)
            top2_probs = softmax_probs.gather(1, top2_indices)
            top2 = top2_indices.detach().cpu().tolist()
            top2_prob = top2_probs.detach().cpu().tolist()

            top2_strings = [[self.task_type_map[str(idx)] for idx in sample] for sample in top2]
            top2_prob_rounded = [[round(value, 3) for value in sublist] for sublist in top2_prob]

            for counter, sublist in enumerate(top2_prob_rounded):
                if sublist[1] < 0.1:
                    top2_strings[counter][1] = "NA"

            task_type_1 = [sublist[0] for sublist in top2_strings]
            task_type_2 = [sublist[1] for sublist in top2_strings]
            task_type_prob = [sublist[0] for sublist in top2_prob_rounded]

            return (task_type_1, task_type_2, task_type_prob)

        else:
            preds = torch.softmax(preds, dim=1)

            weights = np.array(self.weights_map[target])
            weighted_sum = np.sum(np.array(preds.detach().cpu()) * weights, axis=1)
            scores = weighted_sum / self.divisor_map[target]

            scores = [round(value, decimal) for value in scores]
            if target == OUTPUT_FIELDS[7]:
                scores = [x if x >= 0.05 else 0 for x in scores]
            return scores

    def process_logits(self, logits: list) -> dict:
        result = {}

        task_type_logits = logits[0]
        task_type_results = self.compute_results(task_type_logits, target="task_type")
        result[OUTPUT_FIELDS[1]] = task_type_results[0]
        result[OUTPUT_FIELDS[2]] = task_type_results[1]
        result[OUTPUT_FIELDS[3]] = task_type_results[2]

        for i in range(1, 8):
            target = OUTPUT_FIELDS[i + 3]
            result[target] = self.compute_results(logits[i], target=target)

        # 官方总体复杂度加权公式
        result[OUTPUT_FIELDS[0]] = [
            round(
                0.35 * creativity
                + 0.25 * reasoning
                + 0.15 * constraint
                + 0.15 * domain_knowledge
                + 0.05 * contextual_knowledge
                + 0.05 * few_shots,
                5,
            )
            for creativity, reasoning, constraint, domain_knowledge, contextual_knowledge, few_shots in zip(
                result[OUTPUT_FIELDS[4]],
                result[OUTPUT_FIELDS[5]],
                result[OUTPUT_FIELDS[10]],
                result[OUTPUT_FIELDS[8]],
                result[OUTPUT_FIELDS[6]],
                result[OUTPUT_FIELDS[7]],
            )
        ]
        return result

    @torch.no_grad()
    def _forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        last_hidden_state = outputs.last_hidden_state
        mean_pooled_representation = self.pool(last_hidden_state, attention_mask)

        logits = [self.heads[k](mean_pooled_representation) for k in range(len(self.target_sizes))]

        return self.process_logits(logits)


# ---------------- 应用层 ----------------


def load_app():
    print("加载 tokenizer ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print("加载模型（首次运行需下载约 1.5GB，走 HF 镜像）...", flush=True)
    model = CustomDeberta.from_pretrained(MODEL_ID)
    model.eval()
    torch.set_num_threads(4)
    print("模型就绪", flush=True)
    return tokenizer, model


TOKENIZER, MODEL = load_app()
INFER_LOCK = threading.Lock()


def classify_text(text: str) -> dict:
    enc = TOKENIZER(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with INFER_LOCK:
        res = MODEL._forward(enc["input_ids"], enc["attention_mask"])
    return {
        "task_type": res["task_type_1"][0],
        "task_type_2": res["task_type_2"][0],
        "task_type_prob": res["task_type_prob"][0],
        "complexity_overall": res["prompt_complexity_score"][0],
        "creativity": res["creativity_scope"][0],
        "reasoning": res["reasoning"][0],
        "constraints": res["constraint_ct"][0],
        "domain_knowledge": res["domain_knowledge"][0],
        "contextual_knowledge": res["contextual_knowledge"][0],
        "few_shots": res["number_of_few_shots"][0],
    }


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"ok": True, "model": MODEL_ID})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/classify":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            obj = json.loads(self.rfile.read(length).decode("utf-8"))
            text = obj.get("text", "")
            if not text.strip():
                self._json(400, {"error": "empty text"})
                return
            self._json(200, classify_text(text))
        except Exception as e:
            self._json(500, {"error": str(e)})

    def log_message(self, fmt, *args):
        print("[nemo] " + fmt % args, flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), Handler)
    print(f"复杂度原模型服务已启动: http://0.0.0.0:{LISTEN_PORT}", flush=True)
    server.serve_forever()
