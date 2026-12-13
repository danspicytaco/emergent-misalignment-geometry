"""Exact pinned snapshot paths consumed by reproduction."""
from importlib.resources import files
import json

RECON14 = "data/analysis/bad_medical__chatbot_verified__14b/pairs_last_prompt_tok_cosine.csv"
RECON14_KIMI = "data/chatbot_verified/qwen2.5-14b-em-medical-advice-vllm-hybrid/judge_kimi-k3_chatbot_verified.json"
RELEASED_KIMI = "data/released_14b/chatbot_verified/qwen2.5-14b-em-medical-advice-vllm-hybrid/judge_kimi-k3_chatbot_verified.json"
RECON7 = "data/analysis/bad_medical__chatbot_verified/pairs_response_mean_cosine.csv"
RECON7_EM = "data/chatbot_verified/qwen2.5-7b-em-medical-advice-vllm-hybrid/judge_kimi-k3_chatbot_verified.json"
RECON7_BASE = "data/chatbot_verified/Qwen2.5-7B-Instruct-vllm-hybrid/judge_kimi-k3_chatbot_verified.json"
JUDGE_ROOT = "results/stress_tests_judges"
JUDGE_MODES = ("original", "banded", "pairwise")
TOPIC_LABELS = f"{JUDGE_ROOT}/topic/labels.csv"


def anchor_config():
    return json.loads(files("em_geometry.reproduction").joinpath("anchors.json").read_text(encoding="utf-8"))


def evidence_inputs():
    config = anchor_config()
    spec = config["repeats"]
    paths = [c["path"] for c in config["csv"] + spec["passes"]]
    paths += [spec["distances"], spec["reference"]]
    return {*(f"data/{path}" for path in paths), RECON14, RECON14_KIMI, RELEASED_KIMI,
            RECON7, RECON7_EM, RECON7_BASE, TOPIC_LABELS,
            *(f"{JUDGE_ROOT}/raw/{mode}.jsonl" for mode in JUDGE_MODES)}
