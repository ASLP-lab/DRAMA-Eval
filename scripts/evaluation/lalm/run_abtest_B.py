#!/usr/bin/env python3
"""DRAMA-Eval B judge. Gemini via Google Cloud Vertex AI (Application Default Credentials)."""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

DIMS = ("B1_Instruction_Following", "B2_Prosody_Fluency", "B3_Local_Expressiveness")
PROMPT = Path(__file__).resolve().parent / "prompts" / "abtest_prompt_B.txt"
DEFAULT_MODEL = "gemini-3.8-flash"
CLOUD_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class VerdictError(ValueError):
    """结构不完整时整条记录失败，禁止用平局补齐。"""


def norm_utt(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError("Missing or invalid utterance ID")
    return str(value).strip().lstrip("0") or "0"


@lru_cache(maxsize=4)
def audio_index(folder):
    # 重名音频不能任意选取，否则同一条评测可能读到不同录音。
    result = {}
    for path in Path(folder).rglob("*"):
        if path.suffix.lower() in (".wav", ".mp3", ".flac") and path.is_file():
            key = norm_utt(path.stem)
            result[key] = path if key not in result else None
    return result


def get_audio_path(utt, search_dir):
    index = audio_index(str(search_dir))
    key = norm_utt(utt)
    if key in index and index[key] is None:
        raise ValueError(f"Ambiguous audio ID: {key}")
    return index.get(key)


def encode_audio(path):
    raw = path.read_bytes()
    if not raw:
        raise ValueError("Empty audio")
    return base64.b64encode(raw).decode("ascii")


def audio_format(encoded):
    if encoded.startswith("ZkxhQ"):
        return "flac"
    if encoded.startswith(("SUQz", "//", "/+")):
        return "mp3"
    return "wav"


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise VerdictError("Duplicate JSON field")
        obj[key] = value
    return obj


def parse_verdict(text):
    if not isinstance(text, str):
        raise VerdictError("No text from judge")
    # 仅剥离完整的 Markdown 代码块，避免从截断或混合的多段 JSON 猜判决。
    block = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text.strip(), re.I | re.S)
    try:
        obj = json.loads(block.group(1) if block else text.strip(), object_pairs_hook=unique_keys)
    except json.JSONDecodeError:
        raise VerdictError("Invalid judge JSON") from None
    if not isinstance(obj, dict):
        raise VerdictError("Expected a JSON object")
    return obj


def judge_winner(obj, dim):
    field = obj.get(dim) if isinstance(obj, dict) else None
    winner = field.get("winner") if isinstance(field, dict) else None
    if winner not in ("A", "B", "Tie"):
        raise VerdictError(f"Invalid or missing winner for {dim}")
    return winner


def combine(normal, swapped, dim):
    # 交换播放顺序后，B 才是生成音频。仅当两次都支持同一方时才记胜负。
    a = judge_winner(normal, dim)
    b = judge_winner(swapped, dim)
    first = {"A": "Model", "B": "GT", "Tie": "Tie"}[a]
    second = {"A": "GT", "B": "Model", "Tie": "Tie"}[b]
    final = first if first == second else "Tie"
    result = dict(final_winner=final, norm_winner=first, swap_winner=second,
                  raw_norm_winner=a, raw_swap_winner=b,
                  reasoning=normal[dim].get("comparison_reasoning", ""))
    if final == "Tie":
        if first == second:
            result["tie_reason"] = "both_tie"
        elif "Tie" in (first, second):
            result["tie_reason"] = "one_tie"
        else:
            result["tie_reason"] = "opposite_preferences"
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    # 禁止将携带音频和凭据的请求自动转发到其他地址。
    def redirect_request(self, *args, **kwargs):
        return None


def endpoint(project, location, model):
    """Only construct Google Vertex AI publisher-model URLs."""
    if not isinstance(project, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", project):
        raise ValueError("Set --project or GOOGLE_CLOUD_PROJECT to a valid Google Cloud project ID")
    if not re.fullmatch(r"[a-z][a-z0-9-]*", location):
        raise ValueError("Invalid Google Cloud location")
    if not re.fullmatch(r"gemini-[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
        raise ValueError("Expected a Gemini model ID, e.g. gemini-3.8-flash")
    host = "aiplatform.googleapis.com"
    if location in ("us", "eu"):
        host = f"aiplatform.{location}.rep.googleapis.com"
    elif location != "global":
        host = f"{location}-{host}"
    return (f"https://{host}/v1/projects/{project}/locations/{location}"
            f"/publishers/google/models/{model}:generateContent")


class VertexClient:
    """同一次运行共享 Google 凭据，仅在准备认证头时加锁，音频请求可以并行。"""

    def __init__(self, project, location, model):
        try:
            import google.auth
            from google.auth.exceptions import GoogleAuthError
            from google.auth.transport.requests import Request
        except ImportError:
            raise ValueError('Install the dependency: python -m pip install "google-auth[requests]>=2.29,<3"') from None

        try:
            self.credentials, detected = google.auth.default(scopes=[CLOUD_SCOPE])
        except GoogleAuthError:
            raise ValueError("Google ADC unavailable. Configure application default credentials.") from None
        self.url = endpoint(project or detected, location, model)
        self._auth_request = Request()
        self._lock = threading.Lock()
        # 批量提交之前验证凭据，避免把整批场景写成认证错误。
        self.headers()

    def headers(self):
        headers = {"Content-Type": "application/json"}
        try:
            with self._lock:
                self.credentials.before_request(self._auth_request, "POST", self.url, headers)
        except Exception:
            raise ValueError("Failed to refresh Google ADC. Check credentials and network access.") from None
        if not any(k.lower() == "authorization" and v.lower().startswith("bearer ")
                   for k, v in headers.items()):
            raise ValueError("Google ADC did not provide an OAuth access token")
        return headers


def call_api(enc_a, enc_b, ctx, prompt_t, client):
    def audio(data):
        mime = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}
        return {"inlineData": {"mimeType": mime[audio_format(data)], "data": data}}

    prompt = prompt_t + "\n<script_data>\n" + json.dumps(ctx, ensure_ascii=False) + "\n</script_data>"
    parts = [{"text": prompt}, audio(enc_a),
             {"text": "Above is Audio A. Below is Audio B:"}, audio(enc_b)]
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 8192},
    }
    request = urllib.request.Request(client.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=client.headers(), method="POST")
    with urllib.request.build_opener(NoRedirect).open(request, timeout=300) as response:
        data = json.load(response)
    try:
        candidate = data["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise VerdictError("Incomplete or blocked Vertex AI response")
        text = "".join(part.get("text", "") for part in candidate["content"]["parts"]
                       if not part.get("thought"))
    except (KeyError, IndexError, TypeError, AttributeError):
        raise VerdictError("Missing Vertex AI response content") from None
    return parse_verdict(text)


def request_side(args, prompt_t, enc_a, enc_b, ctx, side):
    # 只重试失败的方向，避免重复请求已通过校验的另一侧。
    attempts = getattr(args, "attempts", 1)
    for attempt in range(attempts):
        try:
            result = call_api(enc_a, enc_b, ctx, prompt_t, args.client)
            return validate(result, ctx)
        except urllib.error.HTTPError as exc:
            reason = f"HTTP {exc.code}"
            exc.close()
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise VerdictError(f"{side}: {reason}") from None
        except VerdictError as exc:
            reason = str(exc)
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            reason = type(exc).__name__
        if attempt + 1 < attempts:
            time.sleep(min(2 ** attempt, 8))
    raise VerdictError(f"{side}: {reason}")


def index_turns(turns, owner):
    if not isinstance(turns, list) or not turns:
        raise VerdictError(f"{owner}: missing or empty turns")
    indexed = {}
    for turn in turns:
        n = turn.get("turn_num") if isinstance(turn, dict) else None
        if isinstance(n, str) and re.fullmatch(r"[0-9]+", n):
            n = int(n)
        if type(n) is not int or n < 0:
            raise VerdictError(f"{owner}: missing or invalid turn_num")
        if n in indexed:
            raise VerdictError(f"{owner}: duplicate turn {n}")
        indexed[n] = turn
    return indexed


def validate(result, ctx):
    turns = result.get("utterance_evaluations") if isinstance(result, dict) else None
    got = index_turns(turns, "judge")
    expected = index_turns(ctx["content"], "script")
    if got.keys() != expected.keys():
        missing = sorted(expected.keys() - got.keys())
        extra = sorted(got.keys() - expected.keys())
        raise VerdictError(f"Turn mismatch: missing={missing}, extra={extra}")
    for n, turn in got.items():
        for dim in DIMS:
            try:
                judge_winner(turn, dim)
            except VerdictError as exc:
                raise VerdictError(f"turn {n}: {exc}") from None
    return got


def build_dual_ctx(row_asr, row_gt, is_swap, allow_gt_timestamps=False):
    script = index_turns(row_gt.get("content"), "script")
    aligned = row_asr.get("content")
    model = index_turns(aligned, "model") if aligned else {}
    if model.keys() - script.keys():
        raise ValueError("Unexpected model timestamp turn")
    ctx = {"context_background": row_gt.get("context_background", ""),
           "character": row_gt.get("character", {}), "content": []}
    for n, turn in script.items():
        gt_ts = turn.get("audio_assets")
        model_ts = model.get(n, {}).get("audio_assets")
        if not model_ts and allow_gt_timestamps:
            model_ts = gt_ts
        for source, ts in (("model", model_ts), ("GT", gt_ts)):
            if not isinstance(ts, dict) or not ts:
                raise ValueError(f"Missing {source} audio_assets at turn {n}")
        a, b = (gt_ts, model_ts) if is_swap else (model_ts, gt_ts)
        ctx["content"].append({"turn_num": n, "speaker_info": turn.get("speaker_info", {}),
                               "text": turn.get("text", ""), "context": turn.get("context", ""),
                               "Audio_A_timestamps_ms": a, "Audio_B_timestamps_ms": b})
    return ctx


def judge(args, prompt_t, enc_m, enc_g, row_gt, row_asr):
    fallback = getattr(args, "allow_gt_timestamps", False)
    ctx = build_dual_ctx(row_asr, row_gt, False, fallback)
    reverse = build_dual_ctx(row_asr, row_gt, True, fallback)
    normal = request_side(args, prompt_t, enc_m, enc_g, ctx, "normal")
    swap = request_side(args, prompt_t, enc_g, enc_m, reverse, "swapped")
    # 两侧均须覆盖剧本中每句台词，按剧本顺序写出；不能只取两侧交集。
    rows = []
    for turn in ctx["content"]:
        n = turn["turn_num"]
        row = {"turn_num": n}
        row.update({dim: combine(normal[n], swap[n], dim) for dim in DIMS})
        rows.append(row)
    return {"utterances": rows}


def evaluate(task, args, prompt_t, gt_data_dict):
    item, run_index = task
    row_asr = item if isinstance(item, dict) else {}
    utt = str(row_asr.get("utt", row_asr.get("id", "")) if isinstance(item, dict) else item)
    record = {"utt": utt, "run_index": run_index, "validation_version": 1}
    record.update(provider="vertex_ai", model=args.model_name, location=args.location)
    try:
        gt = gt_data_dict.get(norm_utt(utt))
        if not gt:
            raise ValueError("GT data missing")
        path_m = get_audio_path(utt, args.audio_dir_model)
        path_g = get_audio_path(utt, args.audio_dir_gt)
        if not path_m or not path_g:
            raise ValueError("Audio missing")
        result = judge(args, prompt_t, encode_audio(path_m), encode_audio(path_g), gt, row_asr)
        return dict(record, status="ok", result=result)
    except Exception as exc:
        # 同一场景有任何必需判决未通过校验时，不写入部分分数或 API 响应正文。
        msg = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        return dict(record, status="error", error=msg[:300])


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
                if not isinstance(row, dict):
                    raise ValueError
            except ValueError:
                raise ValueError(f"Invalid JSONL at {path}:{number}") from None
            yield row


def read_index(path):
    rows = {}
    for row in read_rows(path):
        key = norm_utt(row.get("utt", row.get("id")))
        if key in rows:
            raise ValueError(f"Duplicate utterance {key} in {path}")
        rows[key] = row
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def completed(path, run_index, model=None, location=None):
    done = set()
    if path.exists():
        for row in read_rows(path):
            if row.get("run_index", run_index) != run_index:
                raise ValueError("Use a separate output file for each run_index")
            if row.get("status") == "ok":
                if model and (row.get("provider"), row.get("model"), row.get("location")) != (
                    "vertex_ai", model, location
                ):
                    raise ValueError("Output contains results of a different or unknown origin. Use a new --output.")
                key = norm_utt(row.get("utt"))
                if key in done:
                    raise ValueError(f"Duplicate successful output for {key}")
                done.add(key)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if any(arg.split("=", 1)[0] in ("--api_key", "--api_url") for arg in sys.argv[1:]):
        parser.error("Use Google Cloud ADC and --project, not --api_key or --api_url.")
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--gt_jsonl", type=Path, required=True)
    parser.add_argument("--audio_dir_model", type=Path, required=True)
    parser.add_argument("--audio_dir_gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("../../../results/metrics/lalm/local_eval_results.jsonl"))
    parser.add_argument("--prompt", type=Path, default=PROMPT)
    parser.add_argument("--run_index", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--attempts", type=int, default=3, help="Attempts per audio order")
    parser.add_argument("--project", "--project_id", default=os.getenv("GOOGLE_CLOUD_PROJECT"),
                        help="Google Cloud project ID (defaults to GOOGLE_CLOUD_PROJECT, then ADC)")
    parser.add_argument("--location", default=os.getenv("GOOGLE_CLOUD_LOCATION") or "global")
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument("--allow_gt_timestamps", action="store_true",
                        help="Explicitly allow legacy GT timing fallback for unaligned model turns")
    args = parser.parse_args()
    if min(args.concurrency, args.attempts, args.run_index) < 1:
        parser.error("concurrency, attempts and run_index must be positive")
    prompt = args.prompt.read_text(encoding="utf-8-sig").strip()
    if not prompt:
        parser.error("Empty prompt")
    output = args.output.resolve()
    if output in {p.resolve() for p in (args.gt_jsonl, args.jsonl, args.prompt) if p}:
        parser.error("Output must not overwrite an input")
    gt = read_index(args.gt_jsonl)
    done = completed(output, args.run_index, args.model_name, args.location)
    source = read_index(args.jsonl)
    tasks = [(row, args.run_index) for key, row in source.items() if key not in done]
    if not tasks:
        print("No pending tasks", file=sys.stderr)
        return 0
    for folder in (args.audio_dir_model, args.audio_dir_gt):
        if not folder.is_dir():
            raise ValueError(f"Audio directory missing: {folder}")
        audio_index(str(folder))
    args.client = VertexClient(args.project, args.location, args.model_name)
    print(f"Vertex AI: {args.client.url}", file=sys.stderr)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 追加前修复合法末行缺失的换行符。损坏的 JSONL 已在读取时报告。
    need_newline = False
    if output.exists() and output.stat().st_size:
        with output.open("rb") as stream:
            stream.seek(-1, 2)
            need_newline = stream.read(1) != b"\n"
    failed = 0
    with output.open("a", encoding="utf-8") as dest, ThreadPoolExecutor(args.concurrency) as pool:
        if need_newline:
            dest.write("\n")
        jobs = [pool.submit(evaluate, task, args, prompt, gt) for task in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            record = job.result()
            dest.write(json.dumps(record, ensure_ascii=False) + "\n")
            dest.flush()
            failed += record["status"] != "ok"
            print(f"[{i}/{len(tasks)}] {record['utt']} {record['status']} {record.get('error', '')}",
                  file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        sys.exit(f"Input/output error: {exc}")
