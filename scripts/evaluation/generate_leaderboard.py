#!/usr/bin/env python3
"""Build the DRAMA-Eval leaderboard from local JSONL files. Python 3.10+, standard library."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR.parent / "data"
OUT_MD = BASE_DIR / "Leaderboard.md"
LANGS = ("en", "zh")
B_DIMS = ("B1_Instruction_Following", "B2_Prosody_Fluency", "B3_Local_Expressiveness")
C_DIMS = ("C1_Interaction_Naturalness", "C2_Global_Flow", "C3_Scene_Immersion")
ALL_DIMS = B_DIMS + C_DIMS
LABELS = ("B1 指令遵循", "B2 韵律流畅", "B3 局部表现力",
          "C1 交互自然度（多人）", "C2 全局流畅", "C3 场景沉浸")
POINTS = {"Model": 100, "Tie": 50, "GT": 0}


def norm_utt(value):
    """Match the scene IDs used by the two judges, including zero-padded IDs."""
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError("Missing or invalid utt")
    return str(value).strip().lstrip("0") or "0"


def turn_id(turn):
    n = turn.get("turn_num") if isinstance(turn, dict) else None
    if isinstance(n, str) and n.isascii() and n.isdigit():
        n = int(n)
    if type(n) is not int or n < 0:
        raise ValueError("Invalid turn_num")
    return n


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_object)
                if not isinstance(row, dict):
                    raise ValueError("Expected an object")
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from None
            yield number, row


def load_script(path):
    """C1 看实际发言角色，不能按 character 里的角色总数筛选。"""
    turns, multi, unknown = {}, set(), set()
    for line, row in records(path):
        key = norm_utt(row.get("utt", row.get("id")))
        content = row.get("content")
        if key in turns or not isinstance(content, list) or not content:
            raise ValueError(f"{path}:{line}: duplicate scene or empty content for {key}")
        turns[key] = {turn_id(t) for t in content}
        if len(turns[key]) != len(content):
            raise ValueError(f"{path}:{line}: duplicate script turn in {key}")
        names = set()
        missing = False
        for t in content:
            if "text" in t and not str(t["text"] or "").strip():
                continue
            info = t.get("speaker_info")
            name = info.get("speaker_name") if isinstance(info, dict) else None
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
            else:
                missing = True
        if len(names) >= 2:
            multi.add(key)
        elif missing or not names:
            unknown.add(key)
    if not turns:
        raise ValueError(f"No scenes in {path}")
    return turns, multi, unknown


def get_winner(value):
    """Validate an explicit final verdict. Never infer a tie from an absent field."""
    if not isinstance(value, dict):
        return None
    final = value.get("final_winner")
    if final not in ("Model", "Tie", "GT"):
        return None
    # 旧日志可能只有最终判决。存在正反序标签时，必须成对且与最终判决一致。
    norm, swap = value.get("norm_winner"), value.get("swap_winner")
    if "norm_winner" in value or "swap_winner" in value:
        if norm not in ("Model", "Tie", "GT") or swap not in ("Model", "Tie", "GT"):
            return None
        if final != (norm if norm == swap else "Tie"):
            return None
    if "raw_norm_winner" in value or "raw_swap_winner" in value:
        a, b = value.get("raw_norm_winner"), value.get("raw_swap_winner")
        if a not in ("A", "B", "Tie") or b not in ("A", "B", "Tie"):
            return None
        if norm != {"A": "Model", "B": "GT", "Tie": "Tie"}[a]:
            return None
        if swap != {"A": "GT", "B": "Model", "Tie": "Tie"}[b]:
            return None
    return final


def score_scene(result, key, dims, turns, multi, partial):
    if not isinstance(result, dict):
        raise ValueError("invalid_result")
    if dims[0].startswith("C"):
        units = {key: result}
        if key not in multi:
            # 单人场景只跳过 C1。即使旧日志误给胜负，也不能进入 C1 的分子或分母。
            dims = C_DIMS[1:]
    else:
        rows = result.get("utterances")
        if not isinstance(rows, list) or not rows:
            raise ValueError("empty_turns")
        units = {(key, turn_id(row)): row for row in rows}
        ids = {n for _, n in units}
        if len(ids) != len(rows) or not ids <= turns[key]:
            raise ValueError("duplicate_or_unknown_turn")
        if not partial and ids != turns[key]:
            raise ValueError("incomplete_turns")

    # 先校验整场再写入统计，避免半条记录已经被计分。
    output = {dim: {} for dim in dims}
    for unit, row in units.items():
        for dim in dims:
            winner = get_winner(row.get(dim))
            if winner is None:
                raise ValueError("invalid_" + dim[:2])
            output[dim][unit] = POINTS[winner]
    return output


def load_run(path, index, dims, script, partial):
    turns, multi, unknown = script
    scores = {dim: {} for dim in dims}
    seen, counts, examples = set(), Counter(), {}
    for line, row in records(path):
        if row.get("status") != "ok":
            counts["non_ok_rows"] += 1
            continue
        if str(row.get("run_index", index)) != str(index):
            raise ValueError(f"{path}:{line}: run_index does not match filename")
        key = norm_utt(row.get("utt", row.get("id")))
        if key not in turns:
            raise ValueError(f"{path}:{line}: unknown scene {key}. Check the language and script.")
        if key in seen:
            raise ValueError(f"{path}:{line}: multiple successful records for {key}")
        seen.add(key)
        try:
            scene = score_scene(row.get("result"), key, dims, turns, multi, partial)
        except ValueError as exc:
            reason = str(exc)
            counts[reason] += 1
            counts["excluded_scenes"] += 1
            examples.setdefault(reason, key)
            continue
        if C_DIMS[0] in dims and key not in multi:
            counts["c1_unknown" if key in unknown else "c1_single"] += 1
        if B_DIMS[1] in dims and len(scene[B_DIMS[1]]) < len(turns[key]):
            counts["partial_scenes_kept"] += 1
        for dim, points in scene.items():
            scores[dim].update(points)
    if examples:
        print(f"Warning: {path}: {counts['excluded_scenes']} excluded, examples {examples}",
              file=sys.stderr)
    return scores, {"counts": dict(counts), "examples": examples}


def summarize(runs, shared=None):
    """Average run scores equally. The sample SD is undefined for a single valid run."""
    per_run = {}
    for index, points in runs.items():
        counts = Counter(points[k] for k in shared) if shared is not None else Counter(points.values())
        n = sum(counts.values())
        per_run[index] = dict(n=n, wins=counts[100], ties=counts[50], losses=counts[0],
                              score=(100 * counts[100] + 50 * counts[50]) / n if n else None)
    values = [r["score"] for r in per_run.values() if r["n"]]
    return {"runs": per_run, "mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None, "r": len(values)}


def objective(path, status, field):
    values = []
    if path.is_file():
        for line, row in records(path):
            if row.get(status) != "ok" or row.get(field) is None:
                continue
            value = float(row[field])
            if not math.isfinite(value):
                raise ValueError(f"{path}:{line}: non-finite {field}")
            values.append(value)
    return {"n": len(values), "mean": statistics.mean(values) if values else None}


def collect(lang, results, data, lalm, *, common=False, no_b1=(), partial=False, models=None):
    wer = results / "objective" / "wer"
    sim = results / "objective" / "sim"
    inputs = set()
    for folder, filename in ((wer, "results.jsonl"), (sim, "main_sim.jsonl"),
                             (lalm / "local", "run_[123].jsonl"),
                             (lalm / "global", "run_[123].jsonl")):
        for path in sorted(folder.glob(f"*/{lang}/{filename}")):
            inputs.add(path.parents[1].name)
    if models and inputs:
        missing = set(models) - inputs
        if missing:
            raise ValueError(f"{lang}: missing results for {', '.join(sorted(missing))}")
        inputs = set(models)
    report = {"models": {}, "script": None}
    script = None
    raw = {dim: {} for dim in ALL_DIMS}
    for model in sorted(inputs):
        info = report["models"][model] = {
            "WER/CER": objective(wer / model / lang / "results.jsonl", "wer_status", "wer"),
            "Spk_Sim": objective(sim / model / lang / "main_sim.jsonl", "main_sim_status", "main_sim_mean"),
            "audit": {}, "metrics": {},
        }
        for level, dims in (("local", B_DIMS), ("global", C_DIMS)):
            if level == "local" and model in no_b1:
                dims = B_DIMS[1:]
            for index in (1, 2, 3):
                path = lalm / level / model / lang / f"run_{index}.jsonl"
                if not path.is_file():
                    continue
                if script is None:
                    script = load_script(data / lang / f"{lang}-data.jsonl")
                    report["script"] = dict(scenes=len(script[0]), multi=len(script[1]),
                                            unknown=len(script[2]), turns=sum(map(len, script[0].values())))
                    if script[2]:
                        print(f"Warning: {lang} has {len(script[2])} scenes with unknown speaker count",
                              file=sys.stderr)
                scores, audit = load_run(path, index, dims, script, partial)
                info["audit"][f"{level}/{index}"] = audit
                for dim, points in scores.items():
                    raw[dim].setdefault(model, {})[index] = points

    if common:
        for level, dim in (("local", B_DIMS[1]), ("global", C_DIMS[1])):
            missing = inputs - raw[dim].keys()
            if raw[dim] and missing:
                raise ValueError(f"{lang}/{level}: missing runs for {', '.join(sorted(missing))}. "
                                 "Select a complete group with --models.")
    # 交集按语言和计分单位分别建立。B 用 (utt, turn_num)，C 用 utt。
    for dim, systems in raw.items():
        scope = None
        if common and systems:
            # B1 仅在适用模型中展示，但与 B2、B3 共享同一批台词。
            source = raw[B_DIMS[1]] if dim in B_DIMS else systems
            for runs in source.values():
                for points in runs.values():
                    if scope is None:
                        scope = set(points)
                    else:
                        scope.intersection_update(points)
            if not scope:
                print(f"Warning: no common {lang} {dim[:2]} units", file=sys.stderr)
        for model, runs in systems.items():
            report["models"][model]["metrics"][dim] = summarize(runs, scope)
    return report


def format_score(metric):
    if not metric or not metric["r"]:
        return "—"
    mean = f"{metric['mean']:.1f}%"
    if metric["sd"] is None:
        return mean + " (R=1)"
    suffix = " (R=2)" if metric["r"] == 2 else ""
    return mean + f" ± {metric['sd']:.1f}%" + suffix


def render(report):
    mode = "跨模型、跨已有运行的共同样本" if report["common"] else "各模型每轮有效样本"
    text = ["# DRAMA-Eval Benchmark Leaderboard", "",
            f"主观指标使用{mode}。C1 只统计有至少两名不同角色发言的场景。C2、C3 保留单人场景。",
            "每轮得分为 100 ×（模型胜场数 + 0.5 × 平局数）/ 有效数。各轮等权，± 为样本标准差。"
            "默认 3 轮，R 表示实际可计分轮数。单轮不估计标准差。",
            "WER/CER 为原始比率。主观均分取该模型有分数的维度，缺项时参与平均的维度可能不同。", ""]
    if report["partial"]:
        text += ["此表保留历史记录中已返回的有效台词，缺失台词不计分。", ""]
    if report["no_b1"]:
        text += ["B1 不适用的模型为 " + "、".join(report["no_b1"]) + "。", ""]
    for lang, group in report["languages"].items():
        if not group["models"]:
            continue
        text += [f"## {'中文' if lang == 'zh' else 'English'}", ""]
        gt = group["script"]
        if gt:
            text += [f"剧本共 {gt['scenes']} 场，其中 {gt['multi']} 场有多人发言，"
                     f"{gt['unknown']} 场无法确认发言人数。", ""]
        headers = ["模型", "WER/CER ↓", "Spk-Sim ↑", *LABELS, "主观均分 ↑"]
        text += ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        rows, coverage = [], []
        for model, info in group["models"].items():
            label = model.replace("|", r"\|")
            metrics = info["metrics"]
            scores = [m["mean"] for m in metrics.values() if m["r"]]
            avg = statistics.mean(scores) if scores else None
            row = [label]
            for field in ("WER/CER", "Spk_Sim"):
                value = info[field]["mean"]
                row.append(f"{value:.4f}" if value is not None else "—")
            row += [format_score(metrics.get(dim)) for dim in ALL_DIMS]
            row.append(f"**{avg:.1f}%**" if avg is not None else "—")
            rows.append((-(avg if avg is not None else -1), label, "| " + " | ".join(row) + " |"))
            if metrics:
                counts = []
                for dim in ALL_DIMS:
                    runs = metrics.get(dim, {}).get("runs", {})
                    counts.append(" / ".join(str(runs[i]["n"]) if i in runs else "—" for i in (1, 2, 3)))
                coverage.append("| " + " | ".join([label, *counts]) + " |")
        text.extend(row for _, _, row in sorted(rows))
        if coverage:
            text += ["", "### 各轮分母", "", "按第 1、2、3 轮排列。B 按台词计数，C 按场景计数。"
                     "横线表示缺少该轮或不适用，0 表示该轮有文件但无有效样本。", "",
                     "| 模型 | B1 | B2 | B3 | C1 | C2 | C3 |", "|---|---|---|---|---|---|---|", *coverage]
        text.append("")
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RES_DIR, help="Root containing objective/ and lalm/")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root containing en/ and zh/ scripts")
    parser.add_argument("--lalm-dir", type=Path, help="Override the directory containing local/ and global/")
    parser.add_argument("--lang", choices=LANGS, help="Default: process both languages")
    parser.add_argument("--models", nargs="+", metavar="MODEL", help="Restrict the comparison to these model directories")
    parser.add_argument("--common", action="store_true", help="Intersect valid units across available runs and models")
    parser.add_argument("--no-b1", action="append", default=[], metavar="MODEL", help="Exclude a model from B1 (repeatable)")
    parser.add_argument("--allow-partial-b", action="store_true", help="Keep returned turns in incomplete legacy scenes")
    parser.add_argument("--output", type=Path, default=OUT_MD)
    parser.add_argument("--audit-json", type=Path, help="Write run-level counts, scores and exclusions")
    args = parser.parse_args()
    if args.audit_json and args.audit_json.resolve() == args.output.resolve():
        parser.error("Markdown and audit outputs must be different files")
    root = args.lalm_dir or args.results_dir / "lalm"
    languages = (args.lang,) if args.lang else LANGS
    report = {"common": args.common, "partial": args.allow_partial_b,
              "no_b1": sorted(set(args.no_b1)), "languages": {}}
    for lang in languages:
        report["languages"][lang] = collect(lang, args.results_dir, args.data_dir, root,
                                           common=args.common, no_b1=args.no_b1, partial=args.allow_partial_b,
                                           models=args.models)
    if not any(group["models"] for group in report["languages"].values()):
        parser.error("No results found. Check --results-dir, --lalm-dir and --lang.")
    markdown = render(report)
    for path in (args.output, args.audit_json):
        if path:
            if path.suffix.lower() == ".jsonl":
                parser.error("Output must not overwrite JSONL input files")
            path.parent.mkdir(parents=True, exist_ok=True)
    if args.audit_json:
        args.audit_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output.write_text(markdown, encoding="utf-8")
    print(f"Leaderboard written to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"Leaderboard error: {exc}")
