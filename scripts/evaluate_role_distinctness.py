#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


ROLE_MARKERS = {
    "黛玉": ["冷笑", "嗤", "泪", "眼圈", "帕", "心里", "病", "怨", "薄命", "伤心", "恼", "你们"],
    "宝玉": ["忙", "笑", "赔", "姐姐", "妹妹", "我不过", "原是", "急", "痴", "玉", "饶"],
    "宝钗": ["笑道", "不妨", "倒不如", "理", "劝", "稳", "规矩", "老太太", "该", "仔细", "体面"],
    "凤姐": ["笑道", "吩咐", "管", "账", "银子", "丫头", "糊涂", "罚", "快", "奶奶", "掌嘴"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate role distinctness from role_compare.jsonl.")
    parser.add_argument("jsonl", type=Path, help="Path to role_compare.jsonl.")
    parser.add_argument("--show-examples", type=int, default=3, help="Number of scenes to print.")
    parser.add_argument("--out", type=Path, default=None, help="Optional markdown report path.")
    args = parser.parse_args()

    rows = load_jsonl(args.jsonl)
    if not rows:
        raise SystemExit(f"empty jsonl: {args.jsonl}")

    report = build_report(rows, args.jsonl, args.show_examples)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"\nWrote report: {args.out}")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_report(rows: list[dict], path: Path, show_examples: int) -> str:
    by_scene: dict[int, dict[str, dict]] = defaultdict(dict)
    roles = []
    for row in rows:
        role = row["role"]
        roles.append(role)
        by_scene[int(row["scene_index"])][role] = row

    role_order = sorted(set(roles), key=roles.index)
    pair_stats = collect_pair_stats(by_scene)
    length_stats = collect_length_stats(rows)
    marker_stats = collect_marker_stats(rows)
    duplicate_scenes = [scene for scene, scene_rows in by_scene.items() if has_duplicate_predictions(scene_rows)]

    avg_jaccard = mean([x["char_jaccard"] for x in pair_stats])
    avg_lcs = mean([x["lcs_ratio"] for x in pair_stats])
    avg_len_cv = mean([x["length_cv"] for x in scene_length_variation(by_scene)])
    distinctness = 1 - avg_jaccard
    grade = grade_distinctness(distinctness, avg_lcs, duplicate_scenes)

    lines = [
        "# Role Distinctness Report",
        "",
        f"- jsonl: `{path}`",
        f"- records: {len(rows)}",
        f"- scenes: {len(by_scene)}",
        f"- roles: {', '.join(role_order)}",
        f"- verdict: **{grade}**",
        "",
        "## Summary Metrics",
        "",
        f"- avg char Jaccard similarity: `{avg_jaccard:.3f}` lower is better",
        f"- char distinctness: `{distinctness:.3f}` higher is better",
        f"- avg LCS similarity: `{avg_lcs:.3f}` lower is better",
        f"- avg per-scene length CV: `{avg_len_cv:.3f}` higher means lengths differ more",
        f"- exact/near duplicate scenes: `{len(duplicate_scenes)}`",
        "",
        "## Length By Role",
        "",
    ]

    for role in role_order:
        stats = length_stats[role]
        lines.append(
            f"- {role}: avg_cn_chars `{stats['avg']:.1f}`, min `{stats['min']}`, max `{stats['max']}`"
        )

    lines.extend(["", "## Role Marker Hit Rate", ""])
    for role in role_order:
        stats = marker_stats.get(role, {"hit_rate": 0.0, "top_hits": []})
        hits = ", ".join(f"{word}:{count}" for word, count in stats["top_hits"][:6]) or "-"
        lines.append(f"- {role}: hit_rate `{stats['hit_rate']:.2f}`, top `{hits}`")

    lines.extend(["", "## Most Similar Role Pairs", ""])
    for stat in sorted(pair_stats, key=lambda x: x["char_jaccard"], reverse=True)[:8]:
        lines.append(
            f"- scene `{stat['scene']}` {stat['role_a']} vs {stat['role_b']}: "
            f"jaccard `{stat['char_jaccard']:.3f}`, lcs `{stat['lcs_ratio']:.3f}`"
        )

    lines.extend(["", "## Most Different Role Pairs", ""])
    for stat in sorted(pair_stats, key=lambda x: x["char_jaccard"])[:8]:
        lines.append(
            f"- scene `{stat['scene']}` {stat['role_a']} vs {stat['role_b']}: "
            f"jaccard `{stat['char_jaccard']:.3f}`, lcs `{stat['lcs_ratio']:.3f}`"
        )

    if duplicate_scenes:
        lines.extend(["", "## Duplicate Warning", ""])
        lines.append("- Scenes with exact/near duplicate predictions: " + ", ".join(map(str, duplicate_scenes[:20])))

    lines.extend(["", "## Human Check Examples", ""])
    for scene in sorted(by_scene)[:show_examples]:
        first = next(iter(by_scene[scene].values()))
        lines.append(f"### Scene {scene}: {first.get('title', '')}")
        for role in role_order:
            row = by_scene[scene].get(role)
            if not row:
                continue
            pred = compact(row.get("prediction", ""))
            lines.append(f"- **{role}**: {pred}")
        lines.append("")

    return "\n".join(lines).rstrip()


def collect_pair_stats(by_scene: dict[int, dict[str, dict]]) -> list[dict]:
    stats = []
    for scene, scene_rows in sorted(by_scene.items()):
        for role_a, role_b in combinations(scene_rows, 2):
            pred_a = scene_rows[role_a].get("prediction", "")
            pred_b = scene_rows[role_b].get("prediction", "")
            stats.append(
                {
                    "scene": scene,
                    "role_a": role_a,
                    "role_b": role_b,
                    "char_jaccard": char_jaccard(pred_a, pred_b),
                    "lcs_ratio": lcs_ratio(pred_a, pred_b),
                }
            )
    return stats


def collect_length_stats(rows: list[dict]) -> dict[str, dict]:
    lengths: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        lengths[row["role"]].append(len(chinese_chars(row.get("prediction", ""))))
    return {
        role: {"avg": mean(vals), "min": min(vals), "max": max(vals)}
        for role, vals in lengths.items()
        if vals
    }


def collect_marker_stats(rows: list[dict]) -> dict[str, dict]:
    by_role: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_role[row["role"]].append(row.get("prediction", ""))

    stats = {}
    for role, preds in by_role.items():
        markers = ROLE_MARKERS.get(role, [])
        hit_count = 0
        counter: Counter[str] = Counter()
        for pred in preds:
            hits = [marker for marker in markers if marker in pred]
            if hits:
                hit_count += 1
                counter.update(hits)
        stats[role] = {
            "hit_rate": hit_count / len(preds) if preds else 0.0,
            "top_hits": counter.most_common(),
        }
    return stats


def scene_length_variation(by_scene: dict[int, dict[str, dict]]) -> list[dict]:
    out = []
    for scene, scene_rows in by_scene.items():
        vals = [len(chinese_chars(row.get("prediction", ""))) for row in scene_rows.values()]
        avg = mean(vals)
        variance = mean([(x - avg) ** 2 for x in vals]) if vals else 0.0
        out.append({"scene": scene, "length_cv": math.sqrt(variance) / avg if avg else 0.0})
    return out


def has_duplicate_predictions(scene_rows: dict[str, dict]) -> bool:
    preds = [normalize_text(row.get("prediction", "")) for row in scene_rows.values()]
    if len(preds) != len(set(preds)):
        return True
    for a, b in combinations(preds, 2):
        if a and b and lcs_ratio(a, b) > 0.82:
            return True
    return False


def char_jaccard(a: str, b: str) -> float:
    left = set(chinese_chars(a))
    right = set(chinese_chars(b))
    return len(left & right) / len(left | right) if left or right else 0.0


def lcs_ratio(a: str, b: str) -> float:
    left = chinese_chars(a)
    right = chinese_chars(b)
    if not left or not right:
        return 0.0
    prev = [0] * (len(right) + 1)
    for ca in left:
        cur = [0] * (len(right) + 1)
        for idx, cb in enumerate(right, 1):
            cur[idx] = prev[idx - 1] + 1 if ca == cb else max(prev[idx], cur[idx - 1])
        prev = cur
    return prev[-1] / max(len(left), len(right))


def chinese_chars(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]", text or "")


def normalize_text(text: str) -> str:
    return "".join(chinese_chars(text))


def compact(text: str, limit: int = 180) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def mean(vals: list[float] | list[int]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def grade_distinctness(distinctness: float, avg_lcs: float, duplicate_scenes: list[int]) -> str:
    if duplicate_scenes:
        return "偏弱：存在同场景近似重复回答"
    if distinctness >= 0.72 and avg_lcs <= 0.35:
        return "较好：角色之间有明显差异"
    if distinctness >= 0.60 and avg_lcs <= 0.48:
        return "中等：有差异，但仍可能共用话术"
    return "偏弱：角色反应仍然相似"


if __name__ == "__main__":
    main()
