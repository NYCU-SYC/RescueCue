"""Native-space connected components and one-to-one matching for teacher mining."""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from .contract import MATCHING_POLICY, json_hash, require


_STRUCTURE_26 = np.ones((3, 3, 3), dtype=np.uint8)


def matching_hash() -> str:
    """Hash of the exact prospective component/matching policy."""
    return json_hash(MATCHING_POLICY)


def label_components(mask: np.ndarray) -> np.ndarray:
    """Return native 26-connected IDs ordered by minimum C-order flat index."""
    array = np.asarray(mask)
    require(array.ndim == 3, "Component extraction requires a 3-D native array")
    labels, count = ndimage.label(array.astype(bool, copy=False), structure=_STRUCTURE_26)
    if count == 0:
        return np.zeros(array.shape, dtype=np.uint32)
    flat = labels.reshape(-1)
    positions = np.flatnonzero(flat)
    minima = np.full(count + 1, flat.size, dtype=np.int64)
    np.minimum.at(minima, flat[positions], positions)
    order = (np.argsort(minima[1:], kind="stable") + 1).tolist()
    lut = np.zeros(count + 1, dtype=np.uint32)
    for new_id, old_id in enumerate(order, 1):
        lut[old_id] = new_id
    return lut[labels]


def _components(ids: np.ndarray) -> list[dict[str, int]]:
    ids = np.asarray(ids)
    require(ids.ndim == 3 and np.issubdtype(ids.dtype, np.integer), "Component IDs must be a 3-D integer map")
    flat = ids.reshape(-1)
    positions = np.flatnonzero(flat > 0)
    if positions.size == 0:
        return []
    values, first, counts = np.unique(flat[positions], return_index=True, return_counts=True)
    result = [{"id": int(value), "voxels": int(n), "key": int(positions[start])}
              for value, start, n in zip(values, first, counts)]
    return sorted(result, key=lambda item: (item["key"], item["id"]))


def _add_cost(a: tuple[Fraction, int], b: tuple[Fraction, int]) -> tuple[Fraction, int]:
    return a[0] + b[0], a[1] + b[1]


def _neg_cost(a: tuple[Fraction, int]) -> tuple[Fraction, int]:
    return -a[0], -a[1]


def _exact_assignment(gt: Sequence[dict[str, int]], pred: Sequence[dict[str, int]],
                      eligible: Sequence[tuple[int, int, int, int]]) -> list[tuple[int, int]]:
    """Exact max-cardinality, max-IoU, lexicographically smallest assignment.

    Costs are pairs ``(-Fraction(IoU), lex_integer)``. Bellman-Ford therefore
    compares exact rational totals; no floating epsilon changes the objective.
    """
    ng, npred = len(gt), len(pred)
    if not eligible:
        return []
    active_gt = sorted({edge[0] for edge in eligible})
    active_pred = sorted({edge[1] for edge in eligible})
    gt_node = {value: index for index, value in enumerate(active_gt)}
    pred_node = {value: index for index, value in enumerate(active_pred)}
    source, gt0 = 0, 1
    pred0, sink = gt0 + len(active_gt), gt0 + len(active_gt) + len(active_pred)
    graph: list[list[list[Any]]] = [[] for _ in range(sink + 1)]

    def add_edge(u: int, v: int, cost: tuple[Fraction, int], tag: Any = None) -> None:
        graph[u].append([v, len(graph[v]), 1, cost, tag])
        graph[v].append([u, len(graph[u]) - 1, 0, _neg_cost(cost), None])

    zero = (Fraction(0), 0)
    for i in active_gt:
        add_edge(source, gt0 + gt_node[i], zero)
    for j in active_pred:
        add_edge(pred0 + pred_node[j], sink, zero)
    base = npred + 1
    unmatched_digit = npred
    weights = [pow(base, ng - 1 - i) for i in range(ng)]
    for i, j, intersection, union in sorted(eligible):
        lex_delta = (j - unmatched_digit) * weights[i]
        add_edge(gt0 + gt_node[i], pred0 + pred_node[j],
                 (-Fraction(int(intersection), int(union)), lex_delta), (i, j))

    flow = 0
    while True:
        distances: list[tuple[Fraction, int] | None] = [None] * len(graph)
        parents: list[tuple[int, int] | None] = [None] * len(graph)
        distances[source] = zero
        for _ in range(len(graph) - 1):
            changed = False
            for u, edges in enumerate(graph):
                if distances[u] is None:
                    continue
                for edge_index, edge in enumerate(edges):
                    if edge[2] <= 0:
                        continue
                    v = int(edge[0])
                    candidate = _add_cost(distances[u], edge[3])
                    if distances[v] is None or candidate < distances[v]:
                        distances[v], parents[v] = candidate, (u, edge_index)
                        changed = True
            if not changed:
                break
        if parents[sink] is None:
            break
        node = sink
        while node != source:
            parent, edge_index = parents[node]
            edge = graph[parent][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = parent
        flow += 1

    chosen = []
    for i in active_gt:
        for edge in graph[gt0 + gt_node[i]]:
            if edge[4] is not None and edge[2] == 0:
                chosen.append(edge[4])
    require(len(chosen) == flow, "Internal matching flow is inconsistent")
    return sorted(chosen)


def match_components(gt_ids: np.ndarray, prediction_ids: np.ndarray,
                     iou_min: float = MATCHING_POLICY["iou_min"]) -> dict[str, Any]:
    """Match native components one-to-one, including IoU equal to the minimum."""
    gt_ids, prediction_ids = np.asarray(gt_ids), np.asarray(prediction_ids)
    require(gt_ids.shape == prediction_ids.shape and gt_ids.ndim == 3,
            "GT and prediction component maps must have the same 3-D shape")
    gt, pred = _components(gt_ids), _components(prediction_ids)
    gt_index = {item["id"]: i for i, item in enumerate(gt)}
    pred_index = {item["id"]: j for j, item in enumerate(pred)}
    gt_flat, prediction_flat = gt_ids.reshape(-1), prediction_ids.reshape(-1)
    foreground_overlap = (gt_flat > 0) & (prediction_flat > 0)
    pairs = np.stack((gt_flat[foreground_overlap], prediction_flat[foreground_overlap]), axis=1)
    overlaps: dict[tuple[int, int], int] = {}
    if len(pairs):
        unique, counts = np.unique(pairs, axis=0, return_counts=True)
        overlaps = {(int(a), int(b)): int(n) for (a, b), n in zip(unique, counts)}
    threshold = Fraction(str(float(iou_min)))
    eligible = []
    details = {}
    for (gid, pid), intersection in overlaps.items():
        i, j = gt_index[gid], pred_index[pid]
        union = gt[i]["voxels"] + pred[j]["voxels"] - intersection
        fraction = Fraction(intersection, union)
        if fraction >= threshold:
            eligible.append((i, j, intersection, union))
            details[(i, j)] = (intersection, union)
    assignment = _exact_assignment(gt, pred, eligible)
    matches = []
    for i, j in assignment:
        intersection, union = details[(i, j)]
        matches.append({"gt_id": gt[i]["id"], "prediction_id": pred[j]["id"],
                        "gt_key": gt[i]["key"], "prediction_key": pred[j]["key"],
                        "intersection": intersection, "union": union,
                        "iou": intersection / union,
                        "iou_fraction": f"{intersection}/{union}"})
    matched_gt = {item["gt_id"] for item in matches}
    matched_pred = {item["prediction_id"] for item in matches}
    return {"matches": matches,
            "matched_gt_ids": sorted(matched_gt),
            "matched_prediction_ids": sorted(matched_pred),
            "unmatched_gt_ids": [item["id"] for item in gt if item["id"] not in matched_gt],
            "unmatched_prediction_ids": [item["id"] for item in pred if item["id"] not in matched_pred],
            "gt_components": gt, "prediction_components": pred,
            "cardinality": len(matches),
            "total_iou": float(sum(Fraction(m["intersection"], m["union"]) for m in matches))}


def _teacher_components(gt_ids, probability):
    probability = np.asarray(probability)
    require(probability.shape == gt_ids.shape and np.issubdtype(probability.dtype, np.floating)
            and np.isfinite(probability).all() and probability.min() >= 0 and probability.max() <= 1,
            "Teacher probabilities must share the native reference grid and lie in [0, 1]")
    components = label_components(probability >= MATCHING_POLICY["threshold"])
    return components, match_components(gt_ids, components, MATCHING_POLICY["iou_min"])


def mine_case(gt: np.ndarray, full_probability: np.ndarray, shared_probability: np.ndarray,
              spacing_zyx: Sequence[float]) -> dict[str, Any]:
    """Return native lesion and hard-background identifiers for training."""
    spacing = np.asarray(spacing_zyx, dtype=float)
    require(spacing.shape == (3,) and np.isfinite(spacing).all() and (spacing > 0).all(),
            "Native spacing must contain three positive finite values")
    gt_ids = label_components(np.asarray(gt) > 0)
    full_ids, full = _teacher_components(gt_ids, full_probability)
    shared_ids, shared = _teacher_components(gt_ids, shared_probability)
    rescue = sorted(set(full["matched_gt_ids"]) - set(shared["matched_gt_ids"]))
    hard = np.isin(full_ids, full["unmatched_prediction_ids"])
    hard |= np.isin(shared_ids, shared["unmatched_prediction_ids"])
    if gt_ids.any():
        distance = ndimage.distance_transform_edt(gt_ids == 0, sampling=spacing)
        hard &= distance > MATCHING_POLICY["hard_background_distance_mm"]
    return {"rescue_native_ids": rescue, "hard_native_ids": label_components(hard),
            "gt_ids": gt_ids, "full_prediction_ids": full_ids, "shared_prediction_ids": shared_ids,
            "full": full, "shared": shared}
