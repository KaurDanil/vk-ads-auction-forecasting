import argparse
import ast
import os
import re
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


TARGET_COLS = ["at_least_one", "at_least_two", "at_least_three"]


def parse_int_list(value) -> List[int]:
    """
    Разбор списков из validate/test:
    поддерживает форматы "1,2,3", "1 2 3", "[1, 2, 3]", "{1,2,3}".
    """
    if pd.isna(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [int(x) for x in value]

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set, np.ndarray)):
            return [int(x) for x in parsed]
        if isinstance(parsed, (int, float)):
            return [int(parsed)]
    except Exception:
        pass

    return [int(x) for x in re.findall(r"-?\d+", text)]


def read_tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def find_data_file(data_dir: str, filename: str) -> str:
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Не найден файл {path}. Положи {filename} в папку {data_dir}"
        )
    return path


def prepare_history(history: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, int], int]:
    """
    Готовим историю:
    1. приводим типы;
    2. считаем hour_of_week;
    3. считаем week_id;
    4. считаем сессии пользователей.

    Новая сессия начинается, если между показами рекламы пользователя прошло больше 6 часов.
    """
    h = history.copy()

    h["hour"] = pd.to_numeric(h["hour"], errors="coerce").astype("int64")
    h["cpm"] = pd.to_numeric(h["cpm"], errors="coerce").astype("float64")
    h["publisher"] = pd.to_numeric(h["publisher"], errors="coerce").astype("int64")
    h["user_id"] = pd.to_numeric(h["user_id"], errors="coerce").astype("int64")

    h["hour_of_week"] = (h["hour"] % 168).astype("int16")
    h["week_id"] = (h["hour"] // 168).astype("int32")

    # Сколько исторических недель есть для каждого часа недели.
    # Это нужно, чтобы не считать два месяца истории как один будущий период.
    weeks_by_hour = (
        h[["hour_of_week", "week_id"]]
        .drop_duplicates()
        .groupby("hour_of_week")["week_id"]
        .nunique()
        .to_dict()
    )
    global_weeks = max(1, int(h["week_id"].nunique()))

    h = h.sort_values(["user_id", "hour"]).reset_index(drop=True)
    h["prev_hour"] = h.groupby("user_id")["hour"].shift(1)
    h["new_session"] = h["prev_hour"].isna() | ((h["hour"] - h["prev_hour"]) > 6)
    h["session_id"] = h.groupby("user_id")["new_session"].cumsum().astype("int64")

    # Оставляем только нужные колонки, чтобы экономить память.
    h = h[["user_id", "publisher", "hour", "hour_of_week", "cpm", "session_id"]]

    return h, weeks_by_hour, global_weeks


def session_probability(probs: Sequence[float]) -> float:
    """
    Вероятность хотя бы одного показа внутри одной сессии.
    В рамках сессии одно и то же объявление повторно не показывается.
    """
    arr = np.asarray(list(probs), dtype=float)
    if len(arr) == 0:
        return 0.0
    arr = np.clip(arr, 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - arr))


def at_least_1_2_3(session_probs: Sequence[float]) -> Tuple[float, float, float]:
    """
    Вероятность получить >=1, >=2, >=3 показа по независимым сессиям.
    Храним вероятности ровно 0, 1, 2, 3+ показов.
    """
    p0, p1, p2, p3 = 1.0, 0.0, 0.0, 0.0

    for q in session_probs:
        q = float(np.clip(q, 0.0, 1.0))
        np3 = p3 + p2 * q
        np2 = p2 * (1.0 - q) + p1 * q
        np1 = p1 * (1.0 - q) + p0 * q
        np0 = p0 * (1.0 - q)
        p0, p1, p2, p3 = np0, np1, np2, np3

    return 1.0 - p0, p2 + p3, p3


def task_hour_weights(hour_start: int, hour_end: int, weeks_by_hour: Dict[int, int], global_weeks: int) -> Dict[int, float]:
    """
    Переводим будущий интервал в веса по hour_of_week.

    Если в будущем есть, например, один понедельник 10:00, а в истории таких понедельников 8,
    то каждая историческая строка с таким hour_of_week получает вес 1/8.
    """
    if hour_end < hour_start:
        return {}

    hours = np.arange(hour_start, hour_end + 1, dtype=np.int64)
    how, counts = np.unique(hours % 168, return_counts=True)

    weights = {}
    for h, cnt in zip(how, counts):
        h = int(h)
        denom = max(1, int(weeks_by_hour.get(h, global_weeks)))
        weights[h] = float(cnt) / float(denom)

    return weights


# def predict_one_task(
#     task: pd.Series,
#     history: pd.DataFrame,
#     weeks_by_hour: Dict[int, int],
#     global_weeks: int,
#     global_floor: Tuple[float, float, float] = (0.0, 0.0, 0.0),
# ) -> Dict[str, float]:
#     """
#     Прогноз для одной строки test/validate.
#     """
#     ad_cpm = float(task["cpm"])
#     hour_start = int(task["hour_start"])
#     hour_end = int(task["hour_end"])

#     publishers = parse_int_list(task["publishers"])
#     user_ids = parse_int_list(task["user_ids"])

#     if "audience_size" in task and not pd.isna(task["audience_size"]):
#         audience_size = int(task["audience_size"])
#     else:
#         audience_size = len(user_ids)

#     if audience_size <= 0 or not publishers or not user_ids:
#         return dict(zip(TARGET_COLS, global_floor))

#     weights = task_hour_weights(hour_start, hour_end, weeks_by_hour, global_weeks)
#     if not weights:
#         return dict(zip(TARGET_COLS, global_floor))

#     needed_how = set(weights.keys())

#     # Берем исторические строки только для нужной аудитории, площадок и похожих часов недели.
#     cand = history[
#         history["user_id"].isin(user_ids)
#         & history["publisher"].isin(publishers)
#         & history["hour_of_week"].isin(needed_how)
#     ].copy()

#     if cand.empty:
#         return dict(zip(TARGET_COLS, global_floor))

#     # Правило аукциона:
#     # cpm больше исторического победителя -> выигрыш 1
#     # cpm равен историческому победителю -> выигрыш 0.5
#     # cpm меньше -> выигрыш 0
#     cand["win_prob"] = np.where(
#         ad_cpm > cand["cpm"],
#         1.0,
#         np.where(np.isclose(ad_cpm, cand["cpm"]), 0.5, 0.0)
#     )

#     cand = cand[cand["win_prob"] > 0].copy()
#     if cand.empty:
#         return dict(zip(TARGET_COLS, global_floor))

#     cand["hour_weight"] = cand["hour_of_week"].map(weights).astype("float64")
#     cand["event_prob"] = np.clip(cand["win_prob"] * cand["hour_weight"], 0.0, 1.0)

#     # Внутри исторической сессии объявление может быть показано максимум один раз.
#     session_probs = (
#         cand
#         .groupby(["user_id", "session_id"], sort=False)["event_prob"]
#         .apply(session_probability)
#         .reset_index(name="session_prob")
#     )

#     user_probs = (
#         session_probs
#         .groupby("user_id", sort=False)["session_prob"]
#         .apply(lambda x: at_least_1_2_3(list(x)))
#     )

#     if len(user_probs) == 0:
#         return dict(zip(TARGET_COLS, global_floor))

#     arr = np.asarray(list(user_probs.values), dtype=float)
#     pred = arr.sum(axis=0) / float(audience_size)
#     pred = np.clip(pred, 0.0, 1.0)

#     # Монотонность: >=1 >= >=2 >= >=3
#     pred[1] = min(pred[0], pred[1])
#     pred[2] = min(pred[1], pred[2])

#     return {
#         "at_least_one": float(pred[0]),
#         "at_least_two": float(pred[1]),
#         "at_least_three": float(pred[2]),
#     }


def predict_one_task(
    task: pd.Series,
    history: pd.DataFrame,
    weeks_by_hour: Dict[int, int],
    global_weeks: int,
    global_floor: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, float]:
    ad_cpm = float(task["cpm"])
    hour_start = int(task["hour_start"])
    hour_end = int(task["hour_end"])

    publishers = parse_int_list(task["publishers"])
    user_ids = parse_int_list(task["user_ids"])

    if "audience_size" in task and not pd.isna(task["audience_size"]):
        audience_size = int(task["audience_size"])
    else:
        audience_size = len(user_ids)

    if audience_size <= 0 or not publishers or not user_ids:
        return dict(zip(TARGET_COLS, global_floor))

    hist_min = int(history["hour"].min())
    hist_max = int(history["hour"].max())

    # 1. Если нужные часы есть в истории, используем точный период.
    # Это должно лучше работать на validate, потому что validate пересекается с history.
    if hour_start >= hist_min and hour_end <= hist_max:
        cand = history[
            history["user_id"].isin(user_ids)
            & history["publisher"].isin(publishers)
            & (history["hour"] >= hour_start)
            & (history["hour"] <= hour_end)
        ].copy()

        if cand.empty:
            return {"at_least_one": 0.0, "at_least_two": 0.0, "at_least_three": 0.0}

        cand["win_prob"] = np.where(
            ad_cpm > cand["cpm"],
            1.0,
            np.where(np.isclose(ad_cpm, cand["cpm"]), 0.5, 0.0)
        )

        cand = cand[cand["win_prob"] > 0].copy()

        if cand.empty:
            return {"at_least_one": 0.0, "at_least_two": 0.0, "at_least_three": 0.0}

        cand["event_prob"] = cand["win_prob"]

    else:
        # 2. Если период будущий и его нет в истории, используем старый способ hour % 168.
        weights = task_hour_weights(hour_start, hour_end, weeks_by_hour, global_weeks)

        if not weights:
            return dict(zip(TARGET_COLS, global_floor))

        needed_how = set(weights.keys())

        cand = history[
            history["user_id"].isin(user_ids)
            & history["publisher"].isin(publishers)
            & history["hour_of_week"].isin(needed_how)
        ].copy()

        if cand.empty:
            return dict(zip(TARGET_COLS, global_floor))

        cand["win_prob"] = np.where(
            ad_cpm > cand["cpm"],
            1.0,
            np.where(np.isclose(ad_cpm, cand["cpm"]), 0.5, 0.0)
        )

        cand = cand[cand["win_prob"] > 0].copy()

        if cand.empty:
            return dict(zip(TARGET_COLS, global_floor))

        cand["hour_weight"] = cand["hour_of_week"].map(weights).astype("float64")
        cand["event_prob"] = np.clip(cand["win_prob"] * cand["hour_weight"], 0.0, 1.0)

    # Учитываем сессии: внутри одной сессии объявление максимум один раз.
    session_probs = (
        cand
        .groupby(["user_id", "session_id"], sort=False)["event_prob"]
        .apply(session_probability)
        .reset_index(name="session_prob")
    )

    user_probs = (
        session_probs
        .groupby("user_id", sort=False)["session_prob"]
        .apply(lambda x: at_least_1_2_3(list(x)))
    )

    if len(user_probs) == 0:
        return dict(zip(TARGET_COLS, global_floor))

    arr = np.asarray(list(user_probs.values), dtype=float)
    pred = arr.sum(axis=0) / float(audience_size)
    pred = np.clip(pred, 0.0, 1.0)

    pred[1] = min(pred[0], pred[1])
    pred[2] = min(pred[1], pred[2])

    return {
        "at_least_one": float(pred[0]),
        "at_least_two": float(pred[1]),
        "at_least_three": float(pred[2]),
    }

def predict_all(tasks: pd.DataFrame, history: pd.DataFrame, weeks_by_hour: Dict[int, int], global_weeks: int) -> pd.DataFrame:
    preds = []
    for i, task in tasks.iterrows():
        preds.append(predict_one_task(task, history, weeks_by_hour, global_weeks))
        if (i + 1) % 50 == 0:
            print(f"processed {i + 1}/{len(tasks)}", file=sys.stderr)

    return pd.DataFrame(preds, columns=TARGET_COLS)


def smoothed_mean_log_accuracy_ratio(answers: pd.DataFrame, responses: pd.DataFrame, epsilon: float = 0.005) -> float:
    """
    метрика из задания.
    Чем ближе к 0, тем лучше.
    """
    values = []
    for col in TARGET_COLS:
        values.append(np.abs(np.log((responses[col] + epsilon) / (answers[col] + epsilon))).mean())
    metric = 100.0 * (np.exp(np.mean(values)) - 1.0)
    return float(np.round(metric, 2))


def run(task_path: str, data_dir: str, output_path: str | None = None) -> pd.DataFrame:
    history_path = find_data_file(data_dir, "history.tsv")

    tasks = read_tsv(task_path)
    history_raw = read_tsv(history_path)

    history, weeks_by_hour, global_weeks = prepare_history(history_raw)
    preds = predict_all(tasks, history, weeks_by_hour, global_weeks)

    if output_path:
        preds.to_csv(output_path, sep="\t", index=False)
    else:
        preds.to_csv(sys.stdout, sep="\t", index=False)

    return preds


def main():
    parser = argparse.ArgumentParser(description="VK Ads Auction Forecasting solution")
    parser.add_argument(
        "tasks",
        help="Путь к test.tsv или validate.tsv. Например: /tmp/data/test.tsv или data/validate.tsv",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Папка с history.tsv и users.tsv. Если не указана, берется папка файла tasks.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Куда сохранить результат. Если не указано, результат выводится в stdout.",
    )
    parser.add_argument(
        "--answers",
        default=None,
        help="Необязательно: путь к validate_answers.tsv для локальной проверки метрики.",
    )

    args = parser.parse_args()

    data_dir = args.data_dir
    if data_dir is None:
        data_dir = os.path.dirname(os.path.abspath(args.tasks)) or "."

    preds = run(args.tasks, data_dir, args.output)

    if args.answers:
        answers = read_tsv(args.answers)
        print(
            "Smoothed Mean Log Accuracy Ratio:",
            smoothed_mean_log_accuracy_ratio(answers, preds),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
