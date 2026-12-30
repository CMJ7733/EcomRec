"""生成与 KuaiRand 同布局的合成 CSV，供测试和冒烟使用"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

_CST = timezone(timedelta(hours=8))
_START, _DAYS = date(2022, 4, 8), 31
_NEW_VIDEO_DAY = 22       # 4/30 起才出现的新视频
_N_NEW, _N_NO_CAT = 10, 5


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _make_log(rng, n_users, n_videos, days, per_day, duration, is_rand) -> pl.DataFrame:
    n = n_users * len(days) * per_day
    user = np.repeat(np.arange(n_users), len(days) * per_day)
    day = np.tile(np.repeat(days, per_day), n_users)
    # 新视频占据编号末尾，只在新视频日期之后可见
    video = rng.integers(0, np.where(day >= _NEW_VIDEO_DAY, n_videos, n_videos - _N_NEW))
    fresh = (day >= _NEW_VIDEO_DAY) & (rng.random(n) < 0.05)
    video = np.where(fresh, rng.integers(n_videos - _N_NEW, n_videos, n), video)
    tab = (rng.random(n) < 0.6).astype(int)  # 1 单列，0 双列
    dur = duration[video]
    match = (user % 5) == (video % 5)
    quality = np.sin(video)  # 固定的视频质量

    wants_long = rng.random(n) < _sigmoid(-1.5 + 2.5 * match + 0.8 * quality)
    long_ms = np.minimum(dur, 18000)
    play = np.where(wants_long, long_ms * rng.uniform(1, 1.3, n), long_ms * rng.uniform(0, 0.95, n))
    valid_ms = np.minimum(dur, 7000)

    # 双列：先点击再播放，约 30% 点击后很快退出，未点击没有播放
    click2 = rng.random(n) < _sigmoid(-2 + 1.5 * match + 0.5 * quality)
    bounce = rng.random(n) < 0.3
    play2 = np.where(bounce, valid_ms * rng.uniform(0.05, 0.9, n), np.maximum(play, valid_ms + 1))
    play = np.where(tab == 1, play, np.where(click2, play2, 0)).astype(np.int64)

    valid = np.where(dur <= 7000, play >= dur, play > 7000)
    long_view = np.where(dur <= 18000, play >= dur, play >= 18000)
    click = np.where(tab == 1, valid, click2)
    ms = rng.integers(0, 86_400_000, n)
    base = datetime(_START.year, _START.month, _START.day, tzinfo=_CST).timestamp() * 1000
    dates = np.array([int((_START + timedelta(days=int(d))).strftime("%Y%m%d")) for d in range(_DAYS)])
    zero = np.zeros(n, dtype=np.int64)
    return pl.DataFrame({
        "user_id": user, "video_id": video, "date": dates[day],
        "hourmin": ms // 3_600_000 * 100 + ms // 60_000 % 60,
        "time_ms": (base + day * 86_400_000 + ms).astype(np.int64),
        "is_click": click.astype(int),
        "is_like": (rng.random(n) < 0.01 + 0.15 * long_view).astype(int),
        "is_follow": zero, "is_comment": zero, "is_forward": zero,
        "is_hate": (rng.random(n) < 0.005 * ~long_view).astype(int),
        "long_view": long_view.astype(int), "play_time_ms": play, "duration_ms": dur,
        "profile_stay_time": zero, "comment_stay_time": zero, "is_profile_enter": zero,
        "is_rand": np.full(n, is_rand), "tab": tab,
    }).sort("time_ms")


def make_synthetic(raw_dir: Path, n_users: int = 200, n_videos: int = 300, seed: int = 0,
                   dataset: str = "KuaiRand-Pure") -> None:
    rng = np.random.default_rng(seed)
    out = Path(raw_dir) / dataset / "data"
    suffix = dataset.split("-")[1].lower()
    out.mkdir(parents=True, exist_ok=True)
    duration = rng.integers(4000, 60000, n_videos)

    first = _make_log(rng, n_users, n_videos, np.arange(0, 14), 8, duration, 0)
    second = _make_log(rng, n_users, n_videos, np.arange(14, _DAYS), 5, duration, 0)
    rand = _make_log(rng, n_users, n_videos, np.arange(14, _DAYS), 3, duration, 1)
    bad = first[100:103].with_columns(duration_ms=pl.lit(0, dtype=pl.Int64),
                                      time_ms=pl.col("time_ms") + 1)
    first = pl.concat([first, first[:5], bad])  # 5 条重复，3 条时长为 0
    first.write_csv(out / f"log_standard_4_08_to_4_21_{suffix}.csv")
    second.write_csv(out / f"log_standard_4_22_to_5_08_{suffix}.csv")
    rand.write_csv(out / f"log_random_4_22_to_5_08_{suffix}.csv")

    users = {
        "user_id": np.arange(n_users), "user_active_degree": ["full_active"] * n_users,
        "is_lowactive_period": 0, "is_live_streamer": 0, "is_video_author": 0,
        "follow_user_num": 5, "follow_user_num_range": "(0,10]", "fans_user_num": 1,
        "fans_user_num_range": "[1,10)", "friend_user_num": 0, "friend_user_num_range": "0",
        "register_days": rng.integers(15, 3000, n_users), "register_days_range": "730+",
    }
    users |= {f"onehot_feat{i}": rng.integers(0, 4, n_users) for i in range(18)}
    pl.DataFrame(users).with_columns(
        # 官方数据中部分加密特征为空
        onehot_feat4=pl.when(pl.col("user_id") < 3).then(None).otherwise(pl.col("onehot_feat4")),
    ).write_csv(out / f"user_features_{suffix}.csv")

    ids = np.arange(n_videos)
    new = ids >= n_videos - _N_NEW
    pl.DataFrame({
        "video_id": ids, "author_id": ids // 3, "video_type": "NORMAL",
        "upload_dt": np.where(new, "2022-04-29", "2022-03-01"), "upload_type": "ShortImport",
        "visible_status": 1, "video_duration": duration.astype(float), "server_width": 720,
        "server_height": 1280, "music_id": ids, "music_type": 4,
        "tag": [f"{i % 7 + 1},{i % 3 + 1}" for i in ids],
    }).write_csv(out / f"video_features_basic_{suffix}.csv")
    pl.DataFrame({"video_id": ids, "show_cnt": 1.0}).write_csv(out / f"video_features_statistic_{suffix}.csv")

    cat = ids[_N_NO_CAT:]  # 前 5 个视频没有类目
    pl.DataFrame({
        "final_video_id": cat, "first_level_category_id": (cat % 5 + 1).astype(float),
        "first_level_category_name": "类目", "first_level_category_prob": 0.9,
        "second_level_category_id": np.where(cat % 11 == 0, -124.0, cat % 13 + 1.0),
        "second_level_category_name": "子类目", "second_level_category_prob": 0.9,
    }).write_csv(Path(raw_dir) / "kuairand_video_categories.csv")

    # 文案不用随机数，否则会改变上面各文件；与类目相同，前 5 个视频没有记录
    caption = [f"#话题{i % 5} 作品{i}" for i in cat]
    cover = [f"封面{i}" for i in cat]
    caption[7 - _N_NO_CAT], cover[7 - _N_NO_CAT] = None, None
    caption[8 - _N_NO_CAT] = '第一行\n第二行,带逗号和"引号" 😀'
    pl.DataFrame({
        "final_video_id": cat, "caption": caption, "show_cover_text": cover,
        "duration": duration[_N_NO_CAT:].astype(float),
    }).write_csv(Path(raw_dir) / "kuairand_video_captions.csv")
