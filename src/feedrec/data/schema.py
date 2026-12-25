"""数据契约常量"""
from __future__ import annotations

TARGETS = ("is_click", "long_view", "is_like", "is_skip")

# 整月平均的统计表，含测试期信息，任何情况下都不读取
FORBIDDEN_FILE_PREFIX = "video_features_statistic"

# 发布时快照或全周期汇总，可能含未来信息
FORBIDDEN_COLUMNS = frozenset({
    "visible_status", "user_active_degree", "is_lowactive_period",
    "follow_user_num", "follow_user_num_range",
    "fans_user_num", "fans_user_num_range",
    "friend_user_num", "friend_user_num_range",
})

# 当次曝光的结果，只能作标签
OUTCOME_COLUMNS = frozenset({
    "is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate",
    "long_view", "play_time_ms", "profile_stay_time", "comment_stay_time",
    "is_profile_enter", "is_skip",
})

LOG_COLUMNS = (
    "user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like",
    "is_follow", "is_comment", "is_forward", "is_hate", "long_view", "play_time_ms",
    "duration_ms", "profile_stay_time", "comment_stay_time", "is_profile_enter",
    "is_rand", "tab",
)
ONEHOT_COLUMNS = tuple(f"onehot_feat{i}" for i in range(18))
USER_COLUMNS = ("user_id", "register_days", *ONEHOT_COLUMNS)
