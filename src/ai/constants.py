
import os
import torch
from data.constants import native_role_names, state_mapping
from data.names import action_axes, play_state_colnames, player_state_colnames


torch_deterministic = os.environ.get("GEN_PLAY_DETERMINISTIC", "0") == "1"
torch.backends.cudnn.deterministic = torch_deterministic
torch.backends.cudnn.benchmark = not torch_deterministic
if torch_deterministic:  torch.use_deterministic_algorithms(True)

global_dim, agent_dim = len(play_state_colnames), len(player_state_colnames[0])
state_dim = global_dim + agent_dim

action_dim = len(action_axes)
x_axis = action_axes.index("x")
y_axis = action_axes.index("y")

state_index = {spec[1]: index for index, spec in state_mapping.items()}


def state_slice(*names):
    """A contiguous view into the full state tensor, in serialized column order."""
    indices = [state_index[name] for name in names]
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError(f"Noncontiguous state columns: {names}")
    return slice(indices[0], indices[-1] + 1)


decoder_mean_preact_std = 0.1

play_tensor_indices = {
    key: [state_index[name] for name in names]
    for key, names in {
        "game": ("game_season", "game_week"),
        "def_count": ("play_defense_drive", "play_defense_game", "play_defense_play"),
        "def_status": ("play_defense_in_lead", "play_defense_is_home_team", "play_defense_timeouts"),
        "down": ("play_down", "play_yards_needed"),
        "off_count": ("play_offense_drive", "play_offense_game", "play_offense_play"),
        "off_status": ("play_offense_in_lead", "play_offense_is_home_team", "play_offense_timeouts"),
        "time": ("play_quarter", "play_time"),
        "score": ("play_score_difference", "play_score_equal"),
        "snap": ("play_snap_center", "play_snap_left", "play_snap_right", "play_snap_x"),
        "snap_y": ("play_snap_y",), "length": ("play_true_length",),
    }.items()
}

_player_fields = {
    "role": tuple(f"player_position_{role.lower()}" for role in native_role_names),
    "acceleration": tuple(f"player_a{axis}" for axis in action_axes),
    "position": tuple(f"player_{axis}" for axis in action_axes),
    "velocity": tuple(f"player_v{axis}" for axis in action_axes),
    "x": ("player_ax", "player_vx", "player_x"),
    "y": ("player_ay", "player_vy", "player_y", "player_yabs"),
    "team": ("player_defense", "player_offense"), "snap": ("player_pre_snap", "player_post_snap"),
}
player_tensor_indices = {key: [state_index[name] - global_dim for name in names]
                         for key, names in _player_fields.items()}


def player_state_slice(group_name):
    return state_slice(*_player_fields[group_name])


formation_slice = state_slice("play_formation_distance", "play_formation_entropy")
play_context_slice = slice(0, state_index["play_true_length"])
player_features_slice = slice(global_dim, state_index["player_defense"])

model_name = "pf"
