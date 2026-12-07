import pytest
from pydantic import ValidationError

from air.contracts import (
    ACTION_STRICTNESS,
    MODE_MASKS,
    Action,
    ActionMask,
    EmoteState,
    EmotionState,
    Mode,
    enforce,
)
from air.fakes import fake_emote_stream, fake_observation_stream


def test_strictest_is_handoff_when_allowed():
    assert MODE_MASKS[Mode.NORMAL].strictest() is Action.HUMAN_HANDOFF
    assert ActionMask.of([Action.CONTINUE, Action.SLOW_DOWN]).strictest() is Action.SLOW_DOWN


def test_every_action_has_strictness():
    assert set(ACTION_STRICTNESS) == set(Action)


def test_mask_cannot_be_empty():
    with pytest.raises(ValidationError):
        ActionMask.of([])


def test_mode_masks_are_nested():
    n, d, h = (MODE_MASKS[m].allowed for m in (Mode.NORMAL, Mode.DEESCALATE, Mode.HANDOFF))
    assert h < d < n
    assert Action.CONTINUE not in d


def test_enforce_falls_back_on_garbage():
    mask = MODE_MASKS[Mode.DEESCALATE]
    assert enforce(mask, Action.CONTINUE) is Action.HUMAN_HANDOFF
    assert enforce(mask, "continue") is Action.HUMAN_HANDOFF
    assert enforce(mask, None) is Action.HUMAN_HANDOFF
    assert enforce(mask, Action.SLOW_DOWN) is Action.SLOW_DOWN


def test_emote_state_rejects_out_of_range_and_nan():
    base = dict(call_id="c", seq=0, t=1.0, arousal=0.0, valence=0.0, state=EmotionState.CALM,
                distress_prob=0.1, confidence=0.9, audio_reliability=0.9)
    EmoteState(**base)
    for k, bad in [("arousal", 1.5), ("distress_prob", -0.1), ("confidence", float("nan"))]:
        with pytest.raises(ValidationError):
            EmoteState(**{**base, k: bad})


def test_models_are_frozen():
    s = next(fake_emote_stream("c"))
    with pytest.raises(ValidationError):
        s.arousal = 0.5  # type: ignore[misc]


def test_fakes_roundtrip_json():
    for s in fake_emote_stream("c", arc="escalation", seconds=20):
        assert EmoteState.model_validate_json(s.model_dump_json()) == s
    obs = list(fake_observation_stream("c", seconds=5))
    assert [o.seq for o in obs] == list(range(5))
