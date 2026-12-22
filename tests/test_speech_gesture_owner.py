import time
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as Msg
from unittest.mock import Mock, patch

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
from agibot_x2_hal.gesture_catalog import AUTO_SPEAKING_AREAS, SPEAKING_RANDOM_AREAS


class TestSpeechOwner(unittest.TestCase):
    def setUp(self):
        h = self.h = AimDKX2HAL(enable_gestures=True, enable_locomotion=True)
        h._aimdk_bound = True
        h._last_mc_ts = time.time()
        h._mc_action_desc = 'STAND_DEFAULT'
        h._mc_motion_area = 21
        h._mc_motion_player_state = 2
        h._neutral_dispatch = Mock(return_value=True)
        h._auto_owner = dict(epoch=h._playback_epoch, area=21, task_id=37, seen=True)
        h._playback_active_until_mono = time.monotonic() + 4

    def test_auto_pool_and_short_tail(self):
        self.assertEqual(set(SPEAKING_RANDOM_AREAS) - set(AUTO_SPEAKING_AREAS), {23, 24, 32, 46, 47})
        self.assertEqual(len(AUTO_SPEAKING_AREAS), 23)
        self.h._playback_active_until_mono = time.monotonic() + 1.6
        self.assertFalse(self.h.trigger_speaking_gesture_once())

    def test_trace_end_idempotent_and_new_owner_untouched(self):
        h = self.h
        h._active_tts_trace_id = 'current'
        for trace in ['old', 'current', 'current']:
            h._on_tts_state(Msg(trace_id=trace, tts_status=Msg(value=3)))
            if trace == 'old':
                h._neutral_dispatch.assert_not_called()
        h.stop_speaking()
        h._neutral_dispatch.assert_called_once_with(37, 21)
        self.assertTrue(h._gesture_finish['waiting_idle'])
        h._on_mc_state(Msg(motion_status=Msg(player_state=Msg(value=0))))
        self.assertFalse(h._gesture_finish['waiting_idle'])

    def test_foreign_or_early_pcm_stop_does_not_interrupt(self):
        h = self.h
        for pkg, state in [('tour_guide', 1), ('other', 2), ('tour_guide', 2)]:
            h._on_pcm_state(Msg(pkg_name=pkg, state=Msg(value=state)))
        h._neutral_dispatch.assert_not_called()
        h._playback_active_until_mono = time.monotonic()
        h._on_pcm_state(Msg(pkg_name='tour_guide', state=Msg(value=2)))
        h._neutral_dispatch.assert_called_once_with(37, 21)

    def test_late_rejection_never_retries_after_mute(self):
        h = self.h
        fut = Future()
        client = Mock()
        client.call_async.return_value = fut
        h._srvs['set_preset_motion'] = client
        h._srv_types['SetMcPresetMotion'] = Msg(Request=Msg)
        h._msg_types.update(RequestHeader=Msg, McControlArea=Msg, McPresetMotion=Msg)
        self.assertTrue(h._dispatch_preset_motion_rpc('speak', 21, 6001, playback_epoch=h._playback_epoch))
        h.set_muted(True)
        fut.set_result(Msg(state=Msg(value=2), task_id=93))
        client.call_async.assert_called_once()
        h._neutral_dispatch.assert_not_called()
        self.assertNotEqual(h._last_gesture_task_id, 93)

    def test_manual_gesture_and_player_interlock(self):
        h = self.h
        with patch.object(h, '_settle_to_stand_for_gesture'), patch.object(h, '_dispatch_preset_motion_rpc', return_value=True):
            self.assertTrue(h.play_gesture('heart', explicit=True))
        h.stop_speaking()
        h._neutral_dispatch.assert_not_called()
        with patch.object(h, '_enable_motion_input_source') as enable:
            for state in (3, 4):
                h._mc_motion_player_state = state
                self.assertFalse(h._prepare_for_locomotion(timeout_s=.2)[0])
            enable.assert_not_called()
