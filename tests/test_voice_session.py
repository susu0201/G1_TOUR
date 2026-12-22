import unittest
from unittest.mock import patch, Mock

from web_console.voice_session import VoiceSession, check_audio_destination
from web_console.state_bridge import TourConsoleBridge


class VoiceTests(unittest.TestCase):
    def test_session_default_passthrough(self):
        with patch('web_console.voice_session.time.monotonic') as clock:
            clock.return_value = 1.0
            session = VoiceSession()
            self.assertFalse(session.status()['wake_word_required'])
            self.assertTrue(session.status()['listening'])
            self.assertEqual(session.admit('能听到吗'), ('query', '能听到吗'))
            self.assertEqual(session.admit('灵犀，带我去看看机器狗'), ('query', '带我去看看机器狗'))
            self.assertEqual(session.admit('灵犀'), ('wake', ''))
            self.assertEqual(session.admit('停下')[0], 'stop')
            self.assertEqual(session.admit('...')[0], 'ignore')

    def test_session_wake_word_mode(self):
        with patch('web_console.voice_session.time.monotonic') as clock:
            clock.return_value = 1
            session = VoiceSession(wake_word_required=True)
            self.assertTrue(session.status()['wake_word_required'])
            self.assertFalse(session.status()['listening'])
            self.assertEqual(session.admit('前进一米')[0], 'ignore')
            self.assertEqual(session.status()['last_unwoken_hint'], '前进一米')
            self.assertEqual(session.admit('灵犀，带我去看看机器狗'), ('query', '带我去看看机器狗'))
            for second in range(11, 101):
                clock.return_value = second
                session.playback(True)
            clock.return_value = 101
            session.playback(False)
            self.assertEqual(session.status()['remaining_s'], 20)
            clock.return_value = 122
            self.assertEqual(session.admit('走两步')[0], 'ignore')
            self.assertEqual(session.admit('停下')[0], 'stop')

    def test_playback_hold_expires_without_telemetry(self):
        with patch('web_console.voice_session.time.monotonic', return_value=10.) as clock:
            session = VoiceSession(wake_word_required=True)
            session.admit('灵犀')
            session.playback(True)
            clock.return_value = 14.
            self.assertEqual(session.admit('走两步')[0], 'ignore')
            self.assertFalse(session.status()['listening'])

    def test_before_llm_wake_required_and_passthrough(self):
        # In wake-word mode, unwoken speech is blocked before LLM.
        bridge = Mock(brain_server_url='http://127.0.0.1:8100', voice_session=VoiceSession(wake_word_required=True))
        bridge.get_status.return_value = {}
        with patch('web_console.state_bridge._http_post_multipart', return_value={'text': '向前走一米'}) as post:
            out = TourConsoleBridge.interact_audio(bridge, b'test', audio_source='onboard_mic')
            self.assertTrue(out['ignored'])
            self.assertTrue(post.call_args.args[0].endswith('/transcribe'))
            bridge.interact_text.assert_not_called()
            bridge.execute_command.assert_not_called()

        # In default pass-through mode, unwoken speech reaches interact_text directly.
        bridge_free = Mock(brain_server_url='http://127.0.0.1:8100', voice_session=VoiceSession())
        bridge_free.get_status.return_value = {}
        bridge_free.interact_text.return_value = {'brain': {'reply_text': '我能听到'}, 'tool_executions': []}
        with patch('web_console.state_bridge._http_post_multipart', return_value={'text': '能听到吗'}):
            out_free = TourConsoleBridge.interact_audio(bridge_free, b'test', audio_source='onboard_mic')
            self.assertFalse(out_free.get('ignored', False))
            bridge_free.interact_text.assert_called_once()

        with self.assertRaises(ValueError):
            check_audio_destination('http://127.0.0.1@external.example:8100')

    def test_combined_turn_executes_only_stop(self):
        bridge = Mock()
        bridge.execute_command.return_value = {'result': {'success': True}}
        result = TourConsoleBridge._dispatch_tool_calls(bridge, [{'name': 'move_relative'}, {'name': 'stop_motion'},
                                                                {'name': 'stop_motion'}, {'name': 'navigate_to_room'}])
        bridge.execute_command.assert_called_once_with('stop_motion')
        self.assertEqual([r['result']['success'] for r in result], [False, True, True, False])

