import unittest
from unittest.mock import AsyncMock

from brain_server.factory import BrainAdapterManager
from brain_server.schemas import BrainRequest, BrainResponse, ToolCall


class TestVoiceGuard(unittest.IsolatedAsyncioTestCase):
    async def test_llm_autonomy_with_safety_bounds(self):
        manager = BrainAdapterManager.__new__(BrainAdapterManager)
        manager.active_backend = 'test'
        adapter = AsyncMock()
        manager.adapters = {'test': adapter}

        # Emergency stops still short-circuit immediately without LLM latency.
        for stop_q in ('停下，不要走两步', '急停', '别动'):
            stop = await manager.interact(BrainRequest(stop_q))
            self.assertEqual([c.name for c in stop.tool_calls], ['stop_motion'])
        adapter.interact.assert_not_awaited()

        # Natural Chinese phrasing reaches the LLM instead of being blocked by regex.
        adapter.interact.return_value = BrainResponse(
            '好的，我向前走两步。',
            'test',
            True,
            1.0,
            0.0,
            tool_calls=[ToolCall('move_relative', {'dx_m': 0.70, 'dy_m': 0.0})],
        )
        res = await manager.interact(BrainRequest('走两步往前'))
        adapter.interact.assert_awaited()
        self.assertEqual(res.reply_text, '好的，我向前走两步。')
        self.assertEqual(res.tool_calls[0].arguments, {'dx_m': 0.70, 'dy_m': 0.0})

        # Multi-step autonomous plans and polite queries are preserved, with numeric bounds clamped safely.
        adapter.interact.return_value = BrainResponse(
            '好的，我先左转再往前走一点。',
            'test',
            True,
            1.0,
            0.0,
            tool_calls=[
                ToolCall('turn_body', {'angle_deg': 30.0}),
                ToolCall('move_relative', {'dx_m': 5.0, 'dy_m': 0.8}),
            ],
        )
        res_clamped = await manager.interact(
            BrainRequest('你可以先左转一点，再往前走吗？', robot_telemetry={'unbounded_motion': False})
        )
        self.assertEqual(res_clamped.tool_calls[0].arguments, {'angle_deg': 30.0})
        self.assertEqual(res_clamped.tool_calls[1].arguments, {'dx_m': 1.0, 'dy_m': 0.4})

        # Unbounded mode allows longer bounded distance up to 15m.
        adapter.interact.return_value = BrainResponse(
            '好的，向前移动 4 米。',
            'test',
            True,
            1.0,
            0.0,
            tool_calls=[ToolCall('move_relative', {'dx_m': 4.0, 'dy_m': 0.0})],
        )
        res_unbounded = await manager.interact(
            BrainRequest('往前走四米', robot_telemetry={'unbounded_motion': True})
        )
        self.assertEqual(res_unbounded.tool_calls[0].arguments, {'dx_m': 4.0, 'dy_m': 0.0})

