import type { BrainProfile, RoomInfo } from '../types/console';

export const PROFILE_OPTIONS: { value: BrainProfile; label: string }[] = [
  { value: 'modular_bonsai_27b_nothink', label: '路线 1B：Bonsai-27B 极速（主力）' },
  { value: 'modular_bonsai_27b_medium', label: '路线 1A：Bonsai-27B 思考' },
];

// Clean architectural skeleton of 18F rooms (live room names, summaries & POIs are fetched via GET /api/rooms
// after real lab materials are bound via AI Knowledge Binding or Scene Annotation).
export const LAB_ROOMS: RoomInfo[] = [
  { room_id: '1801', name: '待录入资料', zone: 'east_wing', summary: '', devices: [] },
  { room_id: '1802', name: '待录入资料', zone: 'east_wing', summary: '', devices: [] },
  { room_id: '1803', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1804', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1805', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1806', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1807', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1808', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1809', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1810', name: '待录入资料', zone: 'south_wing', summary: '', devices: [] },
  { room_id: '1811', name: '待录入资料', zone: 'west_wing', summary: '', devices: [] },
  { room_id: '1812', name: '待录入资料', zone: 'west_wing', summary: '', devices: [] },
  { room_id: '1813', name: '待录入资料', zone: 'north_wing', summary: '', devices: [] },
  { room_id: '1814', name: '待录入资料', zone: 'north_wing', summary: '', devices: [] },
];
