import { useEffect, useState } from 'react';
import { consoleApi } from '../services/api';
import type { PromptSection, SystemPromptConfig } from '../types/console';

const sections: [PromptSection, string][] = [
  ['persona', '人设'], ['tour_rules', '导览规则'], ['safety', '安全边界'], ['spoken_style', '口语风格'],
];

export function SystemPromptPanel() {
  const [config, setConfig] = useState<SystemPromptConfig | null>(null);
  const [draft, setDraft] = useState<SystemPromptConfig['sections'] | null>(null);
  const [busy, setBusy] = useState(true);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const apply = (data: SystemPromptConfig) => {
    setConfig(data);
    setDraft(data.sections);
  };
  useEffect(() => {
    let active = true;
    consoleApi.getSystemPrompt().then((data) => { if (active) apply(data); })
      .catch((err: Error) => { if (active) setError(err.message); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, []);

  const update = async (action: 'save' | 'reset' | 'reload') => {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const data = await (action === 'reset' ? consoleApi.resetSystemPrompt()
        : action === 'save' && draft ? consoleApi.saveSystemPrompt(draft) : consoleApi.getSystemPrompt());
      apply(data);
      setNotice(action === 'reset' ? '已恢复默认；下一轮对话生效。'
        : action === 'save' ? '已保存；下一轮对话生效。' : '已重新读取。');
    } catch (err) {
      setError(err instanceof Error ? err.message : '提示词操作失败');
    } finally {
      setBusy(false);
    }
  };

  const dirty = !!draft && sections.some(([k]) => draft[k] !== config?.sections[k]);
  const textClass = 'w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 p-2 text-xs';
  return (
    <section className="glass-panel rounded-2xl p-4 space-y-3" aria-label="提示词管理">
      <h2 className="text-sm font-bold">提示词管理</h2>
      <p className="text-xs text-slate-500">
        修改由 5090 Brain 保存并在下一轮对话生效。可使用 {'{scene_scope}'} 与 {'{audience_level}'} 占位符；工具协议与执行校验不可编辑。
      </p>
      {error && <p role="alert" className="text-xs text-rose-600">{error}</p>}
      {notice && <p role="status" className="text-xs text-emerald-600">{notice}</p>}
      {config?.source === 'invalid_override' && <p className="text-xs text-amber-600">本地覆盖无效，目前使用默认提示词。</p>}
      {busy && !draft && <p role="status" className="text-xs">正在读取 5090 Brain 配置…</p>}
      {draft && sections.map(([key, title]) => (
        <label key={key} className="block space-y-1 text-xs font-medium">
          <span>{title}</span>
          <textarea className={textClass} rows={key === 'safety' ? 5 : 3} maxLength={4000} disabled={busy}
            data-testid={`prompt-section-${key}`} value={draft[key]}
            onChange={(e) => setDraft({ ...draft, [key]: e.target.value })} />
        </label>
      ))}
      {config && <details>
        <summary className="cursor-pointer text-xs font-semibold">工具协议（只读）</summary>
        <textarea aria-label="工具协议（只读）" data-testid="prompt-protocol" readOnly rows={7} value={config.tool_protocol} className={textClass} />
      </details>}
      <div className="flex flex-wrap gap-2 text-xs">
        <button type="button" data-testid="prompt-save" disabled={busy || !dirty || !draft || sections.some(([k]) => !draft[k].trim())}
          onClick={() => void update('save')} className="rounded-lg btn-accent-grad px-3 py-2 disabled:opacity-40">保存并热生效</button>
        <button type="button" data-testid="prompt-reset" disabled={busy || !config}
          onClick={() => void update('reset')} className="rounded-lg border border-slate-400/40 px-3 py-2 disabled:opacity-40">恢复默认</button>
        <button type="button" disabled={busy} onClick={() => void update('reload')} className="rounded-lg px-3 py-2">重新读取</button>
      </div>
    </section>
  );
}
