// OpenAI-compatible endpoint backend for the app: instead of running models on
// the bundled engine, chat requests are streamed from any server that speaks
// /v1/models and /v1/chat/completions (llama-swap, llama.cpp, LM Studio, ...).
// Also runs an OpenAI function-calling agent loop for read/write/edit/find/
// shell/browser/ask tools with the app's approval + question UI.

import {
  AGENT_TOOLS,
  AgentCfg,
  DocResult,
  KIND,
  LABEL,
  LocalTools,
  ToolHost,
  ToolOut,
  canonicalName,
  clipText,
  coerceArgs,
  deniedOut,
  errOut,
  needsApproval,
  parseAgentConfig,
  previewOf,
  toolSystemPrompt,
} from './remoteTools';

export interface RemoteCfg {
  enabled: boolean;
  baseUrl: string;
  apiKey: string;
  model: string;
}

export interface RemoteState {
  enabled: boolean;
  baseUrl: string;
  apiKey: string;
  model: string;
  models: string[];
  error: string | null;
}

export interface RemoteDeps {
  readDoc: ToolHost['readDoc'];
  writeDoc: ToolHost['writeDoc'];
  browser: ToolHost['browser'];
  defaultWorkspace: ToolHost['defaultWorkspace'];
}

export const REMOTE_PREFIX = 'remote:';
export const fullId = (id: string): string => `${REMOTE_PREFIX}${id}`;
export const stripPrefix = (id: string): string => (id.startsWith(REMOTE_PREFIX) ? id.slice(REMOTE_PREFIX.length) : id);

/** Accepts "host:port", "http://host:port" or ".../v1" and returns the ".../v1" base URL. */
export function normalizeBase(raw: string | undefined | null): string {
  let s = (raw ?? '').trim();
  if (!s) return '';
  if (!/^https?:\/\//i.test(s)) s = `http://${s}`;
  s = s.replace(/\/+$/, '');
  if (!/\/v1$/i.test(s)) s = `${s}/v1`;
  return s;
}

const errText = (e: unknown): string => {
  if (e instanceof Error) {
    const cause = (e as { cause?: unknown }).cause;
    if (cause && typeof cause === 'object') {
      const c = cause as { code?: unknown; message?: unknown; errors?: unknown };
      const first = Array.isArray(c.errors) && c.errors.length && c.errors[0] && typeof c.errors[0] === 'object' ? (c.errors[0] as { code?: unknown; message?: unknown }) : c;
      const detail = typeof first.code === 'string' && first.code ? first.code : typeof first.message === 'string' && first.message && !/fetch failed/i.test(first.message) ? first.message : '';
      if (detail) return `${e.message} (${detail})`;
    }
    return e.message;
  }
  return String(e);
};

function cleanHttpError(status: number, body: string): string {
  const text = body.trim();
  if (text) {
    try {
      const j = JSON.parse(text) as { error?: unknown; message?: unknown; detail?: unknown };
      const err = j.error;
      const msg = typeof err === 'string' ? err : err && typeof err === 'object' && 'message' in err ? String((err as { message?: unknown }).message ?? '') : typeof j.message === 'string' ? j.message : typeof j.detail === 'string' ? j.detail : text;
      if (msg) return `HTTP ${status}: ${msg.slice(0, 400)}`;
    } catch {
      return `HTTP ${status}: ${text.slice(0, 300)}`;
    }
  }
  return `HTTP ${status}`;
}

function authHeaders(cfg: RemoteCfg, extra: Record<string, string> = {}): Record<string, string> {
  return { ...(cfg.apiKey ? { Authorization: `Bearer ${cfg.apiKey}` } : {}), ...extra };
}

export async function fetchModels(cfg: RemoteCfg, timeoutMs = 6000): Promise<string[]> {
  const base = normalizeBase(cfg.baseUrl);
  if (!base) throw new Error('No endpoint URL is set');
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${base}/models`, { headers: authHeaders(cfg, { Accept: 'application/json' }), signal: ctrl.signal });
    const text = await res.text();
    if (!res.ok) throw new Error(cleanHttpError(res.status, text));
    let j: unknown;
    try {
      j = JSON.parse(text);
    } catch {
      throw new Error('The endpoint did not return JSON for /models');
    }
    const list = Array.isArray(j)
      ? j
      : j && typeof j === 'object' && Array.isArray((j as { data?: unknown }).data)
        ? ((j as { data: unknown[] }).data)
        : j && typeof j === 'object' && Array.isArray((j as { models?: unknown }).models)
          ? ((j as { models: unknown[] }).models)
          : [];
    const ids = list
      .map((x) => (typeof x === 'string' ? x : x && typeof x === 'object' ? String((x as { id?: unknown; name?: unknown; model?: unknown }).id ?? (x as { name?: unknown }).name ?? (x as { model?: unknown }).model ?? '') : ''))
      .filter((x) => x.length > 0);
    return Array.from(new Set(ids));
  } catch (e) {
    throw new Error(errText(e));
  } finally {
    clearTimeout(timer);
  }
}

interface WireMsg {
  role: string;
  content?: unknown;
  tool_calls?: unknown[];
  tool_call_id?: string;
}

/** Convert the renderer's chat history ({role, content, images?, tool_calls?}) into OpenAI messages. */
export function toOpenAIMessages(input: unknown): WireMsg[] {
  const arr = Array.isArray(input) ? input : [];
  const out: WireMsg[] = [];
  let pending: string[] = [];
  let seq = 0;
  for (const raw of arr) {
    if (!raw || typeof raw !== 'object') continue;
    const m = raw as Record<string, unknown>;
    const role = typeof m.role === 'string' ? m.role : 'user';
    const content = m.content;
    const text = typeof content === 'string' ? content : content == null ? '' : JSON.stringify(content);
    if (role === 'assistant') {
      pending = [];
      const legacy = Array.isArray(m.tool_calls) ? m.tool_calls : [];
      if (legacy.length) {
        const calls: Record<string, unknown>[] = [];
        for (const item of legacy) {
          if (!item || typeof item !== 'object') continue;
          const t = item as { id?: unknown; type?: unknown; function?: { name?: unknown; arguments?: unknown }; name?: unknown; args?: unknown };
          const id = typeof t.id === 'string' && t.id ? t.id : `hist_${++seq}`;
          const name = t.function ? String(t.function.name ?? '') : String(t.name ?? '');
          const rawArgs = t.function ? typeof t.function.arguments === 'string' ? t.function.arguments : JSON.stringify(t.function.arguments ?? {}) : JSON.stringify(t.args ?? {});
          if (!name) continue;
          pending.push(id);
          calls.push({ id, type: 'function', function: { name, arguments: rawArgs || '{}' } });
        }
        if (calls.length) out.push({ role: 'assistant', content: text, tool_calls: calls });
        else out.push({ role: 'assistant', content: text });
        continue;
      }
      out.push({ role: 'assistant', content: text });
      continue;
    }
    if (role === 'tool') {
      if (typeof m.tool_call_id === 'string' && m.tool_call_id) {
        out.push({ role: 'tool', tool_call_id: m.tool_call_id, content: text });
        continue;
      }
      const id = pending.shift();
      if (id) out.push({ role: 'tool', tool_call_id: id, content: text });
      else out.push({ role: 'user', content: `[Tool result]\n${text}` });
      continue;
    }
    pending = [];
    const imgs = Array.isArray(m.images) ? m.images.filter((x): x is string => typeof x === 'string' && x.length > 0) : [];
    if (imgs.length) {
      out.push({ role, content: [{ type: 'text', text }, ...imgs.map((url) => ({ type: 'image_url', image_url: { url } }))] });
    } else {
      out.push({ role, content: text });
    }
  }
  return out;
}

const estimateTokens = (messages: WireMsg[]): number => Math.max(1, Math.round(JSON.stringify(messages).length / 4));

function makePlan(ids: string[], cfg: RemoteCfg, err: string | null): Record<string, unknown> {
  const all = ids.length ? ids : cfg.model ? [cfg.model] : [];
  const chosen = cfg.model && all.includes(cfg.model) ? cfg.model : all[0];
  const models = all.map((id) => ({
    id: fullId(id),
    name: id,
    short: id,
    maker: 'OpenAI-compatible endpoint',
    released: '',
    context: 'Endpoint context',
    blurb: `Served by ${normalizeBase(cfg.baseUrl)}`,
    aa_index: null,
    available_in: '',
    fits: true,
    best: id === chosen,
    fastest: false,
    runs: true,
    tools: true,
    context_max: 131072,
    context_max_model: 131072,
  }));
  const warning = err
    ? [{ level: 'warn', title: 'Endpoint not reachable', text: `Could not list models from ${normalizeBase(cfg.baseUrl)}: ${err}` }]
    : [{ level: 'info', title: 'OpenAI-compatible endpoint', text: `Chat models come from ${normalizeBase(cfg.baseUrl)} instead of the built-in engine.` }];
  return {
    tier: { gpu_class: 'endpoint', headline: `OpenAI-compatible endpoint · ${normalizeBase(cfg.baseUrl)}`, primary_target: false },
    budget: { cpu_only: false, usable_vram_gb: 0, ram_total_gb: 0, ram_budget_gb: 0, gpu_bw_gbs: 0, ram_bw_gbs: 0, pcie_gbs: 0, measured: false },
    warnings: warning,
    models,
    estimate_note: 'Models and speeds come from the OpenAI-compatible endpoint you configured in Settings.',
  };
}

interface Usage {
  prompt_tokens?: number;
  completion_tokens?: number;
}

interface ParsedCall {
  wireId: string;
  name: string;
  rawArgs: string;
}

interface TurnResult {
  text: string;
  toolCalls: ParsedCall[];
  finish: string | null;
  prompt?: number;
  completion?: number;
  chunks: number;
}

interface Decision {
  allow: boolean;
  always: boolean;
  aborted: boolean;
}

interface StreamHandlers {
  onThink: (text: string) => void;
  onText: (text: string) => void;
  onUsage: (u: Usage | undefined) => void;
  onFinish: (finish: string) => void;
  onToolDelta: (index: number, id: string | undefined, name: string | undefined, args: string | undefined) => void;
  onFullToolCalls: (calls: { id?: string; name?: string; args?: string }[]) => void;
}

const MAX_STEPS = 30;

export class RemoteProvider {
  private ctrl = new Map<string, AbortController>();
  private decisions = new Map<string, (d: Decision) => void>();
  private answers = new Map<string, (text: string | null) => void>();
  private cache: { base: string; key: string; at: number; ids: string[] } | null = null;
  private loaded: string | null = null;
  private loadedCtx = 0;
  private readonly tools: LocalTools;

  constructor(private readonly emit: (m: Record<string, unknown>) => void, private readonly rememberModel: (model: string) => void, private readonly deps: RemoteDeps) {
    this.tools = new LocalTools({
      emit: (m) => this.emit(m),
      readDoc: deps.readDoc,
      writeDoc: deps.writeDoc,
      browser: deps.browser,
      defaultWorkspace: deps.defaultWorkspace,
    });
  }

  on(cfg: RemoteCfg): boolean {
    return !!cfg.enabled;
  }

  private async list(cfg: RemoteCfg, force: boolean): Promise<string[]> {
    const base = normalizeBase(cfg.baseUrl);
    const now = Date.now();
    if (!force && this.cache && this.cache.base === base && this.cache.key === cfg.apiKey && now - this.cache.at < 15_000) return this.cache.ids;
    const ids = await fetchModels(cfg);
    this.cache = { base, key: cfg.apiKey, at: now, ids };
    return ids;
  }

  async state(cfg: RemoteCfg, force = false): Promise<RemoteState> {
    let models: string[] = [];
    let error: string | null = null;
    try {
      models = await this.list(cfg, force);
    } catch (e) {
      error = errText(e);
      if (this.cache && this.cache.base === normalizeBase(cfg.baseUrl)) models = this.cache.ids;
    }
    return { enabled: cfg.enabled, baseUrl: normalizeBase(cfg.baseUrl), apiKey: cfg.apiKey, model: cfg.model, models, error };
  }

  reset(): void {
    for (const gen of [...this.ctrl.keys()]) {
      this.ctrl.get(gen)?.abort();
      this.releasePending(gen);
    }
    this.ctrl.clear();
    this.loaded = null;
    this.loadedCtx = 0;
  }

  private pkey(gen: string, call: string): string {
    return `${gen}\u0000${call}`;
  }

  private releasePending(gen: string): void {
    const prefix = `${gen}\u0000`;
    for (const [k, fn] of [...this.decisions]) {
      if (!k.startsWith(prefix)) continue;
      this.decisions.delete(k);
      fn({ allow: false, always: false, aborted: true });
    }
    for (const [k, fn] of [...this.answers]) {
      if (!k.startsWith(prefix)) continue;
      this.answers.delete(k);
      fn(null);
    }
  }

  private waitDecision(gen: string, call: string, signal: AbortSignal): Promise<Decision> {
    if (signal.aborted) return Promise.resolve({ allow: false, always: false, aborted: true });
    return new Promise<Decision>((resolve) => {
      this.decisions.set(this.pkey(gen, call), resolve);
    });
  }

  private waitAnswer(gen: string, call: string, signal: AbortSignal): Promise<string | null> {
    if (signal.aborted) return Promise.resolve(null);
    return new Promise<string | null>((resolve) => {
      this.answers.set(this.pkey(gen, call), resolve);
    });
  }

  private stateEvent(reason: string): Record<string, unknown> {
    return { type: 'model_state', loaded: this.loaded !== null, model: this.loaded, context: this.loaded ? this.loadedCtx : 0, variant: null, turbo: false, image: false, image_busy: false, reason };
  }

  /** Handle a message coming from the renderer. Returns true when the endpoint backend owns it. */
  handle(msg: Record<string, unknown>, cfg: RemoteCfg): boolean {
    const type = String(msg.type ?? '');
    switch (type) {
      case 'generate':
        this.startGenerate(msg, cfg);
        return true;
      case 'load': {
        const full = String(msg.model ?? '');
        const model = stripPrefix(full);
        if (!model) {
          this.emit({ type: 'error', id: msg.id, message: 'Pick a model for the endpoint in Settings → OpenAI endpoint.' });
          return true;
        }
        this.loaded = full;
        this.loadedCtx = Number(msg.context) || 0;
        this.emit({ type: 'load_start', model: full });
        this.emit(this.stateEvent('load'));
        return true;
      }
      case 'unload': {
        for (const gen of [...this.ctrl.keys()]) {
          this.ctrl.get(gen)?.abort();
          this.releasePending(gen);
        }
        const had = this.loaded !== null;
        this.loaded = null;
        this.loadedCtx = 0;
        if (had) this.emit(this.stateEvent('unload'));
        return true;
      }
      case 'cancel': {
        const gen = String(msg.id ?? '');
        this.ctrl.get(gen)?.abort();
        this.releasePending(gen);
        return true;
      }
      case 'hello':
        void this.sendHello(msg, cfg);
        return true;
      case 'recommend':
        void this.sendRecommend(msg, cfg);
        return true;
      case 'memory':
        this.emit({ type: 'memory', ram_mb: Math.round(process.memoryUsage().rss / 1048576), vram_mb: null, loaded: this.loaded !== null, model: this.loaded });
        return true;
      case 'prime':
      case 'config':
        return true;
      case 'tool_decision': {
        const key = this.pkey(String(msg.id ?? ''), String(msg.call ?? ''));
        const fn = this.decisions.get(key);
        if (fn) {
          this.decisions.delete(key);
          fn({ allow: !!msg.allow, always: !!msg.always, aborted: false });
        }
        return true;
      }
      case 'tool_answer': {
        const key = this.pkey(String(msg.id ?? ''), String(msg.call ?? ''));
        const fn = this.answers.get(key);
        if (fn) {
          this.answers.delete(key);
          fn(String(msg.text ?? ''));
        }
        return true;
      }
      case 'task_output': {
        const task = String(msg.task ?? '');
        this.emit({ type: 'task_output', id: msg.id, task, text: this.tools.taskOutput(task) });
        return true;
      }
      case 'task_stop': {
        const ok = this.tools.stopTask(String(msg.task ?? ''));
        this.emit({ type: 'task_stopped', id: msg.id, ok });
        return true;
      }
      default:
        return false;
    }
  }

  private async sendHello(msg: Record<string, unknown>, cfg: RemoteCfg): Promise<void> {
    const id = msg.id;
    let ids: string[] = [];
    let error: string | null = null;
    try {
      ids = await this.list(cfg, false);
    } catch (e) {
      error = errText(e);
    }
    const downloaded = ids.map(fullId);
    if (!downloaded.length && cfg.model) downloaded.push(fullId(cfg.model));
    this.emit({ type: 'hello', id, engine: 'openai-endpoint', version: 'remote', protocol: 1, downloaded, endpoint: normalizeBase(cfg.baseUrl), error });
    this.emit(this.stateEvent('status'));
  }

  private async sendRecommend(msg: Record<string, unknown>, cfg: RemoteCfg): Promise<void> {
    const id = msg.id;
    let ids: string[] = [];
    let err: string | null = null;
    try {
      ids = await this.list(cfg, true);
    } catch (e) {
      err = errText(e);
    }
    this.emit({ type: 'plan', id, plan: makePlan(ids, cfg, err) });
    if (err) this.emit({ type: 'error', message: `OpenAI endpoint: ${err}` });
  }

  private startGenerate(msg: Record<string, unknown>, cfg: RemoteCfg): void {
    const id = String(msg.id ?? '');
    const full = String(msg.model ?? '');
    const model = stripPrefix(full);
    if (!model) {
      this.emit({ type: 'error', id, message: 'No model selected for the OpenAI-compatible endpoint. Open Settings → OpenAI endpoint.' });
      return;
    }
    if (!normalizeBase(cfg.baseUrl)) {
      this.emit({ type: 'error', id, message: 'No endpoint URL is set. Open Settings → OpenAI endpoint.' });
      return;
    }
    if (model !== cfg.model) this.rememberModel(model);
    this.loaded = full;
    this.loadedCtx = Number(msg.context) || this.loadedCtx;
    this.emit(this.stateEvent('generate'));
    this.emit({ type: 'gen_start', id });
    void this.stream(id, model, msg.messages, cfg, msg.agent);
  }

  private async stream(id: string, model: string, rawMessages: unknown, cfg: RemoteCfg, rawAgent: unknown): Promise<void> {
    const ctrl = new AbortController();
    this.ctrl.set(id, ctrl);
    const openai = toOpenAIMessages(rawMessages);
    const agent = parseAgentConfig(rawAgent, this.deps.defaultWorkspace);
    const tools = agent ? AGENT_TOOLS : undefined;
    const msgs: WireMsg[] = [...openai];
    if (agent) msgs.unshift({ role: 'system', content: toolSystemPrompt(agent) });
    const t0 = Date.now();
    let firstAt: number | null = null;
    const markFirst = (): void => {
      if (firstAt === null) firstAt = Date.now();
    };
    let totalOut = 0;
    let lastPrompt: number | undefined;
    let lastCompletion: number | undefined;
    let lastFinish: string | null = null;
    let cancelled = false;
    const always = new Set<string>(agent?.allow ?? []);
    const counters = { webCalls: 0 };
    const webStart = Date.now();
    let callSeq = 0;
    try {
      for (let step = 0; step < MAX_STEPS; step++) {
        if (ctrl.signal.aborted) {
          cancelled = true;
          break;
        }
        const turn = await this.streamTurn(id, model, msgs, cfg, tools, ctrl.signal, markFirst);
        totalOut += turn.completion ?? turn.chunks;
        if (turn.prompt !== undefined) lastPrompt = turn.prompt;
        lastCompletion = turn.completion ?? turn.chunks;
        lastFinish = turn.finish;
        if (!agent || !turn.toolCalls.length) break;
        msgs.push({
          role: 'assistant',
          content: turn.text || '',
          tool_calls: turn.toolCalls.map((tc) => ({ id: tc.wireId, type: 'function', function: { name: tc.name, arguments: tc.rawArgs || '{}' } })),
        });
        for (const tc of turn.toolCalls) {
          const cid = `c${++callSeq}`;
          const out = await this.executeTool(id, cid, tc, agent, always, ctrl.signal, counters, webStart);
          msgs.push({ role: 'tool', tool_call_id: tc.wireId, content: out.model || '(no output)' });
          if (ctrl.signal.aborted) {
            cancelled = true;
            break;
          }
        }
        if (cancelled) break;
        this.emit({ type: 'turn_end', id, step: step + 1, calls: turn.toolCalls.length, retry: 0 });
      }
    } catch (e) {
      if (ctrl.signal.aborted) {
        cancelled = true;
      } else {
        this.ctrl.delete(id);
        this.releasePending(id);
        this.emit({ type: 'error', id, message: `OpenAI endpoint: ${errText(e)}` });
        return;
      }
    }
    this.ctrl.delete(id);
    this.releasePending(id);
    const prompt = lastPrompt ?? estimateTokens(openai);
    const completion = lastCompletion ?? totalOut;
    const doneAt = Date.now();
    const secs = Math.max(0.001, (doneAt - (firstAt ?? t0)) / 1000);
    this.emit({
      type: 'done',
      id,
      cancelled,
      stats: {
        tokens: totalOut,
        context_full: lastFinish === 'length',
        context_used: (lastPrompt ?? prompt) + completion,
        ttft_ms: firstAt !== null ? firstAt - t0 : 0,
        tok_s: totalOut > 1 ? (totalOut - 1) / secs : 0,
        prompt_tokens: prompt,
        prefilled_tokens: 0,
      },
    });
  }

  private async streamTurn(id: string, model: string, msgs: WireMsg[], cfg: RemoteCfg, tools: unknown[] | undefined, signal: AbortSignal, markFirst: () => void): Promise<TurnResult> {
    const base = normalizeBase(cfg.baseUrl);
    const headers = authHeaders(cfg, { 'Content-Type': 'application/json', Accept: 'text/event-stream, application/json' });
    const toolAcc = new Map<number, { id: string; name: string; args: string }>();
    let text = '';
    let thinking = false;
    let thinkClosed = false;
    let finish: string | null = null;
    let usagePrompt: number | undefined;
    let usageCompletion: number | undefined;
    let chunks = 0;
    const openThinkDone = (): void => {
      if (thinking && !thinkClosed) {
        thinkClosed = true;
        this.emit({ type: 'tokens', id, text: '', count: 0, think: true, think_done: true });
      }
    };
    const pushThink = (t: string): void => {
      if (!t) return;
      markFirst();
      thinking = true;
      this.emit({ type: 'tokens', id, text: t, count: 1, think: true });
    };
    const pushText = (t: string): void => {
      if (!t) return;
      markFirst();
      openThinkDone();
      chunks += 1;
      text += t;
      this.emit({ type: 'tokens', id, text: t, count: 1 });
    };
    const mergeTool = (index: number, tc: { id?: string; name?: string; args?: string }): void => {
      let acc = toolAcc.get(index);
      if (!acc) {
        acc = { id: '', name: '', args: '' };
        toolAcc.set(index, acc);
      }
      if (tc.id) acc.id = tc.id;
      if (tc.name && acc.name !== tc.name) acc.name += tc.name;
      if (tc.args) acc.args += tc.args;
    };
    const handlers: StreamHandlers = {
      onThink: pushThink,
      onText: pushText,
      onUsage: (u) => {
        if (!u) return;
        if (typeof u.prompt_tokens === 'number') usagePrompt = u.prompt_tokens;
        if (typeof u.completion_tokens === 'number') usageCompletion = u.completion_tokens;
      },
      onFinish: (f) => {
        finish = f;
      },
      onToolDelta: (index, tid, name, args) => mergeTool(index, { id: tid, name, args }),
      onFullToolCalls: (calls) => calls.forEach((c, i) => mergeTool(i, c)),
    };
    const body: Record<string, unknown> = { model, messages: msgs, stream: true, stream_options: { include_usage: true } };
    if (tools) {
      body.tools = tools;
      body.tool_choice = 'auto';
    }
    const post = (payload: Record<string, unknown>): Promise<Response> => fetch(`${base}/chat/completions`, { method: 'POST', headers, body: JSON.stringify(payload), signal });
    let res = await post(body);
    if (!res.ok) {
      const errBody = await res.text().catch(() => '');
      if (res.status === 400 && /stream_options|include_usage/i.test(errBody)) {
        const retry = { ...body };
        delete retry.stream_options;
        res = await post(retry);
        if (!res.ok) throw new Error(cleanHttpError(res.status, await res.text().catch(() => '')));
      } else {
        throw new Error(cleanHttpError(res.status, errBody));
      }
    }
    await this.consume(res, handlers);
    openThinkDone();
    const toolCalls: ParsedCall[] = [];
    for (const i of [...toolAcc.keys()].sort((a, b) => a - b)) {
      const acc = toolAcc.get(i)!;
      if (!acc.name) continue;
      toolCalls.push({ wireId: acc.id || `call_${id}_${i}`, name: acc.name, rawArgs: acc.args || '{}' });
    }
    return { text, toolCalls, finish, prompt: usagePrompt, completion: usageCompletion, chunks };
  }

  private async executeTool(
    id: string,
    cid: string,
    tc: ParsedCall,
    cfg: AgentCfg,
    always: Set<string>,
    signal: AbortSignal,
    counters: { webCalls: number },
    webStart: number,
  ): Promise<ToolOut> {
    const orig = tc.name.trim();
    const canonical = canonicalName(orig);
    let args: Record<string, string> = {};
    let parseError: string | null = null;
    try {
      args = coerceArgs(canonical, orig, tc.rawArgs);
    } catch (e) {
      parseError = e instanceof Error ? e.message : String(e);
    }
    const kind = KIND[canonical] ?? 'other';
    const label = LABEL[canonical] ?? 'Tool';
    const uiArgs: Record<string, string> = {};
    for (const [k, v] of Object.entries(args)) if (k !== 'brief') uiArgs[k] = v;
    const base = { id, call: cid, name: canonical, kind, label, args: uiArgs };
    this.emit({ type: 'tool_call', ...base });
    if (parseError || !KIND[canonical]) {
      const out = errOut(label, parseError ?? `there is no tool called ${orig}`);
      this.emit({ type: 'tool_result', id, call: cid, ok: false, title: out.title, detail: out.detail, model: out.model, added: 0, removed: 0, ms: 0 });
      return out;
    }
    if (needsApproval(canonical, args, cfg, always)) {
      this.emit({ type: 'tool_ask', ...base, preview: previewOf(canonical, args, cfg) });
      const d = await this.waitDecision(id, cid, signal);
      if (d.aborted || !d.allow) {
        const out = deniedOut(label);
        this.emit({ type: 'tool_result', id, call: cid, ok: false, denied: true, title: out.title, detail: '', model: out.model, added: 0, removed: 0, ms: 0 });
        return out;
      }
      if (d.always) always.add(canonical);
    }
    this.emit({ type: 'tool_start', id, call: cid });
    const t0 = Date.now();
    let out: ToolOut;
    try {
      if (canonical === 'ask') {
        const q = args.question ?? '';
        this.emit({ type: 'tool_question', ...base, question: q });
        const ans = await this.waitAnswer(id, cid, signal);
        out = ans === null ? errOut('No answer', 'The user did not answer.') : { ok: true, title: 'You answered', detail: ans, model: `The user answered: ${ans}`, added: 0, removed: 0 };
      } else if (canonical === 'browser') {
        out = await this.runBrowser(args, cfg, counters, webStart);
      } else {
        out = await this.tools.exec(canonical, args, cfg);
      }
    } catch (e) {
      out = errOut(label, e instanceof Error ? e.message : String(e));
    }
    this.emit({
      type: 'tool_result',
      id,
      call: cid,
      ok: out.ok,
      title: out.title,
      detail: out.detail,
      model: out.model,
      path: out.path ?? null,
      added: out.added ?? 0,
      removed: out.removed ?? 0,
      ms: Date.now() - t0,
    });
    return out;
  }

  private async runBrowser(args: Record<string, string>, cfg: AgentCfg, counters: { webCalls: number }, webStart: number): Promise<ToolOut> {
    const action = (args.action ?? '').trim().toLowerCase();
    if (['search', 'open', 'newtab', 'web_search', 'web_fetch'].includes(action)) {
      if (counters.webCalls >= cfg.webMax) return errOut('Web lookup limit', `The research limit of ${cfg.webMax} web lookups is reached. Answer with what you have found or ask the user.`);
      if (Date.now() - webStart > cfg.webSecs * 1000) return errOut('Web time limit', 'The research time limit is reached. Answer with what you have found.');
      counters.webCalls += 1;
    }
    const a: Record<string, string> = {};
    for (const [k, v] of Object.entries(args)) if (v !== undefined) a[k] = String(v);
    const timeoutMs = action === 'download' ? 150000 : 60000;
    let r: DocResult;
    try {
      r = await Promise.race([
        this.deps.browser(a, { workspace: cfg.workspace }),
        new Promise<DocResult>((resolve) => setTimeout(() => resolve({ ok: false, text: 'The page took too long and was skipped. Try another page or answer with what you have.', title: 'Page timed out' }), timeoutMs)),
      ]);
    } catch (e) {
      r = { ok: false, text: e instanceof Error ? e.message : String(e), title: 'Browser error' };
    }
    const text = r.text ?? '';
    const title = r.title || (action === 'search' || action === 'web_search' ? `Searched the web for “${args.query ?? ''}”` : `Opened ${args.url ?? args.ref ?? ''}`);
    const modelText = r.model ?? (text.length > 6000 ? clipText(text, 6000) : text);
    return { ok: r.ok, title, detail: text, model: r.ok ? modelText : `Error: ${text}`, path: r.path, added: r.added ?? 0, removed: r.removed ?? 0 };
  }

  private async consume(res: Response, handlers: StreamHandlers): Promise<void> {
    const ct = (res.headers.get('content-type') ?? '').toLowerCase();
    const body = res.body;
    if (!body) throw new Error('The endpoint returned an empty response');
    if (ct.includes('application/json') || ct.includes('application/problem+json')) {
      const j = (await res.json()) as Record<string, any>;
      if (j?.error) throw new Error(String(j.error?.message ?? j.error));
      const ch = Array.isArray(j?.choices) ? j.choices[0] : null;
      const msg = ch?.message ?? {};
      const reason = typeof msg.reasoning_content === 'string' ? msg.reasoning_content : typeof msg.reasoning === 'string' ? msg.reasoning : '';
      if (reason) handlers.onThink(reason);
      const content = typeof msg.content === 'string' ? msg.content : Array.isArray(msg.content) ? msg.content.map((p: any) => (typeof p?.text === 'string' ? p.text : '')).join('') : '';
      if (content) handlers.onText(content);
      const tcs = Array.isArray(msg.tool_calls) ? msg.tool_calls : msg.function_call ? [{ id: '', function: msg.function_call }] : [];
      if (tcs.length) {
        handlers.onFullToolCalls(
          tcs.map((tc: any) => ({
            id: typeof tc?.id === 'string' ? tc.id : undefined,
            name: typeof tc?.function?.name === 'string' ? tc.function.name : typeof tc?.name === 'string' ? tc.name : undefined,
            args: typeof tc?.function?.arguments === 'string' ? tc.function.arguments : tc?.function?.arguments !== undefined ? JSON.stringify(tc.function.arguments) : undefined,
          })),
        );
      }
      if (j?.usage) handlers.onUsage(j.usage);
      if (ch?.finish_reason) handlers.onFinish(String(ch.finish_reason));
      return;
    }
    const reader = body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx = buf.indexOf('\n');
      while (idx >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        idx = buf.indexOf('\n');
        if (!line || line.startsWith(':')) continue;
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (!data || data === '[DONE]') continue;
        let j: any;
        try {
          j = JSON.parse(data);
        } catch {
          continue;
        }
        if (j?.error) throw new Error(String(j.error?.message ?? j.error));
        if (j?.usage) handlers.onUsage(j.usage);
        const ch = Array.isArray(j?.choices) ? j.choices[0] : null;
        if (!ch) continue;
        if (ch.finish_reason) handlers.onFinish(String(ch.finish_reason));
        const d = ch.delta ?? {};
        const reason = typeof d.reasoning_content === 'string' ? d.reasoning_content : typeof d.reasoning === 'string' ? d.reasoning : '';
        if (reason) handlers.onThink(reason);
        const c = d.content;
        const text = typeof c === 'string' ? c : Array.isArray(c) ? c.map((p: any) => (typeof p === 'string' ? p : typeof p?.text === 'string' ? p.text : '')).join('') : '';
        if (text) handlers.onText(text);
        if (Array.isArray(d.tool_calls)) {
          for (const tc of d.tool_calls) {
            const fn = tc?.function && typeof tc.function === 'object' ? tc.function : {};
            const index = typeof tc?.index === 'number' ? tc.index : 0;
            const name = typeof fn.name === 'string' ? fn.name : undefined;
            const rawArgs = typeof fn.arguments === 'string' ? fn.arguments : fn.arguments !== undefined ? JSON.stringify(fn.arguments) : undefined;
            handlers.onToolDelta(index, typeof tc?.id === 'string' && tc.id ? tc.id : undefined, name, rawArgs);
          }
        }
        if (d.function_call && typeof d.function_call === 'object') {
          const fc = d.function_call as { name?: unknown; arguments?: unknown };
          handlers.onToolDelta(0, undefined, typeof fc.name === 'string' ? fc.name : undefined, typeof fc.arguments === 'string' ? fc.arguments : undefined);
        }
      }
    }
  }
}
