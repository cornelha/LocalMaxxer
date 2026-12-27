// Local tool implementations for OpenAI-compatible endpoint models: the same
// read / write / edit / find / shell / ask tool set the built-in Rust engine
// gives its models, executed here in the Electron main process.

import { ChildProcess, spawn } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

export interface DocResult {
  ok: boolean;
  text: string;
  title: string;
  model?: string;
  path?: string;
  added?: number;
  removed?: number;
}

export interface ToolOut {
  ok: boolean;
  title: string;
  detail: string;
  model: string;
  path?: string;
  added: number;
  removed: number;
}

export interface AgentCfg {
  workspace: string;
  allow: string[];
  bypass: boolean;
  webMax: number;
  webSecs: number;
}

export interface ToolHost {
  emit: (m: Record<string, unknown>) => void;
  readDoc: (file: string, offset?: number, limit?: number) => DocResult;
  writeDoc: (file: string, content: string) => Promise<DocResult>;
  browser: (args: Record<string, string>, ctx: { workspace?: string }) => Promise<DocResult>;
  defaultWorkspace: () => string;
}

export const MODEL_MAX = 8000;
export const UI_MAX = 40000;

export const KIND: Record<string, string> = {
  read: 'read',
  write: 'edit',
  edit: 'edit',
  find: 'read',
  shell: 'exec',
  browser: 'web',
  ask: 'ask',
  video: 'video',
  computer: 'pc',
};

export const LABEL: Record<string, string> = {
  read: 'Reading',
  write: 'Writing a file',
  edit: 'Editing a file',
  find: 'Searching files',
  shell: 'Running a command',
  browser: 'Browsing',
  ask: 'Question',
  video: 'Making a video',
  computer: 'Using your PC',
};

const NAME_ALIAS: Record<string, string> = {
  read_file: 'read',
  list_directory: 'read',
  write_file: 'write',
  edit_file: 'edit',
  search_files: 'find',
  grep: 'find',
  run_shell_command: 'shell',
  background_output: 'shell',
  web_search: 'browser',
  web_fetch: 'browser',
  ask_user: 'ask',
};

export function canonicalName(name: string): string {
  const n = name.trim();
  return NAME_ALIAS[n] ?? n;
}

const fn = (name: string, description: string, properties: Record<string, unknown>, required: string[]): Record<string, unknown> => ({
  type: 'function',
  function: { name, description, parameters: { type: 'object', properties, required } },
});

export const AGENT_TOOLS: Record<string, unknown>[] = [
  fn('read', 'Read a file (any text or code, csv, docx, xlsx, pptx, pdf) or list a folder.', {
    path: { type: 'string', description: 'File or folder path (relative to the working folder, or absolute)' },
    offset: { type: 'integer', description: 'First line to show (default 1)' },
    limit: { type: 'integer', description: 'How many lines to show (default 400)' },
  }, ['path']),
  fn('write', 'Create or overwrite a file. For .docx write markdown, for .xlsx write CSV.', {
    path: { type: 'string' },
    content: { type: 'string' },
  }, ['path', 'content']),
  fn('edit', 'Replace exact text in a file. old must be unique unless all is true.', {
    path: { type: 'string' },
    old: { type: 'string', description: 'Exact text to replace' },
    new: { type: 'string', description: 'Replacement text' },
    all: { type: 'boolean', description: 'Replace every occurrence instead of requiring a unique match' },
  }, ['path', 'old', 'new']),
  fn('find', 'Find files by name glob and/or text inside files.', {
    name: { type: 'string', description: 'File name glob like *.py' },
    text: { type: 'string', description: 'Text to search for inside files (optional)' },
    path: { type: 'string', description: 'Folder to search (default: working folder)' },
  }, []),
  fn('shell', 'Run a shell command. background=true for long jobs; pass task to check one.', {
    command: { type: 'string' },
    dir: { type: 'string', description: 'Folder to run in (default: working folder)' },
    background: { type: 'boolean' },
    task: { type: 'string', description: 'Background task id to check' },
    timeout: { type: 'integer', description: 'Seconds before the command is stopped (default 120)' },
  }, []),
  fn('browser', 'Web browser. action: search(query), open(url), newtab(url), read, find(text), click(ref), rightclick(ref), hover(ref), type(ref,text), select(ref,text), key(text), copy(ref), scroll(text=up/down), back, download(url or ref), upload(ref,path), tabs, tab(index), close(index). read lists elements with refs.', {
    action: { type: 'string' },
    query: { type: 'string' },
    url: { type: 'string' },
    ref: { type: 'integer' },
    text: { type: 'string' },
    path: { type: 'string' },
    index: { type: 'integer' },
  }, ['action']),
  fn('ask', 'Ask the user and wait for the answer.', {
    question: { type: 'string' },
  }, ['question']),
];

export const STATIC_PROMPT =
  "You are LocalMaxxer, a helpful assistant running on the user's PC. Answer directly when no tool is needed. Use tools for files, commands and the web. Read files before editing. Edits, commands and typing into web pages need the user's approval; never repeat a declined action. Use ask for logins or decisions. Keep thinking short and act early. For facts, rules, prices or news that may have changed, search instead of reasoning from memory: search once, open the one to three best results, then answer and name your sources; stop as soon as you can answer. If a cookie or terms pop-up blocks a page, click its accept button. Be brief.";

export function toolSystemPrompt(agent: AgentCfg): string {
  const sys = process.platform === 'win32' ? 'Windows, shell is PowerShell' : process.platform === 'darwin' ? 'macOS, shell is zsh' : 'Linux, shell is sh';
  const today = new Date().toISOString().slice(0, 10);
  return `${STATIC_PROMPT}\nWorking folder: ${agent.workspace}. System: ${sys}. Today: ${today}. Web lookups allowed: ${agent.webMax}. Use the provided function tools for files, commands, the web and questions to the user; paths may be relative to the working folder or absolute.`;
}

const str = (v: unknown): string | undefined => {
  if (typeof v === 'string') return v;
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  return undefined;
};

/** Turn an OpenAI tool-call arguments JSON string into the engine-style string map. */
export function coerceArgs(canonical: string, original: string, rawArgs: string): Record<string, string> {
  let parsed: unknown = {};
  const raw = (rawArgs ?? '').trim();
  if (raw) {
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw new Error('the tool arguments were not valid JSON');
    }
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('the tool arguments must be a JSON object');
  const src = parsed as Record<string, unknown>;
  const a: Record<string, string> = {};
  for (const [k, v] of Object.entries(src)) {
    const s = str(v);
    if (s !== undefined) a[k] = s;
  }
  const pick = (...keys: string[]): string | undefined => {
    for (const k of keys) if (a[k] !== undefined && a[k] !== '') return a[k];
    return undefined;
  };
  if (original === 'web_search') {
    a.action = a.action ?? 'search';
  } else if (original === 'web_fetch') {
    a.action = a.action ?? 'open';
  }
  if (canonical === 'read' || canonical === 'write' || canonical === 'edit') {
    const p = pick('path', 'file_path', 'file', 'filename');
    if (p !== undefined && a.path === undefined) a.path = p;
  }
  const setIf = (key: string, v: string | undefined): void => {
    if (v !== undefined) a[key] = v;
  };
  if (canonical === 'edit') {
    if (a.old === undefined) setIf('old', pick('old_string', 'old_text', 'search', 'find'));
    if (a.new === undefined) setIf('new', pick('new_string', 'new_text', 'replace'));
    if (a.all === undefined && a.replace_all !== undefined) a.all = a.replace_all;
  }
  if (canonical === 'find') {
    if (a.name === undefined) setIf('name', pick('pattern', 'glob'));
    if (a.text === undefined) setIf('text', pick('query', 'content'));
  }
  if (canonical === 'shell') {
    if (a.command === undefined) setIf('command', pick('cmd'));
    if (a.dir === undefined) setIf('dir', pick('directory', 'cwd', 'workdir'));
    if (a.task === undefined) setIf('task', pick('task_id'));
    if (a.timeout === undefined) setIf('timeout', pick('timeout_seconds'));
  }
  if (canonical === 'ask') {
    if (a.question === undefined) setIf('question', pick('prompt', 'text'));
  }
  return a;
}

export function clipText(s: string, max: number): string {
  if (s.length <= max) return s;
  const head = Math.floor((max * 2) / 3);
  const tail = s.length - (max - head);
  return `${s.slice(0, head)}\n… [${tail - head} characters cut] …\n${s.slice(tail)}`;
}

export function errOut(title: string, msg: string): ToolOut {
  return { ok: false, title, detail: msg, model: `Error: ${msg}`, added: 0, removed: 0 };
}

export function deniedOut(name: string): ToolOut {
  return { ok: false, title: `${name} not allowed`, detail: `The user declined this action. Do not try it again; ask them what they want instead.`, model: 'The user declined this action. Do not try it again; ask them what they want instead.', added: 0, removed: 0 };
}

export function resolveIn(workspace: string, raw: string): string {
  let p = (raw ?? '').trim();
  if ((p.startsWith('"') && p.endsWith('"')) || (p.startsWith("'") && p.endsWith("'"))) p = p.slice(1, -1);
  while (p.length > 1 && p.endsWith('.') && !p.endsWith('..') && !p.endsWith('/.') && !p.endsWith('\\.')) p = p.slice(0, -1);
  if (p === '~' || p.startsWith('~/') || p.startsWith('~\\')) p = path.join(os.homedir(), p.slice(1).replace(/^[/\\]+/, ''));
  const full = path.isAbsolute(p) ? p : path.join(workspace, p || '.');
  return path.normalize(full);
}

const foldPath = (s: string): string => (process.platform === 'win32' || process.platform === 'darwin' ? s.toLowerCase() : s);

export function insideDir(workspace: string, p: string): boolean {
  const a = foldPath(path.normalize(p));
  const b = foldPath(path.normalize(workspace));
  return a === b || a.startsWith(b.replace(/[\\/]+$/, '') + path.sep);
}

export function relTo(workspace: string, p: string): string {
  const rel = path.relative(workspace, p);
  if (!rel.startsWith('..') && !path.isAbsolute(rel)) return rel.replace(/\\/g, '/');
  return p;
}

const boolArg = (v: string | undefined): boolean => !!v && ['true', '1', 'yes'].includes(v.trim().toLowerCase());
const numArg = (v: string | undefined): number | undefined => {
  if (v === undefined) return undefined;
  const n = Number(v.trim());
  return Number.isFinite(n) ? Math.max(0, Math.floor(n)) : undefined;
};
const docExt = /\.(docx|xlsx|pptx|pdf|xlsm|odt)$/i;
export const isDoc = (p: string): boolean => docExt.test(p.trim().replace(/^["']|["']$/g, ''));

function splitLines(text: string): string[] {
  if (!text) return [];
  const lines = text.split(/\r?\n/);
  if (lines.length && lines[lines.length - 1] === '') lines.pop();
  return lines;
}

function diffCounts(oldText: string, newText: string): { added: number; removed: number; diff: string } {
  const a = splitLines(oldText);
  const b = splitLines(newText);
  let s = 0;
  while (s < a.length && s < b.length && a[s] === b[s]) s += 1;
  let e = 0;
  while (e < a.length - s && e < b.length - s && a[a.length - 1 - e] === b[b.length - 1 - e]) e += 1;
  const out: string[] = [];
  const ctx = 3;
  for (const l of a.slice(Math.max(0, s - ctx), s)) out.push(` ${l}`);
  for (const l of a.slice(s, a.length - e)) out.push(`-${l}`);
  for (const l of b.slice(s, b.length - e)) out.push(`+${l}`);
  for (const l of a.slice(a.length - e, Math.min(a.length, a.length - e + ctx))) out.push(` ${l}`);
  return { added: b.length - s - e, removed: a.length - s - e, diff: out.join('\n') };
}

function human(n: number): string {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(1)} GB`;
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`;
  if (n >= 1 << 10) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

function globMatch(pat: string, s: string): boolean {
  const m = (p: number, i: number): boolean => {
    let pi = p;
    let si = i;
    while (pi < pat.length) {
      if (pat.startsWith('**', pi)) {
        const slash = pat[pi + 2] === '/';
        const rest = slash ? pi + 3 : pi + 2;
        for (let k = si; k <= s.length; k++) {
          if ((k === 0 || s[k - 1] === '/') && m(rest, k)) return true;
          if (!slash && m(rest, k)) return true;
        }
        return false;
      }
      const pc = pat[pi];
      if (pc === '*') {
        for (let k = si; k <= s.length; k++) {
          if (m(pi + 1, k)) return true;
          if (k < s.length && s[k] === '/') break;
        }
        return false;
      }
      if (si >= s.length) return false;
      const sc = s[si];
      if (pc === '?') {
        if (sc === '/') return false;
      } else if (pc.toLowerCase() !== sc.toLowerCase()) {
        return false;
      }
      pi += 1;
      si += 1;
    }
    return si === s.length;
  };
  return m(0, 0);
}

const SKIP_DIRS = new Set(['.git', 'node_modules', 'target', '.venv', 'venv', '__pycache__', 'dist', 'build', '.next']);

function walkFiles(root: string, fn: (p: string, rel: string) => boolean): void {
  const stack = [root];
  let seen = 0;
  while (stack.length) {
    const d = stack.pop()!;
    let rd: fs.Dirent[];
    try {
      rd = fs.readdirSync(d, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const e of rd) {
      seen += 1;
      if (seen > 200000) return;
      const p = path.join(d, e.name);
      if (e.isDirectory()) {
        if (!SKIP_DIRS.has(e.name) && !e.name.startsWith('.')) stack.push(p);
        continue;
      }
      const rel = path.relative(root, p).replace(/\\/g, '/');
      if (!fn(p, rel)) return;
    }
  }
}

function readText(p: string): string {
  const st = fs.statSync(p);
  if (st.size > 20 * 1024 * 1024) throw new Error('the file is larger than 20 MB');
  const bytes = fs.readFileSync(p);
  const n = Math.min(bytes.length, 8000);
  for (let i = 0; i < n; i++) if (bytes[i] === 0) throw new Error('this looks like a binary file, not text');
  return bytes.toString('utf8');
}

function firstLine(s: string): string {
  const l = (s.split(/\r?\n/)[0] ?? '').trim();
  if (l.length > 80) return `${l.slice(0, 80)}…`;
  if (splitLines(s).length > 1) return `${l} …`;
  return l;
}

interface BgTask {
  command: string;
  started: number;
  output: string;
  child: ChildProcess;
  exit: number | null;
}

function killTree(child: ChildProcess): void {
  const pid = child.pid;
  if (!pid) return;
  if (process.platform === 'win32') {
    try {
      spawn('taskkill', ['/T', '/F', '/PID', String(pid)], { stdio: 'ignore', windowsHide: true });
    } catch {
    }
  }
  try {
    child.kill();
  } catch {
  }
}

export function needsApproval(name: string, args: Record<string, string>, cfg: AgentCfg, always: Set<string>): boolean {
  if (always.has(name)) return false;
  const action = (args.action ?? '').trim().toLowerCase();
  if (name === 'browser' && action === 'upload') return true;
  if (cfg.bypass) return false;
  const kind = KIND[name] ?? 'other';
  if (kind === 'read') {
    const p = resolveIn(cfg.workspace, args.path ?? '.');
    return !insideDir(cfg.workspace, p);
  }
  if (kind === 'edit') return true;
  if (kind === 'exec') return !!(args.command ?? '').trim();
  if (kind === 'web') return ['click', 'type', 'key', 'select', 'rightclick', 'download'].includes(action);
  return false;
}

export function previewOf(name: string, args: Record<string, string>, cfg: AgentCfg): string {
  if (name === 'browser') {
    const act = args.action ?? '';
    const ref = args.ref ?? '?';
    switch (act) {
      case 'type':
        return `Type into element [${ref}]:\n${args.text ?? ''}`;
      case 'upload':
        return `Upload this file from your PC to the page (element [${ref}]):\n${resolveIn(cfg.workspace, args.path ?? '')}`;
      case 'download':
        return `Download ${args.url ?? args.ref ?? 'the file'} into the working folder`;
      case 'select':
        return `Choose "${args.text ?? ''}" in dropdown [${ref}]`;
      case 'click':
        return `Click element [${ref}] on the current page`;
      case 'key':
        return `Press ${args.text ?? ''}`;
      default:
        return `${act} ${args.url ?? args.query ?? ''}`;
    }
  }
  if (name === 'shell') {
    return `${args.command ?? ''}${args.dir ? `\n(in ${args.dir})` : ''}`;
  }
  if (name === 'write') {
    const p = resolveIn(cfg.workspace, args.path ?? '');
    const next = args.content ?? '';
    let old: string | null = null;
    try {
      old = readText(p);
    } catch {
    }
    if (old !== null) return clipText(diffCounts(old, next).diff, UI_MAX);
    return clipText(splitLines(next).map((l) => `+${l}`).join('\n'), UI_MAX);
  }
  if (name === 'edit') {
    return clipText(diffCounts(args.old ?? '', args.new ?? '').diff, UI_MAX);
  }
  return Object.entries(args).map(([k, v]) => `${k}: ${clipText(v, 400)}`).join('\n');
}

export class LocalTools {
  private bg = new Map<string, BgTask>();

  constructor(private readonly host: ToolHost) {}

  emit: (m: Record<string, unknown>) => void = (m) => this.host.emit(m);

  taskOutput(id: string): string | null {
    const t = this.bg.get(id.trim());
    return t ? clipText(t.output, UI_MAX) : null;
  }

  stopTask(id: string): boolean {
    const t = this.bg.get(id.trim());
    if (!t) return false;
    killTree(t.child);
    return true;
  }

  async exec(name: string, args: Record<string, string>, cfg: AgentCfg): Promise<ToolOut> {
    try {
      if (name === 'read') return this.read(args, cfg);
      if (name === 'write') return await this.write(args, cfg);
      if (name === 'edit') return this.edit(args, cfg);
      if (name === 'find') return this.find(args, cfg);
      if (name === 'shell') return await this.shell(args, cfg);
      return errOut(LABEL[name] ?? 'Tool', `there is no tool called ${name}`);
    } catch (e) {
      return errOut(`${LABEL[name] ?? 'Tool'} failed`, e instanceof Error ? e.message : String(e));
    }
  }

  private read(args: Record<string, string>, cfg: AgentCfg): ToolOut {
    const p = resolveIn(cfg.workspace, args.path ?? '.');
    let st: fs.Stats;
    try {
      st = fs.statSync(p);
    } catch (e) {
      return errOut('Reading failed', `${p}: ${e instanceof Error ? e.message : String(e)}`);
    }
    if (st.isDirectory()) return this.listDir(p, cfg);
    if (isDoc(p)) return this.docRead(p, args);
    let text: string;
    try {
      text = readText(p);
    } catch (e) {
      return errOut('Reading failed', e instanceof Error ? e.message : String(e));
    }
    const lines = splitLines(text);
    const off = Math.max(1, numArg(args.offset) ?? 1);
    const lim = Math.min(2000, Math.max(1, numArg(args.limit) ?? 400));
    const s = Math.min(off - 1, lines.length);
    const e = Math.min(s + lim, lines.length);
    let body = lines.slice(s, e).join('\n');
    if (body.length > MODEL_MAX) body = clipText(body, MODEL_MAX);
    const more = e < lines.length ? `\n[showing lines ${s + 1}-${e} of ${lines.length}; read more with offset=${e + 1}]` : '';
    const title = s === 0 && e === lines.length ? `Read ${relTo(cfg.workspace, p)} · ${lines.length} lines` : `Read ${relTo(cfg.workspace, p)} · lines ${s + 1}-${e} of ${lines.length}`;
    return { ok: true, title, model: `${body}${more}`, detail: clipText(lines.slice(s, e).join('\n'), UI_MAX), path: p, added: 0, removed: 0 };
  }

  private docRead(p: string, args: Record<string, string>): ToolOut {
    const r = this.host.readDoc(p, numArg(args.offset), numArg(args.limit));
    return { ok: r.ok, title: r.title, detail: r.text, model: r.ok ? (r.model ?? clipText(r.text, 6000)) : `Error: ${r.text}`, path: r.path ?? p, added: r.added ?? 0, removed: r.removed ?? 0 };
  }

  private listDir(p: string, cfg: AgentCfg): ToolOut {
    let rd: fs.Dirent[];
    try {
      rd = fs.readdirSync(p, { withFileTypes: true });
    } catch (e) {
      return errOut('Listing failed', `${p}: ${e instanceof Error ? e.message : String(e)}`);
    }
    const items = rd.map((e) => {
      let size = 0;
      try {
        size = fs.statSync(path.join(p, e.name)).size;
      } catch {
      }
      return { dir: e.isDirectory(), name: e.name, size };
    });
    items.sort((a, b) => Number(b.dir) - Number(a.dir) || a.name.toLowerCase().localeCompare(b.name.toLowerCase()));
    const total = items.length;
    let text = items.slice(0, 500).map((x) => (x.dir ? `${x.name}/` : `${x.name}  (${human(x.size)})`)).join('\n');
    if (total > 500) text += `\n… and ${total - 500} more`;
    if (total === 0) text = '(empty folder)';
    const rel = relTo(cfg.workspace, p);
    const name = p === cfg.workspace || !rel ? 'the working folder' : rel;
    return { ok: true, title: `Listed ${name} · ${total} item${total === 1 ? '' : 's'}`, detail: `${p}:\n${text}`, model: text, added: 0, removed: 0 };
  }

  private async write(args: Record<string, string>, cfg: AgentCfg): Promise<ToolOut> {
    const rawPath = args.path;
    if (!rawPath) return errOut('Writing failed', 'missing the path parameter');
    if (args.content === undefined) return errOut('Writing failed', 'missing the content parameter');
    const p = resolveIn(cfg.workspace, rawPath);
    const content = args.content;
    if (isDoc(p)) {
      const r = await this.host.writeDoc(p, content);
      return { ok: r.ok, title: r.title, detail: r.text, model: r.ok ? (r.model ?? clipText(r.text, 6000)) : `Error: ${r.text}`, path: r.path ?? p, added: r.added ?? 0, removed: r.removed ?? 0 };
    }
    let old: string | null = null;
    try {
      old = fs.readFileSync(p, 'utf8');
    } catch {
    }
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, content, 'utf8');
    const d = old !== null ? diffCounts(old, content) : { added: splitLines(content).length, removed: 0, diff: splitLines(content).map((l) => `+${l}`).join('\n') };
    const verb = old !== null ? 'Rewrote' : 'Created';
    return { ok: true, title: `${verb} ${relTo(cfg.workspace, p)}`, model: `${verb} ${p} (${splitLines(content).length} lines).`, detail: clipText(d.diff, UI_MAX), path: p, added: d.added, removed: d.removed };
  }

  private edit(args: Record<string, string>, cfg: AgentCfg): ToolOut {
    const rawPath = args.path;
    if (!rawPath) return errOut('Editing failed', 'missing the path parameter');
    if (args.old === undefined) return errOut('Editing failed', 'missing the old parameter');
    const p = resolveIn(cfg.workspace, rawPath);
    const oldS = args.old;
    const newS = args.new ?? '';
    if (!oldS) return errOut('Editing failed', 'old is empty; use write to create a file');
    let text: string;
    try {
      text = readText(p);
    } catch (e) {
      return errOut('Editing failed', e instanceof Error ? e.message : String(e));
    }
    const crlf = text.includes('\r\n');
    const norm = (s: string): string => {
      const lf = s.replace(/\r\n/g, '\n');
      return crlf ? lf.replace(/\n/g, '\r\n') : lf;
    };
    const hay = text;
    const needle = norm(oldS);
    const repl = norm(newS);
    if (needle === repl) return errOut('Editing failed', 'old and new are exactly the same, so nothing was changed. The file already has this text, so the mistake is on another line, or your change is missing from new. Read the lines around it before you try again.');
    const n = hay.split(needle).length - 1;
    if (n === 0) return errOut('Editing failed', 'old was not found in the file. Read the file again and copy the exact text, including spaces.');
    const all = boolArg(args.all ?? args.replace_all);
    if (n > 1 && !all) return errOut('Editing failed', `old appears ${n} times; add more surrounding lines to make it unique, or set all=true`);
    const updated = all ? hay.split(needle).join(repl) : hay.replace(needle, repl);
    fs.writeFileSync(p, updated, 'utf8');
    const d = diffCounts(text, updated);
    return {
      ok: true,
      title: `Edited ${relTo(cfg.workspace, p)}`,
      model: `Edited ${p} (${all ? n : 1} replacement${all && n > 1 ? 's' : ''}).`,
      detail: clipText(diffCounts(oldS, newS).diff, UI_MAX),
      path: p,
      added: d.added,
      removed: d.removed,
    };
  }

  private find(args: Record<string, string>, cfg: AgentCfg): ToolOut {
    const root = resolveIn(cfg.workspace, args.path ?? '.');
    const textQuery = (args.text ?? '').trim();
    if (textQuery) {
      const q = textQuery.toLowerCase();
      const inc = args.name ? (args.name.includes('/') ? args.name : `**/${args.name}`) : null;
      const out: string[] = [];
      let files = 0;
      const check = (p: string, r: string): boolean => {
        if (inc && !globMatch(inc, r)) return true;
        let body: string;
        try {
          if (fs.statSync(p).size > 4 * 1024 * 1024) return true;
          body = readText(p);
        } catch {
          return true;
        }
        let any = false;
        const lines = body.split(/\r?\n/);
        for (let i = 0; i < lines.length; i++) {
          if (lines[i].toLowerCase().includes(q)) {
            any = true;
            const l = lines[i].length > 240 ? `${lines[i].slice(0, 240)}…` : lines[i];
            out.push(`${r}:${i + 1}: ${l.trimEnd()}`);
            if (out.length >= 200) return false;
          }
        }
        if (any) files += 1;
        return true;
      };
      let st: fs.Stats | null = null;
      try {
        st = fs.statSync(root);
      } catch {
      }
      if (st?.isFile()) check(root, path.basename(root));
      else walkFiles(root, check);
      const text = out.length ? out.join('\n') : 'No matches.';
      return {
        ok: true,
        title: `Searched for “${textQuery}” · ${out.length} match${out.length === 1 ? '' : 'es'} in ${files} file${files === 1 ? '' : 's'}`,
        model: clipText(text, MODEL_MAX),
        detail: clipText(text, UI_MAX),
        added: 0,
        removed: 0,
      };
    }
    const rawName = args.name ?? '*';
    const pat = rawName.replace(/\\/g, '/').includes('/') ? rawName.replace(/\\/g, '/') : `**/${rawName.replace(/\\/g, '/')}`;
    const hits: string[] = [];
    walkFiles(root, (_p, r) => {
      if (globMatch(pat, r)) hits.push(r);
      return hits.length < 300;
    });
    hits.sort();
    const text = hits.length ? hits.join('\n') : 'No files match.';
    return {
      ok: true,
      title: `Found ${hits.length} file${hits.length === 1 ? '' : 's'} for ${rawName}`,
      model: `In ${root}:\n${text}`,
      detail: text,
      added: 0,
      removed: 0,
    };
  }

  private spawnShell(command: string, dir: string): ChildProcess {
    if (process.platform === 'win32') {
      const ps = `[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; ${command}`;
      return spawn('powershell.exe', ['-NoLogo', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', ps], { cwd: dir, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    }
    return spawn('/bin/sh', ['-c', command], { cwd: dir, stdio: ['ignore', 'pipe', 'pipe'] });
  }

  private pump(child: ChildProcess, sink: (chunk: string) => void): void {
    const on = (d: Buffer): void => {
      sink(d.toString('utf8'));
    };
    child.stdout?.on('data', on);
    child.stderr?.on('data', on);
  }

  private shell(args: Record<string, string>, cfg: AgentCfg): Promise<ToolOut> {
    const command = args.command ?? '';
    const dir = args.dir ? resolveIn(cfg.workspace, args.dir) : cfg.workspace;
    let isDir = false;
    try {
      isDir = fs.statSync(dir).isDirectory();
    } catch {
    }
    if (!isDir) return Promise.resolve(errOut('Running a command failed', `the folder ${dir} does not exist`));
    if (!command.trim()) {
      const task = (args.task ?? '').trim();
      if (!task) return Promise.resolve(errOut('Running a command failed', 'missing the command parameter'));
      const t = this.bg.get(task);
      if (!t) return Promise.resolve(errOut('Checking a background task failed', `there is no background task ${task}`));
      const state = t.exit !== null ? `finished with exit code ${t.exit}` : `still running (${((Date.now() - t.started) / 1000).toFixed(0)}s)`;
      const body = t.output.trim() ? t.output.trimEnd() : '(no output yet)';
      return Promise.resolve({
        ok: true,
        title: `Checked ${firstLine(t.command)}`,
        model: `${task}: ${state}\n${clipText(body, MODEL_MAX)}`,
        detail: `$ ${t.command}\n${clipText(body, UI_MAX)}\n[${state}]`,
        added: 0,
        removed: 0,
      });
    }
    let child: ChildProcess;
    try {
      child = this.spawnShell(command, dir);
    } catch (e) {
      return Promise.resolve(errOut('Running a command failed', `could not start the shell: ${e instanceof Error ? e.message : String(e)}`));
    }
    let out = '';
    const sink = (c: string): void => {
      out += c;
      if (out.length > 2 * 1024 * 1024) out = out.slice(out.length - 1024 * 1024);
    };
    this.pump(child, sink);
    if (boolArg(args.background)) {
      const id = `task${Date.now().toString(36)}${Math.floor(Math.random() * 1e6).toString(36)}`;
      const task: BgTask = { command, started: Date.now(), output: '', child, exit: null };
      this.bg.set(id, task);
      const timer = setInterval(() => {
        task.output = out;
      }, 300);
      child.on('close', (code) => {
        clearInterval(timer);
        task.output = out;
        task.exit = code ?? -1;
        this.host.emit({ type: 'task', task: id, command, state: 'done', exit_code: code ?? -1 });
      });
      child.on('error', () => {
        clearInterval(timer);
        task.exit = -1;
        this.host.emit({ type: 'task', task: id, command, state: 'done', exit_code: -1 });
      });
      this.host.emit({ type: 'task', task: id, command, state: 'running' });
      return Promise.resolve({
        ok: true,
        title: `Started in the background: ${firstLine(command)}`,
        model: `Started in the background as task ${id}. Call shell with task=${id} to check on it.`,
        detail: `$ ${command}\n(running in the background as ${id})`,
        added: 0,
        removed: 0,
      });
    }
    const timeoutSecs = Math.min(1800, Math.max(1, numArg(args.timeout) ?? 120));
    const t0 = Date.now();
    return new Promise<ToolOut>((resolve) => {
      let done = false;
      let timedOut = false;
      const finish = (code: number): void => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        const secs = (Date.now() - t0) / 1000;
        const note = timedOut ? `\n[stopped after ${timeoutSecs} seconds]` : '';
        const exit = timedOut ? -1 : code;
        const body = out.trim() ? out.trimEnd() : '(no output)';
        resolve({
          ok: exit === 0,
          title: `Ran ${firstLine(command)}`,
          model: `Exit code ${exit}${note}\n${clipText(body, MODEL_MAX)}`,
          detail: `$ ${command}\n${clipText(body, UI_MAX)}\n[exit code ${exit} · ${secs.toFixed(1)}s]${note}`,
          added: 0,
          removed: 0,
        });
      };
      const timer = setTimeout(() => {
        timedOut = true;
        killTree(child);
      }, timeoutSecs * 1000);
      child.on('close', (code) => finish(code ?? -1));
      child.on('error', (err) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        resolve(errOut('Running a command failed', `could not start the shell: ${err.message}`));
      });
    });
  }
}

export function parseAgentConfig(raw: unknown, defaultWorkspace: () => string): AgentCfg | null {
  if (!raw || typeof raw !== 'object') return null;
  const a = raw as Record<string, unknown>;
  if (a.pc === true) return null;
  if (a.video === true) return null;
  const ws = typeof a.workspace === 'string' && a.workspace.trim() ? a.workspace : defaultWorkspace();
  const allow = Array.isArray(a.allow) ? a.allow.filter((x): x is string => typeof x === 'string') : [];
  const research = a.research && typeof a.research === 'object' ? (a.research as { lookups?: unknown; secs?: unknown }) : null;
  const webMax = research && typeof research.lookups === 'number' && research.lookups > 0 ? Math.floor(research.lookups) : 8;
  const webSecs = research && typeof research.secs === 'number' && research.secs > 0 ? Math.floor(research.secs) : 240;
  return { workspace: ws, allow, bypass: a.bypass === true, webMax, webSecs };
}
