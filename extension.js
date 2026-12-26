'use strict';

const vscode = require('vscode');
const path = require('path');
const fs = require('fs');

const MAX_DISPLAY_DIM = 80; // 单轴最大直接渲染表格尺寸，超过会自动截取前 N 并提示

/**
 * 构建在 Python Debug 帧内执行的单行求值表达式。
 * 支持: numpy.ndarray, torch.Tensor, scipy.sparse.*, list/tuple
 * 不会污染用户调试命名空间（全部封装在立即执行的 lambda 内）。
 * 关键：把 expr 直接作为最外层 lambda 的参数传入，才能直接解析调试栈帧的 locals/globals！
 */
function buildPythonFetchExpr(expr, options, extra = {}) {
  const optJson = JSON.stringify({
    rowAxis: options.rowAxis ?? null,
    colAxis: options.colAxis ?? null,
    slices: options.slices ?? null,
    maxDim: MAX_DISPLAY_DIM,
    mode: extra.mode || 'full',
    start: extra.start ?? 0,
    end: extra.end ?? 0
  });
  const b64 = Buffer.from(optJson, 'utf8').toString('base64');

  return `(lambda _val, _b64: (lambda _json, _np: (lambda _cfg: (lambda _arr, _kind: (lambda _shape, _ndim: (lambda _ra, _ca, _sl: (lambda _sub, _truncated: (
    _json.dumps({
      "ok": True,
      "data": _np.where(_np.isfinite(_sub[int(_cfg["start"]):int(_cfg["end"])]), _sub[int(_cfg["start"]):int(_cfg["end"])], None).tolist()
    }, separators=(",", ":"))
    if _cfg["mode"] == "chunk" else
    _json.dumps({
      "ok": True,
      "kind": _kind,
      "origShape": list(_shape),
      "ndim": _ndim,
      "dtype": str(_arr.dtype),
      "rowAxis": _ra,
      "colAxis": _ca,
      "slices": [None if isinstance(_x, slice) else int(_x) for _x in _sl],
      "viewShape": list(_sub.shape),
      "truncated": _truncated,
      "min": float(_np.nanmin(_sub)) if _sub.size > 0 else 0.0,
      "max": float(_np.nanmax(_sub)) if _sub.size > 0 else 0.0,
      "mean": float(_np.nanmean(_sub)) if _sub.size > 0 else 0.0,
      "std": float(_np.nanstd(_sub)) if _sub.size > 0 else 0.0,
      "nanCount": int(_np.isnan(_sub).sum()) if _np.issubdtype(_sub.dtype, _np.floating) else 0,
      "infCount": int(_np.isinf(_sub).sum()) if _np.issubdtype(_sub.dtype, _np.floating) else 0,
      "data": None if _cfg["mode"] == "meta" else _np.where(_np.isfinite(_sub), _sub, None).tolist()
    }, separators=(",", ":"))
  ))(*(lambda _s: (
    (_s[:_cfg["maxDim"]], True) if (_s.ndim == 1 and _s.shape[0] > _cfg["maxDim"]) else
    (_s[:_cfg["maxDim"], :_cfg["maxDim"]], True) if (_s.ndim == 2 and (_s.shape[0] > _cfg["maxDim"] or _s.shape[1] > _cfg["maxDim"])) else
    (_s, False)
  ))(
    _arr.astype(float) if _ndim == 1 else
    _np.transpose(_arr[tuple(_sl)], (
      sum(1 for _i in range(_ra) if _sl[_i] == slice(None)),
      sum(1 for _i in range(_ca) if _sl[_i] == slice(None))
    )).astype(float)
  )))(*(lambda _ndim2: (
    (0, None, [slice(None)]) if _ndim2 == 1 else
    (lambda _r, _c: (
      _r, _c,
      [slice(None) if _i in (_r, _c) else int((_cfg["slices"] or {}).get(str(_i), 0)) for _i in range(_ndim2)]
    ))(
      int(_cfg["rowAxis"]) if _cfg["rowAxis"] is not None else max(0, _ndim2 - 2),
      int(_cfg["colAxis"]) if _cfg["colAxis"] is not None else _ndim2 - 1
    )
  ))(_ndim)))(_arr.shape, _arr.ndim))(*(
    (_val.detach().cpu().numpy(), "torch.Tensor") if (type(_val).__module__.startswith("torch") and hasattr(_val, "detach")) else
    (_val.toarray(), type(_val).__name__) if hasattr(_val, "toarray") else
    (_val, "numpy.ndarray") if isinstance(_val, _np.ndarray) else
    (_np.asarray(_val), type(_val).__name__)
  )))(_json.loads(__import__("base64").b64decode(_b64).decode("utf-8"))))(__import__("json"), __import__("numpy")))(${expr}, "${b64}")`.replace(/\n\s*/g, ' ');
}

/**
 * 构建在 Python Debug 帧内直接修改单个元素值的表达式。
 * 支持 1D / 2D / 3D+（自动把当前视图的 [r, c] 映射回原始轴与切片索引）。
 */
function buildPythonSetCellExpr(expr, state, r, c, newValue) {
  const ndim = state.lastPayload?.ndim ?? 2;
  const idxParts = [];
  if (ndim === 1) {
    idxParts.push(Number(c));
  } else {
    const origShape = state.lastPayload?.origShape || [];
    for (let dim = 0; dim < origShape.length; dim++) {
      if (dim === state.rowAxis) idxParts.push(Number(r));
      else if (dim === state.colAxis) idxParts.push(Number(c));
      else idxParts.push(Number(state.slices?.[String(dim)] ?? 0));
    }
  }
  const idxTuple = idxParts.join(', ');
  const valLit = Number(newValue);
  if (!Number.isFinite(valLit)) {
    throw new Error('请输入有效的有限数值');
  }
  return `(lambda _target, _val: (_target.__setitem__((${idxTuple}), _val) if hasattr(_target, "__setitem__") else None) or "OK")(${expr}, ${valLit})`;
}

/**
 * 解析 debugpy evaluate 返回的 Python 字符串字面量，提取内部 JSON 对象。
 */
function parseDebugpyJson(raw) {
  if (typeof raw !== 'string') {
    throw new Error('调试器返回了非字符串结果');
  }
  const s = raw.trim();
  if (s.startsWith('{') && s.endsWith('}')) {
    return JSON.parse(s);
  }
  if ((s.startsWith("'") && s.endsWith("'")) || (s.startsWith('"') && s.endsWith('"'))) {
    const inner = s.slice(1, -1);
    const quote = s[0];
    let unescaped = '';
    for (let i = 0; i < inner.length; i++) {
      if (inner[i] === '\\' && i + 1 < inner.length) {
        const next = inner[i + 1];
        if (next === '\\') unescaped += '\\';
        else if (next === quote) unescaped += quote;
        else if (next === 'n') unescaped += '\n';
        else if (next === 'r') unescaped += '\r';
        else if (next === 't') unescaped += '\t';
        else unescaped += next;
        i++;
      } else {
        unescaped += inner[i];
      }
    }
    return JSON.parse(unescaped);
  }
  throw new Error('无法解析返回值: ' + s.slice(0, 200));
}

async function getActiveFrameId(session) {
  const activeItem = vscode.debug.activeStackItem;
  if (activeItem && activeItem.session && activeItem.session.id === session.id && typeof activeItem.frameId === 'number') {
    return activeItem.frameId;
  }
  const threadsRes = await session.customRequest('threads');
  const threadId = activeItem?.threadId ?? threadsRes.threads?.[0]?.id;
  if (threadId === undefined) {
    throw new Error('未找到活动调试线程，请先在断点处暂停。');
  }
  const stackRes = await session.customRequest('stackTrace', {
    threadId,
    startFrame: 0,
    levels: 1
  });
  const frame = stackRes.stackFrames?.[0];
  if (!frame) {
    throw new Error('未找到当前栈帧，请确认程序已在断点处暂停。');
  }
  return frame.id;
}

class MatrixPanelManager {
  constructor(context) {
    this.context = context;
    this.panel = null;
    this.tabs = new Map(); // expr -> { rowAxis, colAxis, slices, lastPayload, lastError }
    this.tabOrder = [];
    this.activeExpr = null;
    this.autoRefresh = true;
  }

  ensurePanel() {
    if (this.panel) {
      this.panel.reveal(vscode.ViewColumn.Beside, true);
      return;
    }

    const panel = vscode.window.createWebviewPanel(
      'matrixDebugViewer',
      '矩阵调试台',
      vscode.ViewColumn.Beside,
      {
        enableScripts: true,
        retainContextWhenHidden: true
      }
    );

    const htmlPath = path.join(this.context.extensionPath, 'webview.html');
    panel.webview.html = fs.readFileSync(htmlPath, 'utf8');

    panel.onDidDispose(() => {
      this.panel = null;
      this.tabs.clear();
      this.tabOrder = [];
      this.activeExpr = null;
    });

    panel.webview.onDidReceiveMessage(async (msg) => {
      if (msg.type === 'selectTab') {
        if (this.tabs.has(msg.expr)) {
          this.activeExpr = msg.expr;
          this.postState();
        }
      } else if (msg.type === 'removeTab') {
        this.removeTab(msg.expr);
      } else if (msg.type === 'reorderTabs') {
        this.reorderTabs(msg.order);
      } else if (msg.type === 'addTabPrompt') {
        const input = await vscode.window.showInputBox({
          prompt: '输入要加入选项卡跟踪的变量或表达式（如 X、P、K、H[:10,:10]）'
        });
        if (input && input.trim()) {
          await this.addOrActivate(input.trim());
        }
      } else if (msg.type === 'refresh') {
        await this.refreshAll();
      } else if (msg.type === 'changeSlice') {
        const st = this.tabs.get(msg.expr);
        if (st) {
          st.rowAxis = msg.rowAxis;
          st.colAxis = msg.colAxis;
          st.slices = msg.slices || {};
          await this.fetchOne(msg.expr);
          this.postState();
        }
      } else if (msg.type === 'setAutoRefresh') {
        this.autoRefresh = Boolean(msg.value);
      } else if (msg.type === 'editCell') {
        await this.editCell(msg.expr, msg.r, msg.c, msg.value);
      }
    });

    this.panel = panel;
  }

  async addOrActivate(expr) {
    const cleanExpr = expr.trim();
    if (!cleanExpr) return;

    const session = vscode.debug.activeDebugSession;
    if (!session) {
      vscode.window.showWarningMessage('当前没有活动的 Debug 会话，请先在断点处暂停。');
      return;
    }

    this.ensurePanel();
    if (!this.tabs.has(cleanExpr)) {
      this.tabs.set(cleanExpr, {
        rowAxis: null,
        colAxis: null,
        slices: {},
        lastPayload: null,
        lastError: null
      });
      this.tabOrder.push(cleanExpr);
    }
    this.activeExpr = cleanExpr;
    await this.fetchOne(cleanExpr);
    this.postState();
  }

  removeTab(expr) {
    if (!this.tabs.has(expr)) return;
    this.tabs.delete(expr);
    this.tabOrder = this.tabOrder.filter((e) => e !== expr);
    if (this.activeExpr === expr) {
      this.activeExpr = this.tabOrder.length > 0 ? this.tabOrder[this.tabOrder.length - 1] : null;
    }
    this.postState();
  }

  reorderTabs(order) {
    if (!Array.isArray(order) || order.length === 0) return;
    const seen = new Set();
    const nextOrder = [];
    for (const expr of order) {
      if (this.tabs.has(expr) && !seen.has(expr)) {
        seen.add(expr);
        nextOrder.push(expr);
      }
    }
    for (const expr of this.tabOrder) {
      if (!seen.has(expr)) {
        seen.add(expr);
        nextOrder.push(expr);
      }
    }
    this.tabOrder = nextOrder;
    this.postState();
  }

  async evalJson(session, frameId, expr, st, extra = {}) {
    const pyExpr = buildPythonFetchExpr(expr, st, extra);
    const evalRes = await session.customRequest('evaluate', {
      expression: pyExpr,
      frameId,
      context: 'clipboard'
    });
    return parseDebugpyJson(evalRes.result);
  }

  async fetchOneChunked(session, frameId, expr, st) {
    const meta = await this.evalJson(session, frameId, expr, st, { mode: 'meta' });
    const nRows = meta.viewShape?.[0] ?? 0;
    const nCols = meta.ndim === 1 ? 1 : (meta.viewShape?.[1] ?? 1);
    const maxElemsPerChunk = 400;
    const step = Math.max(1, Math.floor(maxElemsPerChunk / Math.max(1, nCols)));
    const data = [];
    for (let start = 0; start < nRows; start += step) {
      const end = Math.min(nRows, start + step);
      const chunk = await this.evalJson(session, frameId, expr, st, {
        mode: 'chunk',
        start,
        end
      });
      data.push(...chunk.data);
    }
    meta.data = data;
    return meta;
  }

  async fetchOne(expr, frameIdOverride = null) {
    const st = this.tabs.get(expr);
    if (!st) return;

    const session = vscode.debug.activeDebugSession;
    if (!session) {
      st.lastError = '调试会话已结束或未暂停。';
      return;
    }

    try {
      const frameId = frameIdOverride ?? (await getActiveFrameId(session));
      let payload;
      try {
        payload = await this.evalJson(session, frameId, expr, st, { mode: 'full' });
      } catch (err) {
        const msg = String(err?.message || err);
        const maybeTruncated =
          err instanceof SyntaxError ||
          msg.includes('JSON') ||
          msg.includes('无法解析返回值');
        if (!maybeTruncated) throw err;
        payload = await this.fetchOneChunked(session, frameId, expr, st);
      }
      st.rowAxis = payload.rowAxis;
      st.colAxis = payload.colAxis;
      const nextSlices = {};
      if (payload.ndim >= 3) {
        payload.origShape.forEach((_, i) => {
          if (i !== payload.rowAxis && i !== payload.colAxis) {
            nextSlices[String(i)] = typeof payload.slices[i] === 'number' ? payload.slices[i] : 0;
          }
        });
      }
      st.slices = nextSlices;
      st.lastPayload = payload;
      st.lastError = null;
    } catch (err) {
      st.lastError = String(err?.message || err);
    }
  }

  async editCell(expr, r, c, rawValue) {
    const st = this.tabs.get(expr);
    if (!st || !st.lastPayload) return;

    const session = vscode.debug.activeDebugSession;
    if (!session) {
      vscode.window.showWarningMessage('调试会话已结束或未暂停，无法修改数值。');
      return;
    }

    const numVal = Number(rawValue);
    if (!Number.isFinite(numVal)) {
      vscode.window.showWarningMessage(`无效数值: ${rawValue}`);
      return;
    }

    try {
      const frameId = await getActiveFrameId(session);
      const setExpr = buildPythonSetCellExpr(expr, st, r, c, numVal);
      await session.customRequest('evaluate', {
        expression: setExpr,
        frameId,
        context: 'repl'
      });
      await this.fetchOne(expr, frameId);
      this.postState();
    } catch (err) {
      vscode.window.showErrorMessage(`修改 ${expr}[${r}, ${c}] 失败: ${err?.message || err}`);
    }
  }

  async refreshAll() {
    if (!this.panel || this.tabOrder.length === 0) return;
    const session = vscode.debug.activeDebugSession;
    if (!session) {
      for (const expr of this.tabOrder) {
        const st = this.tabs.get(expr);
        if (st) st.lastError = '调试会话已结束或未暂停。';
      }
      this.postState();
      return;
    }

    let frameId = null;
    try {
      frameId = await getActiveFrameId(session);
    } catch (err) {
      for (const expr of this.tabOrder) {
        const st = this.tabs.get(expr);
        if (st) st.lastError = String(err?.message || err);
      }
      this.postState();
      return;
    }

    for (const expr of this.tabOrder) {
      await this.fetchOne(expr, frameId);
    }
    this.postState();
  }

  postState() {
    if (!this.panel) return;
    const active = this.activeExpr ? this.tabs.get(this.activeExpr) : null;
    this.panel.title = this.activeExpr
      ? `矩阵调试台 (${this.tabOrder.length}): ${this.activeExpr}`
      : '矩阵调试台';

    this.panel.webview.postMessage({
      type: 'state',
      tabOrder: this.tabOrder.map((expr) => {
        const st = this.tabs.get(expr);
        return {
          expr,
          shape: st?.lastPayload?.origShape || null,
          hasError: Boolean(st?.lastError)
        };
      }),
      activeExpr: this.activeExpr,
      autoRefresh: this.autoRefresh,
      payload: active?.lastPayload || null,
      error: active?.lastError || null
    });
  }
}

function activate(context) {
  const manager = new MatrixPanelManager(context);

  // Variables 面板右键
  context.subscriptions.push(
    vscode.commands.registerCommand('matrixDebugViewer.inspectVariable', async (item) => {
      const expr = item?.variable?.evaluateName || item?.variable?.name || item?.evaluateName || item?.name;
      if (!expr) {
        const input = await vscode.window.showInputBox({
          prompt: '输入要可视化的变量或表达式（如 P、K、H[:10,:10]）'
        });
        if (input && input.trim()) {
          await manager.addOrActivate(input.trim());
        }
        return;
      }
      await manager.addOrActivate(expr);
    })
  );

  // 编辑器选中文本右键 / Ctrl+Shift+M
  context.subscriptions.push(
    vscode.commands.registerCommand('matrixDebugViewer.inspectSelection', async () => {
      const editor = vscode.window.activeTextEditor;
      let expr = '';
      if (editor) {
        const sel = editor.document.getText(editor.selection).trim();
        if (sel) {
          expr = sel;
        } else {
          const wordRange = editor.document.getWordRangeAtPosition(editor.selection.active);
          if (wordRange) expr = editor.document.getText(wordRange).trim();
        }
      }
      if (!expr) {
        expr = (await vscode.window.showInputBox({
          prompt: '输入要可视化的变量或表达式（如 P、X、K、tensor[0]）'
        }))?.trim() || '';
      }
      if (expr) {
        await manager.addOrActivate(expr);
      }
    })
  );

  // 每次单步 F10/F11 切换栈帧时自动刷新所有已跟踪的选项卡
  context.subscriptions.push(
    vscode.debug.onDidChangeActiveStackItem(async (item) => {
      if (item && manager.panel && manager.tabOrder.length > 0 && manager.autoRefresh) {
        setTimeout(() => {
          manager.refreshAll();
        }, 120);
      }
    })
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
