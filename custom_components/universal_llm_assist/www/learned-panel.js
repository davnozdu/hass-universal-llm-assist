// Панель «Выученные команды»: список, поиск, ручное добавление, редактирование и удаление.
// Без внешних библиотек: обычный DOM, чтобы не ломаться при обновлениях HA.
const STATUS = {
  active: ["Работает", "#2e7d32"],
  pending: ["Ждёт подтверждения", "#ef6c00"],
  watching: ["Учится", "#1565c0"],
  broken: ["Не сработала", "#c62828"],
};

const DOMAIN_ORDER = [
  "script", "vacuum", "scene", "button", "light", "switch",
  "media_player", "climate", "cover", "fan", "humidifier", "input_boolean",
];

const DOMAIN_LABELS = {
  script: "Скрипты",
  vacuum: "Пылесосы",
  scene: "Сцены",
  button: "Кнопки",
  light: "Свет",
  switch: "Выключатели",
  media_player: "Медиа",
  climate: "Климат",
  cover: "Шторы",
  fan: "Вентиляторы",
  humidifier: "Увлажнители",
  input_boolean: "Переключатели",
};

const DOMAIN_SERVICES = {
  script: [["run_script", "Запустить сценарий"]],
  scene: [["activate_scene", "Активировать сцену"]],
  button: [["press", "Нажать кнопку"]],
  vacuum: [
    ["start", "Запустить уборку"],
    ["return_to_base", "Вернуть на базу"],
    ["pause", "Пауза"],
    ["stop", "Остановить"],
  ],
  cover: [
    ["open", "Открыть"],
    ["close", "Закрыть"],
  ],
  media_player: [
    ["turn_on", "Включить"],
    ["turn_off", "Выключить"],
    ["play_pause", "Пауза / воспроизведение"],
    ["volume_up", "Громче"],
    ["volume_down", "Тише"],
    ["next", "Следующий трек"],
    ["prev", "Предыдущий трек"],
  ],
  default: [
    ["turn_on", "Включить"],
    ["turn_off", "Выключить"],
    ["toggle", "Переключить"],
  ],
};

class LearnedCommandsPanel extends HTMLElement {
  constructor() {
    super();
    this._query = "";
    this._status = "";
    this._timer = null;
    this._rules = [];
    this._targets = [];
    this._editingOldPhrase = null;
    this.attachShadow({ mode: "open" });
  }

  set hass(hass) {
    this._hass = hass;
    if (!this._built) {
      this._build();
      this._loadTargets();
      this._load();
    }
  }

  _build() {
    this._built = true;
    this.shadowRoot.innerHTML = `
      <style>
        :host { display:block; padding:16px; font-family: var(--paper-font-body1_-_font-family, Roboto, sans-serif); }
        h1 { font-size:20px; font-weight:500; margin:0 0 12px; }
        .bar { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-bottom:12px; }
        input, select { padding:8px 10px; font-size:14px; border:1px solid var(--divider-color,#ccc);
          border-radius:6px; background: var(--card-background-color,#fff); color: inherit; }
        input { min-width:260px; }
        table { width:100%; border-collapse:collapse; font-size:14px; }
        th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--divider-color,#eee); vertical-align:top; }
        th { font-weight:500; opacity:.7; }
        code { font-family: ui-monospace, Menlo, monospace; font-size:12px; opacity:.85; }
        button { padding:5px 10px; font-size:13px; border-radius:6px; border:1px solid var(--divider-color,#ccc);
          background:transparent; color:inherit; cursor:pointer; }
        button:hover { background: rgba(127,127,127,.12); }
        button.primary { background: var(--primary-color, #03a9f4); color:#fff; border-color:transparent; font-weight:500; padding:7px 14px; }
        button.primary:hover { opacity:.9; }
        .actions { display:flex; gap:6px; flex-wrap:wrap; }
        .muted { opacity:.6; font-size:13px; }
        .empty { padding:24px; text-align:center; opacity:.6; }
        .editor { display:none; margin:12px 0 16px; padding:14px 16px; border:1px solid var(--divider-color,#ccc);
          border-radius:10px; background: var(--card-background-color,#fff); }
        .editor.open { display:block; }
        .editor h2 { font-size:16px; font-weight:500; margin:0 0 12px; }
        .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap:12px; margin-bottom:12px; }
        .field { display:flex; flex-direction:column; gap:4px; }
        .field label { font-size:12px; opacity:.75; }
        .field input, .field select { min-width:0; width:100%; box-sizing:border-box; }
        .err { color:#c62828; font-size:13px; margin-bottom:8px; }
      </style>
      <h1>Выученные команды</h1>
      <p class="muted">Подтверждённые и добавленные вручную команды выполняются сразу на первом шаге без вопроса «Верно?».</p>
      <div class="bar">
        <button id="addBtn" class="primary">+ Добавить команду</button>
        <input id="q" type="search" placeholder="Поиск: фраза, прибор, вызов…" />
        <select id="status">
          <option value="">Все статусы</option>
          <option value="active">Работают</option>
          <option value="pending">Ждут подтверждения</option>
          <option value="watching">Учатся</option>
          <option value="broken">Не сработали</option>
        </select>
        <span class="muted" id="count"></span>
      </div>

      <div id="editor" class="editor">
        <h2 id="editorTitle">Новая команда</h2>
        <div class="grid">
          <div class="field">
            <label for="fPhrase">Голосовая фраза</label>
            <input id="fPhrase" type="text" placeholder="Например: Запусти уборку" />
          </div>
          <div class="field">
            <label for="fFilter">Фильтр скриптов и устройств</label>
            <input id="fFilter" type="search" placeholder="Поиск по имени или entity_id…" />
          </div>
          <div class="field">
            <label for="fTarget">Скрипт или устройство</label>
            <select id="fTarget"></select>
          </div>
          <div class="field" id="fServiceWrap">
            <label for="fService">Действие</label>
            <select id="fService"></select>
          </div>
        </div>
        <div id="fErr" class="err"></div>
        <div class="actions">
          <button id="fSave" class="primary">Сохранить</button>
          <button id="fCancel">Отмена</button>
        </div>
      </div>

      <div id="list"></div>
    `;

    const q = this.shadowRoot.getElementById("q");
    q.addEventListener("input", () => {
      clearTimeout(this._timer);
      this._timer = setTimeout(() => {
        this._query = q.value.trim();
        this._load();
      }, 250);
    });
    this.shadowRoot.getElementById("status").addEventListener("change", (event) => {
      this._status = event.target.value;
      this._load();
    });
    this.shadowRoot.getElementById("addBtn").addEventListener("click", () => this._openEditor(null));
    this.shadowRoot.getElementById("fCancel").addEventListener("click", () => this._closeEditor());
    this.shadowRoot.getElementById("fSave").addEventListener("click", () => this._saveEditor());
    this.shadowRoot.getElementById("fFilter").addEventListener("input", (event) => {
      this._populateTargets(event.target.value, this.shadowRoot.getElementById("fTarget").value);
    });
    this.shadowRoot.getElementById("fTarget").addEventListener("change", () => {
      this._populateServices(this.shadowRoot.getElementById("fTarget").value, null);
    });
  }

  async _loadTargets() {
    try {
      const response = await this._hass.callService(
        "universal_llm_assist",
        "learned",
        { action: "targets" },
        undefined,
        false,
        true
      );
      this._targets = (response && response.response && response.response.targets) || [];
    } catch (_err) {
      this._targets = [];
    }
  }

  _populateTargets(filterText, selectedId) {
    const sel = this.shadowRoot.getElementById("fTarget");
    const needle = String(filterText || "").trim().toLowerCase();
    const filtered = this._targets.filter((item) => {
      if (!needle) return true;
      return `${item.name} ${item.entity_id} ${item.area}`.toLowerCase().includes(needle);
    });
    const groups = new Map();
    for (const d of DOMAIN_ORDER) groups.set(d, []);
    for (const item of filtered) {
      const bucket = groups.has(item.domain) ? item.domain : "other";
      if (!groups.has(bucket)) groups.set(bucket, []);
      groups.get(bucket).push(item);
    }
    let html = "";
    for (const [domain, items] of groups.entries()) {
      if (!items.length) continue;
      items.sort((a, b) => a.name.localeCompare(b.name, "ru"));
      const label = DOMAIN_LABELS[domain] || domain;
      html += `<optgroup label="${this._escape(label)}">`;
      for (const item of items) {
        const area = item.area ? ` (${item.area})` : "";
        const selAttr = item.entity_id === selectedId ? " selected" : "";
        html += `<option value="${this._escape(item.entity_id)}"${selAttr}>${this._escape(item.name + area)} — ${this._escape(item.entity_id)}</option>`;
      }
      html += `</optgroup>`;
    }
    if (!html) {
      html = `<option value="">Ничего не найдено</option>`;
    }
    sel.innerHTML = html;
    if (selectedId && Array.from(sel.options).some((o) => o.value === selectedId)) {
      sel.value = selectedId;
    }
    this._populateServices(sel.value, null);
  }

  _populateServices(entityId, selectedService) {
    const sel = this.shadowRoot.getElementById("fService");
    const domain = entityId && entityId.includes(".") ? entityId.split(".", 1)[0] : "";
    const options = DOMAIN_SERVICES[domain] || DOMAIN_SERVICES.default;
    sel.innerHTML = options
      .map(([val, label]) => `<option value="${this._escape(val)}">${this._escape(label)}</option>`)
      .join("");
    if (selectedService && options.some(([val]) => val === selectedService)) {
      sel.value = selectedService;
    }
  }

  _extractRuleTarget(rule) {
    const first = (rule && rule.actions && rule.actions[0]) || null;
    if (!first) return { entityId: "", service: "" };
    const [name, args = {}] = first;
    const entityId = args.script_id || args.scene_id || args.entity_id || "";
    const service = args.service || args.action || (name === "run_script" ? "run_script" : name === "activate_scene" ? "activate_scene" : "");
    return { entityId, service };
  }

  async _openEditor(rule) {
    if (!this._targets.length) {
      await this._loadTargets();
    }
    const editor = this.shadowRoot.getElementById("editor");
    const title = this.shadowRoot.getElementById("editorTitle");
    const fPhrase = this.shadowRoot.getElementById("fPhrase");
    const fFilter = this.shadowRoot.getElementById("fFilter");
    const fErr = this.shadowRoot.getElementById("fErr");
    fErr.textContent = "";
    fFilter.value = "";
    if (rule) {
      this._editingOldPhrase = rule.phrase || "";
      title.textContent = "Редактировать команду";
      fPhrase.value = rule.phrase || "";
      const { entityId, service } = this._extractRuleTarget(rule);
      this._populateTargets("", entityId);
      this._populateServices(entityId || this.shadowRoot.getElementById("fTarget").value, service);
    } else {
      this._editingOldPhrase = null;
      title.textContent = "Новая команда (сразу на 1-й шаг)";
      fPhrase.value = "";
      this._populateTargets("", "");
    }
    editor.classList.add("open");
    fPhrase.focus();
  }

  _closeEditor() {
    this.shadowRoot.getElementById("editor").classList.remove("open");
    this.shadowRoot.getElementById("fErr").textContent = "";
    this._editingOldPhrase = null;
  }

  async _saveEditor() {
    const phrase = this.shadowRoot.getElementById("fPhrase").value.trim();
    const entityId = this.shadowRoot.getElementById("fTarget").value;
    const service = this.shadowRoot.getElementById("fService").value;
    const fErr = this.shadowRoot.getElementById("fErr");
    const btn = this.shadowRoot.getElementById("fSave");
    fErr.textContent = "";
    if (!phrase) {
      fErr.textContent = "Введите голосовую фразу.";
      return;
    }
    if (!entityId) {
      fErr.textContent = "Выберите скрипт или устройство.";
      return;
    }
    const payload = { action: "save", phrase, entity_id: entityId, service };
    if (this._editingOldPhrase) {
      payload.old_phrase = this._editingOldPhrase;
    }
    btn.disabled = true;
    try {
      await this._hass.callService("universal_llm_assist", "learned", payload);
      this._closeEditor();
      await this._load();
    } catch (err) {
      fErr.textContent = String(err && err.message ? err.message : err);
    } finally {
      btn.disabled = false;
    }
  }

  async _load() {
    const data = { action: "search", query: this._query };
    if (this._status) data.status = this._status;
    let rules = [];
    let failed = null;
    try {
      const response = await this._hass.callService(
        "universal_llm_assist",
        "learned",
        data,
        undefined,
        false,
        true
      );
      rules = (response && response.response && response.response.rules) || [];
    } catch (err) {
      failed = String(err && err.message ? err.message : err);
    }
    this._rules = rules;
    this._render(rules, failed);
  }

  _render(rules, failed) {
    const list = this.shadowRoot.getElementById("list");
    this.shadowRoot.getElementById("count").textContent = failed
      ? ""
      : `${rules.length} ${rules.length === 1 ? "команда" : "команд"}`;
    if (failed) {
      list.innerHTML = `<div class="empty">Не удалось прочитать кэш: ${this._escape(failed)}</div>`;
      return;
    }
    if (!rules.length) {
      list.innerHTML = `<div class="empty">Пока ничего не выучено. Нажмите «+ Добавить команду», чтобы создать вручную.</div>`;
      return;
    }
    const rows = rules
      .map((rule, idx) => {
        const [label, color] = STATUS[rule.status] || [rule.status, "#666"];
        const actions = (rule.actions || [])
          .map((item) => {
            const args = Object.entries(item[1] || {})
              .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
              .join(", ");
            return `${this._escape(item[0])}(${this._escape(args)})`;
          })
          .join("<br>");
        const phrase = this._escape(rule.phrase || "");
        return `<tr>
          <td>${phrase}<br><span class="muted">${this._escape(rule.signature || "")}</span></td>
          <td><code>${actions}</code></td>
          <td>${rule.count || 0}</td>
          <td style="color:${color}">${this._escape(label)}</td>
          <td>
            <div class="actions">
              ${rule.status === "active" ? "" : `<button data-approve="1" data-idx="${idx}">Включить</button>`}
              <button data-edit="1" data-idx="${idx}">Редактировать</button>
              <button data-forget="1" data-idx="${idx}">Удалить</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
    list.innerHTML = `<table>
      <thead><tr><th>Фраза</th><th>Что делает</th><th>Повторов</th><th>Статус</th><th></th></tr></thead>
      <tbody>${rows}</tbody></table>`;

    list.querySelectorAll("button[data-edit]").forEach((button) => {
      button.addEventListener("click", () => {
        const rule = this._rules[Number(button.dataset.idx)];
        if (rule) this._openEditor(rule);
      });
    });

    list.querySelectorAll("button[data-forget], button[data-approve]").forEach((button) => {
      button.addEventListener("click", async () => {
        const rule = this._rules[Number(button.dataset.idx)];
        if (!rule) return;
        const action = button.hasAttribute("data-forget") ? "forget" : "approve";
        button.disabled = true;
        try {
          await this._hass.callService("universal_llm_assist", "learned", { action, phrase: rule.phrase });
        } finally {
          this._load();
        }
      });
    });
  }

  _escape(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}

customElements.define("learned-commands-panel", LearnedCommandsPanel);
