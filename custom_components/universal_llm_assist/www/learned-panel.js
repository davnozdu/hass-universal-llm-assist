// Панель «Выученные команды»: список, поиск и удаление по одной.
// Без внешних библиотек: обычный DOM, чтобы не ломаться при обновлениях HA.
const STATUS = {
  active: ["Работает", "#2e7d32"],
  pending: ["Ждёт подтверждения", "#ef6c00"],
  watching: ["Учится", "#1565c0"],
  broken: ["Не сработала", "#c62828"],
};

class LearnedCommandsPanel extends HTMLElement {
  constructor() {
    super();
    this._query = "";
    this._status = "";
    this._timer = null;
    this.attachShadow({ mode: "open" });
  }

  set hass(hass) {
    this._hass = hass;
    if (!this._built) {
      this._build();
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
        input { min-width:280px; }
        table { width:100%; border-collapse:collapse; font-size:14px; }
        th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--divider-color,#eee); vertical-align:top; }
        th { font-weight:500; opacity:.7; }
        code { font-family: ui-monospace, Menlo, monospace; font-size:12px; opacity:.85; }
        button { padding:5px 10px; font-size:13px; border-radius:6px; border:1px solid var(--divider-color,#ccc);
          background:transparent; color:inherit; cursor:pointer; }
        button:hover { background: rgba(127,127,127,.12); }
        .muted { opacity:.6; font-size:13px; }
        .empty { padding:24px; text-align:center; opacity:.6; }
      </style>
      <h1>Выученные команды</h1>
      <p class="muted">На вопрос «Верно?» отвечайте только «да» или «нет»; молчание считается «да»,
        а любая другая фраза в этот момент отбрасывается.</p>
      <div class="bar">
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
    this._render(rules, failed);
  }

  _render(rules, failed) {
    const list = this.shadowRoot.getElementById("list");
    this.shadowRoot.getElementById("count").textContent = failed
      ? ""
      : `${rules.length} ${rules.length === 1 ? "команда" : "команд"}`;
    if (failed) {
      list.innerHTML = `<div class="empty">Не удалось прочитать кэш: ${failed}</div>`;
      return;
    }
    if (!rules.length) {
      list.innerHTML = `<div class="empty">Пока ничего не выучено.</div>`;
      return;
    }
    const rows = rules
      .map((rule) => {
        const [label, color] = STATUS[rule.status] || [rule.status, "#666"];
        const actions = (rule.actions || [])
          .map((item) => {
            const args = Object.entries(item[1] || {})
              .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
              .join(", ");
            return `${item[0]}(${args})`;
          })
          .join("<br>");
        const phrase = this._escape(rule.phrase || "");
        return `<tr>
          <td>${phrase}<br><span class="muted">${this._escape(rule.signature || "")}</span></td>
          <td><code>${actions}</code></td>
          <td>${rule.count || 0}</td>
          <td style="color:${color}">${label}</td>
          <td>
            ${rule.status === "active" ? "" : '<button data-approve="1">Включить</button>'}
            <button data-forget="1">Удалить</button>
          </td>
        </tr>`;
      })
      .join("");
    list.innerHTML = `<table>
      <thead><tr><th>Фраза</th><th>Что делает</th><th>Повторов</th><th>Статус</th><th></th></tr></thead>
      <tbody>${rows}</tbody></table>`;
    list.querySelectorAll("button[data-forget], button[data-approve]").forEach((button) => {
      button.addEventListener("click", async () => {
        const row = button.closest("tr");
        const phrase = row ? row.querySelector("td").childNodes[0].textContent : "";
        const action = button.hasAttribute("data-forget") ? "forget" : "approve";
        button.disabled = true;
        try {
          await this._hass.callService("universal_llm_assist", "learned", { action, phrase });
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
      .replace(/>/g, "&gt;");
  }
}

customElements.define("learned-commands-panel", LearnedCommandsPanel);
