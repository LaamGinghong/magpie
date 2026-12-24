let observer, styled;
let entries = [];
export function present(entry) {
  if (!entries.includes(entry)) entries.push(entry);
  for (const entry of entries) {
    if (!entry.unframed && !entry.visibleOption) continue;
    for (const sec of document.querySelectorAll(`.plugin-panel[data-panel="${entry.key}"]`)) {
      sec.classList.toggle("unframed", entry.unframed === true);
      sec.querySelector(".plugin-panel-body").classList.toggle("unframed", entry.unframed === true);
      const option = document.querySelector(`.plugin-option[data-key="${entry.visibleOption}"] .opt[data-seg="on"]`);
      sec.hidden = !!entry.visibleOption && option?.getAttribute("aria-pressed") !== "true";
    }
  }
  if (!observer) {
    observer = new MutationObserver(() => { const current = entries; entries = []; for (const entry of current) present(entry); });
    observer.observe(document.documentElement, { attributes: true, subtree: true, attributeFilter: ["aria-pressed"] });
  }
  if (styled) return;
  styled = document.createElement("style");
  styled.textContent = ".plugin-panel-body.unframed{border:0;border-radius:0;background:transparent}.editor .plugin-panel.unframed .row-head{padding-top:0}";
  document.head.append(styled);
}
