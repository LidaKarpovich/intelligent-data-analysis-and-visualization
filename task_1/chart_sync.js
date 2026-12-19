(function () {
  if (window.__socChartSync) return;
  window.__socChartSync = true;
  var ROUTES = [
    ["/overview", "Обзор"], ["/composition", "Состав"], ["/rules", "Правила"],
    ["/rules_table", "Таблица правил"], ["/wait", "Ожидание"], ["/groups", "Группы ожидания"],
    ["/shape", "Форма"], ["/flow", "Потоки"], ["/search", "Где искать"],
    ["/addresses", "Адреса и правила"]
  ];
  function ensureNav() {
    var host = document.querySelector(".nav-select");
    if (!host || host.querySelector("select.soc-page")) return;
    var sel = document.createElement("select");
    sel.className = "soc-page";
    sel.setAttribute("aria-label", "Страница");
    ROUTES.forEach(function (route) {
      var opt = document.createElement("option");
      opt.value = route[0];
      opt.textContent = route[1];
      if (location.pathname === route[0]) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", function () { location.href = sel.value; });
    host.appendChild(sel);
    var old = host.querySelector(".taipy-selector");
    if (old) old.style.display = "none";
  }
  setInterval(function () {
    ensureNav();
    document.querySelectorAll(".js-plotly-plot").forEach(function (el) {
      var svg = el.querySelector(".svg-container");
      if (!svg) return;
      var figH = el._fullLayout && el._fullLayout.height;
      var h = figH ? figH + "px" : svg.style.height;
      if (h && h !== "100%" && el.style.height !== h) el.style.height = h;
      var parent = el.parentElement;
      if (!window.Plotly || !parent) return;
      var want = parent.clientWidth;
      if (want > 40 && Math.abs(el.clientWidth - want) > 2) window.Plotly.Plots.resize(el);
    });
  }, 300);
})();
