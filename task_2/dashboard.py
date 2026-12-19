"""
dashboard.py — дашборд Taipy «Можно ли доверять модели»: как модель-советник, которая сортирует
карточки SOC по вероятности инцидента, отработала в эксплуатации.

Запуск из папки task_2 (после prepare.py):
    python dashboard.py
и открыть http://localhost:5003

Пять страниц — пять вопросов руководителя SOC:
    1 · Итоги          — что модель дала за период эксплуатации?
    2 · Согласие       — как часто модель согласна с вердиктом аналитиков?
    3 · Пропуски       — сколько реальных инцидентов модель пропускает и какие?
    4 · Зоны ошибок    — ошибается случайно или систематически? где именно?
    5 · Можно ли верить — честна ли оценка модели и не устарела ли она?
На листах — только KPI-плитки и графики: важные числа упакованы в плитки, а выводы и ответ
«почему выбран именно этот график» (WHY в dashboard_charts.py) вынесены в REPORT.md (report.py).
"""
from __future__ import annotations

import pandas as pd
from taipy.gui import Gui, navigate

from chart_sync import ChartSyncLibrary

import dashboard_charts as ch
import dashboard_data as dd
import dashboard_kpis as kp
from dashboard_charts import PLOT_CONFIG  # noqa: F401  (используется в разметке страниц)
from dashboard_data import CRIT_ORDER  # noqa: F401

STORE = dd.load()
TARGET_MISS = dd.target_miss(STORE)          # доля пропусков на приёмке — уровень, с которым модель сдана

# ---------------------------------------------------------------- состояние (значения по умолчанию)
PERIODS = dd.period_options(STORE)
ORGS = dd.org_options(STORE)
POLICIES = list(STORE.policies)
period, org, crit_sel, policy = dd.PERIOD_ALL, dd.ALL, list(CRIT_ORDER), dd.default_policy(STORE)
crit_caption = "Все уровни"
SEG_LOV = list(dd.SEGMENTS)
seg_by = SEG_LOV[0]
METRIC_LOV = list(dd.METRICS)
seg_metric = METRIC_LOV[0]
MISS_VIEW_LOV = ["Доли (%)", "Количество"]
miss_view = MISS_VIEW_LOV[0]

NAV = [("/results", "1 · Итоги"), ("/agreement", "2 · Согласие"), ("/misses", "3 · Пропуски"),
       ("/errors", "4 · Зоны ошибок"), ("/score", "5 · Уверенность"),
       ("/curves", "6 · Кривые"), ("/shift", "7 · Сдвиг"), ("/drift", "8 · Динамика")]
PAGE_NAV = [label for _, label in NAV]
page_nav = PAGE_NAV[0]
seg_height = "380px"


def _filters(s) -> dd.Filters:
    return dd.Filters(period=s.period, org=s.org, crit=list(s.crit_sel or []), policy=s.policy)


# ================================================================ расчёт представлений
def caption(store: dd.Store, f: dd.Filters, oper: pd.DataFrame) -> str:
    p = store.meta["periods"]
    span = (f"эксплуатация {dd.fmt_date(p['oper'][0])} — {dd.fmt_date(p['oper'][1])}" if f.period == dd.PERIOD_ALL
            else f"эксплуатация: {f.period.lower()}")
    n_lab = int((oper["y"] >= 0).sum())
    # метрики, каскад и разгрузка очереди считаются только по карточкам с вердиктом — показываем обе базы
    acc = f"приёмка: весь тест-сплит окна {dd.fmt_date(p['train'][0])} — {dd.fmt_date(p['train'][1])} без фильтров"
    if not dd.is_default_policy(store, f):
        acc += f", пересчитан при пороге {dd.fmt_num(dd.threshold_of(store, f), 4)} (не карточка модели)"
    return (f"{span} · {acc} "
            f"· порог {dd.fmt_num(dd.threshold_of(store, f), 4)} · {dd.fmt_int(len(oper))} "
            f"{dd.plural(len(oper), ('карточка', 'карточки', 'карточек'))}: с вердиктом {dd.fmt_int(n_lab)}, "
            f"без вердикта {dd.fmt_int(len(oper) - n_lab)} — вне метрик")


def view_segments(oper: pd.DataFrame, by: str, metric_label: str) -> dict:
    metric = dd.METRICS[metric_label]
    return dict(fig_seg=ch.fig_segments(dd.segment_table(oper, by, metric), metric))


def dumbbell_rows(cv: dd.Confusion, c: dd.Confusion) -> list:
    """Показатели, которые можно сравнивать между выборками с разной долей инцидентов (методичка, 5.1):
    recall и согласие на FP от доли инцидентов не зависят; precision зависит — её здесь нет.
    Доля инцидентов в потоке — контекст: показывает, насколько выборки различаются."""
    nan = float("nan")
    return [("Найдено реальных инцидентов (recall)", cv.recall, c.recall),
            ("Согласие с аналитиком на FP", cv.specificity, c.specificity),
            ("Очередь разгружена (низкий приоритет)", cv.low_share, c.low_share),
            ("Доля инцидентов в потоке", cv.pos / cv.n if cv.n else nan, c.pos / c.n if c.n else nan)]


def crit_label(selected) -> str:
    chosen = list(selected or [])
    if not chosen or len(chosen) == len(CRIT_ORDER):
        return "Все уровни"
    if len(chosen) == 1:
        return chosen[0]
    return f"Выбрано {len(chosen)} из {len(CRIT_ORDER)}"


def compute_all(store: dd.Store, f: dd.Filters, ctl: dict) -> dict:
    thr = dd.threshold_of(store, f)
    oper = dd.apply_filters(store, f)            # эксплуатация: фильтры шапки (месяц, организация, критичность)
    val = dd.acceptance(store, f)                # приёмка: всегда весь тест-сплит, фильтры шапки не действуют
    acc = dd.acceptance_label(store, f)          # «на приёмке» или «на приёмке при пороге …» для «что если»
    mon = dd.timeline(store, f)
    mon_oper = mon[mon["part"] == dd.OPER] if len(mon) else mon
    sel = dd.selected_month(store, f)
    c, cv = dd.confusion(oper), dd.confusion(val)
    tm = cv.miss if cv.pos else TARGET_MISS        # уровень приёмки при выбранном пороге

    out = dict(period_caption=caption(store, f, oper))
    # 1 · Итоги
    out |= dict(fig_waterfall=ch.fig_queue_waterfall(c), fig_gains=ch.fig_gains(val, oper, thr))
    out |= kp.results(oper, c, cv, tm, val, acc=acc)
    # 2 · Согласие
    out |= dict(fig_sankey=ch.fig_sankey(c), fig_agree=ch.fig_agreement_monthly(mon, sel))
    out |= kp.agreement(oper, c, cv, acc=acc)
    # 3 · Пропуски
    miss_mode = "count" if str(ctl.get("miss_view", "")).startswith("Кол") else "rate"
    out |= dict(fig_miss=ch.fig_miss_monthly(mon, tm, sel, ref_label=acc, mode=miss_mode),
                fig_missed_rules=ch.fig_missed_rules(oper))
    out |= kp.misses(oper, c, mon_oper, thr, tm, val, acc=acc)
    # 4 · Зоны ошибок
    out |= view_segments(oper, ctl["seg_by"], ctl["seg_metric"])
    out |= dict(fig_hist=ch.fig_score_hist(oper, thr))
    out |= kp.errors(oper, c, cv, acc=acc)
    # 5 · Можно ли верить
    val_title = "Приёмка" if dd.is_default_policy(store, f) else f"Приёмка, порог {dd.fmt_num(thr, 4)}"
    out |= dict(fig_rocpr=ch.fig_roc_pr(val, oper, thr, val_title),
                fig_cal=ch.fig_calibration(val, oper), fig_drift=ch.fig_drift(mon, sel),
                fig_dumbbell=ch.fig_dumbbell(dumbbell_rows(cv, c)))
    out |= kp.trust(oper, val, mon_oper, store.meta, acc=acc)
    out["crit_caption"] = crit_label(f.crit)
    seg = out.get("fig_seg")
    out["seg_height"] = f"{int(getattr(getattr(seg, 'layout', None), 'height', None) or 380)}px"
    return out


_ctl0 = dict(seg_by=seg_by, seg_metric=seg_metric, miss_view=miss_view)
globals().update(compute_all(STORE, dd.Filters(policy=policy), _ctl0))   # начальные значения для Taipy


# ================================================================ обработчики
def _assign(state, values: dict):
    with state:                                    # одно обновление интерфейса вместо десятков
        for k, v in values.items():
            setattr(state, k, v)


def _ctl(state) -> dict:
    return {k: getattr(state, k) for k in _ctl0}


def on_filter(state, var_name=None, value=None):
    _assign(state, compute_all(STORE, _filters(state), _ctl(state)))


def on_reset(state, *args):
    with state:
        state.period, state.org, state.crit_sel = dd.PERIOD_ALL, dd.ALL, list(CRIT_ORDER)
        state.policy = dd.default_policy(STORE)
        state.crit_caption = "Все уровни"
    on_filter(state)


def on_segments(state, var_name, value):
    vals = view_segments(dd.apply_filters(STORE, _filters(state)), state.seg_by, state.seg_metric)
    fig = vals["fig_seg"]
    vals["seg_height"] = f"{int(getattr(fig.layout, 'height', None) or 380)}px"
    _assign(state, vals)


def on_page_nav(state, var_name=None, value=None):
    label = value or state.page_nav
    route = next((path.strip("/") for path, name in NAV if name == label), "results")
    navigate(state, route)


def on_navigate(state, page_name):
    label = next((name for path, name in NAV if path.strip("/") == page_name), None)
    if label:
        state.page_nav = label
    return page_name


def on_init(state):
    navigate(state, "results")


# ================================================================ разметка страниц
def card(title: str, fig: str, height: int | str, controls: str = "", note: str = "") -> str:
    """Карточка графика: вопрос-заголовок, при необходимости переключатели, сам график.
    Обоснование выбора графика — в REPORT.md, а не на листе."""
    n_ctl = controls.count("selector")
    cols = " ".join(["1"] + ["auto"] * n_ctl)
    note_html = f"<|{note}|text|class_name=card-note|>\n" if note else ""
    head = (f"<|layout|columns={cols}|gap=12px|class_name=card-head|\n<|{title}|text|class_name=card-title|>\n\n{controls}\n|>"
            if controls else f"<|{title}|text|class_name=card-title|>")
    return (f"<|part|class_name=card|\n{head}\n{note_html}"
            f"<|chart|figure={{{fig}}}|plot_config={{PLOT_CONFIG}}|height={height if isinstance(height, str) else str(height) + 'px'}|>\n|>")


def two(a: str, b: str, cols: str = "1 1") -> str:
    return f"<|layout|columns={cols}|gap=16px|\n{a}\n{b}\n|>"


def question(text: str) -> str:
    return f"<|{text}|text|class_name=page-q|>"


root_page = """
<|part|class_name=topbar|
<|layout|columns=1 auto|class_name=topbar-row|
<|part|class_name=brand|
<|SOC · можно ли доверять модели курса lgbm_gate1|text|class_name=brand-title|>
<|{period_caption}|text|class_name=brand-sub|>
|>
<|navbar|lov={NAV}|class_name=nav|>
|>
<|part|class_name=nav-select|
<|{page_nav}|selector|lov={PAGE_NAV}|dropdown|label=Страница|on_change=on_page_nav|>
|>

<|layout|columns=1 1 2 2 auto|gap=12px|class_name=filters|
<|{period}|selector|lov={PERIODS}|dropdown|label=Период эксплуатации|on_change=on_filter|>

<|{org}|selector|lov={ORGS}|dropdown|label=Организация|on_change=on_filter|>

<|part|
<|{crit_caption}|text|class_name=crit-summary|>
<|{crit_sel}|selector|lov={CRIT_ORDER}|dropdown|multiple|label=Критичность|on_change=on_filter|>
|>

<|{policy}|selector|lov={POLICIES}|dropdown|label=Порог модели: рабочий или «что если»|on_change=on_filter|>

<|Сбросить фильтры|button|on_action=on_reset|class_name=reset|>
|>
|>

<|part|class_name=page|
<|content|>
|>
"""

results_page = "\n\n".join([
    question("Что модель дала SOC за период эксплуатации?"),
    kp.markup("results"),
    two(card("Карточки с вердиктом: сколько модель убрала из очереди и чем за это заплатили", "fig_waterfall", 360),
        card("Сколько очереди надо разобрать, чтобы найти инциденты", "fig_gains", 360)),
])

agreement_page = "\n\n".join([
    question("Как часто модель соглашается с вердиктом аналитиков SOC?"),
    kp.markup("agreement"),
    two(card("Вердикт аналитика → решение модели", "fig_sankey", 380),
        card("Когда модель начала расходиться с аналитиками", "fig_agree", 360)),
])

misses_page = "\n\n".join([
    question("Сколько реальных инцидентов модель пропускает?"),
    kp.markup("misses"),
    two(card("Пропущенные инциденты по месяцам", "fig_miss", 380, controls=(
            "<|{miss_view}|selector|lov={MISS_VIEW_LOV}|dropdown|label=Показать|on_change=on_filter|>")),
        card("На каких правилах SIEM модель пропускает инциденты", "fig_missed_rules", 360),
        cols="3 2"),
])

errors_page = "\n\n".join([
    question("Модель ошибается случайно или систематически? Где именно?"),
    kp.markup("errors"),
    card("В каких срезах ошибок больше, чем по всем карточкам", "fig_seg", "{seg_height}", controls=(
        "<|{seg_by}|selector|lov={SEG_LOV}|dropdown|label=Срез|on_change=on_segments|>\n\n"
        "<|{seg_metric}|selector|lov={METRIC_LOV}|dropdown|label=Ошибка|on_change=on_segments|>")),
])

score_page = "\n\n".join([
    question("Насколько модель была уверена, когда ошиблась?"),
    kp.markup("score"),
    card("Где лежат оценки найденных, ложных и пропущенных", "fig_hist", 480),
])

curves_page = "\n\n".join([
    question("Насколько модель различает инциденты и ложные срабатывания?"),
    kp.markup("curves"),
    card("ROC и precision-recall на приёмке и в эксплуатации", "fig_rocpr", 580),
])

shift_page = "\n\n".join([
    question("Не устарела ли модель после приёмки?"),
    kp.markup("shift"),
    two(card("Если модель выдаёт «30 %», сколько на самом деле инцидентов", "fig_cal", 280),
        card("Что изменилось между приёмкой и эксплуатацией", "fig_dumbbell", 280)),
])

drift_page = "\n\n".join([
    question("Когда модель начала устаревать?"),
    card("Помесячная динамика", "fig_drift", 280,
         note="Обогащение: заполнены оба поля, «Вендор из сием» и «Алерт»."),
])

pages = {"/": root_page, "results": results_page, "agreement": agreement_page, "misses": misses_page,
         "errors": errors_page, "score": score_page, "curves": curves_page, "shift": shift_page,
         "drift": drift_page}

stylekit = {
    "color_primary": "#2a78d6", "color_secondary": "#52514e",
    "color_background_light": "#f8f9fb", "color_paper_light": "#ffffff",
    "font_family": "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif",
    "border_radius": 10, "input_button_height": "40px", "root_margin": "0",
}

# Gui создаётся на уровне модуля: Taipy берёт переменные страниц из кадра, где вызван Gui()
gui = Gui(pages=pages, css_file="dashboard.css")
gui.add_library(ChartSyncLibrary())

if __name__ == "__main__":
    gui.run(title="SOC · доверие к модели", dark_mode=False, stylekit=stylekit, port=5003,
            watermark="", use_reloader=False)
