"""
dashboard.py — дашборд Taipy для задания 3 (SHAP / XAI · команда team = 5).

Запуск из папки task_3 (после prepare.py):
    python dashboard.py
и открыть http://localhost:5004

Пять страниц — три уровня объяснений (карточка, группа похожих, весь поток), дрейф и проверка кейсов:
    1 · Почему так?       — локальный SHAP-водопад, баланс, Top-N, поля карточки, ручка порога τ
    2 · Похожие карточки  — Hexbin-карта похожести (SHAP / PCA / t-SNE), 20-NN и Violin по группе
    3 · Весь поток        — Beeswarm, глобальная важность + Ablation, ALE / PDP / ICE и group-PDP
    4 · Дрейф             — гантели сдвига |SHAP| + PSI и профили распределений Приёмка -> Прод
    5 · Проверка кейсов   — сверка топ-признаков с 95 % ДИ Уилсона: подтверждённые и сомнительные кейсы
"""
from __future__ import annotations

import numpy as np
from taipy.gui import Gui, navigate

from chart_sync import ChartSyncLibrary

import dashboard_charts as ch
import dashboard_data as dd
import dashboard_kpis as kp
from dashboard_charts import PLOT_CONFIG  # noqa: F401
from feature_registry import CAT_FEATURES_12, FEATURE_ORDER_73, NUMERIC_FEATURES_43, REGISTRY

STORE = dd.load()

# ---------------------------------------------------------------- опции селекторов
NAV = [
    ("/card", "1 · Почему так?"),
    ("/similar", "2 · Похожие"),
    ("/neighbors", "3 · Соседи"),
    ("/signals", "4 · Сигналы"),
    ("/shape", "5 · Форма признака"),
    ("/corr", "6 · Почему не PDP"),
    ("/drift", "7 · Дрейф"),
    ("/cases", "8 · Проверка"),
]
PAGE_NAV = [label for _, label in NAV]
page_nav = PAGE_NAV[0]
map_note = "Кластеры: MiniBatchKMeans, 12 групп. Сейчас PCA по 73 вкладам SHAP."

OUTCOME_LOV = ["Все (8)", "FN", "FP", "TP", "TN"]
PRESET_LOV = list(dd.PRESETS.keys())
DETAIL_LOV = ["73 поля SOC", "1 099 фич модели"]
SPACE_LOV = ["SHAP 73D (PCA)", "Признаки (SVD-20)", "SHAP (t-SNE)"]
COLOR_LOV = [
    "Доля инцидентов (факт)",
    "Плотность карточек (классический Hexbin)",
    "Решение модели (приоритет)",
    "Доля ошибок модели",
    "Кластер выбранной карточки",
    "Топ-5 кластеров (дискретно)",
]
GROUP_LOV = ["40 ближайших по SHAP", "Тот же исход (практика 320)", "Весь срез практики (320)"]
SAMPLE_LOV = ["Эксплуатация", "Приёмка"]
DRIFT_SORT_LOV = ["По сдвигу |SHAP|", "По PSI", "По росту пропусков"]
CASE_LOV = list(dd.CURATED_CASES.keys())
VERIF_PER_LOV = ["Эксплуатация", "Обучение"]

NUM_LABEL_TO_COL = {f"{REGISTRY[c].label_ru} ({c})": c for c in NUMERIC_FEATURES_43}
NUM_LOV = list(NUM_LABEL_TO_COL.keys())
CAT_LABEL_TO_COL = {f"{REGISTRY[c].label_ru} ({c})": c for c in CAT_FEATURES_12}
CAT_LOV = list(CAT_LABEL_TO_COL.keys())
ALL_LABEL_TO_COL = {f"{REGISTRY[c].label_ru} ({c})": c for c in FEATURE_ORDER_73}
DRIFT_FEAT_LOV = list(ALL_LABEL_TO_COL.keys())

# ---------------------------------------------------------------- состояние по умолчанию
outcome_flt = OUTCOME_LOV[0]
tau_preset = PRESET_LOV[0]
log10_tau = float(np.log10(dd.DEFAULT_TAU))
CARD_LOV = dd.card_options(STORE, outcome_flt, dd.DEFAULT_TAU)
card_sel = CARD_LOV[0]                                # первая FN-карточка (#1 · 523480)
top_n = 10
detail_lvl = DETAIL_LOV[0]

map_space = SPACE_LOV[0]
map_color = COLOR_LOV[0]
group_mode = GROUP_LOV[0]

bw_sample = SAMPLE_LOV[0]
num_feat_lbl = next((k for k, v in NUM_LABEL_TO_COL.items() if v == "create_lag_s"), NUM_LOV[0])
curve_period = SAMPLE_LOV[0]
cat_feat_lbl = next((k for k, v in CAT_LABEL_TO_COL.items() if v == "Вендор из сием"), CAT_LOV[0])

drift_sort = DRIFT_SORT_LOV[0]
drift_feat_lbl = next((k for k, v in ALL_LABEL_TO_COL.items() if v == "Вендор из сием"), DRIFT_FEAT_LOV[0])

case_sel = CASE_LOV[1]                                # сомнительный FP #4 · 526930 по умолчанию для наглядности
verif_period = VERIF_PER_LOV[0]
case_summary_text = ""

# Состояние по умолчанию

ALE_Y_LOV = ["Автофокус (ALE/PDP)", "Полная шкала (0–100 %)"]
VERIF_SCALE_LOV = ["Автофокус по ДИ", "Полная шкала (0–100 %)"]
VERIF_CI_LOV = ["С 95 % ДИ Уилсона", "Без усов (только точки)"]

ale_y_mode = ALE_Y_LOV[0]
verif_scale = VERIF_SCALE_LOV[0]
verif_ci_mode = VERIF_CI_LOV[0]


DIST_MODE_LOV = ["Гистограмма (равные бины)", "KDE (сглаженная плотность)"]
DRIFT_FILTER_LOV = ["Сильный дрейф (PSI ≥ 0,25)", "Все 73 поля"]

ale_dist_mode = DIST_MODE_LOV[0]
kde_bw = 1.0

drift_filter = DRIFT_FILTER_LOV[0]
DRIFT_PAGE_LOV = dd.drift_page_options(len(dd.drift_filtered(STORE, drift_sort, True)))
drift_page = DRIFT_PAGE_LOV[0]


# ---------------------------------------------------------------- расчёт представлений
def current_tau(preset: str, l10: float) -> float:
    p_val = dd.PRESETS.get(preset)
    if p_val is not None:
        return float(p_val)
    return float(np.clip(10.0 ** float(l10), 1e-5, 0.99))


def header_caption(store: dd.Store, tau: float) -> str:
    p = store.meta["counts"]
    cm_p = dd.confusion_from_proba(store.practice_320["y_true"].to_numpy(), store.practice_320["proba"].to_numpy(), tau)
    cm_t5 = dd.confusion_from_proba(store.team5_cards["y_true"].to_numpy(), store.team5_cards["proba_calc"].to_numpy(), tau)
    flag = "" if abs(tau - dd.DEFAULT_TAU) <= 1e-6 else " (НЕ эталон курса)"
    return (
        f"команда team = {store.meta['team']} (8 карточек) · модель lgbm_gate1__v001 (73 поля / 1 099 фич) · "
        f"τ = {dd.fmt_num(tau, 4)}{flag} · команда 5: TP {cm_t5['tp']}/FP {cm_t5['fp']}/FN {cm_t5['fn']}/TN {cm_t5['tn']} · "
        f"практика ({p['practice_total']}): TP {cm_p['tp']}/FP {cm_p['fp']}/FN {cm_p['fn']}/TN {cm_p['tn']}"
    )


def view_card(store: dd.Store, eid: int, tau: float, n_top: int, detail: str) -> dict:
    slc = dd.slice_top_n(store, eid, n_top, detail)
    fig_wf = ch.fig_card_waterfall(slc, tau)
    px = int(getattr(fig_wf.layout, "height", None) or ch.waterfall_px(n_top + 1))
    return (
        kp.page_card(store, eid, tau, slc)
        | dict(
            fig_card_wf=fig_wf,
            wf_height=f"{px}px",
            fig_card_bal=ch.fig_card_balance(slc),
            tbl_card_fields=dd.build_card_table(store, eid, n_top, only_top=False),
        )
    )


def projection_note(space: str) -> str:
    if "t-SNE" in space:
        return "Кластеры: MiniBatchKMeans, 12 групп. Сейчас t-SNE по вкладам SHAP, только для глаза."
    if "SVD" in space:
        return "Кластеры: MiniBatchKMeans, 12 групп. Сейчас SVD по 20 компонентам признаков."
    return "Кластеры: MiniBatchKMeans, 12 групп. Сейчас PCA по 73 вкладам SHAP."


def view_similar(store: dd.Store, eid: int, space: str, color: str, grp_mode: str, tau: float) -> dict:
    grp = dd.similar_group_shap(store, eid, grp_mode)
    return (
        kp.page_similar(store, eid, space, tau)
        | dict(
            fig_hexmap=ch.fig_sim_hexmap(store, eid, space, color, tau, show_neighbors=True),
            fig_violin=ch.fig_group_violin(grp, eid),
            tbl_neighbors=dd.neighbors_table(store, eid, space, tau),
            map_note=projection_note(space),
        )
    )


def view_global(
    store: dd.Store, sample: str, n_lbl: str, c_per: str, c_lbl: str, eid: int,
    y_mode: str = ALE_Y_LOV[0], dist_mode: str = DIST_MODE_LOV[0], bw: float = 1.0,
) -> dict:
    nf = NUM_LABEL_TO_COL[n_lbl]
    cf = CAT_LABEL_TO_COL[c_lbl]
    return (
        kp.page_global(store, sample, nf, c_per)
        | dict(
            fig_beeswarm=ch.fig_beeswarm(store, sample),
            fig_global_dot=ch.fig_global_dot(store),
            fig_ale=ch.fig_ale_pdp_ice(store, nf, c_per, eid, show_ice=True, y_mode=y_mode,
                                       dist_mode=dist_mode, kde_bw=float(bw)),
            fig_gpdp=ch.fig_cat_gpdp(store, cf),
            fig_corr_hm=ch.fig_corr_heatmap(store, min_abs_corr=0.50),
        )
    )


def view_drift(store: dd.Store, sort_by: str, f_lbl: str, flt_lbl: str, page_lbl: str) -> dict:
    col = ALL_LABEL_TO_COL[f_lbl]
    only_high = flt_lbl.startswith("Сильный")
    p_idx = dd.parse_page_idx(page_lbl)
    return (
        kp.page_drift(store)
        | dict(
            fig_drift_db=ch.fig_drift_dumbbell(store, sort_by, only_high_psi=only_high, page_idx=p_idx),
            fig_drift_dist=ch.fig_drift_dist(store, col),
        )
    )


def view_cases(store: dd.Store, case_name: str, period: str, tau: float,
               scale_mode: str = VERIF_SCALE_LOV[0], ci_mode: str = VERIF_CI_LOV[0]) -> dict:
    info = dd.CURATED_CASES[case_name]
    eid = int(info["EntityId"])
    why = str(info["why_case"]).split(".")[0].strip()
    txt = f"{info['verdict_tag']}. {why}. {info['action']}."
    return (
        kp.page_cases(store, eid, period, tau)
        | dict(
            case_summary_text=txt,
            fig_verify=ch.fig_verify_wilson(store, eid, period, scale_mode=scale_mode, show_ci=ci_mode.startswith("С")),
            tbl_verify=dd.verification_table(store, eid, period),
        )
    )


def compute_all(
    store: dd.Store, eid: int, tau: float, n_top: int, detail: str,
    space: str, color: str, grp_mode: str,
    sample: str, n_lbl: str, c_per: str, c_lbl: str,
    y_mode: str, dist_mode: str, bw: float,
    d_sort: str, d_feat: str, d_flt: str, d_page: str,
    c_name: str, v_per: str, v_scale: str, v_ci: str,
) -> dict:
    out = dict(
        period_caption=header_caption(store, tau),
        tau_display=f"τ = {dd.fmt_num(tau, 4)} ({dd.fmt_proba(tau)})",
    )
    out |= view_card(store, eid, tau, n_top, detail)
    out |= view_similar(store, eid, space, color, grp_mode, tau)
    out |= view_global(store, sample, n_lbl, c_per, c_lbl, eid, y_mode, dist_mode, bw)
    out |= view_drift(store, d_sort, d_feat, d_flt, d_page)
    out |= view_cases(store, c_name, v_per, tau, v_scale, v_ci)
    return out


_eid0 = dd.parse_entity_id(card_sel, int(STORE.team5_cards["EntityId"].iloc[0]))
globals().update(compute_all(
    STORE, _eid0, dd.DEFAULT_TAU, top_n, detail_lvl,
    map_space, map_color, group_mode,
    bw_sample, num_feat_lbl, curve_period, cat_feat_lbl,
    ale_y_mode, ale_dist_mode, kde_bw,
    drift_sort, drift_feat_lbl, drift_filter, drift_page,
    case_sel, verif_period, verif_scale, verif_ci_mode,
))


# ---------------------------------------------------------------- обработчики Taipy
def _assign(state, values: dict):
    with state:
        for k, v in values.items():
            setattr(state, k, v)


def _cur_eid(state) -> int:
    return dd.parse_entity_id(state.card_sel, int(STORE.team5_cards["EntityId"].iloc[0]))


def _refresh_card_and_similar(state, tau: float):
    eid = _cur_eid(state)
    vals = dict(
        period_caption=header_caption(STORE, tau),
        tau_display=f"τ = {dd.fmt_num(tau, 4)} ({dd.fmt_proba(tau)})",
    )
    vals |= view_card(STORE, eid, tau, int(state.top_n), state.detail_lvl)
    vals |= view_similar(STORE, eid, state.map_space, state.map_color, state.group_mode, tau)
    vals |= view_global(STORE, state.bw_sample, state.num_feat_lbl, state.curve_period, state.cat_feat_lbl, eid, state.ale_y_mode, state.ale_dist_mode, state.kde_bw)
    vals |= view_cases(STORE, state.case_sel, state.verif_period, tau, state.verif_scale, state.verif_ci_mode)
    _assign(state, vals)


def on_outcome_filter(state, var_name=None, value=None):
    tau = current_tau(state.tau_preset, state.log10_tau)
    opts = dd.card_options(STORE, state.outcome_flt, tau)
    sel = state.card_sel if state.card_sel in opts else opts[0]
    with state:
        state.CARD_LOV = opts
        state.card_sel = sel
    _refresh_card_and_similar(state, tau)


def on_card_change(state, var_name=None, value=None):
    tau = current_tau(state.tau_preset, state.log10_tau)
    _refresh_card_and_similar(state, tau)


def on_tau_preset(state, var_name=None, value=None):
    p_val = dd.PRESETS.get(state.tau_preset)
    if p_val is not None:
        with state:
            state.log10_tau = float(np.log10(p_val))
    tau = current_tau(state.tau_preset, state.log10_tau)
    opts = dd.card_options(STORE, state.outcome_flt, tau)
    eid = _cur_eid(state)
    matched = next((o for o in opts if str(eid) in o), opts[0])
    with state:
        state.CARD_LOV = opts
        state.card_sel = matched
    _refresh_card_and_similar(state, tau)


def on_tau_slider(state, var_name=None, value=None):
    custom_key = "Свой порог (слайдер)"
    tau = float(np.clip(10.0 ** float(state.log10_tau), 1e-5, 0.99))
    opts = dd.card_options(STORE, state.outcome_flt, tau)
    eid = _cur_eid(state)
    matched = next((o for o in opts if str(eid) in o), opts[0])
    with state:
        state.tau_preset = custom_key
        state.CARD_LOV = opts
        state.card_sel = matched
    _refresh_card_and_similar(state, tau)


def on_card_ctl(state, var_name=None, value=None):
    tau = current_tau(state.tau_preset, state.log10_tau)
    _assign(state, view_card(STORE, _cur_eid(state), tau, int(state.top_n), state.detail_lvl))


def on_similar_ctl(state, var_name=None, value=None):
    tau = current_tau(state.tau_preset, state.log10_tau)
    _assign(state, view_similar(STORE, _cur_eid(state), state.map_space, state.map_color, state.group_mode, tau))


def on_global_ctl(state, var_name=None, value=None):
    _assign(state, view_global(
        STORE, state.bw_sample, state.num_feat_lbl, state.curve_period,
        state.cat_feat_lbl, _cur_eid(state), state.ale_y_mode, state.ale_dist_mode, state.kde_bw,
    ))


def on_drift_ctl(state, var_name=None, value=None):
    only_high = state.drift_filter.startswith("Сильный")
    opts = dd.drift_page_options(len(dd.drift_filtered(STORE, state.drift_sort, only_high)))
    # При смене фильтра или сортировки возвращаемся на 1-ю страницу
    page_sel = state.drift_page if (var_name == "drift_page" and state.drift_page in opts) else opts[0]
    with state:
        state.DRIFT_PAGE_LOV = opts
        state.drift_page = page_sel
    _assign(state, view_drift(STORE, state.drift_sort, state.drift_feat_lbl, state.drift_filter, page_sel))


def on_drift_prev(state, *args):
    opts = list(state.DRIFT_PAGE_LOV)
    idx = opts.index(state.drift_page) if state.drift_page in opts else 0
    if idx > 0:
        state.drift_page = opts[idx - 1]
        on_drift_ctl(state, var_name="drift_page")


def on_drift_next(state, *args):
    opts = list(state.DRIFT_PAGE_LOV)
    idx = opts.index(state.drift_page) if state.drift_page in opts else 0
    if idx + 1 < len(opts):
        state.drift_page = opts[idx + 1]
        on_drift_ctl(state, var_name="drift_page")


def on_case_ctl(state, var_name=None, value=None):
    tau = current_tau(state.tau_preset, state.log10_tau)
    _assign(state, view_cases(STORE, state.case_sel, state.verif_period, tau,
                              state.verif_scale, state.verif_ci_mode))


def on_open_case_in_card(state, *args):
    eid = int(dd.CURATED_CASES[state.case_sel]["EntityId"])
    tau = current_tau(state.tau_preset, state.log10_tau)
    opts = dd.card_options(STORE, OUTCOME_LOV[0], tau)
    matched = next((o for o in opts if str(eid) in o), opts[0])
    with state:
        state.outcome_flt = OUTCOME_LOV[0]
        state.CARD_LOV = opts
        state.card_sel = matched
    _refresh_card_and_similar(state, tau)
    navigate(state, "card")


def on_reset(state, *args):
    opts = dd.card_options(STORE, OUTCOME_LOV[0], dd.DEFAULT_TAU)
    with state:
        state.outcome_flt = OUTCOME_LOV[0]
        state.tau_preset = PRESET_LOV[0]
        state.log10_tau = float(np.log10(dd.DEFAULT_TAU))
        state.CARD_LOV = opts
        state.card_sel = opts[0]
        state.top_n = 10
        state.detail_lvl = DETAIL_LOV[0]
    _refresh_card_and_similar(state, dd.DEFAULT_TAU)


def on_page_nav(state, var_name=None, value=None):
    label = value or state.page_nav
    route = next((path.strip("/") for path, name in NAV if name == label), "card")
    navigate(state, route)


def on_navigate(state, page_name):
    label = next((name for path, name in NAV if path.strip("/") == page_name), None)
    if label:
        state.page_nav = label
    return page_name


def on_init(state):
    navigate(state, "card")


# ---------------------------------------------------------------- разметка страниц
def card(title: str, fig: str, height: int | str, controls: str = "", n_ctl: int = 0, note: str = "") -> str:
    # Экранируем вертикальную черту, чтобы Taipy не обрезал заголовки.
    # Строка высоты вида "{wf_height}" подставляется как привязка Taipy, не как CSS auto.
    safe_title = title.replace("|", "∣")
    note_html = f"<|{note}|text|class_name=card-note|>\n" if note else ""
    if controls:
        cols = " ".join(["1"] * max(n_ctl, 1))
        head = (
            f"<|{safe_title}|text|class_name=card-title|>\n"
            f"{note_html}"
            f"<|layout|columns={cols}|gap=12px|class_name=card-controls|\n{controls}\n|>"
        )
    else:
        head = f"<|{safe_title}|text|class_name=card-title|>\n{note_html}".rstrip("\n")
    chart_height = f"{height}px" if isinstance(height, int) else height
    return (
        f"<|part|class_name=card|\n{head}\n"
        f"<|chart|figure={{{fig}}}|plot_config={{PLOT_CONFIG}}|height={chart_height}|>\n|>"
    )


def table_card(title: str, tbl_var: str, page_size: int = 15) -> str:
    return (
        f"<|part|class_name=card|\n<|{title}|text|class_name=card-title|>\n"
        f"<|{{{tbl_var}}}|table|page_size={page_size}|show_all=False|class_name=card-table|>\n|>"
    )


def two(a: str, b: str, cols: str = "1 1") -> str:
    return f"<|layout|columns={cols}|gap=16px|\n{a}\n{b}\n|>"


def question(text: str) -> str:
    return f"<|{text}|text|class_name=page-q|>"


root_page = """
<|part|class_name=topbar|
<|layout|columns=1 auto|class_name=topbar-row|
<|part|class_name=brand|
<|SOC · объяснение решений модели lgbm_gate1 (SHAP / XAI)|text|class_name=brand-title|>
<|{period_caption}|text|class_name=brand-sub|>
|>
<|navbar|lov={NAV}|class_name=nav|>
|>
<|part|class_name=nav-select|
<|{page_nav}|selector|lov={PAGE_NAV}|dropdown|label=Страница|on_change=on_page_nav|>
|>

<|layout|columns=1 2 2 2 auto|gap=12px|class_name=filters|
<|{outcome_flt}|selector|lov={OUTCOME_LOV}|dropdown|label=Фильтр исхода|on_change=on_outcome_filter|>

<|{card_sel}|selector|lov={CARD_LOV}|dropdown|label=Карточка команды 5 (team = 5)|on_change=on_card_change|>

<|{tau_preset}|selector|lov={PRESET_LOV}|dropdown|label=Порог модели τ (пресет)|on_change=on_tau_preset|>

<|part|class_name=slider-box|
<|Ручка порога (лог-шкала): {tau_display}|text|class_name=slider-label|>
<|{log10_tau}|slider|min=-5.0|max=0.0|step=0.05|continuous=False|on_change=on_tau_slider|>
|>

<|Сбросить|button|on_action=on_reset|class_name=reset|>
|>
|>

<|part|class_name=page|
<|content|>
|>
"""

card_page = "\n\n".join([
    question("Почему модель дала выбранной карточке именно такую оценку?"),
    kp.markup("card"),
    card(
        "Куда признаки сдвинули оценку этой карточки?",
        "fig_card_wf", "{wf_height}",
        controls=(
            "<|part|class_name=slider-box-sm|\n"
            "<|Top-N признаков: {top_n}|text|class_name=slider-label|>\n"
            "<|{top_n}|slider|min=5|max=20|step=1|continuous=False|on_change=on_card_ctl|>\n|>\n\n"
            "<|{detail_lvl}|selector|lov={DETAIL_LOV}|dropdown|label=Уровень детализации|on_change=on_card_ctl|>"
        ),
        n_ctl=2,
        note="Вклад объясняет оценку модели, не причину инцидента.",
    ),
    card("Сколько аргументов за инцидент и сколько за ложное?", "fig_card_bal", 210),
    table_card("Поля карточки и их вклады", "tbl_card_fields", page_size=6),
])

similar_page = "\n\n".join([
    question("Где эта карточка среди всего потока?"),
    kp.markup("similar"),
    card(
        "Карта потока",
        "fig_hexmap", 520,
        controls=(
            "<|{map_space}|selector|lov={SPACE_LOV}|dropdown|label=Пространство проекции|on_change=on_similar_ctl|>\n\n"
            "<|{map_color}|selector|lov={COLOR_LOV}|dropdown|label=Окраска ячеек|on_change=on_similar_ctl|>"
        ),
        n_ctl=2,
        note="{map_note}",
    ),
])

neighbors_page = "\n\n".join([
    question("Как вклады у похожих карточек?"),
    two(
        card(
            "Вклады в группе сравнения",
            "fig_violin", 440,
            controls="<|{group_mode}|selector|lov={GROUP_LOV}|dropdown|label=Группа сравнения|on_change=on_similar_ctl|>",
            n_ctl=1,
        ),
        table_card("Двадцать ближайших карточек", "tbl_neighbors", page_size=10),
        cols="3 2",
    ),
])

signals_page = "\n\n".join([
    question("На какие поля модель опирается во всём потоке?"),
    kp.markup("global"),
    two(
        card(
            "Куда толкает поле: к инциденту или к ложному?",
            "fig_beeswarm", 480,
            controls="<|{bw_sample}|selector|lov={SAMPLE_LOV}|dropdown|label=Выборка|on_change=on_global_ctl|>",
            n_ctl=1,
        ),
        card("Какие поля сильны в среднем?", "fig_global_dot", 440),
    ),
])

shape_page = "\n\n".join([
    question("Как значение признака меняет оценку?"),
    two(
        card(
            "Как числовое поле меняет оценку?",
            "fig_ale", 500,
            note="SHAP сюда не входит: он объясняет одну карточку, а не форму оценки по потоку.",
            controls=(
                "<|{num_feat_lbl}|selector|lov={NUM_LOV}|dropdown|label=Числовой признак|on_change=on_global_ctl|>\n\n"
                "<|{curve_period}|selector|lov={SAMPLE_LOV}|dropdown|label=Период|on_change=on_global_ctl|>\n\n"
                "<|{ale_y_mode}|selector|lov={ALE_Y_LOV}|dropdown|label=Ось Y|on_change=on_global_ctl|>\n\n"
                "<|{ale_dist_mode}|selector|lov={DIST_MODE_LOV}|dropdown|label=Нижний график|on_change=on_global_ctl|>\n\n"
                "<|part|class_name=slider-box-sm|\n"
                "<|Сглаживание KDE: {kde_bw}|text|class_name=slider-label|>\n"
                "<|{kde_bw}|slider|min=0.2|max=2.5|step=0.1|continuous=False|on_change=on_global_ctl|>\n|>"
            ),
            n_ctl=5,
        ),
        card(
            "Как уровень категории меняет оценку?",
            "fig_gpdp", 500,
            controls="<|{cat_feat_lbl}|selector|lov={CAT_LOV}|dropdown|label=Категориальное поле|on_change=on_global_ctl|>",
            n_ctl=1,
        ),
    ),
])

corr_page = "\n\n".join([
    question("Почему для связанных полей не хватает одного PDP?"),
    kp.markup("corr"),
    card("Какие числовые поля связаны между собой?", "fig_corr_hm", 680),
])

drift_page = "\n\n".join([
    question("Что изменилось от приёмки к эксплуатации?"),
    kp.markup("drift"),
    two(
        card(
            "Какие поля сдвинулись от приёмки к эксплуатации?",
            "fig_drift_db", 470,
            controls=(
                "<|{drift_filter}|selector|lov={DRIFT_FILTER_LOV}|dropdown|label=Показать поля|on_change=on_drift_ctl|>\n\n"
                "<|{drift_sort}|selector|lov={DRIFT_SORT_LOV}|dropdown|label=Сортировка|on_change=on_drift_ctl|>\n\n"
                "<|{drift_page}|selector|lov={DRIFT_PAGE_LOV}|dropdown|label=Страница|on_change=on_drift_ctl|>\n\n"
                "<|layout|columns=1 1|gap=8px|\n"
                "<|← Пред.|button|on_action=on_drift_prev|class_name=reset|>\n"
                "<|След. →|button|on_action=on_drift_next|class_name=reset|>\n|>"
            ),
            n_ctl=4,
        ),
        card(
            "Как распределено выбранное поле?",
            "fig_drift_dist", 500,
            controls="<|{drift_feat_lbl}|selector|lov={DRIFT_FEAT_LOV}|dropdown|label=Поле|on_change=on_drift_ctl|>",
            n_ctl=1,
        ),
    ),
])

cases_page = "\n\n".join([
    question("Где объяснение подтверждается данными, а где нет?"),
    """
<|part|class_name=card|
<|layout|columns=2 1 auto|gap=12px|class_name=card-head|
<|{case_sel}|selector|lov={CASE_LOV}|dropdown|label=Кейс команды 5|on_change=on_case_ctl|>

<|{verif_period}|selector|lov={VERIF_PER_LOV}|dropdown|label=База сверки|on_change=on_case_ctl|>

<|Открыть на «Почему так?»|button|on_action=on_open_case_in_card|class_name=reset|>
|>
<|{case_summary_text}|text|class_name=case-summary|>
|>
""",
    kp.markup("cases"),
    card(
        "Согласуется ли вклад SHAP с долей инцидентов в сопоставимой группе?",
        "fig_verify", 640,
        controls=(
            "<|{verif_scale}|selector|lov={VERIF_SCALE_LOV}|dropdown|label=Масштаб оси долей|on_change=on_case_ctl|>\n\n"
            "<|{verif_ci_mode}|selector|lov={VERIF_CI_LOV}|dropdown|label=Доверительные интервалы|on_change=on_case_ctl|>"
        ),
        n_ctl=2,
    ),
    table_card("Топ-12 признаков кейса", "tbl_verify", page_size=8),
])

pages = {
    "/": root_page,
    "card": card_page,
    "similar": similar_page,
    "neighbors": neighbors_page,
    "signals": signals_page,
    "shape": shape_page,
    "corr": corr_page,
    "drift": drift_page,
    "cases": cases_page,
}

stylekit = {
    "color_primary": "#2a78d6",
    "color_secondary": "#52514e",
    "color_background_light": "#f8f9fb",
    "color_paper_light": "#ffffff",
    "font_family": "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif",
    "border_radius": 10,
    "input_button_height": "40px",
    "root_margin": "0",
}

gui = Gui(pages=pages, css_file="dashboard.css")
gui.add_library(ChartSyncLibrary())

if __name__ == "__main__":
    gui.run(
        title="SOC · объяснимость модели (SHAP / XAI)",
        dark_mode=False,
        stylekit=stylekit,
        port=5004,
        watermark="",
        use_reloader=False,
    )