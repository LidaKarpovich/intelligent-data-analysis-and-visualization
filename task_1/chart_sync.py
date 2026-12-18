"""Клиентский скрипт: высота контейнера графика следует за фигурой Plotly."""
from taipy.gui.extension import ElementLibrary


class ChartSyncLibrary(ElementLibrary):
    def get_name(self) -> str:
        return "soc_chart_sync"

    def get_elements(self) -> dict:
        return {}

    def get_scripts(self) -> list[str]:
        return ["chart_sync.js"]
