"""Графики экономики API и собственного сервера (matplotlib, офлайн Agg)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

MODEL_LABELS = {
    "amazon/nova-micro-v1": "Amazon Nova Micro",
    "gpt-6-luna": "GPT-6 Luna",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "openai/gpt-oss-20b": "GPT-OSS-20B API",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
}
MODEL_COLORS = {
    "amazon/nova-micro-v1": "#2ca02c",
    "gpt-6-luna": "#1f77b4",
    "deepseek/deepseek-v4.1-flash": "#9467bd",
    "openai/gpt-oss-20b": "#ff7f0e",
    "claude-sonnet-5-5": "#d62728",
}
SERVER_LABEL = "GPT-OSS-20B собственный сервер"


def _dec(value: Any) -> Decimal:
    return Decimal(str(value))


def create_charts(
    *,
    api_economics: Mapping[str, Any],
    server: Mapping[str, Any],
    business_tasks: int,
    output_dir: str | Path,
) -> dict[str, list[str]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fixed = _dec(server["fixed"]["fixed_server"])
    variable = _dec(server["variable_cost_per_task"])
    capacity = int(server["capacity_tasks_per_month"])
    x_main_max = max(int(capacity * 1.32), int(business_tasks * 1.55))

    def space_formatter(value: float, _pos: int) -> str:
        return f"{value:,.0f}".replace(",", " ")

    api_models = [model for model in MODEL_LABELS if model in api_economics["models"]]
    per_solved = {
        model: float(_dec(api_economics["models"][model]["cost_per_solved_usd"]))
        for model in api_models
        if api_economics["models"][model]["cost_per_solved_usd"] is not None
    }

    # Основной график: все шесть вариантов.
    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    xs_main = [x_main_max * i / 300 for i in range(301)]
    for model in api_models:
        if model not in per_solved:
            continue
        ys = [per_solved[model] * x for x in xs_main]
        ax.plot(
            xs_main,
            ys,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            linewidth=2.1,
        )
    server_x = [capacity * i / 300 for i in range(301)]
    server_y = [float(fixed + variable * Decimal(str(x))) for x in server_x]
    ax.plot(
        server_x,
        server_y,
        label=SERVER_LABEL,
        color="#111111",
        linewidth=2.5,
        linestyle="-",
    )
    ax.scatter([capacity], [float(fixed + variable * Decimal(capacity))], color="#111111", s=45, zorder=5)
    y_max_main = max(
        [per_solved[m] * x_main_max for m in per_solved] + [server_y[-1]]
    ) * 1.08

    ax.axvline(
        business_tasks,
        color="#555555",
        linestyle="--",
        linewidth=1.4,
        label=f"{business_tasks:,}".replace(",", " ") + " задач/мес (пилот)",
    )
    ax.axvline(
        capacity,
        color="#777777",
        linestyle=":",
        linewidth=1.6,
        label=f"Предел мощности сервера: {capacity:,}".replace(",", " ") + " задач/мес",
    )
    ax.annotate(
        f"Предел мощности\n{capacity:,} задач/мес".replace(",", " "),
        xy=(capacity, float(fixed + variable * Decimal(capacity))),
        xytext=(-30, 145),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        color="#333333",
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 1},
    )
    ax.annotate(
        f"{business_tasks:,} задач/мес".replace(",", " ") + "\n(пилот)",
        xy=(business_tasks, y_max_main * 0.62),
        xytext=(8, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#555555",
    )

    achievable = []
    for model in api_models:
        item = server["intersections"].get(model, {})
        if item.get("status") == "achievable" and item.get("tasks") is not None:
            tasks = float(_dec(item["tasks"]))
            y = float(fixed + variable * _dec(item["tasks"]))
            achievable.append((model, tasks, y))
            ax.scatter([tasks], [y], color=MODEL_COLORS[model], edgecolor="white", s=75, zorder=6)
            ax.annotate(
                f"{MODEL_LABELS[model]} ≈ {tasks:,.0f} задач".replace(",", " "),
                xy=(tasks, y),
                xytext=(18, -26),
                textcoords="offset points",
                fontsize=8.5,
                color=MODEL_COLORS[model],
                arrowprops={"arrowstyle": "-", "color": MODEL_COLORS[model], "lw": 0.8},
            )

    ax.set_title(
        "Полные ежемесячные расходы: API-модели и собственный сервер GPT-OSS-20B",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Успешно решённые задачи в месяц", fontsize=11)
    ax.set_ylabel("Полные ежемесячные расходы, USD", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_xlim(0, x_main_max)
    ax.set_ylim(0, y_max_main)
    ax.xaxis.set_major_formatter(FuncFormatter(space_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(space_formatter))
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.015, 1.0),
        borderaxespad=0.0,
        fontsize=9,
        frameon=True,
    )
    fig.tight_layout()
    main_png = out / "economics_api_vs_server.png"
    main_svg = out / "economics_api_vs_server.svg"
    fig.savefig(main_png, dpi=180, bbox_inches="tight")
    fig.savefig(main_svg, bbox_inches="tight")
    plt.close(fig)

    # Детальный график: дешёвые API-модели и собственный сервер без Sonnet.
    cheap_models = [model for model in api_models if model != "claude-sonnet-5-5"]
    fig, ax = plt.subplots(figsize=(12.0, 6.8))
    xs_detail = [capacity * i / 300 for i in range(301)]
    for model in cheap_models:
        if model not in per_solved:
            continue
        ys = [per_solved[model] * x for x in xs_detail]
        ax.plot(
            xs_detail,
            ys,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            linewidth=2.2,
        )
    server_y_detail = [float(fixed + variable * Decimal(str(x))) for x in xs_detail]
    ax.plot(
        xs_detail,
        server_y_detail,
        label=SERVER_LABEL,
        color="#111111",
        linewidth=2.5,
    )
    ax.scatter([capacity], [float(fixed + variable * Decimal(capacity))], color="#111111", s=45, zorder=5)
    ax.axvline(
        business_tasks,
        color="#555555",
        linestyle="--",
        linewidth=1.4,
        label=f"{business_tasks:,}".replace(",", " ") + " задач/мес (пилот)",
    )
    ax.axvline(
        capacity,
        color="#777777",
        linestyle=":",
        linewidth=1.6,
        label=f"Предел мощности сервера: {capacity:,}".replace(",", " ") + " задач/мес",
    )
    ax.annotate(
        f"Предел мощности\n{capacity:,} задач/мес".replace(",", " "),
        xy=(capacity, float(fixed + variable * Decimal(capacity))),
        xytext=(-12, -32),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9,
        color="#333333",
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 1},
    )
    ax.annotate(
        f"{business_tasks:,} задач/мес".replace(",", " ") + "\n(пилот)",
        xy=(business_tasks, float(server_y_detail[-1]) * 0.66),
        xytext=(8, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#555555",
    )
    ax.set_title(
        "Детализация: дешёвые API-модели и собственный сервер (без Claude Sonnet 5.5)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Успешно решённые задачи в месяц", fontsize=11)
    ax.set_ylabel("Полные ежемесячные расходы, USD", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_xlim(0, capacity * 1.03)
    ax.set_ylim(0, float(server_y_detail[-1]) * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(space_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}"))
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.015, 1.0),
        borderaxespad=0.0,
        fontsize=9,
        frameon=True,
    )
    fig.tight_layout()
    detail_png = out / "economics_cheap_models.png"
    detail_svg = out / "economics_cheap_models.svg"
    fig.savefig(detail_png, dpi=180, bbox_inches="tight")
    fig.savefig(detail_svg, bbox_inches="tight")
    plt.close(fig)

    return {
        "main": [str(main_png), str(main_svg)],
        "cheap_models": [str(detail_png), str(detail_svg)],
        "achievable_intersections": [
            {"model": model, "tasks": tasks, "monthly_cost_usd": y}
            for model, tasks, y in achievable
        ],
    }
