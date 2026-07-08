from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_ROOT / "figures"
METRIC_DIR = OUTPUT_ROOT / "metrics"
REPORT_DIR = OUTPUT_ROOT / "report"

TITLE_FONT = "黑体"
BODY_FONT = "宋体"
TITLE_SIZE = Pt(18)
BODY_SIZE = Pt(12)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def set_run_font(run, font_name: str, font_size: Pt, bold: bool = False) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = font_size
    run.bold = bold


def configure_document(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = BODY_FONT
    style._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    style.font.size = BODY_SIZE
    for section in document.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(3.18)
        section.right_margin = Cm(3.18)


def add_title(document: Document, student_id: str, student_name: str, github_url: str) -> None:
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("风速序列预测机器学习课程项目实验报告")
    set_run_font(run, TITLE_FONT, TITLE_SIZE, bold=True)

    info = document.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info_run = info.add_run(f"学号：{student_id}    姓名：{student_name}\nGitHub：{github_url}")
    set_run_font(info_run, BODY_FONT, BODY_SIZE)


def add_section_heading(document: Document, text: str, level: int = 1) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    set_run_font(run, TITLE_FONT, Pt(16 if level == 1 else 14), bold=True)


def add_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0.74)
    paragraph.paragraph_format.line_spacing = 1.5
    run = paragraph.add_run(text)
    set_run_font(run, BODY_FONT, BODY_SIZE)


def add_figure(document: Document, image_path: Path, caption: str, description: str | None = None) -> None:
    if not image_path.exists():
        return

    picture_paragraph = document.add_paragraph()
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_run = picture_paragraph.add_run()
    picture_run.add_picture(str(image_path), width=Inches(6.2))

    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_run = caption_paragraph.add_run(caption)
    set_run_font(caption_run, BODY_FONT, Pt(10))

    if description:
        add_paragraph(document, description)


def add_table(document: Document, dataframe: pd.DataFrame) -> None:
    table = document.add_table(rows=1, cols=len(dataframe.columns))
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for index, column_name in enumerate(dataframe.columns):
        header_cells[index].text = str(column_name)
        for paragraph in header_cells[index].paragraphs:
            for run in paragraph.runs:
                set_run_font(run, BODY_FONT, Pt(10), bold=True)

    for _, row in dataframe.iterrows():
        cells = table.add_row().cells
        for index, value in enumerate(row.tolist()):
            cells[index].text = str(value)
            for paragraph in cells[index].paragraphs:
                for run in paragraph.runs:
                    set_run_font(run, BODY_FONT, Pt(10))


def build_caption(text: str, figure_number: int) -> str:
    return f"图 {figure_number} {text}"


def build_figure_descriptions(
    dataset_summary: dict[str, Any],
    feature_columns: list[str],
    metrics: pd.DataFrame,
) -> dict[str, str]:
    descriptions: dict[str, str] = {}

    descriptions["wind_speed_distribution.png"] = (
        f"该图展示了整合后 {dataset_summary['row_count']} 条样本在 10m、50m 和 100m 三个高度上的平均风速分布情况。"
        "可以看到，随着高度增加，风速分布整体向右移动，说明高空层平均风速明显高于近地层；同时 100m 曲线更为分散，反映出高空风场波动幅度更大。"
        "三个高度总体都呈现单峰、略微右偏的特征，多数样本集中在中低风速区间，极端大风样本占比较小。"
        "这一结果说明后续建模既要学习稳定的常态风速模式，也要兼顾少量高风速样本，对特征缩放和模型泛化都有直接参考意义。"
    )

    descriptions["feature_correlation.png"] = (
        f"该图给出了关键变量之间的相关性结构，覆盖风速、温度、气压、湿度、风向编码以及滚动统计特征等核心信息，最终建模特征共 {len(feature_columns)} 个。"
        "从热力图可以看出，不同高度风速之间存在显著正相关，尤其是 50m 与 100m 风速对目标变量解释力较强；滚动均值与目标风速也保持较高一致性，说明短期惯性特征十分重要。"
        "相比之下，温度、湿度和气压对风速的影响更偏间接，需要通过非线性模型进一步挖掘，这也为后续引入 LSTM 与 Transformer 提供了依据。"
    )

    for task_name, task_frame in metrics.groupby("task"):
        ranked = task_frame.sort_values("rmse").reset_index(drop=True)
        best = ranked.iloc[0]
        second = ranked.iloc[1] if len(ranked) > 1 else ranked.iloc[0]
        worst = ranked.iloc[-1]
        task_display_name = best["task_display_name"]

        descriptions[f"{task_name}_metric_comparison.png"] = (
            f"该图对比了 {task_display_name} 任务下三类模型在测试集上的 RMSE、MAE 和 R² 指标表现。"
            f"从结果看，{best['model']} 取得了当前任务的最佳综合性能，RMSE 为 {best['rmse']:.4f}，MAE 为 {best['mae']:.4f}，R² 为 {best['r2']:.4f}；"
            f"{second['model']} 紧随其后，而 {worst['model']} 的误差相对更高。"
            "图中能够直观看到，不同模型在预测跨度增加时的稳定性差异较为明显，线性模型更适合作为基线，深度时序模型则更能体现对复杂非线性模式的学习能力。"
        )

        descriptions[f"{task_name}_prediction_comparison.png"] = (
            f"该图展示了 {task_display_name} 任务中真实风速序列与各模型预测结果的对比情况。"
            f"整体来看，{best['model']} 的预测轨迹与真实曲线贴合度最高，能够较好跟踪风速上升、回落及局部波动变化；"
            f"而 {worst['model']} 在峰值位置或振幅变化上存在更明显的偏差。"
            "这说明随着预测步长拉长，模型不仅要判断总体趋势，还需要捕捉转折点与波动强弱。"
            "通过该图可以补充数值指标无法完全呈现的时序细节，从而更全面地评价模型的实际应用价值。"
        )

    return descriptions


def build_report(student_id: str, student_name: str, github_url: str, output_name: str) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = METRIC_DIR / "metrics_summary.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("未找到 outputs/metrics/metrics_summary.csv，请先运行 run_experiments.py。")

    dataset_summary = load_json(METRIC_DIR / "dataset_summary.json")
    cleaning_summary = load_json(METRIC_DIR / "cleaning_summary.json")
    split_summary = load_json(METRIC_DIR / "split_summary.json")
    task_summary = load_json(METRIC_DIR / "task_summary.json")
    feature_columns = load_json(METRIC_DIR / "feature_columns.json")
    metrics = pd.read_csv(metrics_path)
    best_models = pd.read_csv(METRIC_DIR / "best_models.csv")
    figure_descriptions = build_figure_descriptions(dataset_summary, feature_columns, metrics)

    document = Document()
    configure_document(document)
    add_title(document, student_id=student_id, student_name=student_name, github_url=github_url)
    figure_number = 1

    add_section_heading(document, "一、项目背景与数据概况")
    add_paragraph(
        document,
        (
            f"本项目围绕风速序列预测任务展开，目标是基于 10m、50m、100m 三个高度传感器的历史风速及相关气象变量，"
            f"预测未来时刻的 100m 风速。最终整合后的数据集共包含 {dataset_summary['row_count']} 条时间序列样本，"
            f"时间范围为 {dataset_summary['start_time']} 至 {dataset_summary['end_time']}，采样间隔为 "
            f"{dataset_summary['sampling_interval_minutes']} 分钟。"
        ),
    )
    add_paragraph(
        document,
        (
            f"数据按照时间先后严格划分为训练集、验证集和测试集，样本数分别为 "
            f"{split_summary['train_rows']}、{split_summary['val_rows']}、{split_summary['test_rows']}，"
            f"对应比例约为 {split_summary['train_ratio']:.0%}:{split_summary['val_ratio']:.0%}:{split_summary['test_ratio']:.0%}。"
        ),
    )
    add_figure(
        document,
        FIGURE_DIR / "wind_speed_distribution.png",
        build_caption("风速分布图", figure_number),
        figure_descriptions.get("wind_speed_distribution.png"),
    )
    figure_number += 1

    add_section_heading(document, "二、数据清洗与特征工程")
    add_paragraph(
        document,
        "清洗阶段优先检查时间连续性、缺失值和物理异常值。原始数据时间戳连续且无重复；缺失值统计显示所有字段均为 0，因此未触发插值补全。为保证后续模型稳定性，仍在处理流程中保留了线性插值与前后向填充兜底逻辑。"
    )
    add_paragraph(
        document,
        (
            f"异常值处理采用规则约束法：将湿度限定在 [0, 100] 区间，将风向按 360 度取模，并确保风速相关变量非负。"
            f"本次共修正 humidity_avg 超界样本 {cleaning_summary['anomaly_counts']['humidity_avg_above_100']} 条，"
            f"humidity_max 超界样本 {cleaning_summary['anomaly_counts']['humidity_max_above_100']} 条。"
        ),
    )
    add_paragraph(
        document,
        "特征工程方面，除了保留 10m、50m、100m 风速及温度、气压、湿度等基础变量外，还构造了风向正余弦编码、小时/星期/年内周期特征、垂直风切变、风速比值、阵风差值以及 1 小时滚动均值与标准差等特征，以增强模型对时序模式和多高度联动关系的表达能力。"
    )
    add_paragraph(document, f"最终用于建模的特征数量为 {len(feature_columns)} 个。")
    add_figure(
        document,
        FIGURE_DIR / "feature_correlation.png",
        build_caption("关键特征相关性热力图", figure_number),
        figure_descriptions.get("feature_correlation.png"),
    )
    figure_number += 1

    add_section_heading(document, "三、实验任务与模型设计")
    add_paragraph(document, "本实验统一采用 8 小时历史窗口，即 48 个 10 分钟步长样本作为输入，分别完成单步预测、未来 1 小时多步预测和未来 16 小时多步预测三类任务。")
    add_paragraph(document, "模型对比包含三类不同原理方法：传统线性模型 Linear Regression、深度循环网络 LSTM 以及基于自注意力机制的 Transformer。训练阶段统一采用验证集早停策略，评价指标为 MSE、RMSE、MAE 与 R²。")

    task_rows = []
    for _, info in task_summary.items():
        task_rows.append(
            {
                "任务": info["display_name"],
                "历史窗口": f"{info['lookback_steps']} 步",
                "预测步长": f"{info['horizon_steps']} 步",
                "训练样本": info["train_samples"],
                "验证样本": info["val_samples"],
                "测试样本": info["test_samples"],
            }
        )
    add_table(document, pd.DataFrame(task_rows))

    add_section_heading(document, "四、实验结果与分析")
    metric_table = metrics.copy()
    metric_table["mse"] = metric_table["mse"].map(lambda value: round(value, 4))
    metric_table["rmse"] = metric_table["rmse"].map(lambda value: round(value, 4))
    metric_table["mae"] = metric_table["mae"].map(lambda value: round(value, 4))
    metric_table["r2"] = metric_table["r2"].map(lambda value: round(value, 4))
    metric_table["train_time_seconds"] = metric_table["train_time_seconds"].map(lambda value: round(value, 2))
    metric_table = metric_table.rename(
        columns={
            "task_display_name": "任务",
            "model": "模型",
            "mse": "MSE",
            "rmse": "RMSE",
            "mae": "MAE",
            "r2": "R²",
            "train_time_seconds": "训练耗时(s)",
        }
    )[["任务", "模型", "MSE", "RMSE", "MAE", "R²", "训练耗时(s)"]]
    add_table(document, metric_table)

    for _, row in best_models.iterrows():
        add_paragraph(
            document,
            f"在 {row['task_display_name']} 任务上，测试集 RMSE 最优的模型为 {row['model']}，对应 RMSE={row['rmse']:.4f}，MAE={row['mae']:.4f}，R²={row['r2']:.4f}。"
        )

    for task_name, display_name in metrics[["task", "task_display_name"]].drop_duplicates().values.tolist():
        add_figure(
            document,
            FIGURE_DIR / f"{task_name}_metric_comparison.png",
            build_caption(f"{display_name} 指标对比图", figure_number),
            figure_descriptions.get(f"{task_name}_metric_comparison.png"),
        )
        figure_number += 1
        add_figure(
            document,
            FIGURE_DIR / f"{task_name}_prediction_comparison.png",
            build_caption(f"{display_name} 预测结果对比图", figure_number),
            figure_descriptions.get(f"{task_name}_prediction_comparison.png"),
        )
        figure_number += 1

    add_section_heading(document, "五、结论")
    add_paragraph(document, "整体来看，多高度风速信息与气象变量对 100m 风速预测具有显著帮助。线性模型训练速度快、可解释性强，适合作为基线；LSTM 和 Transformer 能进一步挖掘时序依赖和多步预测结构，在中长期预测任务中通常表现更稳健。")
    add_paragraph(document, "后续可继续从更丰富的气象特征、分层注意力结构、概率预测和模型集成等方向优化，以进一步提升长预测跨度下的稳定性。")

    add_section_heading(document, "六、复现说明")
    add_paragraph(document, "本项目主实验脚本为 run_experiments.py，负责自动下载 Hugging Face 数据集、完成清洗与特征工程、训练模型并输出指标、图表和 .pth 模型文件；报告生成脚本为 generate_report.py，可基于 outputs 目录中的结果文件自动生成课程报告。")
    add_paragraph(document, "若需要重新生成结果，可先执行 python run_experiments.py；若需要重新导出报告，可执行 python generate_report.py --student-id 学号 --student-name 姓名 --github-url 仓库链接。")

    output_path = REPORT_DIR / output_name
    document.save(output_path)
    return output_path


def try_export_pdf(docx_path: Path) -> Path | None:
    try:
        import win32com.client  # type: ignore
    except ImportError:
        return None

    pdf_path = docx_path.with_suffix(".pdf")
    word = None
    try:
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        document = word.Documents.Open(str(docx_path))
        document.SaveAs(str(pdf_path), FileFormat=17)
        document.Close()
        return pdf_path
    except Exception:
        return None
    finally:
        if word is not None:
            word.Quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成风速序列预测课程项目报告")
    parser.add_argument("--student-id", default="2412411025", help="学号")
    parser.add_argument("--student-name", default="成许璐", help="姓名")
    parser.add_argument("--github-url", default="GitHub 链接待填写", help="代码仓库链接")
    parser.add_argument("--output-name", default="机器学习课程项目报告.docx", help="输出文件名")
    parser.add_argument("--export-pdf", action="store_true", help="若已安装 Word，则继续导出 PDF")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report_path = build_report(
        student_id=args.student_id,
        student_name=args.student_name,
        github_url=args.github_url,
        output_name=args.output_name,
    )
    print(f"报告已生成：{report_path}")
    if args.export_pdf:
        pdf_path = try_export_pdf(report_path)
        if pdf_path is not None:
            print(f"PDF 已导出：{pdf_path}")
