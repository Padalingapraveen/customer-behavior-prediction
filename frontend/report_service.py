"""Generate in-memory reports from verified batch prediction responses."""

from io import BytesIO
from typing import Any

from api.schemas.batch import BatchPredictionResponse
from frontend.batch_client import batch_results_frame, summarize_batch


ROWS_PER_PAGE = 24


def build_batch_csv(result: BatchPredictionResponse) -> bytes:
    """Export all prediction fields, guarding spreadsheet formula strings."""
    frame = batch_results_frame(result)
    for column in frame.select_dtypes(include=['object', 'string']).columns:
        frame[column] = frame[column].map(_safe_csv_value)
    return frame.to_csv(index=False, lineterminator='\n').encode('utf-8-sig')


def _safe_csv_value(value: Any) -> Any:
    """Escape potentially executable text without changing numeric values."""
    if isinstance(value, str) and (value.startswith(('\t', '\r', '\n'))
                                   or value.lstrip().startswith(('=', '+', '-', '@'))):
        return "'" + value
    return value


def build_batch_pdf(result: BatchPredictionResponse) -> bytes:
    """Create a paginated PDF with summary and every prediction record."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    summary = summarize_batch(result)
    output = BytesIO()
    pages = (result.total_records + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    with PdfPages(output, metadata={'Title': 'Batch Customer Prediction Report'}) as pdf:
        for page in range(pages):
            fig = Figure(figsize=(11.7, 8.3), facecolor='white')
            fig.text(.045, .94, 'VANTARA RETAIL SOLUTIONS', color='#475569', fontsize=10)
            fig.text(.045, .89, 'Batch customer prediction report', fontsize=22,
                     weight='bold', color='#14283e')
            fig.text(.045, .845, f"Records: {summary['total_records']:,}   |   "
                     f"Unique customers: {summary['unique_customers']:,}   |   "
                     f"Churn records: {summary['predicted_churn_records']:,}   |   "
                     f"Churn rate: {summary['churn_rate']:.2%}", fontsize=10)
            fig.text(.045, .81, f"Total predicted CLV across records: GBP "
                     f"{summary['total_predicted_clv']:,.2f}   |   Horizon: 90 days",
                     fontsize=10)
            fig.text(.045, .775, 'Repeated customer IDs may contribute more than once. '
                     'Predicted churn is not observed churn.', fontsize=9, color='#475569')
            ax = fig.add_axes([.045, .12, .91, .61])
            ax.set_axis_off()
            start = page * ROWS_PER_PAGE
            records = result.predictions[start:start + ROWS_PER_PAGE]
            rows = [[str(p.prediction_id), str(p.customer_id), str(p.prediction_date),
                     f'{p.churn_probability:.4%}', f'{p.churn_threshold:.2%}',
                     'Churn' if p.churn_class else 'Non-churn',
                     f'{p.predicted_clv:,.2f}'] for p in records]
            table = ax.table(cellText=rows, colLabels=['Prediction ID', 'Customer ID',
                             'Snapshot date', 'Churn risk', 'Threshold', 'Class', 'CLV (GBP)'],
                             colWidths=[.17, .17, .13, .13, .10, .11, .19],
                             cellLoc='center', loc='upper center',
                             bbox=[0, 1 - (len(rows)+1)/25, 1, (len(rows)+1)/25])
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for (row, _), cell in table.get_celld().items():
                cell.set_edgecolor('#dbe3ec')
                cell.set_linewidth(.4)
                if row == 0:
                    cell.set_facecolor('#14283e')
                    cell.set_text_props(color='white', weight='bold')
                else:
                    cell.set_facecolor('#f1f5f9' if row % 2 == 0 else 'white')
            fig.text(.045, .07, 'Full model provenance and unrounded values are available in the CSV export.',
                     fontsize=9, color='#475569')
            fig.text(.955, .045, f'Page {page + 1} of {pages}', ha='right', fontsize=9)
            pdf.savefig(fig)
            fig.clear()
    return output.getvalue()
