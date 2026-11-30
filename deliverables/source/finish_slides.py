"""Store chart labels as ordinary categories, so charts also display in Keynote."""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.oxml.ns import qn

path = Path(__file__).resolve().parents[1] / "presentation/CasaCast_Presentation.pptx"
deck = Presentation(path)
count = 0
for slide in deck.slides:
    for shape in slide.shapes:
        if not shape.has_chart:
            continue
        chart = shape.chart
        data = CategoryChartData()
        data.categories = [str(label) for label in chart.plots[0].categories]
        for series in chart.plots[0].series:
            data.add_series(series.name, list(series.values))
        chart.replace_data(data)
        for corners in chart._chartSpace.iter(qn("c:roundedCorners")):
            corners.set("val", "0")
        count += 1
deck.save(path)
print(f"updated {count} charts")
