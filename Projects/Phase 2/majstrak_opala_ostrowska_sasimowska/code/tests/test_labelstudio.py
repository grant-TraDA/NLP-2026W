
import pytest

from labelstudio_to_gt import annotated_pages, convert

OID = "1cd2b7cc-5523-4421-9814-79952b4b155d"


def _task(image, results, cancelled=False):
    return {"data": {"image": image},
            "annotations": [{"was_cancelled": cancelled, "result": results}]}


def _rect(id_, x, y, w, h):
    return {"id": id_, "type": "rectanglelabels", "original_width": 2000, "original_height": 3000,
            "value": {"x": x, "y": y, "width": w, "height": h, "rectanglelabels": ["Headline"]}}


def test_convert_percent_to_pixels_and_text():
    results = [_rect("a", 10, 20, 50, 5),
               {"id": "a", "type": "textarea", "value": {"text": ["Wojna!"]}}]
    df = convert([_task(f"/data/upload/1/3f2a9c1e-{OID}_p0.jpg", results)])
    row = df.iloc[0]
    assert (row.object_id, row.page) == (OID, 0)
    assert (row.x, row.y, row.w, row.h) == (200, 600, 1000, 150)
    assert row.text == "Wojna!"
    assert row.box_id == f"{OID}_p0_1"


def test_cancelled_and_empty_tasks_are_skipped():
    tasks = [_task(f"{OID}_p1.jpg", [_rect("b", 0, 0, 1, 1)], cancelled=True),
             {"data": {"image": f"{OID}_p2.jpg"}, "annotations": []}]
    assert convert(tasks).empty


def test_bad_file_name_raises():
    with pytest.raises(ValueError):
        convert([_task("page.jpg", [])])


def test_completed_empty_page_counts_but_cancelled_page_does_not():
    tasks = [
        {"data": {"period": "interwar", "image": f"{OID}_p0.jpg"}, "annotations": [{"result": []}]},
        _task(f"{OID}_p1.jpg", [], cancelled=True),
    ]
    assert list(annotated_pages(tasks)) == [(OID, 0, [])]
    assert convert(tasks).empty
