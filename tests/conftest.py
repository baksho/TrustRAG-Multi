import copy

import pytest

# A tiny paper in the *raw QASPER JSON* layout (lists of records).
RAW_PAPER = {
    "title": "A Study of Widgets",
    "abstract": "We study widgets and their calibration.",
    "full_text": [
        {
            "section_name": "Introduction",
            "paragraphs": [
                "Widgets are small devices used in many settings.",
                "We collected 1,200 widgets from three factories for this study.",
            ],
        },
        {
            "section_name": "Results",
            "paragraphs": [
                "The calibrated model reached an accuracy of 91 percent on held-out widgets.",
                "",
                "Widgets are small devices used in many settings.",  # duplicate paragraph
            ],
        },
    ],
    "qas": [
        {
            "question": "How many widgets were collected?",
            "question_id": "q1",
            "answers": [
                {
                    "answer": {
                        "unanswerable": False,
                        "extractive_spans": ["1,200 widgets"],
                        "yes_no": None,
                        "free_form_answer": "",
                        "evidence": ["We collected 1,200 widgets from three factories for this study."],
                        "highlighted_evidence": [],
                    },
                    "annotation_id": "a1",
                    "worker_id": "w1",
                },
                {
                    "answer": {
                        "unanswerable": False,
                        "extractive_spans": [],
                        "yes_no": None,
                        "free_form_answer": "1200",
                        "evidence": [
                            "We  collected 1,200 widgets from three factories for this study. ",
                            "FLOAT SELECTED: Table 1: Widget counts per factory.",
                        ],
                        "highlighted_evidence": [],
                    },
                    "annotation_id": "a2",
                    "worker_id": "w2",
                },
            ],
        },
        {
            "question": "What is the color of the CEO's car?",
            "question_id": "q2",
            "answers": [
                {
                    "answer": {
                        "unanswerable": True,
                        "extractive_spans": [],
                        "yes_no": None,
                        "free_form_answer": "",
                        "evidence": [],
                        "highlighted_evidence": [],
                    },
                    "annotation_id": "a3",
                    "worker_id": "w3",
                }
            ],
        },
        {
            "question": "Is the model calibrated?",
            "question_id": "q3",
            "answers": [
                {
                    "answer": {
                        "unanswerable": False,
                        "extractive_spans": [],
                        "yes_no": True,
                        "free_form_answer": "",
                        "evidence": ["FLOAT SELECTED: Figure 2: Reliability diagram of the calibrated model"],
                        "highlighted_evidence": [],
                    },
                    "annotation_id": "a4",
                    "worker_id": "w4",
                }
            ],
        },
    ],
    "figures_and_tables": [
        {"caption": "Table 1: Widget counts per factory.", "file": "t1.png"},
        {"caption": "Figure 2: Reliability diagram of the calibrated model.", "file": "f2.png"},
    ],
}


def to_hf_columnar(paper_id: str, raw: dict) -> dict:
    """Convert a raw paper into the HuggingFace columnar layout."""
    p = copy.deepcopy(raw)
    ft = p["full_text"]
    qas = p["qas"]
    fts = p["figures_and_tables"]

    def answers_columnar(answers):
        return {
            "answer": [a["answer"] for a in answers],
            "annotation_id": [a["annotation_id"] for a in answers],
            "worker_id": [a["worker_id"] for a in answers],
        }

    return {
        "id": paper_id,
        "title": p["title"],
        "abstract": p["abstract"],
        "full_text": {
            "section_name": [s["section_name"] for s in ft],
            "paragraphs": [s["paragraphs"] for s in ft],
        },
        "qas": {
            "question": [q["question"] for q in qas],
            "question_id": [q["question_id"] for q in qas],
            "answers": [answers_columnar(q["answers"]) for q in qas],
        },
        "figures_and_tables": {
            "caption": [f["caption"] for f in fts],
            "file": [f["file"] for f in fts],
        },
    }


@pytest.fixture
def raw_paper():
    return copy.deepcopy(RAW_PAPER)
