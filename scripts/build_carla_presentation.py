"""Build the editable DriveLM presentation from local experiment artifacts."""

from pathlib import Path
import argparse
import json

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


PAPER, WHITE, INK = "F6F5EF", "FFFFFF", "152B2A"
MUTED, RULE, TEAL = "516461", "D8E0D9", "126E60"
MINT, AMBER, RUST = "DDEBE4", "F5E5CB", "8A4925"
DARK, LIGHT, SUBTLE = "112B27", "F5F5EC", "A5C9BA"
FONT = "Aptos"


def rgb(color):
    return RGBColor.from_string(color)


def box(slide, x, y, w, h, fill, outline=None):
    obj = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    obj.fill.solid()
    obj.fill.fore_color.rgb = rgb(fill)
    if outline:
        obj.line.color.rgb = rgb(outline)
    else:
        obj.line.fill.background()
    return obj


def text(slide, value, x, y, w, h, size=20, color=INK, bold=False, right=False):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
    return tf


def line(slide, x0, y0, x1, y1, color=RULE, weight=1, arrow=False):
    obj = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    obj.line.color.rgb = rgb(color)
    obj.line.width = Pt(weight)
    if arrow:
        end = OxmlElement("a:tailEnd")
        end.set("type", "triangle")
        obj._element.spPr.get_or_add_ln().append(end)


def image(slide, path, x, y, w, h):
    with Image.open(path) as photo:
        source_ratio = photo.width / photo.height
    obj = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    frame_ratio = w / h
    if source_ratio > frame_ratio:
        obj.crop_left = obj.crop_right = (1 - frame_ratio / source_ratio) / 2
    else:
        obj.crop_top = obj.crop_bottom = (1 - source_ratio / frame_ratio) / 2


def header(prs, number, section, title, subtitle=None, dark=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(DARK if dark else PAPER)
    text(slide, section.upper(), .65, .4, 12, .28, 11, SUBTLE if dark else TEAL, True)
    text(slide, title, .65, .82, 12.05, .76, 35, LIGHT if dark else INK, True)
    if subtitle:
        text(slide, subtitle, .68, 1.62, 11.95, .65, 17, SUBTLE if dark else MUTED)
    line(slide, .65, 7.0, 12.66, 7.0, "35524C" if dark else RULE)
    text(slide, "DRIVELM GRAPH REASONING    /    CMPE 249", .65, 7.13, 10, .19, 9, SUBTLE if dark else MUTED)
    text(slide, f"{number:02d}", 11.9, 7.10, .76, .25, 11, SUBTLE if dark else MUTED, True, True)
    return slide


def note(slide, timing, body):
    label = timing if timing.startswith("Backup") else "Speaker notes"
    slide.notes_slide.notes_text_frame.text = f"{label}\n\n{body}"


def table(slide, x, y, widths, labels, rows, highlights=(), row_height=.48):
    total = sum(widths)
    box(slide, x, y, total, .43, DARK)
    for index, (w, label) in enumerate(zip(widths, labels)):
        text(slide, label, x + sum(widths[:index]) + .13, y + .10, w - .24, .24, 12, LIGHT, True)
    for r, row in enumerate(rows):
        top = y + .43 + r * row_height
        bg = MINT if r in highlights else WHITE if r % 2 == 0 else PAPER
        box(slide, x, top, total, row_height, bg)
        for c, (w, value) in enumerate(zip(widths, row)):
            text(slide, str(value), x + sum(widths[:c]) + .13, top + .11, w - .24,
                 row_height - .11, 15, INK, c == 0 or r in highlights)
        line(slide, x, top + row_height, x + total, top + row_height)


def card(slide, x, y, w, h, label, body, fill=WHITE):
    box(slide, x, y, w, h, fill)
    text(slide, label, x + .22, y + .18, w - .44, .31, 13, TEAL, True)
    text(slide, body, x + .22, y + .58, w - .44, h - .65, 18)


def pill(slide, label, x, y, w, body, accent=MINT):
    box(slide, x, y, w, .95, accent)
    text(slide, label, x + .16, y + .11, w - .32, .24, 12, TEAL, True)
    text(slide, body, x + .16, y + .42, w - .32, .50, 15, INK, True)


def frame_label(case):
    path = Path(case["frame_json"])
    return f"{path.parent.name} / {path.stem}"


def case_photo(slide, case_root, case, sign):
    src = case_root / case["image"]
    x, y, w, h = .68, 2.28, 5.80, 2.90
    image(slide, src, x, y, w, h)
    cx, cy = sign
    marker = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(x + w * cx - .085), Inches(y + h * cy - .085),
        Inches(.17), Inches(.17),
    )
    marker.fill.background()
    marker.line.color.rgb = rgb("FFC874")
    marker.line.width = Pt(2)
    crop = slide.shapes.add_picture(str(src), Inches(4.97), Inches(5.40), Inches(1.51), Inches(.97))
    crop.crop_left = cx - .055
    crop.crop_right = 1 - cx - .055
    crop.crop_top = cy - .071
    crop.crop_bottom = 1 - cy - .071
    text(slide, frame_label(case), .70, 5.45, 3.99, .30, 15, INK, True)
    text(slide, "Original front-camera frame · Stop-sign detail enlarged", .70, 5.92, 4.01, .54, 11, MUTED)


def answer_card(slide, x, y, w, h, label, answer, fill=WHITE, size=17):
    box(slide, x, y, w, h, fill)
    text(slide, label, x + .19, y + .15, w - .38, .27, 12, TEAL, True)
    text(slide, answer, x + .19, y + .49, w - .38, h - .56, size)


def add_drivelm_takeaway(prs):
    slide = header(prs, len(prs.slides) + 1, "Conclusions",
                   "Better evidence, mixed decisions",
                   "Qwen · Route-held-out DriveLM-CARLA", dark=True)
    takeaways = [
        ("All generated parents lowered overall action accuracy.",
         "Accuracy fell from 71.4% to 66.7%. Generated context corrected 206 actions and broke 326."),
        ("Higher text scores can leave actions nearly unchanged.",
         "With gold parents, Token F1 rose from 0.763 to 0.814. Only two more actions matched."),
        ("Top-4 helped in the original-mask runs.",
         "Keeping four parents raised audited action accuracy from 61.9% to 65.6%."),
        ("Better parent answers left actions unchanged in the pilot.",
         "Parent exact match rose from 63% to 77%. All 63 planning action labels stayed the same."),
    ]
    for i, (title, detail) in enumerate(takeaways):
        y = 2.17 + i * 1.05
        line(slide, .71, y, 12.56, y, "35524C")
        text(slide, title, .75, y + .14, 11.68, .34, 20, LIGHT, True)
        text(slide, detail, .75, y + .57, 11.68, .34, 15, SUBTLE)
    add_next_step(slide)
    repo = text(slide, "Project repository", 10.25, .40, 2.41, .26, 11, LIGHT, True, True)
    repo.paragraphs[0].runs[0].hyperlink.address = "https://github.com/jainish1p-code/DriveLM-GraphReasoning"
    note(slide, "", "Close with the tradeoff across the benchmarks. Adding all predicted parents made the answers closer to the reference text while hurting action agreement. Gold parents improved the text most and added just two correct action labels overall. Top four helped with the earlier training mask, under the same contradiction-aware scorer. The matched parent pilot used the corrected planner in both arms and found no change among 63 scored action labels. These are results for one held-out CARLA scenario and rule-based reference actions. A next experiment would keep the planner fixed and replace one generated parent answer with its gold counterpart to identify which evidence changes an action.")


def add_next_step(slide):
    line(slide, .71, 6.31, 12.56, 6.31, "35524C")
    text(slide, "WHAT’S NEXT", .75, 6.53, 1.54, .25, 11, SUBTLE, True)
    text(slide, "Replace one generated parent answer with its gold answer and measure which actions change.",
         2.33, 6.48, 10.24, .39, 16, LIGHT)


def add_pipeline_slide(prs, number):
    slide = header(prs, number, "Experimental setup", "How the three conditions reach a planning answer",
                   "Qwen2-VL-7B-Instruct · Separately trained 4-bit QLoRA adapters")
    for x, width, label in (
        (.68, 2.38, "VALIDATION INPUT"), (3.58, 3.02, "EVIDENCE CONDITION"),
        (7.16, 2.30, "PLANNER"), (10.09, 2.55, "EVALUATION"),
    ):
        text(slide, label, x, 2.36, width, .26, 12, TEAL, True)

    flow_color = "587871"
    centers = (3.18, 4.43, 5.68)
    line(slide, 3.06, 4.43, 3.30, 4.43, flow_color, 1.5)
    line(slide, 3.30, centers[0], 3.30, centers[2], flow_color, 1.5)
    for y in centers:
        line(slide, 3.30, y, 3.55, y, flow_color, 1.5, arrow=True)
        line(slide, 6.60, y, 7.13, y, flow_color, 1.5, arrow=True)
    line(slide, 9.46, centers[0], 10.06, centers[0], flow_color, 1.5, arrow=True)
    line(slide, 9.46, 4.91, 10.06, 4.91, flow_color, 1.5, arrow=True)

    box(slide, .68, 2.74, 2.38, 3.44, WHITE, RULE)
    text(slide, "Front-camera image\nTarget planning question", .86, 3.00, 2.02, 1.21, 17, INK, True)
    line(slide, .86, 4.30, 2.87, 4.30)
    text(slide, "Graph supplies the linked parent questions for the two context conditions.", .86, 4.55, 2.00, 1.36, 15, MUTED)

    for y, title, detail, fill in (
        (2.74, "IMAGE ONLY", "Image and target question", WHITE),
        (3.93, "PREDICTED PARENTS", "Parent predictor answers the linked questions from the image", AMBER),
        (5.18, "GOLD PARENTS", "Dataset answers the same linked questions", MINT),
    ):
        answer_card(slide, 3.58, y, 3.02, 1.02, title, detail, fill, 13)

    box(slide, 7.16, 2.74, 2.30, .89, WHITE, RULE)
    text(slide, "Image-only planner", 7.33, 2.93, 1.96, .53, 16, INK, True)
    box(slide, 7.16, 3.93, 2.30, 2.25, MINT)
    text(slide, "Shared context planner", 7.33, 4.21, 1.96, .70, 16, INK, True)
    text(slide, "Image + target question + linked QA", 7.33, 5.08, 1.96, .79, 14, MUTED)

    box(slide, 10.09, 2.74, 2.55, 3.44, WHITE, RULE)
    text(slide, "Planning answer", 10.27, 2.99, 2.15, .34, 17, INK, True)
    text(slide, "Compare with the reference answer", 10.27, 3.42, 2.15, .65, 14, MUTED)
    line(slide, 10.27, 4.16, 12.46, 4.16)
    text(slide, "Text · Token F1, ROUGE-L", 10.27, 4.39, 2.15, .53, 14, INK)
    text(slide, "Action · Accuracy, Macro-F1", 10.27, 5.10, 2.15, .65, 14, INK)
    text(slide, "Matched inputs across conditions  ·  3,673 planning questions  ·  2,528 scored for action",
         .70, 6.49, 11.95, .29, 13, MUTED)
    note(slide, "", "Read left to right. Every condition receives the same front-camera image and target planning question. The dataset graph supplies which parent questions to ask. In the predicted branch, a separate adapter answers them from the image. In the gold branch, their answers come from the dataset. Both branches use the same context-trained planner. Image-only uses its own matched adapter. We score each output against the same reference, with text metrics and rule-based action metrics. Top-four and threshold filtering, when evaluated, operate on the predicted parent answers before the shared planner.")
    return slide


def build(project, output):
    reports = project / "reports"
    audit = reports / "frame_audit_train/frame_front.jpg"
    full = reports / "carla_eos_full"
    comparison = json.loads((full / "comparison.json").read_text())
    image_run, predicted_run, gold_run = [
        comparison[name] for name in ("corrected_image", "corrected_predicted", "corrected_gold")
    ]
    control, corrected = [comparison[name]["raw"] for name in ("control_predicted", "corrected_predicted")]
    pilot = reports / "carla_parent_eos_pilot_clean"
    parent_summary = json.loads((pilot / "parent_comparison.json").read_text())
    pilot_plan = json.loads((pilot / "planning_comparison.json").read_text())
    pilot_effect = json.loads((pilot / "planning_paired_effect.json").read_text())
    case_root = reports / "presentation_validation_cases"
    cases = json.loads((case_root / "cases.json").read_text())
    recovery, regression = (cases[name] for name in ("recovery", "regression_same_question"))
    assert recovery["target_question"] == regression["target_question"]
    assert recovery["reference_action"] == regression["reference_action"] == "STOP"
    assert all(len(case["direct_parents"]) == 1 for case in (recovery, regression))
    case_question = recovery["target_question"]
    photo_sample = case_root / cases["regression_other_route"]["image"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = "Better Evidence, Better Driving Decisions?"
    prs.core_properties.author = "Jainish Patel"

    s = header(prs, 1, "CMPE 249 · Final project", "Better Evidence, Better Driving Decisions?", dark=True)
    image(s, audit, 6.0, 1.89, 6.67, 4.38)
    text(s, "Evaluating graph-linked answers and action accuracy in DriveLM-CARLA", .68, 2.14, 4.98, 2.12, 29, LIGHT, True)
    text(s, "A camera frame. A planning question. Three sources of evidence.", .72, 4.58, 4.72, 1.01, 18, SUBTLE)
    text(s, "Jainish Patel", .72, 5.91, 4.95, .34, 17, LIGHT, True)
    text(s, "DriveLM-CARLA front camera · Town13", 6.03, 6.44, 6.53, .23, 11, SUBTLE)
    note(s, "0:00–0:45", "A driving model has to turn observations into decisions. We use a question about braking to make that problem concrete. The project asks whether the same camera image becomes more useful when the model also receives related questions and answers. We compare dataset reference context with context that the model itself produces.")

    s = header(prs, 2, "Data audit", "The graph links determined the dataset", "DriveLM-CARLA · Town13 / AccidentTwoWays")
    answer_card(s, .68, 2.10, 11.97, 1.11, "NUScenes → CARLA",
                "377,956 audited nuScenes QA records had empty graph-link fields. CARLA supplied the links and matching camera frames.", MINT, 16)
    image(s, audit, .68, 3.56, 2.75, 1.375)
    image(s, photo_sample, 3.58, 3.56, 2.75, 1.375)
    text(s, "Route0_Rep0 · train", .68, 5.03, 2.75, .30, 12, MUTED)
    text(s, "Route14_Rep0 · validation", 3.58, 5.03, 2.75, .30, 12, MUTED)
    for i, task in enumerate(("Perception", "Prediction", "Planning")):
        x = 6.70 + i * 2.00
        pill(s, "LINKED QA", x, 3.79, 1.75, task)
        if i < 2:
            text(s, "→", x + 1.76, 4.10, .24, .28, 14, TEAL, True)
    text(s, "Each camera frame has a graph of related questions.", 6.73, 5.03, 5.70, .61, 15, MUTED)
    text(s, "28 route groups  ·  2,098 training frames  ·  632 validation frames  ·  3,673 validation planning questions", .70, 6.08, 11.91, .61, 16, INK, True)
    note(s, "0:45–1:40", "We originally expected to use nuScenes. The audited release had no usable graph links, so we moved to CARLA. Read the diagram from left to right. A route provides multiple frames, and repetitions of a route stay in the same split. Each frame consists of a front-camera image and linked questions about what is visible, what may happen, and what the ego vehicle should do. The seven validation route groups supply 3,673 target planning QA pairs. Next, show what those links look like on one frame.")

    s = header(prs, 3, "One training frame", "A single planning question gets its own evidence", "Route0_Rep0 / 0010 · Brake question · 4 of 8 direct parent nodes shown")
    image(s, audit, .68, 2.34, 5.18, 2.75)
    text(s, "24 QA pairs in this frame", .69, 5.30, 5.11, .38, 17, INK, True)
    text(s, "12 perception   /   7 prediction   /   5 planning", .69, 5.76, 5.2, .55, 14, MUTED)
    parents = [
        ("1:1 · STOP SIGN", "Remain stopped behind other vehicles."),
        ("2:2 · TRAFFIC LIGHT", "No traffic light affects the ego vehicle."),
        ("3:7 · SPEED LIMIT", "The speed limit is 80 km/h."),
        ("4:3 · PATH CONFLICT", "The navy car ahead is in the path."),
    ]
    for i, (label, body) in enumerate(parents):
        pill(s, label, 6.19 + (i % 2) * 3.19, 2.35 + (i // 2) * 1.06, 3.04, body)
    text(s, "↓", 8.97, 4.36, .53, .43, 24, TEAL, True)
    card(s, 6.19, 4.85, 6.23, 1.40, "6:0 · DOES THE EGO VEHICLE NEED TO BRAKE?", "Reference answer: Stop because of the navy car ahead.")
    note(s, "1:40–2:40", "This frame contains 24 QA records. The braking question is linked to eight direct parent nodes. The slide shows four, paraphrased for readability. The graph selects the evidence for each target question. Other targets have their own parent set. Across validation there are 3.13 parents per target on average. Show the car ahead and the stop sign as concrete context. These are dataset annotations from a training frame.")

    add_pipeline_slide(prs, 4)
    parent = recovery["direct_parents"][0]
    for number, mode, title, source_label, fill in (
        (5, "corrected_image", "Image-only misses the stop decision", "", WHITE),
        (6, "corrected_predicted", "Generated evidence recovers STOP", "GENERATED PARENT ANSWER · EXCERPT", AMBER),
        (7, "corrected_gold", "Gold evidence also recovers STOP", "GOLD PARENT ANSWER · DATASET", MINT),
    ):
        s = header(prs, number, f"Validation frame A · {mode.removeprefix('corrected_')}",
                   title, "Same camera image and target question across all three conditions")
        case_photo(s, case_root, recovery, (.55, .496))
        result = recovery["planning_outputs"][mode]
        if mode == "corrected_image":
            answer_card(s, 6.81, 2.29, 5.82, 1.29, "TARGET QA · NODE 1:1", case_question, MINT)
            answer_card(s, 6.81, 3.80, 5.82, 1.27, "MODEL ANSWER · CONTINUE", result["answer"], AMBER)
            answer_card(s, 6.81, 5.23, 5.82, 1.25, "REFERENCE ANSWER · STOP", recovery["reference_answer"], WHITE, 15)
            note(s, "", "Ask the audience to look for the small stop sign just right of the car ahead. The image-only adapter receives this front image and the planning question. The output and reference are quoted verbatim. The reference action is STOP.")
        else:
            evidence = (parent["predicted_answer"].split(". ", 1)[0] + "."
                        if mode == "corrected_predicted" else parent["gold_answer"])
            answer_card(s, 6.81, 2.27, 5.82, 1.77, source_label + " · NODE 1:0", parent["question"] + "\n" + evidence, fill, 15)
            text(s, "↓", 9.50, 4.08, .39, .39, 21, TEAL, True)
            answer_card(s, 6.81, 4.49, 5.82, 1.02, "TARGET QUESTION · NODE 1:1", case_question, WHITE, 15)
            answer_card(s, 6.81, 5.62, 5.82, 1.16, "MODEL ANSWER · STOP · MATCHES REFERENCE", result["answer"], MINT, 15)
            note(s, "", "The arrow shows the actual direct parent relationship in the validation manifest. The context-trained Qwen2-VL planner is shared between generated and gold conditions. The generated parent is excerpted to the first complete sentence on the slide. Its full wording is in the appendix. The target and final answer are shown verbatim.")

    s = header(prs, 8, "Validation frame B · Evidence", "The generated answer says the sign is cleared",
               "Same route, same stop-sign question, and the same reference action as frame A")
    case_photo(s, case_root, regression, (.58, .51))
    parent = regression["direct_parents"][0]
    lead = parent["predicted_answer"].split(". ", 1)[0] + "."
    answer_card(s, 6.81, 2.29, 5.82, 1.08, "LINKED PARENT QUESTION · NODE 1:0", parent["question"], WHITE, 16)
    answer_card(s, 6.81, 3.50, 5.82, 1.22, "GOLD PARENT ANSWER", parent["gold_answer"], MINT, 16)
    answer_card(s, 6.81, 4.87, 5.82, 1.25, "GENERATED PARENT ANSWER · EXCERPT", lead, AMBER, 16)
    text(s, "↓  Linked to the stop-sign planning question on the next slide", 6.83, 6.32, 5.73, .44, 12, TEAL, True)
    note(s, "", "This is the same route a few frames later. The reference parent says the sign is still active. The generated parent's first sentence says it has already been cleared. The linked parent question and the gold answer are exact. The appendix preserves the full generated answer.")

    s = header(prs, 9, "Validation frame B · Planning outcomes", "Generated evidence flips STOP to CONTINUE", case_question)
    case_photo(s, case_root, regression, (.58, .51))
    displayed = [("REFERENCE · STOP", regression["reference_answer"], WHITE)]
    for mode, label, fill in (
        ("corrected_image", "IMAGE ONLY", WHITE),
        ("corrected_predicted", "PREDICTED CONTEXT", AMBER),
        ("corrected_gold", "GOLD CONTEXT", MINT),
    ):
        result = regression["planning_outputs"][mode]
        displayed.append((label + " · " + result["action"], result["answer"], fill))
    for i, (label, answer, fill) in enumerate(displayed):
        answer_card(s, 6.81, 2.24 + i * 1.11, 5.82, 1.02, label, answer, fill, 14)
    note(s, "", "Read the benchmark reference first. Image only and gold context each produce a STOP label. With generated context, the same context-trained planner says the sign has been cleared and receives CONTINUE. These are matched validation outputs with one direct parent for each target. The frame is a benchmark mismatch, so describe the flip in terms of the reference action.")

    s = header(prs, 10, "Evaluation metrics", "High text overlap can hide the wrong action",
               "Illustrative example · Reference: “The ego vehicle should stop now.”")
    table(s, .68, 2.32, [6.00, 1.60, 1.56, 2.82], ["Model answer", "Token F1", "ROUGE-L", "Action match"], [
        ("Now the ego vehicle should stop.", "1.000", "0.833", "Yes · STOP"),
        ("The ego vehicle should not stop now.", "0.923", "0.923", "No · CONTINUE"),
    ], (0,), .64)
    card(s, .68, 4.59, 3.82, 1.53, "TOKEN F1", "Counts shared words.", WHITE)
    card(s, 4.75, 4.59, 3.82, 1.53, "ROUGE-L", "Counts shared words in order.", WHITE)
    card(s, 8.81, 4.59, 3.82, 1.53, "ACTION ACCURACY", "Checks whether the action agrees.", MINT)
    note(s, "", "This is a short illustration of the actual metric definitions. The first answer has all six words but moves now to the front. The second still contains all six reference words in order but adds not. The negation changes the action label. The benchmark reports text scores on all 3,673 questions and action metrics on 2,528 direct-action questions.")

    s = header(prs, 11, "Main benchmark · Fixed mask", "Better answers, mixed action results", "3,673 planning questions · 2,528 direct-action questions · 100-step planners")
    runs = (image_run, predicted_run, gold_run)
    summary_rows = [
        ("Token F1", *(f"{run['raw']['token_f1']:.3f}" for run in runs)),
        ("ROUGE-L", *(f"{run['raw']['rouge_l']:.3f}" for run in runs)),
        ("Action accuracy", *(f"{run['raw']['action_accuracy']:.1%}" for run in runs)),
        ("Action Macro-F1", *(f"{run['raw']['action_macro_f1']:.3f}" for run in runs)),
    ]
    table(s, .68, 2.26, [3.42, 2.86, 2.86, 2.85], ["Overall metric", "Image only", "Predicted parents", "Gold parents"], summary_rows, (0, 2), .53)
    card(s, .68, 5.14, 5.81, 1.34, "PREDICTED VS IMAGE ONLY", "Token F1 gained 0.020. Action accuracy fell 4.7 points.", AMBER)
    card(s, 6.83, 5.14, 5.82, 1.34, "GOLD VS IMAGE ONLY", "Token F1 gained 0.052. Only two more actions matched.", MINT)
    note(s, "3:55–5:10", "All four full-run files were verified against the same frame and question IDs. The three variants shown here use the fixed training mask. Gold parent answers are dataset reference evidence, and predicted parents come from the existing upstream adapter. Compared with image-only, both contexts improve lexical agreement. Gold changes action accuracy by 0.08 percentage points, or two additional correct labels. Predicted context loses 120 correct labels net. Interpret action scores as rule-based agreement with benchmark references, for this scenario and training budget.")

    s = header(prs, 12, "Action breakdown · Fixed mask", "Most accuracy loss came from lane decisions", "Action accuracy by question category · 632 questions per row")
    category_names = [("Braking", "brake"), ("Lane / center", "lane_or_center"),
                      ("Stop sign", "stop_sign"), ("Traffic light", "traffic_light")]
    category_rows = [
        (label, *(f"{run['raw']['action_by_category'][key]['accuracy']:.1%}" for run in runs))
        for label, key in category_names
    ]
    table(s, .68, 2.28, [3.42, 2.86, 2.86, 2.85], ["Question category", "Image only", "Predicted parents", "Gold parents"],
          category_rows, (1,), .53)
    card(s, .68, 5.16, 5.81, 1.35, "ACTION FLIPS · PREDICTED VS IMAGE", "206 wrong answers recovered. 326 correct answers became wrong.", AMBER)
    card(s, 6.83, 5.16, 5.82, 1.35, "BRAKE VS STOP", "The corrected planners mapped most BRAKE references to STOP.")
    note(s, "5:10–6:10", "Braking here is the question category, which can have STOP, BRAKE or CONTINUE as its reference action. The BRAKE action class is specifically the label assigned to deceleration wording. Of 145 BRAKE references, image-only and gold mapped all to STOP, and predicted context mapped 140 to STOP and five to CONTINUE. The largest predicted-context loss versus image-only was in lane or center decisions. There are many correct-to-wrong and wrong-to-correct flips even when an average changes little. The traffic-light category contains only no-light reference answers in this pilot.")

    s = header(prs, 13, "Matched methods check · Full validation", "The mask fix made answers stop cleanly", "Same 3,673 questions, same generated parents, and the same training budget")
    table(s, .68, 2.28, [4.23, 3.80, 3.96], ["Metric", "Original training mask", "Corrected training mask"], [
        ("Answers with exact repeats", *(f"{round(row['repeated_sentence'] * 3673)} / 3,673" for row in (control, corrected))),
        ("Answers that hit the token cap", *(str(row["stop_reasons"].get("token_cap", 0)) for row in (control, corrected))),
        ("Answers stopped at EOS", *(f"{row['stop_reasons'].get('eos', 0):,} / 3,673" for row in (control, corrected))),
        ("Token F1", *(f"{row['token_f1']:.3f}" for row in (control, corrected))),
        ("Action accuracy", *(f"{row['action_accuracy']:.1%}" for row in (control, corrected))),
    ], (0, 1), .55)
    text(s, "The corrected mask supervises the exact assistant response and the end-of-answer token.", .70, 5.98, 11.89, .53, 17, INK, True)
    note(s, "7:20–8:00", "Both planners receive the same generated parent text. We fixed the assistant token boundary and included the end token in the training target. Together those changes cleared measured repetition and cap hits on the full validation set. Action accuracy fell by about 1.4 points. The cleaner output made evaluation easier, while choosing the reference action remained a separate problem.")

    s = header(prs, 14, "Parent-predictor pilot", "Better parents left action labels unchanged", "Two matched 100-step parent adapters · Same corrected planner · Seven held-out route groups")
    parent_runs = [parent_summary[f"parents_{name}"] for name in ("control", "corrected")]
    pilot_runs = [pilot_plan[f"planning_{name}"]["raw"] for name in ("control", "corrected")]
    table(s, .68, 2.25, [5.17, 3.42, 3.40], ["Metric", "Original parent mask", "Corrected parent mask"], [
        ("Parent Token F1 · 284 questions", *(f"{r['token_f1']:.3f}" for r in parent_runs)),
        ("Parent exact match", *(f"{r['exact_match']:.1%}" for r in parent_runs)),
        ("Planning Token F1 · 84 questions", *(f"{r['token_f1']:.3f}" for r in pilot_runs)),
        ("Correct planning actions", *(f"{round(r['action_accuracy'] * r['action_n'])} / {r['action_n']}" for r in pilot_runs)),
    ], (0, 3), .57)
    card(s, .68, 5.22, 11.99, 1.22, "PAIRED ACTION CHECK",
         f"{pilot_effect['action_gains']} corrections and {pilot_effect['action_losses']} regressions among {pilot_effect['action_questions']} action questions.", MINT)
    note(s, "8:00–8:50", "To test transfer, we improved the parent predictor while holding the planner fixed. Both parent adapters trained on the same set of nonblank references, with 44 blank labels removed before training. Parent exact matches rose from 178 to 219 out of 284. The final planner changed the wording on 16 of 84 prompts. Every one of the 63 scored action labels stayed the same, and 36 matched the reference in both arms. This is the result for one matched pilot, with seven route groups and a fixed planner.")

    s = header(prs, 15, "Backup · Original checkpoints", "Filtering changed the action tradeoff", "Historical results from before the assistant-mask correction")
    s._element.set("show", "0")
    table(s, .68, 2.32, [4.40, 2.45, 2.45, 2.69], ["Predicted-parent condition", "Token F1", "ROUGE-L", "Audited action accuracy"], [
        ("All linked parents", "0.442", "0.440", "61.9%"),
        ("Top 4 · graph order retained", "0.461", "0.457", "65.6%"),
        ("Threshold gate", "0.469", "0.464", "59.7%"),
    ], (2,), .55)
    card(s, .68, 4.74, 5.81, 1.60, "TOP-4 VS ALL PARENTS", "93 more correct actions. Macro-F1 rose from 0.389 to 0.468.", MINT)
    card(s, 6.83, 4.74, 5.82, 1.60, "THRESHOLD GATING VS ALL PARENTS", "55 fewer correct actions. Macro-F1 rose from 0.389 to 0.435.")
    note(s, "Backup · filtering results", "All action numbers use the same contradiction-aware audit. On 2,528 action questions, all parents scored 1,565 correct, top four scored 1,658, and threshold gating scored 1,510. The 93 additional correct top-four answers all came from braking questions. The top-four run preserves graph order. The threshold was chosen from the validation score distribution. These runs use the original-mask planner.")

    s = header(prs, 16, "Appendix · Raw validation QA", "The complete generated parent answers",
               recovery["direct_parents"][0]["question"])
    s._element.set("show", "0")
    for x, case, fill in ((.68, recovery, MINT), (6.83, regression, AMBER)):
        answer_card(s, x, 2.30, 5.82, 4.20, frame_label(case),
                    case["direct_parents"][0]["predicted_answer"], fill, 16)
    note(s, "Backup", "Both generated answers are reproduced as saved, including repetition or a final fragment. The main slides show the first sentence as a clearly marked excerpt. Both examples use one linked parent node and the same stop-sign planning question.")
    add_drivelm_takeaway(prs)

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    build(args.project, args.output)
