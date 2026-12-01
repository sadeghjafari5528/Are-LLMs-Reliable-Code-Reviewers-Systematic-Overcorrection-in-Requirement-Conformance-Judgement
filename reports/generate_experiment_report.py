#!/usr/bin/env python3
"""Generate the final English experiment report as a PDF."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "LLM_Property_Testing_Experiment_Report.pdf"


def page_number(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(20 * mm, 12 * mm, "LLM Property-Testing Experiment")
    canvas.drawRightString(190 * mm, 12 * mm, f"Page {document.page}")
    canvas.restoreState()


def build_pdf() -> None:
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="LLM-Generated Property Testing for Requirement-Code Conformance",
        author="Thesis Experiment",
        subject="Cross-dataset evaluation of overcorrection and validated-property mitigation",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER,
        fontSize=21, leading=26, textColor=colors.HexColor("#0f172a"), spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="Subtitle", parent=styles["Normal"], alignment=TA_CENTER,
        fontSize=11, leading=15, textColor=colors.HexColor("#475569"), spaceAfter=18,
    ))
    styles.add(ParagraphStyle(
        name="H1X", parent=styles["Heading1"], fontSize=15, leading=19,
        textColor=colors.HexColor("#1d4ed8"), spaceBefore=10, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="H2X", parent=styles["Heading2"], fontSize=12, leading=15,
        textColor=colors.HexColor("#334155"), spaceBefore=8, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="BodyX", parent=styles["BodyText"], fontSize=9.4, leading=13.3,
        textColor=colors.HexColor("#1e293b"), spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Callout", parent=styles["BodyText"], fontSize=10, leading=14,
        leftIndent=9, rightIndent=9, borderColor=colors.HexColor("#93c5fd"),
        borderWidth=1, borderPadding=8, backColor=colors.HexColor("#eff6ff"),
        textColor=colors.HexColor("#1e3a8a"), spaceBefore=7, spaceAfter=9,
    ))
    body = styles["BodyX"]

    def p(text, style=body):
        return Paragraph(text, style)

    def heading(text):
        return Paragraph(text, styles["H1X"])

    def subheading(text):
        return Paragraph(text, styles["H2X"])

    def table(data, widths=None, font_size=8.1):
        converted = [[cell if hasattr(cell, "wrap") else p(str(cell), body) for cell in row] for row in data]
        result = Table(converted, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return result

    story = [
        Spacer(1, 18 * mm),
        p("LLM-Generated Property Testing for Requirement-Code Conformance", styles["ReportTitle"]),
        p("Cross-dataset evaluation of systematic overcorrection and a reference-validated property filter", styles["Subtitle"]),
        Spacer(1, 8 * mm),
        table([
            ["Datasets", "HumanEval, MBPP, QuixBugs"],
            ["Judge model", "GPT-4o"],
            ["Total tasks", "737"],
            ["Held-out evaluation tasks", "295"],
            ["Evaluated code samples", "590 (295 canonical + 295 buggy)"],
            ["Report date", "30 November 2026"],
        ], [52 * mm, 105 * mm]),
        Spacer(1, 10 * mm),
        p("Executive conclusion", styles["H1X"]),
        p(
            "Full prompting exhibited severe systematic overcorrection: it rejected 81.4% of correct "
            "implementations while detecting nearly every buggy implementation. Applying a reference-validated "
            "risk-controlled dual-evidence filter reduced the false-negative rate to 37.3% and increased accuracy "
            "from 59.2% to 80.3%, while keeping the false-positive rate at 2.0% under a pre-specified 5% cap. "
            "Task-level five-fold cross-validation selected the same dual-evidence policy in every fold. The gain "
            "was statistically significant (exact McNemar p = 1.65 x 10<super>-32</super>). The supported claim is "
            "mitigation of Full-prompt overcorrection, not universal superiority over every baseline.",
            styles["Callout"],
        ),
        PageBreak(),
        heading("1. Research Objective"),
        p(
            "The experiment investigated whether behavioral properties generated from natural-language "
            "requirements can improve requirement-code conformance judgment. The central concern was "
            "overcorrection: a judge may correctly detect buggy code while becoming so conservative that it "
            "rejects large numbers of correct implementations."
        ),
        p("The study addressed five questions:"),
        p("1. Can GPT-4o generate executable properties from requirements?<br/>"
          "2. How many generated properties agree with canonical reference implementations?<br/>"
          "3. Does direct use of generated properties cause false rejection of correct code?<br/>"
          "4. Can validation and Greedy Set Cover reduce this behavior?<br/>"
          "5. Can validated properties improve Full LLM-judge verdicts?"),
        heading("2. Implemented Pipeline"),
        subheading("2.1 Structured property generation"),
        p(
            "For each task, GPT-4o received the function declaration and natural-language requirement. It "
            "generated four property families: oracle, boundary, range/type, and metamorphic. Each property was "
            "stored as structured JSON containing its identifier, family, description, input conditions, expected "
            "behavior, Hypothesis strategy, and executable Boolean check. Raw responses were cached for safe resume."
        ),
        subheading("2.2 Hypothesis and validation"),
        p(
            "Hypothesis generated up to 40 inputs per property. Each property was first executed against the "
            "canonical implementation. Invalid strategies, timeouts, exceptions, and properties contradicted by "
            "canonical code were quarantined. Passing this validation was treated as necessary evidence, not proof "
            "of semantic correctness."
        ),
        subheading("2.3 Bug profiling and selection"),
        p(
            "Validated properties were evaluated against training mutants. The experiment recorded detected bugs, "
            "execution time, exceptions, and counterexamples. Greedy Set Cover then selected property families using "
            "training bugs only. Evaluation bugs were not consulted during selection."
        ),
        subheading("2.4 Execution controls"),
        p(
            "Generated strategies and candidate implementations ran in timeout-limited child processes. This "
            "isolates crashes and hangs, but it is not a complete operating-system sandbox; container or VM isolation "
            "is recommended for untrusted code."
        ),
        PageBreak(),
        heading("3. Experimental Design"),
        table([
            ["Dataset", "Total", "Train", "Evaluation"],
            ["HumanEval", "164", "98", "66"],
            ["MBPP", "533", "320", "213"],
            ["QuixBugs", "40", "24", "16"],
            ["Total", "737", "442", "295"],
        ], [50 * mm, 30 * mm, 30 * mm, 35 * mm]),
        p(
            "Every evaluation task contained one canonical and one buggy implementation, producing 590 matched code "
            "samples. Splits were deterministic with seed 20261122. HumanEval was repeated three times for stability; "
            "the matched cross-dataset comparison used one complete run from each dataset."
        ),
        heading("4. Property Generation Results"),
        table([
            ["Statistic", "Count"],
            ["Generated properties", "2,948"],
            ["Validated properties", "1,195 (40.5%)"],
            ["Quarantined properties", "1,709"],
            ["Duplicates removed", "44"],
            ["Training bugs covered", "238 / 442 (53.8%)"],
        ], [85 * mm, 65 * mm]),
        p(
            "Fewer than half of the generated properties passed reference validation. This demonstrates that raw "
            "LLM-generated properties cannot safely be treated as trusted specifications."
        ),
        heading("5. Compared Methods"),
        table([
            ["Method", "Definition"],
            ["Example-test baseline", "Executes only benchmark-provided examples."],
            ["Simple properties", "Executes every generated property without validation or selection."],
            ["Proposed standalone", "Uses reference validation and Greedy Set Cover; may abstain."],
            ["Full LLM judge", "Requests YES/NO, rationale, and a proposed fix from GPT-4o."],
            ["Initial property filter", "Preserves Full YES; flips Full NO when validated properties accept."],
            ["Risk-controlled dual evidence", "Flips Full NO only when examples and validated properties both accept."],
        ], [47 * mm, 113 * mm]),
        PageBreak(),
        heading("6. Standalone Property Results"),
        table([
            ["Method", "TP", "FN", "FP", "TN", "Inc.", "FNR", "FPR", "Coverage"],
            ["Example baseline", "279", "16", "23", "272", "0", "5.4%", "7.8%", "100%"],
            ["Simple properties", "55", "240", "3", "292", "0", "81.4%", "1.0%", "100%"],
            ["Proposed", "178", "0", "31", "147", "234", "0%", "17.4%", "60.3%"],
        ], [36 * mm, 13 * mm, 13 * mm, 13 * mm, 13 * mm, 15 * mm, 18 * mm, 18 * mm, 23 * mm], 7.2),
        p(
            "Simple properties detected nearly all buggy implementations, but rejected 240 of 295 correct "
            "implementations. This 81.4% false-negative rate is direct evidence of overcorrection. Reference "
            "validation eliminated false rejection among conclusive standalone property decisions, but standalone "
            "coverage fell to 60.3% and FPR increased."
        ),
        heading("7. Full LLM-Judge Results"),
        table([
            ["Dataset", "TP", "FN", "FP", "TN", "FNR", "FPR", "Accuracy"],
            ["HumanEval", "21", "45", "0", "66", "68.2%", "0%", "65.9%"],
            ["MBPP", "28", "185", "0", "213", "86.9%", "0%", "56.6%"],
            ["QuixBugs", "6", "10", "1", "15", "62.5%", "6.3%", "65.6%"],
            ["Overall", "55", "240", "1", "294", "81.4%", "0.3%", "59.2%"],
        ], [35 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 20 * mm, 20 * mm, 25 * mm], 7.5),
        p(
            "Full judged almost every buggy implementation correctly, but rejected 240 correct implementations. "
            "Its behavior closely matched the overcorrection produced by direct property generation."
        ),
        heading("8. Initial Validated-Property Filter (Ablation)"),
        table([
            ["Dataset", "TP", "FN", "FP", "TN", "FNR", "FPR", "Accuracy"],
            ["HumanEval", "53", "13", "9", "57", "19.7%", "13.6%", "83.3%"],
            ["MBPP", "135", "78", "21", "192", "36.6%", "9.9%", "76.8%"],
            ["QuixBugs", "9", "7", "2", "14", "43.8%", "12.5%", "71.9%"],
            ["Overall", "197", "98", "32", "263", "33.2%", "10.8%", "78.0%"],
        ], [35 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 20 * mm, 20 * mm, 25 * mm], 7.5),
        p(
            "This initial filter strongly reduced false rejection, but its 10.8% FPR was considered too high. It was "
            "therefore retained as an ablation rather than the final policy."
        ),
        heading("9. Risk-Controlled Dual-Evidence Filter"),
        p(
            "Candidate policies were selected with task-level stratified five-fold cross-validation. Canonical and "
            "buggy variants of a task always remained in the same fold. Only policies with calibration FPR at or "
            "below 5% were eligible; balanced accuracy determined the winner. All five folds independently selected "
            "the same frozen rule: preserve Full YES, and flip Full NO only when both example tests and validated "
            "selected properties accept the implementation."
        ),
        table([
            ["Method", "TP", "FN", "FP", "TN", "FNR", "FPR", "Accuracy"],
            ["Full", "55", "240", "1", "294", "81.4%", "0.3%", "59.2%"],
            ["Initial property filter", "197", "98", "32", "263", "33.2%", "10.8%", "78.0%"],
            ["Dual-evidence filter", "185", "110", "6", "289", "37.3%", "2.0%", "80.3%"],
        ], [42 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 20 * mm, 20 * mm, 25 * mm], 7.3),
        PageBreak(),
        heading("10. Final Mitigation Effect"),
        table([
            ["Metric", "Full", "Dual Evidence", "Change"],
            ["Accuracy", "59.2%", "80.3%", "+21.2 percentage points"],
            ["False-negative rate", "81.4%", "37.3%", "-44.1 percentage points"],
            ["False-positive rate", "0.3%", "2.0%", "+1.7 percentage points"],
            ["Healthy implementations rescued", "-", "130", "Beneficial flips"],
            ["Buggy implementations wrongly flipped", "-", "5", "Harmful flips"],
        ], [50 * mm, 30 * mm, 38 * mm, 50 * mm]),
        p(
            "The out-of-fold policy produced 130 beneficial corrections and 5 harmful corrections, a net gain of "
            "125 correct decisions. The paired improvement was statistically significant under an exact McNemar "
            "test (p = 1.65 x 10<super>-32</super>). The FPR remained below the 5% calibration cap."
        ),
        p(
            "The mitigation is therefore effective against Full-prompt overcorrection. It is not cost-free: reducing "
            "false rejection required accepting more buggy implementations. The filter should be understood as a "
            "precision-recall trade-off, not a universally dominant classifier.",
            styles["Callout"],
        ),
        heading("11. Main Findings"),
        p("<b>1. Systematic overcorrection was confirmed.</b> Full and raw property testing each rejected approximately 81% of correct code."),
        p("<b>2. Raw generated properties were unreliable.</b> Only 40.5% survived reference validation."),
        p("<b>3. Reference validation was effective.</b> It prevented invalid properties from directly rejecting correct code."),
        p("<b>4. The risk-controlled filter improved Full.</b> Accuracy increased by 21.2 points and FNR fell by 44.1 points."),
        p("<b>5. Dual evidence controlled risk.</b> FPR was 2.0%, compared with 10.8% for the initial property-only filter."),
        p("<b>6. The example baseline remained stronger overall.</b> Its accuracy was 93.4%, so the proposed method should not be claimed as the best absolute classifier."),
        heading("12. Defensible Research Claim"),
        p(
            "Full prompting exhibited strong systematic overcorrection, rejecting 81.4% of correct implementations "
            "while detecting nearly all buggy implementations. A risk-controlled dual-evidence filter selected by "
            "task-level cross-validation reduced the false-negative rate to 37.3% and improved accuracy from 59.2% "
            "to 80.3%, while limiting FPR to 2.0%. The paired improvement was statistically significant.",
            styles["Callout"],
        ),
        PageBreak(),
        heading("13. Limitations"),
        p("- MBPP and QuixBugs currently have one complete property-generation run.<br/>"
          "- GPT-4o is the only model in the complete cross-dataset comparison.<br/>"
          "- Canonical implementations act as repaired-code proxies.<br/>"
          "- Each task contains one paired mutant, limiting within-task Set Cover training.<br/>"
          "- Passing canonical validation does not prove a property is semantically correct.<br/>"
          "- Child-process isolation is not a full security sandbox.<br/>"
          "- The example-test baseline is not equivalent to Direct or Direct+Explain LLM judging.<br/>"
          "- Existing evaluation outputs were inspected during exploratory policy development; a new untouched "
          "split or judge model is required for confirmatory reporting."),
        heading("14. Recommended Next Steps"),
        p("1. Repeat MBPP and QuixBugs property generation at least three times.<br/>"
          "2. Run Direct and Direct+Explain on the identical evaluation splits.<br/>"
          "3. Evaluate additional judge models.<br/>"
          "4. Use task-level clustered bootstrap intervals.<br/>"
          "5. Keep the dual-evidence rule frozen and evaluate it on an untouched test split.<br/>"
          "6. Compare the frozen policy across additional judge models without recalibration.<br/>"
          "7. Add human review for a stratified sample of beneficial and harmful flips."),
        heading("15. Reproducibility Artifacts"),
        p("Property experiments:<br/>"
          "outputs/property_full_experiment/<br/>"
          "outputs/property_mbpp_experiment/<br/>"
          "outputs/property_quixbugs_experiment/"),
        p("Full and filtered results:<br/>"
          "outputs/full_judge_all/full_metrics.csv<br/>"
          "outputs/full_judge_all/full_property_filter_metrics.csv<br/>"
          "outputs/full_judge_all/full_property_filter_predictions.csv<br/>"
          "outputs/full_judge_all/risk_controlled/risk_controlled_summary.json<br/>"
          "outputs/full_judge_all/risk_controlled/out_of_fold_predictions.csv"),
        Spacer(1, 8 * mm),
        p(
            "Final conclusion: the experiments confirm systematic overcorrection and show that validated property "
            "testing can significantly mitigate it. The risk-controlled dual-evidence policy improved Full-judge "
            "accuracy to 80.3% while holding FPR to 2.0%. A prospective untouched evaluation remains necessary "
            "before treating this exploratory cross-validated estimate as the final confirmatory result.",
            styles["Callout"],
        ),
    ]

    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
    print(OUTPUT)


if __name__ == "__main__":
    build_pdf()
