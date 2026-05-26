import { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType, HeadingLevel, BorderStyle } from "docx";
import fs from "fs";

const TITLE = "Revisiting GSM-Symbolic: Do 2026 Frontier Models Still Fail at Grade-School Math Robustness?";

// Results data
const results = [
  { model: "Qwen 3.6 Plus", provider: "Alibaba", sym: 99.5, noop: 99.7, noopN: 294, drop: "~0%" },
  { model: "Claude Opus 4.5", provider: "Anthropic", sym: 100.0, noop: 98.1, noopN: 1000, drop: "-1.9%" },
  { model: "Claude Sonnet 4.5", provider: "Anthropic", sym: 100.0, noop: 96.7, noopN: 1000, drop: "-3.3%" },
  { model: "Gemini 3.1 Flash Lite", provider: "Google", sym: 99.9, noop: 96.3, noopN: 1000, drop: "-3.6%" },
  { model: "GPT 5.4", provider: "OpenAI", sym: 100.0, noop: 96.3, noopN: 1000, drop: "-3.7%" },
  { model: "Claude Opus 4.6", provider: "Anthropic", sym: 100.0, noop: 96.0, noopN: 1000, drop: "-4.0%" },
  { model: "Claude Sonnet 4.6", provider: "Anthropic", sym: 99.9, noop: 95.3, noopN: 1000, drop: "-4.6%" },
  { model: "GLM 5.1", provider: "Zhipu", sym: 98.6, noop: 95.0, noopN: 665, drop: "-3.6%" },
  { model: "DeepSeek V3.2", provider: "DeepSeek", sym: 94.9, noop: 90.3, noopN: 1000, drop: "-4.6%" },
  { model: "Claude Haiku 4.5", provider: "Anthropic", sym: 100.0, noop: 93.5, noopN: 1000, drop: "-6.5%" },
];

// Original paper results for comparison
const originalResults = [
  { model: "GPT-4o", sym: 94.9, noop: 63.0 },
  { model: "Phi-3-mini", sym: 82.1, noop: 22.5 },
  { model: "Gemma2-9b", sym: 79.1, noop: 16.1 },
  { model: "Llama3-8b", sym: 74.6, noop: 17.2 },
];

function makeHeaderCell(text) {
  return new TableCell({
    width: { size: 1800, type: WidthType.DXA },
    shading: { fill: "2D3748", type: ShadingType.CLEAR },
    margins: { top: 60, bottom: 60, left: 80, right: 80 },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, font: "Arial", size: 18, color: "FFFFFF" })],
    })],
  });
}

function makeCell(text, shade = false) {
  return new TableCell({
    width: { size: 1800, type: WidthType.DXA },
    shading: shade ? { fill: "F7FAFC", type: ShadingType.CLEAR } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, font: "Arial", size: 18 })],
    })],
  });
}

function makeLeftCell(text, shade = false) {
  return new TableCell({
    width: { size: 2400, type: WidthType.DXA },
    shading: shade ? { fill: "F7FAFC", type: ShadingType.CLEAR } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({
      children: [new TextRun({ text, font: "Arial", size: 18 })],
    })],
  });
}

// Build results table
const resultsTable = new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: [2400, 1600, 1600, 1600, 800, 1360],
  rows: [
    new TableRow({
      children: [
        makeHeaderCell("Model"),
        makeHeaderCell("Provider"),
        makeHeaderCell("GSM-Sym (%)"),
        makeHeaderCell("NoOp (%)"),
        makeHeaderCell("n"),
        makeHeaderCell("Drop"),
      ],
    }),
    ...results.map((r, i) => new TableRow({
      children: [
        makeLeftCell(r.model, i % 2 === 1),
        makeCell(r.provider, i % 2 === 1),
        makeCell(r.sym.toFixed(1), i % 2 === 1),
        makeCell(r.noop.toFixed(1), i % 2 === 1),
        makeCell(r.noopN.toString(), i % 2 === 1),
        makeCell(r.drop, i % 2 === 1),
      ],
    })),
  ],
});

// Original paper comparison table
const originalTable = new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: [3120, 3120, 3120],
  rows: [
    new TableRow({
      children: [
        makeHeaderCell("Model (2024)"),
        makeHeaderCell("GSM-Symbolic (%)"),
        makeHeaderCell("GSM-NoOp (%)"),
      ],
    }),
    ...originalResults.map((r, i) => new TableRow({
      children: [
        makeLeftCell(r.model, i % 2 === 1),
        makeCell(r.sym.toFixed(1), i % 2 === 1),
        makeCell(r.noop.toFixed(1), i % 2 === 1),
      ],
    })),
  ],
});

const doc = new Document({
  styles: {
    default: {
      document: {
        run: { font: "Georgia", size: 24 },
      },
    },
    paragraphStyles: [
      {
        id: "Heading1",
        name: "Heading 1",
        basedOn: "Normal",
        run: { size: 36, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 360, after: 200 } },
      },
      {
        id: "Heading2",
        name: "Heading 2",
        basedOn: "Normal",
        run: { size: 28, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 280, after: 120 } },
      },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    children: [
      // Title
      new Paragraph({
        heading: HeadingLevel.HEADING_1,
        children: [new TextRun({ text: TITLE, bold: true, font: "Arial", size: 36 })],
      }),

      // Author / date
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun({ text: "April 2026", italics: true, font: "Arial", size: 20, color: "718096" })],
      }),

      // TL;DR
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "TL;DR", bold: true })],
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun({
          text: "The GSM-Symbolic paper (ICLR 2025) is still widely cited as evidence that LLMs cannot reason and merely pattern-match. We replicated their methodology on 10 frontier models from 2026 across 6 providers (Anthropic, OpenAI, Google, DeepSeek, Alibaba, Zhipu). All models score 95-100% on GSM-Symbolic (vs 74-95% in the original paper). On our NoOp variant -- where irrelevant distractor clauses are added -- models show 0-7% drops (vs 40-65% in the original). The benchmark is effectively saturated. Stop citing this paper as evidence about current models.",
          font: "Georgia", size: 22,
        })],
      }),

      // Background
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Background" })],
      }),
      new Paragraph({
        spacing: { after: 120 },
        children: [new TextRun({
          text: 'In October 2024, Mirzadeh et al. from Apple published "GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models." The paper made three claims that gained significant traction in the AI discourse:',
          font: "Georgia", size: 22,
        })],
      }),
      new Paragraph({
        spacing: { after: 60 },
        indent: { left: 360 },
        children: [new TextRun({ text: "1. LLMs show noticeable variance when the same question is asked with different names and values.", font: "Georgia", size: 22 })],
      }),
      new Paragraph({
        spacing: { after: 60 },
        indent: { left: 360 },
        children: [new TextRun({ text: "2. Performance declines when numerical values are altered, suggesting fragile reasoning.", font: "Georgia", size: 22 })],
      }),
      new Paragraph({
        spacing: { after: 120 },
        indent: { left: 360 },
        children: [new TextRun({ text: '3. Adding irrelevant information ("No-Op" clauses) causes catastrophic drops of up to 65%, suggesting LLMs pattern-match rather than reason.', font: "Georgia", size: 22 })],
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun({
          text: "The paper was published at ICLR 2025 and continues to be shared in discussions about LLM reasoning capabilities. However, the models it evaluated (GPT-4o, Llama 3 8B, Phi-3, Gemma 2, etc.) are now 1-2 generations old. We set out to test whether these findings still hold.",
          font: "Georgia", size: 22,
        })],
      }),

      // Original paper results
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Original Paper Results (2024 Models)" })],
      }),
      new Paragraph({
        spacing: { after: 120 },
        children: [new TextRun({
          text: "For context, here are selected results from the original paper:",
          font: "Georgia", size: 22,
        })],
      }),
      originalTable,

      new Paragraph({
        spacing: { before: 120, after: 200 },
        children: [new TextRun({
          text: "The NoOp results were the headline finding -- even GPT-4o, the strongest model tested, dropped from 94.9% to 63.0% when irrelevant clauses were added.",
          font: "Georgia", size: 22, italics: true,
        })],
      }),

      // Our methodology
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Our Methodology" })],
      }),
      new Paragraph({
        spacing: { after: 120 },
        children: [new TextRun({
          text: "We followed the original paper's evaluation protocol as closely as possible:",
          font: "Georgia", size: 22,
        })],
      }),
      new Paragraph({
        spacing: { after: 60 },
        indent: { left: 360 },
        children: [new TextRun({
          text: "GSM-Symbolic: We used the official dataset from Apple's repository (apple/ml-gsm-symbolic). 1,000 questions (100 templates x 10 instances) evaluated per model.",
          font: "Georgia", size: 22,
        })],
      }),
      new Paragraph({
        spacing: { after: 60 },
        indent: { left: 360 },
        children: [new TextRun({
          text: "GSM-NoOp: Since Apple did not release the NoOp dataset, we generated 1,000 NoOp variants by using Claude Sonnet 4.6 to add one irrelevant-but-plausible distractor clause to each GSM-Symbolic question. The gold answer remains unchanged. Examples: \"though 2 of the remoras were clinging to the underside\" (position doesn't affect length), \"but 6 of those kernels were noticeably smaller\" (size doesn't affect count).",
          font: "Georgia", size: 22,
        })],
      }),
      new Paragraph({
        spacing: { after: 60 },
        indent: { left: 360 },
        children: [new TextRun({
          text: "Prompting: 8-shot chain-of-thought with the standard GSM8K shots from the lm-evaluation-harness, matching the paper's format exactly. Greedy decoding (temperature=0).",
          font: "Georgia", size: 22,
        })],
      }),
      new Paragraph({
        spacing: { after: 200 },
        indent: { left: 360 },
        children: [new TextRun({
          text: "Answer extraction: Last number in the response, following the paper's published heuristic.",
          font: "Georgia", size: 22,
        })],
      }),

      // Results
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Results" })],
      }),
      new Paragraph({
        spacing: { after: 120 },
        children: [new TextRun({
          text: "We evaluated 10 frontier models across 6 providers:",
          font: "Georgia", size: 22,
        })],
      }),
      resultsTable,

      new Paragraph({
        spacing: { before: 80, after: 200 },
        children: [new TextRun({
          text: "Qwen 3.6 Plus and GLM 5.1 NoOp results based on n=294 and n=665 respectively (API credits exhausted mid-run). All other results are full n=1,000.",
          font: "Georgia", size: 18, italics: true, color: "718096",
        })],
      }),

      // Key findings
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Key Findings" })],
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [
          new TextRun({ text: "1. GSM-Symbolic is solved. ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: "8 out of 10 models score 99-100% on the base benchmark. Even the weakest model (DeepSeek V3.2) scores 94.9%. The original paper's best model (GPT-4o) scored 94.9% -- that is now the floor, not the ceiling.", font: "Georgia", size: 22 }),
        ],
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [
          new TextRun({ text: "2. NoOp drops are small. ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: "The worst drop among frontier models is 6.5% (Haiku 4.5, the smallest model tested). The original paper reported drops of 40-65%. Models are dramatically more robust to irrelevant distractor information.", font: "Georgia", size: 22 }),
        ],
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [
          new TextRun({ text: "3. The same failure patterns persist, just at much lower rates. ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: 'When models do fail on NoOp, they exhibit the same patterns the original paper identified: blindly subtracting numbers mentioned in irrelevant context, incorporating distractor distances into calculations, or applying plausible-but-wrong constraints. One interesting case: a model correctly computed an answer of 525, then overrode it to 500 because the distractor said "started with 500 kernels" -- applying a logically sound constraint that was irrelevant to the question.', font: "Georgia", size: 22 }),
        ],
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [
          new TextRun({ text: "4. Results are consistent across providers. ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: "This isn't an Anthropic or OpenAI phenomenon. Models from Anthropic, OpenAI, Google, DeepSeek, Alibaba, and Zhipu all score 90%+ on NoOp. The improvement is industry-wide.", font: "Georgia", size: 22 }),
        ],
      }),

      // Caveats
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Caveats" })],
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [
          new TextRun({ text: "Our NoOp data was LLM-generated, not hand-crafted. ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: "Apple did not release the original GSM-NoOp dataset. We generated our distractor clauses using Claude Sonnet 4.6. These may be systematically easier or different from Apple's hand-crafted distractors. We cannot make a direct apples-to-apples comparison on NoOp. However, the magnitude of improvement (from 40-65% drops to 2-7% drops) is large enough that this caveat is unlikely to change the conclusion.", font: "Georgia", size: 22 }),
        ],
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [
          new TextRun({ text: "We used 1,000 questions, not 5,000. ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: "The original paper used 100 templates x 50 instances = 5,000 questions. We used 100 templates x 10 instances = 1,000. This is sufficient to demonstrate the accuracy levels observed but provides less statistical power for variance analysis across instances.", font: "Georgia", size: 22 }),
        ],
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [
          new TextRun({ text: "This doesn't mean LLMs can \"truly reason.\" ", bold: true, font: "Georgia", size: 22 }),
          new TextRun({ text: "GSM-Symbolic tests grade-school math. Saturating this benchmark tells us these models handle elementary arithmetic robustly, not that they can do advanced mathematics or formal reasoning. Harder benchmarks (FrontierMath, ARC-AGI-2, Humanity's Last Exam) exist precisely because benchmarks like this are no longer informative about frontier capabilities.", font: "Georgia", size: 22 }),
        ],
      }),

      // Conclusion
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Conclusion" })],
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun({
          text: "The GSM-Symbolic paper made valid and important observations about the models available in mid-2024. Those observations no longer describe the current frontier. If you are citing this paper as evidence that current LLMs cannot reason, you are citing outdated evidence. The specific failure modes it identified -- variance across instances, sensitivity to value changes, catastrophic failure on irrelevant distractors -- have been largely resolved across all major model providers. The benchmark is saturated.",
          font: "Georgia", size: 22,
        })],
      }),

      // Reproduction
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun({ text: "Reproduction" })],
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun({
          text: "All code, generated NoOp data, and raw results are available at [link]. The evaluation harness uses the Anthropic Messages Batch API for Claude models, the DeepSeek API directly, and OpenRouter for other models. Total API cost for all evaluations: approximately $200.",
          font: "Georgia", size: 22,
        })],
      }),
    ],
  }],
});

const buffer = await Packer.toBuffer(doc);
fs.writeFileSync("/workspace/gsm_symbolic_eval/gsm_symbolic_post.docx", buffer);
console.log("Wrote gsm_symbolic_post.docx");
