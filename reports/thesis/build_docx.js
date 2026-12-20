// Build the Thai thesis draft (.docx) from content/*.txt
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header,
  AlignmentType, WidthType, BorderStyle, ShadingType, PageNumber, TabStopType,
  TableOfContents, HighlightColor, LevelFormat, HeadingLevel, PageBreak, VerticalAlign,
} = require("docx");

const DIR = __dirname;
const FONT = "TH SarabunPSK";
const BODY = 32; // 16 pt
const CONTENT_W = 8640; // 6 inch (Letter, left 1.5", right 1")
const read = (f) => fs.readFileSync(path.join(DIR, "content", f), "utf8").split("\n");

// ---------- inline runs with **bold** ----------
function runs(text, opt = {}) {
  const out = [];
  text.split(/(\*\*[^*]+\*\*)/).forEach((part) => {
    if (!part) return;
    const bold = part.startsWith("**") && part.endsWith("**");
    out.push(new TextRun({ text: bold ? part.slice(2, -2) : part, bold: bold || opt.bold, size: opt.size,
      font: opt.font, italics: opt.italics, highlight: opt.highlight }));
  });
  return out;
}
const P = (text, o = {}) => new Paragraph({
  children: runs(text, o),
  alignment: o.align ?? AlignmentType.THAI_DISTRIBUTE,
  indent: o.indent ?? { firstLine: 720 },
  spacing: { after: o.after ?? 0, before: o.before ?? 0 },
  keepNext: o.keepNext, style: o.style, pageBreakBefore: o.pageBreakBefore,
});

// ---------- tables ----------
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(rows, size = 28) {
  const ncol = rows[0].length;
  if (ncol >= 8) size = Math.min(size, 26);
  const len = Array(ncol).fill(4);
  rows.forEach((r, i) => r.forEach((c, j) => { len[j] = Math.max(len[j], Math.min(c.replace(/\*\*/g, '').length * (i === 0 ? 0.6 : 1), 22)); }));
  let w = len.map((l) => Math.max(l, 7.5));
  const tot = w.reduce((a, b) => a + b, 0);
  w = w.map((x) => Math.round((x / tot) * CONTENT_W));
  w[ncol - 1] += CONTENT_W - w.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: r.map((c, j) => new TableCell({
        borders, width: { size: w[j], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
        shading: i === 0 ? { fill: "E8ECF2", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        children: [new Paragraph({ children: runs(c, { bold: i === 0, size }),
          alignment: (i === 0 || (j > 0 && /^[−+\-<>≈0-9.,% ()=p\[\]–*]+$/.test(c))) ? AlignmentType.CENTER : AlignmentType.LEFT })],
      })),
    })),
  });
}
const parseRow = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((s) => s.trim());

// ---------- body parser ----------
let ch = 0, fig = 0;
const children = [];
function caption(text, style) {
  return new Paragraph({ style, alignment: AlignmentType.CENTER, keepNext: style === "TableCaption",
    spacing: { before: style === "TableCaption" ? 160 : 60, after: style === "TableCaption" ? 60 : 200 },
    children: [new TextRun({ text, bold: true, size: 30 })] });
}
function heading(level, text, extra = {}) {
  const sizes = { 1: 40, 2: 36, 3: 32 };
  return new Paragraph({ heading: level === 1 ? HeadingLevel.HEADING_1 : level === 2 ? HeadingLevel.HEADING_2 : HeadingLevel.HEADING_3,
    alignment: level === 1 ? AlignmentType.CENTER : AlignmentType.LEFT, keepNext: true,
    spacing: { before: level === 1 ? 0 : 200, after: level === 1 ? 360 : 80 },
    pageBreakBefore: extra.pageBreakBefore,
    children: extra.children ?? [new TextRun({ text, bold: true, size: sizes[level] })] });
}
function chapterHeading(label, title) {
  return heading(1, "", { pageBreakBefore: true, children: [
    new TextRun({ text: label, bold: true, size: 40 }), new TextRun({ text: title, bold: true, size: 40, break: 2 })] });
}
function body(lines) {
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (!l.trim()) continue;
    let m;
    if ((m = l.match(/^#CH (\d+)\|(.*)$/))) { ch = +m[1]; fig = 0; children.push(chapterHeading(`บทที่ ${m[1]}`, m[2])); continue; }
    if ((m = l.match(/^#APPX (\S+)\|(.*)$/))) { ch = m[1]; fig = 0; children.push(chapterHeading(`ภาคผนวก ${m[1]}`, m[2])); continue; }
    if ((m = l.match(/^### (.*)$/))) { children.push(heading(3, m[1])); continue; }
    if ((m = l.match(/^## (.*)$/))) { children.push(heading(2, m[1])); continue; }
    if ((m = l.match(/^EQ: (.*) \|\| (.*)$/))) {
      children.push(new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: CONTENT_W / 2 }, { type: TabStopType.RIGHT, position: CONTENT_W }],
        spacing: { before: 80, after: 80 }, children: [new TextRun({ text: "\t" }), new TextRun({ text: m[1], font: "Cambria Math", size: 22 }),
          new TextRun({ text: "\t" + m[2], size: BODY })] }));
      continue;
    }
    if ((m = l.match(/^FIG: (\S+) \| (.*)$/))) {
      fig += 1;
      const buf = fs.readFileSync(path.join(DIR, "figs", m[1]));
      const W = buf.readUInt32BE(16), H = buf.readUInt32BE(20);
      const wpx = 576, hpx = Math.round((H / W) * wpx); // 6 inch at 96 dpi
      children.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
        children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx }, altText: { title: m[2], description: m[2], name: m[1] } })] }));
      children.push(caption(`ภาพที่ ${ch}.${fig} ${m[2]}`, "FigureCaption"));
      continue;
    }
    if ((m = l.match(/^TBL: (.*)$/))) {
      children.push(caption(m[1], "TableCaption"));
      const rows = [];
      while (i + 1 < lines.length && lines[i + 1].trim().startsWith("|")) rows.push(parseRow(lines[++i]));
      children.push(table(rows));
      children.push(P("", { after: 120 }));
      continue;
    }
    if (l.trim() === "STATTABLE") {
      const csv = fs.readFileSync(path.join(DIR, "stationarity_formal_v1.csv"), "utf8").trim().split("\n").map((r) => r.split(","));
      const head = ["ช่วง", "อนุกรม", "n", "ADF p", "PP p", "KPSS p", "ZA p", "GPH d", "AR(1)"];
      const nm = (x) => x.replace(" (daily portfolio return)", " ผลตอบแทนพอร์ต").replace(" (absolute return)", "").replace(" (fwd 5d ann. vol)", "").replace(" (trailing 20d ann. vol)", "");
      const fmt = (x) => (x === "" ? "–" : (+x === 0 ? "<0.001" : x));
      const rows = [head, ...csv.slice(1).map((r) => [r[0].startsWith("full") ? "ทั้งหมด" : "ชุดฝึก", nm(r[1]), r[2], fmt(r[4]), fmt(r[5]), fmt(r[7]), fmt(r[8]), r[9], r[10]])];
      children.push(caption("ตารางที่ ก.1 ผลการทดสอบความนิ่งทุกอนุกรม (ADF: AIC lag, ค่าคงที่; KPSS: ค่าคงที่; GPH: bandwidth n^0.5)", "TableCaption"));
      children.push(table(rows, 24));
      children.push(P("หมายเหตุ: ค่าสถิติ ADF และ KPSS อยู่ในไฟล์ stationarity_formal_v1.csv; ZA ทดสอบเฉพาะช่วงข้อมูลทั้งหมด", { size: 26, indent: { firstLine: 0 } }));
      continue;
    }
    if ((m = l.match(/^NOTE: (.*)$/))) {
      children.push(new Paragraph({ spacing: { before: 60, after: 60 }, indent: { left: 360 },
        children: [new TextRun({ text: "[หมายเหตุสำหรับแก้ไข] ", bold: true, highlight: HighlightColor.YELLOW, size: 28 }),
          new TextRun({ text: m[1], italics: true, highlight: HighlightColor.YELLOW, size: 28 })] }));
      continue;
    }
    if ((m = l.match(/^- (.*)$/))) {
      children.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.THAI_DISTRIBUTE, children: runs(m[1]) }));
      continue;
    }
    if ((m = l.match(/^(\d+)\. (.*)$/))) {
      children.push(new Paragraph({ alignment: AlignmentType.THAI_DISTRIBUTE, indent: { left: 1080, hanging: 360 },
        children: runs(`${m[1]}.\t${m[2]}`), tabStops: [{ type: TabStopType.LEFT, position: 1080 }] }));
      continue;
    }
    if (l.startsWith("หมายเหตุ:")) { children.push(P(l, { size: 28, indent: { firstLine: 0 }, after: 120 })); continue; }
    children.push(P(l));
  }
}

// ---------- front matter ----------
const front = read("00_front.txt");
const meta = {};
front.filter((l) => l.startsWith("@")).forEach((l) => { const [k, ...v] = l.slice(1).split(": "); meta[k] = v.join(": "); });
const block = (tag) => { const s = front.indexOf(tag); const out = []; for (let i = s + 1; i < front.length && !front[i].startsWith("#"); i++) if (front[i].trim()) out.push(front[i]); return out; };
const center = (t, size, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 0, before: o.before ?? 0 },
  pageBreakBefore: o.pageBreakBefore, children: [new TextRun({ text: t, bold: o.bold ?? true, size })] });

children.push(center(meta.TITLE_TH, 36, { before: 1200, after: 240 }));
children.push(center(meta.TITLE_EN, 30, { bold: false, after: 1200 }));
children.push(center("โดย", 32, { after: 120 }));
children.push(center(meta.AUTHOR, 32, { after: 1600 }));
[meta.DEGREE, meta.FACULTY, meta.YEAR].forEach((t) => children.push(center(t, 32, { after: 120 })));

const fmHead = (t) => center(t, 40, { pageBreakBefore: true, after: 360 });
children.push(fmHead("บทคัดย่อ"));
block("#ABSTRACT_TH").forEach((l) => children.push(l.startsWith("คำสำคัญ") ? P(l, { before: 200, indent: { firstLine: 0 } }) : P(l, { after: 120 })));
children.push(fmHead("Abstract"));
block("#ABSTRACT_EN").forEach((l) => children.push(l.startsWith("Keywords") ? P(l, { before: 200, indent: { firstLine: 0 }, align: AlignmentType.JUSTIFIED }) : P(l, { after: 120, align: AlignmentType.JUSTIFIED })));
children.push(fmHead("กิตติกรรมประกาศ"));
block("#ACK").forEach((l) => children.push(P(l, { after: 120 })));

children.push(fmHead("สารบัญ"));
children.push(new TableOfContents("สารบัญ", { hyperlink: true, headingStyleRange: "1-3" }));
children.push(fmHead("สารบัญตาราง"));
children.push(new TableOfContents("สารบัญตาราง", { hyperlink: true, stylesWithLevels: [{ styleName: "TableCaption", level: 1 }] }));
children.push(fmHead("สารบัญภาพ"));
children.push(new TableOfContents("สารบัญภาพ", { hyperlink: true, stylesWithLevels: [{ styleName: "FigureCaption", level: 1 }] }));
children.push(P("หมายเหตุ: สารบัญทั้งสามหน้าเป็นฟิลด์อัตโนมัติ เมื่อเปิดใน Microsoft Word ให้ตอบ \"Yes\" เพื่ออัปเดตฟิลด์ หรือคลิกขวาที่สารบัญแล้วเลือก Update Field", { size: 26, indent: { firstLine: 0 }, before: 200 }));
children.push(fmHead("คำอธิบายสัญลักษณ์และคำย่อ"));
const abbr = front.slice(front.indexOf("#ABBR") + 1).filter((l) => l.trim().startsWith("|")).map(parseRow);
children.push(table(abbr));

// ---------- chapters ----------
["01_intro.txt", "02_lit.txt", "03_method.txt", "04_results.txt", "05_concl.txt"].forEach((f) => body(read(f)));

// ---------- references + appendices ----------
const refs = read("06_refs.txt");
const ra = refs.indexOf("#REFS"), rb = refs.findIndex((l) => l.startsWith("#APPX"));
children.push(heading(1, "บรรณานุกรม", { pageBreakBefore: true }));
refs.slice(ra + 1, rb).filter((l) => l.trim()).forEach((l, k) => children.push(new Paragraph({
  alignment: AlignmentType.LEFT, indent: { left: 567, hanging: 567 }, spacing: { after: 60 },
  children: [new TextRun({ text: `[${k + 1}] `, size: 30 }), new TextRun({ text: l, size: 30 })] })));
body(refs.slice(rb));

// ---------- document ----------
const doc = new Document({
  creator: "draft", title: meta.TITLE_TH, features: { updateFields: true },
  styles: {
    default: { document: { run: { font: { ascii: FONT, hAnsi: FONT, cs: FONT, eastAsia: FONT }, size: BODY, sizeComplexScript: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 40, bold: true }, paragraph: { spacing: { before: 0, after: 360 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 160, after: 60 }, keepNext: true, outlineLevel: 2 } },
      { id: "TableCaption", name: "Table Caption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true }, paragraph: { spacing: { before: 160, after: 60 }, keepNext: true } },
      { id: "FigureCaption", name: "Figure Caption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true }, paragraph: { spacing: { before: 60, after: 200 } } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 1080, hanging: 360 } } } }] }] },
  sections: [{
    properties: { titlePage: true, page: { size: { width: 12240, height: 15840 }, margin: { top: 2160, bottom: 1440, left: 2160, right: 1440, header: 720 } } },
    headers: {
      default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT], size: 32 })] })] }),
      first: new Header({ children: [new Paragraph({ children: [] })] }),
    },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(process.argv[2], b); console.log("wrote", process.argv[2], b.length); });
