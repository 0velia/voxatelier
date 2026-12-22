"""Make small sample books (txt, docx, epub, pdf) for the vs-book tests.

    python tools/make_book_samples.py crates/vs-book/tests/data
Needs python-docx and reportlab.
"""
import sys, zipfile, pathlib

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "crates/vs-book/tests/data")
OUT.mkdir(parents=True, exist_ok=True)

TITLE = "Hujan di Kota Kecil"
CH1 = ("Bab 1", "Pertemuan", [
    "Hujan turun sejak pagi. Aku berdiri di depan gerbang sekolah, menunggu seseorang yang mungkin tidak akan datang.",
    "\u201cKamu masih di sini?\u201d tanya Rin sambil menutup payungnya.",
    "Aku hanya mengangguk. Entah kenapa, suaraku tidak mau keluar pagi itu, padahal ada banyak hal yang ingin kukatakan kepadanya sejak minggu lalu.",
])
CH2 = ("Bab 2", "Janji", [
    "Sore harinya, langit akhirnya cerah. Kami berjalan pulang lewat jalan kecil di belakang pasar.",
    "\u201cBesok kita ke perpustakaan, ya,\u201d katanya.",
])
LONG = " ".join(["Kalimat panjang ini terus berlanjut tanpa henti supaya paragrafnya lebih dari batas."] * 14)

# ---- txt (UTF-16 with BOM, one paragraph per line)
lines = [TITLE, ""]
for head, sub, paras in (CH1, CH2):
    lines += [head, sub] + paras
lines.insert(6, "* * *")
lines.append(LONG)
(OUT / "sample-utf16.txt").write_bytes("\r\n".join(lines).encode("utf-16"))
# windows-1252 with blank lines between paragraphs
(OUT / "sample-1252.txt").write_bytes("Prolog\n\nCaf\xe9 itu sepi.\nBaris kedua paragraf.\n\nParagraf berikutnya.\n".encode("latin-1"))

# ---- docx
import docx
d = docx.Document()
d.core_properties.title = TITLE
d.add_paragraph("Untuk semua yang menunggu.")
for head, sub, paras in (CH1, CH2):
    d.add_heading(head, level=1)
    d.add_heading(sub, level=2)
    for p in paras:
        d.add_paragraph(p)
    d.add_page_break()
p = d.add_paragraph("Baris satu")
p.add_run().add_break()
p.add_run("baris dua")
d.save(OUT / "sample.docx")

# ---- epub 3 (nav + ncx, toc page in spine, chapter split over two files)
def xhtml(body, title="x"):
    return f'<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>{title}</title><link rel="stylesheet" href="s.css"/></head><body>{body}</body></html>'
files = {
    "OEBPS/cover.xhtml": xhtml('<div><img src="cover.jpg" alt="cover"/></div>'),
    "OEBPS/toc.xhtml": xhtml('<h1>Daftar Isi</h1><p><a href="ch1.xhtml">Bab 1: Pertemuan</a></p><p><a href="ch2.xhtml">Bab 2: Janji</a></p><p><a href="ch3.xhtml">Epilog</a></p>'),
    "OEBPS/nav.xhtml": xhtml('<nav epub:type="toc"><ol><li><a href="ch1.xhtml">Bab 1: Pertemuan</a></li><li><a href="ch2.xhtml#top">Bab 2: Janji</a></li><li><a href="ch3.xhtml">Epilog</a></li></ol></nav>'),
    "OEBPS/ch1.xhtml": xhtml('<h2>Bab 1</h2><h3>Pertemuan</h3>' + "".join(f"<p>{p}</p>" for p in CH1[2][:2])),
    "OEBPS/ch1b.xhtml": xhtml(f"<p>{CH1[2][2]}</p><hr/><p>Malam&nbsp;pun tiba&#8230;</p>"),
    "OEBPS/ch2.xhtml": xhtml('<h1 id="top">Bab 2: Janji</h1>' + "".join(f"<p>{p}</p>" for p in CH2[2]) + "<p>* * *</p><p>Selesai.<br/>Benar-benar selesai.</p>"),
    "OEBPS/ch3.xhtml": xhtml('<p class="title">Epilog</p><p>Bertahun-tahun kemudian, aku masih ingat hujan itu. <ruby>雨<rt>ame</rt></ruby></p>'),
}
opf = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="id">x</dc:identifier><dc:title>{TITLE}</dc:title><dc:language>id</dc:language></metadata>
<manifest>
<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>
<item id="toc" href="toc.xhtml" media-type="application/xhtml+xml"/>
<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
<item id="c1b" href="ch1b.xhtml" media-type="application/xhtml+xml"/>
<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
<item id="c3" href="ch3.xhtml" media-type="application/xhtml+xml"/>
</manifest>
<spine><itemref idref="cover"/><itemref idref="toc"/><itemref idref="c1"/><itemref idref="c1b"/><itemref idref="c2"/><itemref idref="c3"/></spine></package>'''
with zipfile.ZipFile(OUT / "sample.epub", "w") as z:
    z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip")
    z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>', zipfile.ZIP_DEFLATED)
    z.writestr("OEBPS/content.opf", opf, zipfile.ZIP_DEFLATED)
    for k, v in files.items():
        z.writestr(k, v, zipfile.ZIP_DEFLATED)

# ---- pdf (wrapped lines, page numbers, two chapters)
from reportlab.lib.pagesizes import A5
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
ss = getSampleStyleSheet()
def footer(c, doc):
    c.setFont("Helvetica", 9)
    c.drawCentredString(A5[0] / 2, 20, str(doc.page))
story = []
for head, sub, paras in (CH1, CH2):
    story += [Paragraph(head, ss["Heading1"]), Paragraph(sub, ss["Heading2"])]
    for p in paras:
        story += [Paragraph(p.replace("\u201c", '"').replace("\u201d", '"'), ss["BodyText"]), Spacer(1, 6)]
    story.append(PageBreak())
SimpleDocTemplate(str(OUT / "sample.pdf"), pagesize=A5, title=TITLE).build(story, onFirstPage=footer, onLaterPages=footer)
print("written to", OUT)
